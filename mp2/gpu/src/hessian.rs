//! The DF-MP2 Hessian's amplitudes' and response parts' pieces
//! (`docs/mp2_hessian.md`, "The first-order response", "The Hessian"):
//! the orbitals' first-order response U^x over every pair
//! ([`orbital_response`]), F̃^x's blocks ([`fock_block`]), the
//! first-order Y ([`first_order_y`], [`carry_back`]), a coordinate's fit
//! on gpu0 ([`fit_coordinate`]), the response phase over a batch of
//! perturbations on every GPU ([`respond`], over each GPU's [`OnGpu`]),
//! and two host contractions ([`dot`], [`dot_rows`]). Moved from
//! `fb-steps`' `steps/src/steps/mp2/hessian/{mod,amplitudes}.rs` (#3827);
//! the steps `mp2_hessian_amplitudes` and `mp2_hessian_response` call
//! them.

#![forbid(unsafe_code)]

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{
    ForkStream, GpuResources, Part, part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode,
    wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::ResponsePhase;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;
/// The metric factor's triangle.
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
/// The metric factor's diagonal, read.
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// A pinned host end, home while no copy holds it.
type Home<'a> = Option<PinnedScratch<'a, f64>>;

/// The doubles of `phase`'s blocks' shares of `n_pert` perturbations'
/// densities, what [`ResponsePhase::deal`] cuts.
#[must_use]
pub fn shares_len(phase: &ResponsePhase, n_pert: usize) -> usize {
    n_pert * phase.blocks() * phase.shares_len()
}

/// U^x over every orbital pair into `u`, `n × n` column-major, from
/// `hessian_response`'s stacks at coordinate `x` (the module's
/// `docs/mp2_hessian.md`, "The first-order response"): `n_occ` occupied
/// orbitals, `nf` of them frozen.
#[allow(
    clippy::too_many_arguments,
    reason = "the response's arrays spelled out"
)]
pub fn orbital_response(
    (n, o, nf): (usize, usize, usize),
    x: usize,
    cphf: &[f64],
    s: &[f64],
    frozen_active: &[f64],
    u: &mut [f64],
) {
    let v = n - o;
    let s = &s[n * n * x..][..n * n];
    let at = |p: usize, q: usize| p + n * q;
    for q in 0..n {
        for p in 0..n {
            let both_occupied = p < o && q < o;
            u[at(p, q)] = if p >= o && q < o {
                cphf[(p - o) + v * q + v * o * x]
            } else if p < o && q >= o {
                -cphf[(q - o) + v * p + v * o * x] - s[at(p, q)]
            } else if both_occupied && p < nf && q >= nf {
                frozen_active[p + nf * (q - nf) + nf * (o - nf) * x]
            } else if both_occupied && q < nf && p >= nf {
                -frozen_active[q + nf * (p - nf) + nf * (o - nf) * x] - s[at(q, p)]
            } else {
                -0.5 * s[at(p, q)]
            };
        }
    }
}

/// F̃^x's block over the orbitals `range` into `out`, `m × m` with `m` the
/// range's length, symmetrised: `F̃_pq = F^(x)_pq + G(D^x)_pq + U_qp ε_q +
/// ε_p U_pq`, then `½ (F̃ + F̃ᵀ)`, which the response phase requires.
pub fn fock_block(
    n: usize,
    (f, g, u): (&[f64], &[f64], &[f64]),
    eps: &[f64],
    range: Range<usize>,
    out: &mut [f64],
) {
    let m = range.len();
    let tilde = |p: usize, q: usize| {
        let at = p + n * q;
        f[at] + g[at] + u[q + n * p] * eps[q] + eps[p] * u[at]
    };
    for (j, q) in range.clone().enumerate() {
        for (i, p) in range.clone().enumerate() {
            out[i + m * j] = 0.5 * (tilde(p, q) + tilde(q, p));
        }
    }
}

/// The first-order Y of Γ^(x) `gx`, `n_aux n_act n_vir`, into `y`,
/// `n_mo (n_act + n_vir)`: `Cᵀ Λ°` of `gx` against `C_vir`, then `Cᵀ Λᵛ`
/// of it exchanged (into `exchanged`) against `C_act`, each an
/// [`EriManager::lambda`] through `lambda`.
///
/// # Errors
/// The manager's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the two back-transforms' inputs spelled out"
)]
pub fn first_order_y(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    (c, c_act, c_vir): (&[f64], Part<'_, f64>, Part<'_, f64>),
    (q, a, v): (usize, usize, usize),
    gx: &[f64],
    (exchanged, lambda): (&mut [f64], &mut [f64]),
    y: &mut [f64],
) -> Status {
    let n = dims.n_ao;
    for i in 0..a {
        for b in 0..v {
            exchanged[q * (i + a * b)..][..q].copy_from_slice(&gx[q * (b + v * i)..][..q]);
        }
    }
    manager.lambda(dims, basis, held, (gx, a), (c_vir, v), &mut lambda[..n * a])?;
    carry_back(n, &c[..n * n], &lambda[..n * a], &mut y[..n * a]);
    manager.lambda(
        dims,
        basis,
        held,
        (exchanged, v),
        (c_act, a),
        &mut lambda[..n * v],
    )?;
    carry_back(n, &c[..n * n], &lambda[..n * v], &mut y[n * a..]);
    Ok(())
}

/// `Cᵀ Λ` on the host: `out`, `n × l` column-major, from the `n` columns
/// of `c` and the `l` of `lambda`, each `n` long.
pub fn carry_back(n: usize, c: &[f64], lambda: &[f64], out: &mut [f64]) {
    for (l, column) in lambda.chunks_exact(n).enumerate() {
        for (orbital, y) in c.chunks_exact(n).zip(&mut out[n * l..n * (l + 1)]) {
            *y = orbital.iter().zip(column).map(|(c, x)| c * x).sum();
        }
    }
}

/// The sum of the elementwise products of `a` and `b`.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `Σ_pq a_pq ε_p b_pq`, `a` and `b` `n × n` column-major.
#[must_use]
pub fn dot_rows(n: usize, eps: &[f64], a: &[f64], b: &[f64]) -> f64 {
    a.chunks_exact(n)
        .zip(b.chunks_exact(n))
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .zip(eps)
                .map(|((x, y), e)| x * e * y)
                .sum::<f64>()
        })
        .sum()
}

/// A coordinate's fit on gpu0 (`docs/mp2_hessian.md`, "The Hessian"):
/// `store`, Γ^(x) on the host, left as `L⁻ᵀ Γ^(x)`, and in `omega`,
/// `n_aux × n_aux`, the weight
///
/// ```text
/// Ω^(x) = ½ (X + Xᵀ),  X = L⁻ᵀ (P Bᵀ − 2 Γ B̃^xᵀ) L⁻¹,  P = 2 m^x Γ − 2 R
/// ```
///
/// the fit of the store `[Γ^(x), R, Γ]` against `[−4 B, 2 B, −2 B̃^x]`
/// with its six blocks of solves folded to two of `n_aux` columns on the
/// product and one on Γ^(x), since B and Γ are every coordinate's. P
/// comes in `h_p`, the host end of `p`, which then holds Γ^(x) for its
/// solve; B and Γ go up once a batch (`constants`), into the first two
/// thirds of the batch's first-order `B_ia` room, B̃^x into the last.
///
/// **Its stages**, under the caller's `fit`: `upload`, `product`, `trsm`
/// (the weight's two solves, then Γ^(x) up and its solve), `download` and
/// `weight`, each ended over gpu0's stream.
///
/// # Errors
/// A copy's, a gemm's or a trsm's failure.
///
/// # Panics
/// If a host end is held by a copy: every one is home between the calls
/// that take it.
#[allow(
    clippy::too_many_arguments,
    reason = "the fit's device rooms and host ends spelled out"
)]
pub fn fit_coordinate<'a>(
    gpu: &GpuResources,
    (dq, dav): (i32, i32),
    (l, p, slab, y): (
        &DeviceScratch<'a, f64>,
        &mut DeviceScratch<'a, f64>,
        &mut DeviceScratch<'a, f64>,
        &mut DeviceScratch<'a, f64>,
    ),
    (h_p, h_slab, h_y): (&mut Home<'a>, &mut Home<'a>, &mut Home<'a>),
    constants: Option<(&[f64], &[f64])>,
    b_tilde: &[f64],
    store: &mut [f64],
    omega: &mut [f64],
) -> Status {
    let qav = store.len();
    let q = omega.len().isqrt();
    let stage = scope!(trace, "upload");
    let up = |host: &[f64], at: usize, slab: &mut DeviceScratch<'a, f64>, h_slab: &mut Home<'a>| {
        let mut h: PinnedScratch<'a, f64> = h_slab.take().expect("the slab's host end is home");
        h[..qav].copy_from_slice(host);
        let pending = gpu.stream().upload(&mut part_mut(slab, at, qav), h)?;
        *h_slab = Some(turn_read!(pending)?);
        Status::Ok(())
    };
    if let Some((b, gamma)) = constants {
        up(b, 0, slab, h_slab)?;
        up(gamma, qav, slab, h_slab)?;
    }
    up(b_tilde, 2 * qav, slab, h_slab)?;
    let h = h_p.take().expect("P's host end is home");
    *h_p = Some(turn_read!(gpu.stream().upload(&mut *p, h)?)?);
    stage.end([gpu.stream()])?;
    // Y = P Bᵀ − 2 Γ B̃^xᵀ.
    let stage = scope!(trace, "product");
    gpu.gemm(
        OP_N,
        OP_T,
        dq,
        dq,
        dav,
        1.0,
        &*p,
        dq,
        &part(&*slab, 0, qav),
        dq,
        0.0,
        &mut *y,
        dq,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        dq,
        dq,
        dav,
        -2.0,
        &part(&*slab, qav, qav),
        dq,
        &part(&*slab, 2 * qav, qav),
        dq,
        1.0,
        &mut *y,
        dq,
    )?;
    stage.end([gpu.stream()])?;
    // X = L⁻ᵀ Y L⁻¹, then L⁻ᵀ Γ^(x) in P's room.
    let stage = scope!(trace, "trsm");
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, dq, dq, 1.0, l, dq, &mut *y, dq,
    )?;
    fb_recipes::trsm(
        gpu, RIGHT, LOWER, OP_N, NON_UNIT, dq, dq, 1.0, l, dq, &mut *y, dq,
    )?;
    let mut h = h_p.take().expect("P's host end is home");
    h[..qav].copy_from_slice(store);
    *h_p = Some(turn_read!(gpu.stream().upload(&mut *p, h)?)?);
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, dq, dav, 1.0, l, dq, &mut *p, dq,
    )?;
    stage.end([gpu.stream()])?;
    let stage = scope!(trace, "download");
    let h = turn_read!(
        gpu.stream()
            .download(h_p.take().expect("P's host end is home"), &*p)?
    )?;
    store.copy_from_slice(&h[..qav]);
    *h_p = Some(h);
    let x = turn_read!(
        gpu.stream()
            .download(h_y.take().expect("Y's host end is home"), &*y)?
    )?;
    stage.end([gpu.stream()])?;
    let stage = scope!(trace, "weight");
    for (col, out) in omega.chunks_mut(q).enumerate() {
        for (row, w) in out.iter_mut().enumerate() {
            *w = 0.5 * (x[row + q * col] + x[col + q * row]);
        }
    }
    *h_y = Some(x);
    drop(stage);
    Ok(())
}

/// One GPU's carved tenants of the phase.
pub struct OnGpu<'a> {
    /// The phase's scratch.
    pub scratch: DeviceScratch<'a, f64>,
    /// The active then the virtual orbital energies.
    pub eps: DeviceScratch<'a, f64>,
    /// A batch's F̃ blocks.
    pub fock: DeviceScratch<'a, f64>,
    /// The phase's staging.
    pub staging: Option<PinnedScratch<'a, f64>>,
    /// The phase's landing.
    pub landing: Option<PinnedScratch<'a, f64>>,
    /// The Fock blocks' host end.
    pub h_fock: Option<PinnedScratch<'a, f64>>,
}

/// The response phase of `k` perturbations on every GPU (the struct's
/// step 3): their `B̃` in `b_x`, `k` of `n_aux n_act n_vir`, and F̃'s
/// active then virtual blocks in `fock`, `k` of each; R into `gamma_x` and
/// P^(x)_ij and P^(x)_ab added into `p_ij` and `p_ab`, `k` of each, from
/// the blocks' shares in `shares`, its head the phase's.
///
/// # Errors
/// The phase's or a copy's failure.
///
/// # Panics
/// If a host end is held by a copy: every one is home between the calls
/// that take it.
#[allow(
    clippy::too_many_arguments,
    reason = "the phase's inputs and results spelled out"
)]
pub fn respond(
    (gpus, rings): (&mut [&mut GpuResources], &[&ForkStream]),
    ons: &mut [OnGpu<'_>],
    phase: &ResponsePhase,
    (a, v): (usize, usize),
    (b_ia, b_x): (&[f64], &[f64]),
    fock: &[f64],
    (gamma_x, shares): (&mut [f64], &mut [f64]),
    (p_ij, p_ab): (&mut [f64], &mut [f64]),
) -> Status {
    let k = b_x.len() / b_ia.len().max(1);
    let (h_oo, h_vv) = fock.split_at(k * a * a);
    let shares = &mut shares[..shares_len(phase, k)];
    {
        let n_gpus = gpus.len();
        let dealt = phase.deal(n_gpus, gamma_x, shares);
        let work: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(rings)
            .zip(ons.iter_mut())
            .zip(dealt)
            .collect();
        fan_out(work, |(((gpu, ring), on), mut tasks)| {
            let g = gpu.gpu();
            let mut h = on.h_fock.take().expect("the Fock blocks' host end is home");
            h[..h_oo.len()].copy_from_slice(h_oo);
            h[h_oo.len()..h_oo.len() + h_vv.len()].copy_from_slice(h_vv);
            let len = h_oo.len() + h_vv.len();
            let up = gpu
                .stream()
                .upload(&mut part_mut(&mut on.fock, 0, len), h)?;
            on.h_fock = Some(turn_read!(up)?);
            let (staging, landing) = phase.run_share(
                (g, n_gpus),
                gpu,
                ring,
                on.staging.take().expect("the staging is home"),
                on.landing.take().expect("the landing is home"),
                b_ia,
                b_x,
                &part(&on.eps, 0, a),
                &part(&on.eps, a, v),
                &part(&on.fock, 0, h_oo.len()),
                &part(&on.fock, h_oo.len(), h_vv.len()),
                &mut on.scratch,
                &mut tasks,
            )?;
            on.staging = Some(staging);
            on.landing = Some(landing);
            Ok(())
        })?;
    }
    phase.add(shares, p_ij, p_ab);
    Ok(())
}
