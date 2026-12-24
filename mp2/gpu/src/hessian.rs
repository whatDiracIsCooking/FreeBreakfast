//! The DF-MP2 Hessian's amplitudes' and response parts' pieces
//! (`docs/mp2_hessian.md`, "The first-order response", "The Hessian"):
//! the orbitals' first-order response U^x over every pair
//! ([`orbital_response`]), F̃^x's blocks ([`fock_block`]), the
//! first-order Y ([`first_order_y`], [`carry_back`]), a coordinate's fit
//! on gpu0 ([`fit_coordinate`]), the response phase over a batch of
//! perturbations on every GPU ([`respond`], over each GPU's [`OnGpu`]),
//! and two host contractions ([`dot`], [`dot_rows`]); and the
//! amplitudes' part itself over them ([`amplitudes_part`]), its batch
//! ([`Sizing`]), its layout ([`tenants`], [`Tenants`]), its inputs
//! ([`Inputs`]) and host buffers ([`Buffers`]). The `fb-steps` steps
//! `mp2_hessian_amplitudes` and `mp2_hessian_response` call them.

#![forbid(unsafe_code)]

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, HeapBuf, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    ForkStream, GpuResources, Part, part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode,
    wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{CoulombPair, EriDims, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;

use crate::ResponsePhase;

mod response;

pub use response::{
    ResponseBuffers, ResponseInputs, ResponseTenants, response_part, response_tenants,
};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;
/// The metric factor's triangle.
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
/// The metric factor's diagonal, read.
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;
/// gpu0, where the fit runs.
const GPU0: usize = 0;
/// The field's components.
const DIPOLE: usize = 3;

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
    manager.lambda(
        dims,
        basis,
        held,
        ((None, gx), a),
        (c_vir, v),
        &mut lambda[..n * a],
    )?;
    carry_back(n, &c[..n * n], &lambda[..n * a], &mut y[..n * a]);
    manager.lambda(
        dims,
        basis,
        held,
        ((None, exchanged), v),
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

/// The slices and device buffers the amplitudes' part reads: the SCF's
/// C (host, `n × n` column-major) and ε, its C and D on gpu0, the metric
/// on gpu0, `hessian_shell`'s M¹ store, `hessian_response`'s U, frozen-
/// active block, whole stacks `[S, F, G]` and field `[U^F, μ, G(D^F)]`,
/// the MP2 `B_ia` and Γ.
pub struct Inputs<'a> {
    /// C, `n × n` column-major.
    pub c: &'a [f64],
    /// Every orbital's energy.
    pub eps: &'a [f64],
    /// C on gpu0.
    pub c_device: &'a DeviceBuf<f64>,
    /// The SCF's density on gpu0.
    pub d_device: &'a DeviceBuf<f64>,
    /// The fitting metric on gpu0, `n_aux × n_aux`.
    pub metric: &'a DeviceBuf<f64>,
    /// `hessian_shell`'s M¹ store.
    pub metric_first: &'a [f64],
    /// `hessian_response`'s U, the CPHF's virtual-occupied block.
    pub u: &'a [f64],
    /// `hessian_response`'s frozen-active block of U.
    pub frozen_active: &'a [f64],
    /// `hessian_response`'s whole stacks, `[S_po, F_po, G_po]`.
    pub stacks: [&'a [f64]; 3],
    /// `hessian_response`'s field, `[U^F, μ, G(D^F)]`.
    pub field: [&'a [f64]; 3],
    /// The MP2 `B_ia`.
    pub b_ia: &'a [f64],
    /// The MP2 Γ.
    pub gamma: &'a [f64],
}

/// The amplitudes' part's host buffers, charged by a caller's
/// `mem_budget`: the part and the first-order stacks it hands on, and a
/// batch's working slabs.
pub struct Buffers {
    /// The part, `3 n_atom × 3 n_atom`, row x the perturbation's.
    pub rows: HeapBuf<f64>,
    /// P^(x)_ij, `n_act n_act × (3 n_atom + 3)`.
    pub p_ij: HeapBuf<f64>,
    /// P^(x)_ab, `n_vir n_vir × (3 n_atom + 3)`.
    pub p_ab: HeapBuf<f64>,
    /// The first-order Y, `n_mo (n_act + n_vir) × (3 n_atom + 3)`.
    pub y: HeapBuf<f64>,
    /// The rotated stack, `n_mo n_vir × (3 n_atom + 3)`.
    pub rotated: HeapBuf<f64>,
    /// A batch's `B̃^x`, then the R^x the phase leaves, `3 s n_aux n_act
    /// n_vir` each.
    pub b_tilde: HeapBuf<f64>,
    /// A batch's R^x, then its `L⁻ᵀ Γ^(x)`.
    pub gamma_x: HeapBuf<f64>,
    /// The phase's blocks' shares of P^(x).
    pub shares: HeapBuf<f64>,
    /// F̃^x's active blocks then its virtual blocks, a batch's.
    pub fock: HeapBuf<f64>,
    /// Γ^(x), then `L⁻ᵀ Γ^(x)`, `n_aux n_act n_vir`.
    pub store: HeapBuf<f64>,
    /// The two rotations.
    pub partner: HeapBuf<f64>,
    /// Γ with its indices exchanged.
    pub gamma_t: HeapBuf<f64>,
    /// Γ^(x) with its indices exchanged.
    pub gamma_x_t: HeapBuf<f64>,
    /// A back-transform's Λ, `n_ao × n_vir` at most.
    pub lambda: HeapBuf<f64>,
    /// Ω^(x), `n_aux²`.
    pub omega: HeapBuf<f64>,
    /// The Coulomb pair's vector, zeros.
    pub zeros: HeapBuf<f64>,
    /// The pass's terms, a batch's.
    pub term: HeapBuf<f64>,
}

/// The DF-MP2 Hessian's amplitudes' part (`docs/mp2_hessian.md`, "The
/// Hessian"), the `mp2_hessian_amplitudes` step's body: a batch of atoms
/// at a time, `B^[x]`, the rotations, the rotated stack and F̃^x's blocks;
/// the response phase on every GPU ([`respond`]); each coordinate's
/// Γ^(x), its first-order Y ([`first_order_y`]), its fit
/// ([`fit_coordinate`]) and its row; pass two over the batch; then the
/// field's three components. `held` holds every GPU's lock and the
/// manager's, `rings` each GPU's ring stream, gpu0 first; `scratch` is
/// the lease [`tenants`] laid out on every GPU at `sizing`; `(nf, a, v)`
/// the frozen, active and virtual orbitals; `pool` runs the host's metric
/// terms. Into `out`.
///
/// # Errors
/// The manager's, the phase's, a gemm's, a trsm's or a copy's failure;
/// `Unsupported` past a gemm's 32-bit dimension.
///
/// # Panics
/// If a pinned host end is held by a copy, which the loop's sequence
/// never leaves, or with no gpu0 among the tenants.
#[allow(
    clippy::too_many_arguments,
    reason = "the part's manager, GPUs, lease and arrays"
)]
#[allow(clippy::too_many_lines, reason = "the loop, in its order")]
pub fn amplitudes_part(
    manager: &EriManager,
    (eri, basis, aux): (&EriDims, &BasisSet, &BasisSet),
    pool: &HostPool,
    (held, rings): (&mut Held<'_>, &[&ForkStream]),
    scratch: &Lease<'_>,
    ((nf, a, v), sizing): ((usize, usize, usize), &Sizing),
    inp: &Inputs<'_>,
    out: &mut Buffers,
) -> Status {
    let sizing = *sizing;
    let (n, q, n_atom) = (eri.n_ao, eri.n_aux, aux.natoms() as usize);
    let o = nf + a;
    let (qav, x_all) = (q * a * v, 3 * n_atom);
    let (c, eps, c_device) = (inp.c, inp.eps, inp.c_device);
    let [s_stack, f_stack, g_stack] = inp.stacks;
    let (b_ia, gamma) = (inp.b_ia, inp.gamma);
    let c_act = part(c_device, n * nf, n * a);
    let c_vir = part(c_device, n * o, n * v);
    let s = sizing.atoms;
    let (dn, dq, dav) = (dim(n)?, dim(q)?, dim(a * v)?);

    // The tenants, carved once.
    let gpus_n = held.all_gpus().len();
    let mut layouts: Vec<Tenants> = (0..gpus_n)
        .map(|g| tenants((eri, n_atom), (a, v), &sizing, g))
        .collect();
    let pass_past = layouts[GPU0].pass;
    let g0 = layouts[GPU0].gpu0.take().expect("gpu0's tenants");
    let (h_eps, mut ons): (Vec<_>, Vec<OnGpu<'_>>) = layouts
        .into_iter()
        .enumerate()
        .map(|(g, t)| {
            let on = OnGpu {
                scratch: scratch.device(g, t.scratch),
                eps: scratch.device(g, t.eps),
                fock: scratch.device(g, t.fock),
                staging: Some(scratch.pinned(g, t.staging)),
                landing: Some(scratch.pinned(g, t.landing)),
                h_fock: Some(scratch.pinned(g, t.h_fock)),
            };
            (scratch.pinned(g, t.h_eps), on)
        })
        .unzip();
    let mut m1 = scratch.device(GPU0, g0.m1);
    let mut l = scratch.device(GPU0, g0.l);
    let mut tile = scratch.device(GPU0, g0.tile);
    let mut flag = scratch.device(GPU0, g0.flag);
    let mut c_gamma = scratch.device(GPU0, g0.c_gamma);
    let mut z = scratch.device(GPU0, g0.z);
    let mut u = scratch.device(GPU0, g0.u);
    let mut factors = scratch.device(GPU0, g0.factors);
    let mut slab = scratch.device(GPU0, g0.slab);
    let mut product = scratch.device(GPU0, g0.product);
    let mut h_z = Some(scratch.pinned(GPU0, g0.h_z));
    let mut h_u = Some(scratch.pinned(GPU0, g0.h_u));
    let mut h_slab = Some(scratch.pinned(GPU0, g0.h_slab));
    let mut h_y = Some(scratch.pinned(GPU0, g0.h_y));
    let mut h_m1 = scratch.pinned(GPU0, g0.h_m1);
    let mut pass_scratch = ResidentScratch::new(scratch, (0, 0));
    let mut transform_scratch = ResidentScratch::new(scratch, pass_past);

    // The constants: the active energies on every GPU, M¹ on gpu0, L
    // and c_Γ = L⁻ᵀ Γ; Γ with its indices exchanged on the host.
    let stage = scope!("constants");
    {
        let mut gpus = held.all_gpus();
        for ((gpu, on), mut h) in gpus.iter_mut().zip(ons.iter_mut()).zip(h_eps) {
            h.copy_from_slice(&eps[nf..n]);
            // Nothing rewrites the host end: the `Pending` is dropped,
            // its bytes carved to the step's end.
            drop(gpu.stream().upload(&mut on.eps, h)?);
        }
    }
    pool.install(|| metric_first_gather(aux, inp.metric_first, &mut h_m1));
    let mut staged = h_z.take().expect("Z's host end is home");
    staged.copy_from_slice(gamma);
    {
        let gpu = held.gpu(GPU0);
        drop(gpu.stream().upload(&mut m1, h_m1)?);
        let up = gpu.stream().upload(&mut c_gamma, staged)?;
        gpu.stream().copy_device(&mut l, inp.metric)?;
        // The manager factored this metric at its build and refused one
        // not positive definite: the flag is not read again.
        fb_recipes::cholesky(gpu, q, &mut l, &mut tile, &mut flag)?;
        fb_recipes::trsm(
            gpu,
            LEFT,
            LOWER,
            OP_T,
            NON_UNIT,
            dq,
            dav,
            1.0,
            &l,
            dq,
            &mut c_gamma,
            dq,
        )?;
        h_z = Some(turn_read!(up)?);
    }
    for i in 0..a {
        for b in 0..v {
            out.gamma_t[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
        }
    }
    out.zeros.fill(0.0);
    // Each aux atom's functions.
    let aux_rows: Vec<Range<usize>> = (0..n_atom as u32)
        .map(|atom| {
            let first = aux.atom_shell_offset(atom);
            let end = first + aux.atom_shell_count(atom);
            let at = |shell: u32| {
                if shell < aux.nshells() {
                    aux.ao_offset_sphe(shell) as usize
                } else {
                    q
                }
            };
            at(first)..at(end)
        })
        .collect();
    drop(stage);

    let batches = n_atom.div_ceil(s);
    for batch in 0..batches {
        let atoms = batch * s..((batch + 1) * s).min(n_atom);
        let (x0, k) = (3 * atoms.start, 3 * atoms.len());
        let phase = sizing.phases[usize::from(atoms.len() < s)];

        // 1. B^[x] of the batch's coordinates, carried to the host.
        let stage = scope!("first-order B_ia");
        let blocks = &mut out.b_tilde[..];
        manager.transform_derivative(
            eri,
            (basis, aux),
            held,
            &mut transform_scratch,
            atoms.clone(),
            (c_act, a),
            (c_vir, v),
            part(&m1, 0, 3 * q * q),
            (&mut slab, s),
            |gpu, run, of| {
                let len = 3 * run.len() * qav;
                let at = 3 * (run.start - atoms.start) * qav;
                let h = h_slab.take().expect("the slab's host end is home");
                let h = turn_read!(gpu.stream().download(h, &of)?)?;
                blocks[at..at + len].copy_from_slice(&h[..len]);
                h_slab = Some(h);
                Ok(())
            },
        )?;
        // 2. The rotations, the rotated stack and F̃^x's blocks.
        for c_at in 0..k {
            let x = x0 + c_at;
            let mut staged = h_u.take().expect("U's host end is home");
            orbital_response(
                (n, o, nf),
                x,
                inp.u,
                s_stack,
                inp.frozen_active,
                &mut staged,
            );
            let (f_x, g_x) = (
                &f_stack[n * n * x..][..n * n],
                &g_stack[n * n * x..][..n * n],
            );
            let (oo, vv) = out.fock.split_at_mut(k * a * a);
            fock_block(
                n,
                (f_x, g_x, &staged),
                eps,
                nf..o,
                &mut oo[a * a * c_at..][..a * a],
            );
            fock_block(
                n,
                (f_x, g_x, &staged),
                eps,
                o..n,
                &mut vv[v * v * c_at..][..v * v],
            );
            {
                let gpu = held.gpu(GPU0);
                let up = gpu.stream().upload(&mut u, staged)?;
                // C U^x over the active and the virtual columns.
                gpu.gemm(
                    OP_N,
                    OP_N,
                    dn,
                    dim(a + v)?,
                    dn,
                    1.0,
                    c_device,
                    dn,
                    &part(&u, n * nf, n * (a + v)),
                    dn,
                    0.0,
                    &mut part_mut(&mut factors, 0, n * (a + v)),
                    dn,
                )?;
                h_u = Some(turn_read!(up)?);
            }
            let factor_o = part(&factors, 0, n * a);
            let factor_v = part(&factors, n * a, n * v);
            let (one, rest) = out.partner.split_at_mut(qav);
            manager.transform(eri, basis, held, (factor_o, a), (c_vir, v), (None, one))?;
            manager.transform(
                eri,
                basis,
                held,
                (c_act, a),
                (factor_v, v),
                (None, &mut rest[..qav]),
            )?;
            let bt = &mut out.b_tilde[qav * c_at..][..qav];
            for ((b, r1), r2) in bt.iter_mut().zip(&*one).zip(&rest[..qav]) {
                *b += r1 + r2;
            }
            manager.lambda(
                eri,
                basis,
                held,
                ((None, &out.gamma_t[..]), v),
                (factor_o, a),
                &mut out.lambda[..n * v],
            )?;
            carry_back(
                n,
                &c[..n * n],
                &out.lambda[..n * v],
                &mut out.rotated[n * v * x..][..n * v],
            );
        }
        drop(stage);

        // 3. The response phase on every GPU.
        let stage = scope!("response phase");
        respond(
            (&mut held.all_gpus(), rings),
            &mut ons,
            &phase,
            (a, v),
            (b_ia, &out.b_tilde[..k * qav]),
            &out.fock[..k * (a * a + v * v)],
            (&mut out.gamma_x[..k * qav], &mut out.shares[..]),
            (
                &mut out.p_ij[a * a * x0..][..a * a * k],
                &mut out.p_ab[v * v * x0..][..v * v * k],
            ),
        )?;
        drop(stage);

        // 4. Each coordinate's Γ^(x), its Y, its fit and its row.
        for c_at in 0..k {
            let x = x0 + c_at;
            let (atom, axis) = (x / 3, x % 3);
            let rows = aux_rows[atom].clone();
            let stage = scope!("metric response");
            {
                let gpu = held.gpu(GPU0);
                gpu.stream().zero(&mut z)?;
                if !rows.is_empty() {
                    let (p0, na) = (rows.start, dim(rows.len())?);
                    let m1_rows = part(&m1, axis * q * q + p0, q * q - p0);
                    // Z's rows on A += M¹_k[A, :] c_Γ, then Z += M¹_k[A, :]ᵀ c_Γ[A, :].
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        na,
                        dav,
                        dq,
                        1.0,
                        &m1_rows,
                        dq,
                        &c_gamma,
                        dq,
                        1.0,
                        &mut part_mut(&mut z, p0, qav - p0),
                        dq,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        dq,
                        dav,
                        na,
                        1.0,
                        &m1_rows,
                        dq,
                        &part(&c_gamma, p0, qav - p0),
                        dq,
                        1.0,
                        &mut z,
                        dq,
                    )?;
                }
                fb_recipes::trsm(
                    gpu, LEFT, LOWER, OP_N, NON_UNIT, dq, dav, 1.0, &l, dq, &mut z, dq,
                )?;
                let h = h_z.take().expect("Z's host end is home");
                let mut h = turn_read!(gpu.stream().download(h, &z)?)?;
                // Γ^(x) = R − ½ m^x Γ, and in Z's host end the fit's
                // left factor P = 2 m^x Γ − 2 R.
                let r = &out.gamma_x[qav * c_at..][..qav];
                for ((g, r), z) in out.store.iter_mut().zip(r).zip(h.iter_mut()) {
                    *g = r - 0.5 * *z;
                    *z = 2.0 * (*z - r);
                }
                h_z = Some(h);
            }
            drop(stage);
            // The first-order Y: Γ^(x) as it lies and exchanged.
            let stage = scope!("first-order Y");
            first_order_y(
                manager,
                (eri, basis),
                held,
                (c, c_act, c_vir),
                (q, a, v),
                &out.store[..qav],
                (&mut out.gamma_x_t[..], &mut out.lambda[..]),
                &mut out.y[n * (a + v) * x..][..n * (a + v)],
            )?;
            drop(stage);
            // The fit, L⁻ᵀ Γ^(x) and Ω^(x); pass two over L⁻ᵀ Γ^(x).
            let stage = scope!("fit");
            {
                let gpu = held.gpu(GPU0);
                fit_coordinate(
                    gpu,
                    (dq, dav),
                    (&l, &mut z, &mut slab, &mut product),
                    (&mut h_z, &mut h_slab, &mut h_y),
                    (c_at == 0).then_some((b_ia, gamma)),
                    &out.b_tilde[qav * c_at..][..qav],
                    &mut out.store[..],
                    &mut out.omega[..],
                )?;
            }
            drop(stage);
            // L⁻ᵀ Γ^(x) kept in the coordinate's slab of R^x, which
            // the phase left and Γ^(x) has read, for the batch's pass
            // two; the metric's term into the row meanwhile.
            out.gamma_x[qav * c_at..][..qav].copy_from_slice(&out.store[..qav]);
            let stage = scope!("metric");
            let weight = pool.install(|| metric_gradient(aux, &out.omega));
            out.rows[x_all * x..][..x_all].copy_from_slice(&weight);
            drop(stage);
        }
        // 5. Pass two once over the batch's k fitted Γ^(x), the
        // derivative integrals shared by its densities.
        let pairs: [CoulombPair<'_>; 1] = [(&out.zeros[..], part(inp.d_device, 0, n * n))];
        let terms = &mut out.term[..k * x_all];
        manager.three_center(
            eri,
            (basis, aux),
            held,
            &mut pass_scratch,
            &pairs,
            fb_integrals::df_eri::Store::new(&out.gamma_x[..k * qav], c_vir, c_act, 2.0),
            terms,
            None,
        )?;
        for (row, t) in out.rows[x_all * x0..][..k * x_all].iter_mut().zip(&*terms) {
            *row += t;
        }
    }

    // The field's three components (`docs/mp2_hessian.md`, "The
    // polarizability"): at `hessian_response`'s U^F, `F^[F] = μ_c` and
    // G(D^F), the rotated stack K^F, `B̃^F = U^Fᵀ B + B U^F` and F̃^F's
    // blocks; then one response phase over the three, and each one's Y
    // at Γ^(F) = R^F, `T^[F]` and `M^F` being zero.
    let stage = scope!("the field's first-order amplitudes");
    let [u_field, mu_field, g_field] = inp.field;
    for component in 0..DIPOLE {
        let at = n * n * component;
        let mut staged = h_u.take().expect("U's host end is home");
        staged.copy_from_slice(&u_field[at..][..n * n]);
        let (oo, vv) = out.fock.split_at_mut(DIPOLE * a * a);
        for (range, block) in [
            (nf..o, &mut oo[a * a * component..][..a * a]),
            (o..n, &mut vv[v * v * component..][..v * v]),
        ] {
            fock_block(
                n,
                (&mu_field[at..][..n * n], &g_field[at..][..n * n], &staged),
                eps,
                range,
                block,
            );
        }
        {
            let gpu = held.gpu(GPU0);
            let up = gpu.stream().upload(&mut u, staged)?;
            // C U^F over the active and the virtual columns.
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dim(a + v)?,
                dn,
                1.0,
                c_device,
                dn,
                &part(&u, n * nf, n * (a + v)),
                dn,
                0.0,
                &mut part_mut(&mut factors, 0, n * (a + v)),
                dn,
            )?;
            h_u = Some(turn_read!(up)?);
        }
        let factor_o = part(&factors, 0, n * a);
        let factor_v = part(&factors, n * a, n * v);
        let bt = &mut out.b_tilde[qav * component..][..qav];
        manager.transform(eri, basis, held, (factor_o, a), (c_vir, v), (None, bt))?;
        let rest = &mut out.partner[..qav];
        manager.transform(eri, basis, held, (c_act, a), (factor_v, v), (None, rest))?;
        for (b, r) in bt.iter_mut().zip(&*rest) {
            *b += r;
        }
        manager.lambda(
            eri,
            basis,
            held,
            ((None, &out.gamma_t[..]), v),
            (factor_o, a),
            &mut out.lambda[..n * v],
        )?;
        carry_back(
            n,
            &c[..n * n],
            &out.lambda[..n * v],
            &mut out.rotated[n * v * (x_all + component)..][..n * v],
        );
    }
    respond(
        (&mut held.all_gpus(), rings),
        &mut ons,
        &sizing.phases[2],
        (a, v),
        (b_ia, &out.b_tilde[..DIPOLE * qav]),
        &out.fock[..DIPOLE * (a * a + v * v)],
        (&mut out.gamma_x[..DIPOLE * qav], &mut out.shares[..]),
        (
            &mut out.p_ij[a * a * x_all..],
            &mut out.p_ab[v * v * x_all..],
        ),
    )?;
    for component in 0..DIPOLE {
        first_order_y(
            manager,
            (eri, basis),
            held,
            (c, c_act, c_vir),
            (q, a, v),
            &out.gamma_x[qav * component..][..qav],
            (&mut out.gamma_x_t[..], &mut out.lambda[..]),
            &mut out.y[n * (a + v) * (x_all + component)..][..n * (a + v)],
        )?;
    }
    drop(stage);
    Ok(())
}

/// The amplitudes' part's batch and the phases cut from one grant
/// (`[mp2] mem_per_gpu`).
#[derive(Clone, Copy)]
pub struct Sizing {
    /// The atoms a batch.
    pub atoms: usize,
    /// The phase of a whole batch, of the last, and of the field's three
    /// components, each cut from the grant a whole batch's slab leaves.
    pub phases: [ResponsePhase; 3],
    /// The atoms of the last batch.
    pub last: usize,
}

impl Sizing {
    /// The most device, staging and landing doubles any phase takes, and
    /// the most host doubles of their shares.
    #[must_use]
    pub fn most(&self) -> (usize, usize, usize, usize) {
        let perturbations = [3 * self.atoms, 3 * self.last, DIPOLE];
        let most = |len: fn(&ResponsePhase) -> usize| self.phases.iter().map(len).max();
        (
            most(ResponsePhase::device_len).unwrap_or(0),
            most(ResponsePhase::staging_len).unwrap_or(0),
            most(ResponsePhase::landing_len).unwrap_or(0),
            self.phases
                .iter()
                .zip(perturbations)
                .map(|(phase, k)| shares_len(phase, k))
                .max()
                .unwrap_or(0),
        )
    }
}

impl Sizing {
    /// The fewest bytes a batch takes: one atom's first-order `B_ia`, `3
    /// n_aux n_act n_vir` doubles, and the response phase's least.
    #[must_use]
    pub fn least_bytes(q: usize, (a, v): (usize, usize)) -> usize {
        (3 * q * a * v * size_of::<f64>()).saturating_add(ResponsePhase::least_bytes(q, a, v))
    }

    /// The batch at `q` aux functions over `n_atom` atoms within `limit`
    /// bytes: of the batches whose first-order `B_ia` leaves the phase its
    /// least, the one of the fewest tasks over every batch, the wider on a
    /// tie.
    ///
    /// # Errors
    /// `InvalidConfig` for `limit` under [`Sizing::least_bytes`], naming
    /// `[mp2] mem_per_gpu` and the bytes; `Unsupported` for a batch of one
    /// atom past the 32-bit extents.
    pub fn new(q: usize, n_atom: usize, (a, v): (usize, usize), limit: usize) -> Result<Sizing> {
        let slab = |s: usize| 3 * s * q * a * v * size_of::<f64>();
        let phase = ResponsePhase::least_bytes(q, a, v);
        let least = slab(1).saturating_add(phase);
        if limit < least {
            return Err(Error::config(format!(
                "[mp2] mem_per_gpu = {limit} holds no batch of the mp2_hessian_amplitudes step: one \
             atom's first-order B_ia, {q} aux functions × {a} occupied × {v} virtual orbitals \
             three times, and the response phase's least need {least} bytes"
            )));
        }
        let fits = |s: usize| i32::try_from(3 * s * a * v).is_ok() && slab(s) + phase <= limit;
        let widest = (1..=n_atom).rev().find(|&s| fits(s)).ok_or_else(|| {
            Error::unsupported(format!(
                "the mp2_hessian_amplitudes step: a batch of one atom's {} columns pass a 32-bit \
             extent",
                3 * a * v
            ))
        })?;
        // Each batch at s atoms, the phase cut from what its slab leaves, and
        // the walk's tasks over every batch.
        let at = |s: usize| {
            let grant = limit - slab(s);
            let last = n_atom - s * (n_atom.div_ceil(s) - 1);
            let cut = |k: usize| ResponsePhase::new(q, a, v, k, grant);
            let phases = [cut(3 * s)?, cut(3 * last)?, cut(DIPOLE)?];
            let tasks = (n_atom.div_ceil(s) - 1) * phases[0].tasks() + phases[1].tasks();
            Some((
                tasks,
                Sizing {
                    atoms: s,
                    phases,
                    last,
                },
            ))
        };
        // The fewest tasks, the wider batch on a tie.
        (1..=widest)
            .rev()
            .filter_map(at)
            .min_by_key(|&(tasks, _)| tasks)
            .map(|(_, sizing)| sizing)
            .ok_or_else(|| Error::unsupported("the mp2_hessian_amplitudes step: no phase fits"))
    }
}

/// The amplitudes' part's scratch on GPU `gpu`, one layout for a caller's
/// `mem_budget` declaration and [`amplitudes_part`]'s carving: at the start of each kind pass two's,
/// then on gpu0 the transform's records; then the phase's
/// scratch and staging, the orbital energies and a batch's Fock blocks;
/// and on gpu0 M¹, L, the tile and flag of its factorization, `c_Γ`, Z,
/// U^x, `C U^x`, the first-order `B_ia` of a batch, whose room the fit
/// takes once the batch's has come down, and the fit's product, `n_aux²`,
/// with their host ends.
pub struct Tenants {
    /// Every device span.
    pub device: Layout,
    /// Every pinned span.
    pub pinned: Layout,
    /// The `past` of the transform.
    pass: (usize, usize),
    scratch: Span<f64>,
    eps: Span<f64>,
    fock: Span<f64>,
    staging: Span<f64>,
    landing: Span<f64>,
    h_eps: Span<f64>,
    h_fock: Span<f64>,
    gpu0: Option<Gpu0>,
}

/// gpu0's tenants past the others'.
struct Gpu0 {
    m1: Span<f64>,
    l: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    c_gamma: Span<f64>,
    z: Span<f64>,
    u: Span<f64>,
    factors: Span<f64>,
    slab: Span<f64>,
    product: Span<f64>,
    h_m1: Span<f64>,
    h_z: Span<f64>,
    h_u: Span<f64>,
    h_slab: Span<f64>,
    h_y: Span<f64>,
}

/// The layout at `eri` over `n_atom` atoms, `(a, v)` orbitals and `sizing`
/// on GPU `gpu`.
#[must_use]
pub fn tenants(
    (eri, n_atom): (&EriDims, usize),
    (a, v): (usize, usize),
    sizing: &Sizing,
    gpu: usize,
) -> Tenants {
    let (n, q) = (eri.n_ao, eri.n_aux);
    let qav = q * a * v;
    let pass = EriManager::three_center_scratch(eri, n_atom, 1, (0, 0));
    let transform = EriManager::transform_derivative_scratch(eri, pass);
    let ahead = if gpu == GPU0 { transform } else { pass };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(ahead.0);
    let _: Span<u8> = pinned.span(ahead.1);
    let (d_len, s_len, l_len, _) = sizing.most();
    let fock = 3 * sizing.atoms * (a * a + v * v);
    let mut t = Tenants {
        pass,
        scratch: device.span(d_len),
        eps: device.span(a + v),
        fock: device.span(fock),
        staging: pinned.span(s_len),
        landing: pinned.span(l_len),
        h_eps: pinned.span(a + v),
        h_fock: pinned.span(fock),
        gpu0: None,
        device: Layout::new(),
        pinned: Layout::new(),
    };
    t.gpu0 = (gpu == GPU0).then(|| Gpu0 {
        m1: device.span(3 * q * q),
        l: device.span(q * q),
        tile: device.span(fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE),
        flag: device.span(1),
        c_gamma: device.span(qav),
        z: device.span(qav),
        u: device.span(n * n),
        factors: device.span(n * n),
        slab: device.span(3 * sizing.atoms * qav),
        product: device.span(q * q),
        h_m1: pinned.span(3 * q * q),
        h_z: pinned.span(qav),
        h_u: pinned.span(n * n),
        h_slab: pinned.span(3 * sizing.atoms * qav),
        h_y: pinned.span(q * q),
    });
    t.device = device;
    t.pinned = pinned;
    t
}

/// A gemm's dimension.
///
/// # Errors
/// `Unsupported` past an `i32`.
pub fn dim(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| {
        Error::unsupported(format!(
            "mp2_hessian_amplitudes: {n} is past a gemm's dimension"
        ))
    })
}
