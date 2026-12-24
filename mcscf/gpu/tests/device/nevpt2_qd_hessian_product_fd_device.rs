//! `fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product` against the
//! five-point difference (tier 4, `docs/nevpt2_hessian.md`, "The
//! Hessian-vector product", "The bars"): SC-QD's product of E\[W\] + Φ^SA
//! in (h, B, {c_r}) at fixed weights, on `common::water`'s state-averaged
//! point (`Sa`): `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,4), all-electron, its SA2 at (0.5, 0.5) solved from its committed
//! start and canonicalized over f^SA, then its correlated core and its
//! virtuals each mixed on the host by `MIXED_SEEDS`' rotations (h and B
//! carried there; the roots, over the active space, unmoved), as
//! `nevpt2_qd_hessian_product_device.rs`'s point, in a fixed gauge
//! (`Sa::gauged`): every canonical orbital's sign and each root's
//! read off a fixed random vector on the host, before the integrals are
//! taken, so the point, the mixing and the seeded directions' frame are
//! the same on every card (the canonicalization's eigensolver picks each
//! orbital's sign, which the mixing would otherwise carry into the point). W = R Rᵀ at R =
//! (0.8, 0.6), a state's form; the multipliers z seeded on the host,
//! symmetric over the core–core and virtual–virtual pairs, as z^c is laid
//! out.
//!
//! - **Each of the product's ḣ̄, Λ̇, ẏ, Ẋ and Ȧ against the five-point
//!   difference of `qd_adjoint` plus `zc::adjoint`** (E\[W\]'s adjoint over
//!   SC's pair walk at W, then Φ^SA's at the weights onto it, at fixed z),
//!   X = 2 h h̄ + 2 B Λ and A = X − Xᵀ formed on the host at each shifted
//!   point, along four random directions: two (ḣ, Ḃ, 0) (`TAKEN`'s seeds;
//!   ḣ symmetric, each Ḃ_L symmetric in its orbital pair, both of unit
//!   norm), one (0, 0, {u_r}) and one (ḣ, Ḃ, {u_r}), each u_r a singlet
//!   orthogonal to every root and of unit norm, the raw functional (every
//!   c_r + s u_r unnormalized), the committed difference
//!   (`tests/data/nevpt2_qd_hessian_product_fd_device_fd.json`, the
//!   generator below): h̄, every root's raw ȳ_r, X and A whole, Λ at
//!   `SAMPLES` elements seeded on the host and in one contraction with a
//!   fixed random weight over all of it. ḣ̄, Λ̇, Ẋ and Ȧ are the raw
//!   tangents along (ḣ, Ḃ, u), u_r = ċ_r here being its own generator; the
//!   product's y is the Hessian in K's gradient over raw directions
//!   (`hessian_product`'s "The QD product"), so the check takes the
//!   differenced ẏ_r there on the host, by that section's K*(M) with the
//!   test's own base ȳ_r, the roots and u_r, and holds the product's y to
//!   it. Each element within `DIFFERENCE` = 1e-7 of its output's largest
//!   element, the contraction within 1e-7 of its term scale, Σ |w Λ̇|.
//!   The guard is every pair walk element's eight class energies, Φ^SA and
//!   the base adjoint's contractions with fixed weights, within 1e-9. The
//!   step and the bar: the bar is the difference's truncation
//!   `h⁴ A⁽⁵⁾ / 30` and its rounding `~ ε |A| / h`; the generator prints its
//!   half-step ladder, whose change at `TAKEN.h` against `h / 2` is the
//!   truncation's measure, at SC's h = 2⁻¹⁴ (`nevpt2_hessian_product_device.rs`).
//!   On the gfx1200 the ladder moved by at most 9.8e-10 of an output's
//!   largest element (the raw y along the second direction), the rounding
//!   of y's sums over h, about twice the step's: the difference at h is
//!   within about 5e-10 and the bar holds it with a margin of two hundred.
//!   The product met it within 4.4e-10 at worst (ẏ along the first
//!   direction, of its largest element), on the gfx1200 and the RTX 3080
//!   alike, the guard within 2e-14 on both.
//! - **No empty tuple populated** along any direction, every ket of every
//!   report: the product is then the derivative the difference takes.
//!
//! The probe, its check ([`check`]) and its generator ([`generate`]) take
//! the pair walk and W as parameters: `nevpt2_qd_pc_hessian_product_fd_device.rs`
//! runs them over PC's, and `nevpt2_qd_coupling_hessian_product_fd_device.rs`
//! at a coupling's trace-0 W^PQ, each into its own reference.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product_pool;
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product_pool, product_len, qd_pc_hessian_product, qd_pc_hessian_product_scratch,
    qd_sc_hessian_product, qd_sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::pc_adjoint::{
    pc_effective_hamiltonian_adjoint, pc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::qd_adjoint::{adjoint_scratch, arrays_len, qd_adjoint};
use fb_mcscf::nevpt2::qd_hvp::{PcQdLifts, QdEmptyReport};
use fb_mcscf::nevpt2::sc_adjoint::{
    sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::zc;

use crate::common;

use common::water::{
    self, BATCH, Cas, Contraction, EriS, MIXED_SEEDS, Run, SA_PC_FLOOR, Sa, Shared,
};
use common::{fd, singlet};

const TEST: &str = "nevpt2_qd_hessian_product_fd_device";
/// The step, the samples' seed and the directions' seeds, PC's
/// (`nevpt2_qd_pc_hessian_product_fd_device.rs`) too.
pub(crate) const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_061_035_156_25,
    seed: 40_900,
    directions: [40_901, 40_902],
};
/// The state average's weights.
const SA2: [f64; 2] = [0.5, 0.5];
/// A state's W = R_P R_Pᵀ at R_P = (0.8, 0.6), PC's
/// (`nevpt2_qd_pc_hessian_product_fd_device.rs`) too, and the coupling's
/// control (`nevpt2_qd_coupling_hessian_product_fd_device.rs`).
pub(crate) const W: [f64; 4] = [0.64, 0.48, 0.48, 0.36];
/// The directions of the run: two (ḣ, Ḃ, 0), one (0, 0, {u_r}) and one
/// (ḣ, Ḃ, {u_r}).
const K: usize = 4;
/// Λ̇'s elements the reference holds, of each direction.
const SAMPLES: usize = 256;
/// Each tangent against the difference, of its output's largest element.
const DIFFERENCE: f64 = 1e-7;
/// The guard, absolute.
const GUARD: f64 = 1e-9;
/// The point's gauge (`Sa::gauged`): the canonical orbitals' and
/// the roots' signs each read off a fixed random vector on the host.
const GAUGE: [u64; 2] = [40_910, 40_911];

/// One evaluation of the adjoint or its tangent, as the reference holds
/// it: h̄ whole, y whole (every root's), Λ at the samples, Λ against the
/// weight, and X and A whole.
#[derive(Clone, Default)]
struct Held3 {
    h: Vec<f64>,
    y: Vec<f64>,
    lambda: Vec<f64>,
    x: Vec<f64>,
    a: Vec<f64>,
    contraction: f64,
    /// Σ |w Λ|, the contraction's term scale.
    scale: f64,
    /// Λ's largest element.
    largest: f64,
}

impl Held3 {
    fn of(h: &[f64], y: &[f64], lambda: &[f64], (x, a): (&[f64], &[f64])) -> Held3 {
        let (at, w) = (samples(lambda.len()), weight(lambda.len()));
        Held3 {
            h: h.to_vec(),
            y: y.to_vec(),
            lambda: at.iter().map(|&i| lambda[i]).collect(),
            x: x.to_vec(),
            a: a.to_vec(),
            contraction: lambda.iter().zip(&w).map(|(a, b)| a * b).sum(),
            scale: lambda.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum(),
            largest: largest(lambda),
        }
    }

    fn flat(&self) -> Vec<f64> {
        let mut v = self.h.clone();
        v.extend(&self.y);
        v.extend(&self.lambda);
        v.push(self.contraction);
        v.extend(&self.x);
        v.extend(&self.a);
        v
    }
}

/// X = 2 h h̄ + 2 Σ_L B^L Λ_L on the host, column-major `m²` (X_xy at
/// `x + m y`), h and h̄ `[p][q]`, B and Λ `[p][q][Q]`; and A = X − Xᵀ.
fn host_source(
    (h, h_bar): (&[f64], &[f64]),
    (b, lambda): (&[f64], &[f64]),
    (m, q): (usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; m * m];
    for xx in 0..m {
        for y in 0..m {
            let mut v = 0.0;
            for r in 0..m {
                v += h[xx * m + r] * h_bar[r * m + y];
                let (br, lr) = (q * (r + m * xx), q * (y + m * r));
                v += (0..q).map(|l| b[br + l] * lambda[lr + l]).sum::<f64>();
            }
            x[xx + m * y] = 2.0 * v;
        }
    }
    let a = (0..m * m).map(|k| x[k] - x[(k % m) * m + k / m]).collect();
    (x, a)
}

/// The fixed multipliers z on the host: symmetric, over the core–core and
/// the virtual–virtual pairs off the diagonal, 0.05 in scale.
fn multipliers(m: usize, nc: usize, v0: usize) -> Vec<f64> {
    let r = fd::direction(TAKEN.seed + 30, m * m);
    let mut z = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..p {
            if (p < nc && qq < nc) || (p >= v0 && qq >= v0) {
                let v = 0.05 * m as f64 * r[p * m + qq];
                z[p * m + qq] = v;
                z[qq * m + p] = v;
            }
        }
    }
    z
}

/// splitmix64's stream from `seed`.
fn stream(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Λ's sampled elements, seeded on the host.
fn samples(len: usize) -> Vec<usize> {
    let mut next = stream(TAKEN.seed);
    (0..SAMPLES)
        .map(|_| (next() % len as u64) as usize)
        .collect()
}

/// Λ's fixed weight.
fn weight(len: usize) -> Vec<f64> {
    fd::direction(TAKEN.seed + 1, len)
}

/// Direction `seed`'s ḣ (symmetric `m²`) and Ḃ (each Ḃ_L symmetric in its
/// orbital pair, `[p][r][Q]`), each of unit norm.
fn direction(seed: u64, m: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    let h = fd::direction(seed * 100, m * m);
    let b = fd::direction(seed * 100 + 1, m * m * q);
    let h: Vec<f64> = (0..m * m)
        .map(|k| 0.5 * (h[k] + h[(k % m) * m + k / m]))
        .collect();
    let b: Vec<f64> = (0..m * m * q)
        .map(|k| {
            let (p, r, l) = (k / (m * q), (k / q) % m, k % q);
            0.5 * (b[k] + b[(r * m + p) * q + l])
        })
        .collect();
    (unit(h), unit(b))
}

/// A CI direction from `seed`: a singlet orthogonal to every root of
/// `roots` (stacked), of unit norm.
fn ci_direction<E>(s: &Shared<E>, roots: &[f64], seed: u64) -> Vec<f64> {
    let dim = s.dim();
    let mut u = singlet(&s.alpha, &s.beta, &fd::direction(seed, dim));
    for c in roots.chunks(dim) {
        let along: f64 = u.iter().zip(c).map(|(u, c)| u * c).sum();
        u.iter_mut().zip(c).for_each(|(u, c)| *u -= along * c);
    }
    unit(u)
}

/// The point's h and B (`[p][q]` and `[p][q][Q]` over every orbital) at
/// the orbitals with the correlated core and the virtuals each mixed by
/// `MIXED_SEEDS`' rotations, as `Water::load` mixes C: orbital `p0 + i`
/// becomes `Σ_k u_ik` orbital `p0 + k`.
fn mixed<E>(s: &Shared<E>, h: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let w = &s.water;
    let (m, q) = (w.n_mo, s.dims.n_aux);
    let mut u = vec![0.0; m * m];
    (0..m).for_each(|p| u[p * m + p] = 1.0);
    let (core, v0) = (w.n_core - 1, w.n_core + w.n_act);
    let virt = m - v0;
    for (p0, len, seed) in [(1, core, MIXED_SEEDS[0]), (v0, virt, MIXED_SEEDS[1])] {
        let r = water::rotation(seed, len);
        for i in 0..len {
            for k in 0..len {
                u[(p0 + i) * m + p0 + k] = r[i * len + k];
            }
        }
    }
    // x'[p][r][..] = Σ u[p][p'] u[r][r'] x[p'][r'][..], one index at a time.
    let turn = |x: &[f64], rest: usize| -> Vec<f64> {
        let mut once = vec![0.0; x.len()];
        for p in 0..m {
            for pp in 0..m {
                let c = u[p * m + pp];
                if c != 0.0 {
                    for k in 0..m * rest {
                        once[p * m * rest + k] += c * x[pp * m * rest + k];
                    }
                }
            }
        }
        let mut out = vec![0.0; x.len()];
        for p in 0..m {
            for r in 0..m {
                for rr in 0..m {
                    let c = u[r * m + rr];
                    if c != 0.0 {
                        for l in 0..rest {
                            out[(p * m + r) * rest + l] += c * once[(p * m + rr) * rest + l];
                        }
                    }
                }
            }
        }
        out
    };
    (turn(h, 1), turn(b, q))
}

fn unit(v: Vec<f64>) -> Vec<f64> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// The product's y from the raw tangents `y_dot` of every ȳ_r along one
/// direction, by `hessian_product`'s "The QD product" on the host: the raw
/// ċ (`c_dot`) to the generators' u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s),
/// M = Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ − (K_u ȳ_r) c_rᵀ] with K_u v =
/// Σ_r [u_r (c_r·v) − c_r (ξ_r·v)], ξ_r = u_r − Σ_s c_s (c_s·u_r), and
/// y = (M − Mᵀ) C − ½ C (Q − Qᵀ), Q = Cᵀ M C; every vector stacked root by
/// root at `dim`.
fn root_set_y(y_dot: &[f64], y_bar: &[f64], c: &[f64], c_dot: &[f64], dim: usize) -> Vec<f64> {
    let n = c.len() / dim;
    let at = |v: &[f64], r: usize| v[r * dim..(r + 1) * dim].to_vec();
    let (cs, cd): (Vec<_>, Vec<_>) = (0..n).map(|r| (at(c, r), at(c_dot, r))).unzip();
    let combine = |terms: &[(f64, &[f64])]| -> Vec<f64> {
        (0..dim)
            .map(|i| terms.iter().map(|(s, v)| s * v[i]).sum())
            .collect()
    };
    let u: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            let mut terms = vec![(1.0, &cd[r][..])];
            let along: Vec<f64> = (0..n)
                .map(|s| -0.5 * (dot(&cs[s], &cd[r]) + dot(&cs[r], &cd[s])))
                .collect();
            terms.extend((0..n).map(|s| (along[s], &cs[s][..])));
            combine(&terms)
        })
        .collect();
    let xi: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            let along: Vec<f64> = (0..n).map(|s| -dot(&cs[s], &u[r])).collect();
            let mut terms = vec![(1.0, &u[r][..])];
            terms.extend((0..n).map(|s| (along[s], &cs[s][..])));
            combine(&terms)
        })
        .collect();
    let k_u = |v: &[f64]| -> Vec<f64> {
        let mut terms = Vec::new();
        let coefficients: Vec<(f64, f64)> =
            (0..n).map(|r| (dot(&cs[r], v), -dot(&xi[r], v))).collect();
        for r in 0..n {
            terms.push((coefficients[r].0, &u[r][..]));
            terms.push((coefficients[r].1, &cs[r][..]));
        }
        combine(&terms)
    };
    // M as rank-one pairs (a, b): M = Σ a bᵀ.
    let mut pairs: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for r in 0..n {
        let yb = at(y_bar, r);
        pairs.push((at(y_dot, r), cs[r].clone()));
        pairs.push((yb.iter().map(|x| 0.5 * x).collect(), u[r].clone()));
        pairs.push((k_u(&yb).iter().map(|x| -0.5 * x).collect(), cs[r].clone()));
    }
    let q: Vec<f64> = (0..n * n)
        .map(|k| {
            let (s, r) = (k / n, k % n);
            pairs
                .iter()
                .map(|(a, b)| dot(&cs[s], a) * dot(b, &cs[r]))
                .sum()
        })
        .collect();
    (0..n)
        .flat_map(|r| {
            let mut terms: Vec<(f64, &[f64])> = Vec::new();
            for (a, b) in &pairs {
                terms.push((dot(b, &cs[r]), a));
                terms.push((-dot(a, &cs[r]), b));
            }
            for s in 0..n {
                terms.push((-0.5 * (q[s * n + r] - q[r * n + s]), &cs[s]));
            }
            combine(&terms)
        })
        .collect()
}

fn download(
    gpu: &GpuResources,
    device: &impl DeviceSlice<f64>,
    (at, len): (usize, usize),
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let e = gpu.stream().download(e, &part(device, at, len))?.sync()?;
    let got = e[..len].to_vec();
    *end = Some(e);
    Ok(got)
}

fn upload(
    gpu: &GpuResources,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let mut e = end.take().expect("the host end is home");
    e[..host.len()].copy_from_slice(host);
    let e = gpu
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), e)?
        .sync()?;
    *end = Some(e);
    Ok(())
}

/// What the probe saw: the guard's energies and Φ^SA, the roots, the raw
/// ċ, the base adjoint, the product along each direction and its reports,
/// and under the generator the difference at `TAKEN.h` and at half of it.
#[derive(Default)]
struct Got {
    energies: Vec<f64>,
    phi: f64,
    roots: Vec<f64>,
    cd: Vec<f64>,
    base: Held3,
    product: Vec<Held3>,
    /// The product along every direction at the control W, if any.
    control: Vec<Held3>,
    reports: Vec<QdEmptyReport>,
    /// PC's: each direction's lifts, and every element's dropped counts at
    /// the point.
    lifts: Vec<PcQdLifts>,
    dropped: Vec<f64>,
    difference: Vec<Vec<f64>>,
    half: Vec<Vec<f64>>,
}

/// The roots, and the generator's shifted h, B and roots.
struct Inputs {
    vectors: DeviceBuf<f64>,
    h_s: DeviceBuf<f64>,
    b_s: DeviceBuf<f64>,
    c_s: DeviceBuf<f64>,
}

struct Bufs {
    h_dot: DeviceBuf<f64>,
    b_dot: DeviceBuf<f64>,
    c_dot: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    /// `zc::adjoint`'s and the product's host work.
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    /// PC's solver flag.
    info: DeviceBuf<i32>,
    host_info: Option<PinnedBuf<i32>>,
    /// The PC product's base walks' slabs.
    pool: HeldPool,
}

struct ProbeOutput {
    sa: Sa,
    /// h and B at the mixed orbitals.
    mo: [DeviceBuf<f64>; 2],
    inputs: Inputs,
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// The bus's extra: whether to take the difference, the pair walk (SC's,
/// or PC's at [`SA_PC_FLOOR`]), the W the adjoint, its difference and the
/// product take, and a control W the product is taken at besides.
type Write = (bool, Contraction, [f64; 4], Option<[f64; 4]>);

/// `qd_adjoint` over `contraction`'s pair walk at `w` (PC's at
/// [`SA_PC_FLOOR`]), then `zc::adjoint` at the weights onto it, at
/// `(h_mo, b_mo)` and the raw roots `vectors`: h̄, Λ and every root's ȳ
/// left in `bufs`; it returns every pair walk element's class energies,
/// their dropped counts (PC's; none for SC) and Φ^SA.
#[allow(
    clippy::too_many_arguments,
    reason = "the walk and W, the point, the roots, the buffers and the scratch"
)]
fn adjoint(
    gpu: &GpuResources,
    (contraction, w): (Contraction, &[f64]),
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vectors: Part<'_, f64>,
    bufs: &mut Bufs,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let (m, q, n) = (f.n_mo(), f.counts.aux, SA2.len());
    let (m2, qm2, ny) = (m * m, q * m * m, vectors.len());
    let (qa, qb) = arrays_len(f, n);
    let counts = f.counts;
    let got = qd_adjoint(
        gpu,
        f,
        &SA2,
        (h_mo, b_mo),
        sets,
        (&vectors, Parity::None),
        |qd, bars, lambda, transition, host, scratch| match contraction {
            Contraction::Sc => sc_effective_hamiltonian_adjoint(
                gpu,
                &counts,
                &qd.blocks(),
                &qd.pairs(),
                w,
                BATCH,
                bars,
                lambda,
                transition,
                host,
                scratch,
            )
            .map(|e| {
                let energies = e.iter().flat_map(|e| e.classes.iter().map(|c| c.energy));
                (energies.collect(), Vec::new())
            }),
            Contraction::Pc => pc_effective_hamiltonian_adjoint(
                gpu,
                &counts,
                &qd.blocks(),
                &qd.pairs(),
                w,
                BATCH,
                SA_PC_FLOOR,
                bars,
                lambda,
                transition,
                (host, &mut bufs.host_info),
                scratch,
                &mut bufs.info,
            )
            .map(|e| {
                let classes = || e.iter().flat_map(|e| e.classes.iter());
                (
                    classes().map(|c| c.energy).collect(),
                    classes().map(|c| c.dropped as f64).collect(),
                )
            }),
        },
        (
            &mut part_mut(&mut bufs.arrays, 0, qa),
            &mut part_mut(&mut bufs.bars, 0, qb),
        ),
        (
            &mut part_mut(&mut bufs.h_bar, 0, m2),
            &mut part_mut(&mut bufs.lambda, 0, qm2),
            &mut part_mut(&mut bufs.y, 0, ny),
        ),
        &mut bufs.host,
        scratch,
    )?;
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, sets),
        (&SA2, vectors),
        part(&bufs.z, 0, m2),
        (
            &mut part_mut(&mut bufs.h_bar, 0, m2),
            &mut part_mut(&mut bufs.lambda, 0, qm2),
            &mut part_mut(&mut bufs.y, 0, ny),
            &mut bufs.w_act,
        ),
        (&mut bufs.host, &mut bufs.work),
        scratch,
    )?;
    let (energies, dropped) = got.walked;
    Ok((energies, dropped, phi))
}

/// h̄, y and Λ read back from `bufs`, with X and A on the host at `(h, b)`.
fn held3(
    gpu: &GpuResources,
    bufs: &mut Bufs,
    (h, b): (&[f64], &[f64]),
    (m, q, ny): (usize, usize, usize),
) -> Result<Held3> {
    let hb = download(gpu, &bufs.h_bar, (0, m * m), &mut bufs.host)?;
    let y = download(gpu, &bufs.y, (0, ny), &mut bufs.host)?;
    let l = download(gpu, &bufs.lambda, (0, q * m * m), &mut bufs.host)?;
    let (x, a) = host_source((h, &hb), (b, &l), (m, q));
    Ok(Held3::of(&hb, &y, &l, (&x, &a)))
}

impl Step<Run<ProbeOutput, Write>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Write>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Write>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Write>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Write>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Write>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), SA2.len());
        let (m2, qm2, ny) = (m * m, q * m * m, n * dim);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?.gauged(GAUGE);
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sc = sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH)?;
        let pc = pc_effective_hamiltonian_adjoint_scratch(&f.counts, n, BATCH, s.lwork)?;
        let qd = adjoint_scratch(&f, dim, (sc.0.max(pc.0), sc.1.max(pc.1)))?;
        let phi = zc::adjoint_scratch(&f, n, &spans);
        let product = match s.extra.1 {
            Contraction::Sc => qd_sc_hessian_product_scratch(&f, &spans, n, K, BATCH)?,
            Contraction::Pc => qd_pc_hessian_product_scratch(&f, &spans, n, K, (BATCH, s.lwork))?,
        };
        let scratch = device.span(qd.0.max(phi.0).max(product.0));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let (arrays, bars) = arrays_len(&f, n);
        let len = K * product_len(&f, ny);
        let host = qd.1.max(phi.1).max(product.1).max(K * qm2).max(len);
        Ok(ProbeOutput {
            sa,
            scratch: Some(scratch),
            mo: [dev(m2), dev(qm2)],
            inputs: Inputs {
                vectors: dev(ny),
                h_s: dev(m2),
                b_s: dev(qm2),
                c_s: dev(ny),
            },
            bufs: Bufs {
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * ny),
                z: dev(m2),
                arrays: dev(arrays),
                bars: dev(bars),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(ny),
                w_act: dev(f.counts.act.pow(2)),
                product: dev(len),
                work: vec![0.0; phi.2.max(product.2)],
                host: Some(budget.pinned(0, host)),
                info: budget.device(0, 1),
                host_info: Some(budget.pinned(0, 1)),
                pool: HeldPool::new(
                    pc_hessian_product_pool(&f.counts, n)
                        .chain(qd_sc_hessian_product_pool(&f.counts, n))
                        .map(|len| budget.heap(len))
                        .collect(),
                ),
            },
            got: Got::default(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Write>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim, n) = (f.n_mo(), f.counts.aux, s.dim(), SA2.len());
        let (m2, qm2, ny) = (m * m, q * m * m, n * dim);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got, [h_mo, b_mo]) = (&mut out.bufs, &mut out.got, &mut out.mo);
        let inputs = &mut out.inputs;
        out.sa.run(s, manager, held, lease, |held, p| {
            let gpu = held.gpu(0);
            let roots = download(gpu, &p.roots, (0, ny), &mut bufs.host)?;
            upload(gpu, &roots, &mut inputs.vectors, &mut bufs.host)?;
            let (host_h, host_b) = mixed(s, p.host_h, p.host_b);
            upload(gpu, &host_h, h_mo, &mut bufs.host)?;
            upload(gpu, &host_b, b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(gpu, &zs, &mut bufs.z, &mut bufs.host)?;
            let ci = |seed: u64| -> Vec<f64> {
                (0..n)
                    .flat_map(|r| ci_direction(s, &roots, seed + r as u64))
                    .collect()
            };
            let (mut hd, mut bd, mut cd) = (Vec::new(), Vec::new(), Vec::new());
            for &seed in &TAKEN.directions {
                let (h, b) = direction(seed, m, q);
                hd.extend(h);
                bd.extend(b);
                cd.extend(vec![0.0; ny]);
            }
            hd.extend(vec![0.0; m2]);
            bd.extend(vec![0.0; qm2]);
            cd.extend(ci(TAKEN.seed + 10));
            let (h, b) = direction(TAKEN.seed + 20, m, q);
            hd.extend(h);
            bd.extend(b);
            cd.extend(ci(TAKEN.seed + 21));
            upload(gpu, &hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(gpu, &cd, &mut bufs.c_dot, &mut bufs.host)?;
            let integrals = (part(&*h_mo, 0, m2), part(&*b_mo, 0, qm2));

            // The base adjoint, the guard's and the root set's terms'.
            let contraction = s.extra.1;
            let (energies, dropped, phi) = adjoint(
                gpu,
                (contraction, &s.extra.2),
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                part(&inputs.vectors, 0, ny),
                bufs,
                &mut scratch,
            )?;
            got.energies = energies;
            got.dropped = dropped.clone();
            got.phi = phi;
            got.base = held3(gpu, bufs, (&host_h, &host_b), (m, q, ny))?;

            // The product along every direction, at W and at the control.
            let (w, control) = (s.extra.2, s.extra.3);
            for (leg, w) in [Some(w), control].into_iter().flatten().enumerate() {
                let none = part(&bufs.h_dot, 0, 0);
                let len = K * product_len(&f, ny);
                let directions = (
                    part(&bufs.h_dot, 0, K * m2),
                    part(&bufs.b_dot, 0, K * qm2),
                    part(&bufs.c_dot, 0, K * ny),
                    None,
                );
                match contraction {
                    Contraction::Sc => {
                        let result = qd_sc_hessian_product(
                            gpu,
                            &f,
                            integrals,
                            (&mut *p.spare, p.sets),
                            (&SA2, part(&inputs.vectors, 0, ny)),
                            (&w, part(&bufs.z, 0, m2)),
                            BATCH,
                            directions,
                            (none, none, none),
                            &mut part_mut(&mut bufs.product, 0, len),
                            (&mut bufs.host, &mut bufs.work, &bufs.pool),
                            &mut scratch,
                        )?;
                        if leg == 0 {
                            got.reports = result.reports;
                        }
                    }
                    Contraction::Pc => {
                        let result = qd_pc_hessian_product(
                            gpu,
                            &f,
                            integrals,
                            (&mut *p.spare, p.sets),
                            (&SA2, part(&inputs.vectors, 0, ny)),
                            (&w, part(&bufs.z, 0, m2)),
                            (BATCH, SA_PC_FLOOR, s.lwork),
                            directions,
                            (none, none, none),
                            &mut part_mut(&mut bufs.product, 0, len),
                            (
                                &mut bufs.host,
                                &mut bufs.host_info,
                                &mut bufs.work,
                                &bufs.pool,
                            ),
                            &mut scratch,
                            &mut bufs.info,
                        )?;
                        if leg == 0 {
                            got.lifts = result.lifts;
                        }
                    }
                }
                let offsets = [0, m2, m2 + qm2, m2 + qm2 + ny, 2 * m2 + qm2 + ny];
                let field = |bufs: &mut Bufs, i: usize, k: usize, size: usize| {
                    download(
                        gpu,
                        &bufs.product,
                        (K * offsets[i] + k * size, size),
                        &mut bufs.host,
                    )
                };
                for k in 0..K {
                    let h = field(bufs, 0, k, m2)?;
                    let l = field(bufs, 1, k, qm2)?;
                    let y = field(bufs, 2, k, ny)?;
                    let x = field(bufs, 3, k, m2)?;
                    let a = field(bufs, 4, k, m2)?;
                    let held = Held3::of(&h, &y, &l, (&x, &a));
                    match leg {
                        0 => got.product.push(held),
                        _ => got.control.push(held),
                    }
                }
            }
            got.roots = roots.clone();
            got.cd = cd.clone();
            if !s.extra.0 {
                return Ok(());
            }

            // The generator: the adjoint at (h + o ḣ, B + o Ḃ, c_r + o u_r),
            // every root unnormalized: the raw functional; X and A on the
            // host there.
            let mut at = |k: usize, o: f64| -> Result<Vec<f64>> {
                let hs: Vec<f64> = (0..m2).map(|i| host_h[i] + o * hd[k * m2 + i]).collect();
                let bs: Vec<f64> = (0..qm2).map(|i| host_b[i] + o * bd[k * qm2 + i]).collect();
                let cs: Vec<f64> = (0..ny).map(|i| roots[i] + o * cd[k * ny + i]).collect();
                upload(gpu, &hs, &mut inputs.h_s, &mut bufs.host)?;
                upload(gpu, &bs, &mut inputs.b_s, &mut bufs.host)?;
                upload(gpu, &cs, &mut inputs.c_s, &mut bufs.host)?;
                let (_, moved, _) = adjoint(
                    gpu,
                    (contraction, &s.extra.2),
                    &f,
                    (part(&inputs.h_s, 0, m2), part(&inputs.b_s, 0, qm2)),
                    (&mut *p.spare, p.sets),
                    part(&inputs.c_s, 0, ny),
                    bufs,
                    &mut scratch,
                )?;
                // The stencil on one branch of the cut: PC's dropped
                // counts the point's at every point it takes.
                assert_eq!(
                    moved, dropped,
                    "direction {k} at {o:e}: the dropped counts move"
                );
                Ok(held3(gpu, bufs, (&hs, &bs), (m, q, ny))?.flat())
            };
            for (step, into) in [(TAKEN.h, 0), (TAKEN.h / 2.0, 1)] {
                for k in 0..K {
                    let mut d = vec![0.0; got.base.flat().len()];
                    for (o, wt) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
                        for (d, x) in d.iter_mut().zip(at(k, o * step)?) {
                            *d += wt * x / (12.0 * step);
                        }
                    }
                    match into {
                        0 => got.difference.push(d),
                        _ => got.half.push(d),
                    }
                }
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The guard's quantity: every pair walk element's class energies, Φ^SA,
/// then the base adjoint's h̄ and y against fixed weights and Λ's
/// contraction, and PC's dropped counts.
fn guard_value(got: &Got) -> Vec<f64> {
    let b = &got.base;
    let mut v = got.energies.clone();
    v.push(got.phi);
    for (seed, of) in [(TAKEN.seed + 2, &b.h), (TAKEN.seed + 3, &b.y)] {
        let w = fd::direction(seed, of.len());
        v.push(dot(of, &w));
    }
    v.push(b.contraction);
    v.extend(&got.dropped);
    v
}

/// The extents of a [`Held3::flat`]: h̄, y, Λ's samples, then the
/// contraction, X and A.
fn extents(t: &Held3) -> (usize, usize, usize, usize) {
    (t.h.len(), t.y.len(), t.lambda.len(), t.x.len())
}

/// Each of `t`'s outputs against direction `k`'s difference `d`, with its
/// scale: ḣ̄, ẏ (by [`root_set_y`] at the run's base ȳ), Λ̇, Ẋ and Ȧ, each its
/// worst element of its largest, then Λ̇'s contraction of its term scale.
fn misses(got: &Got, dim: usize, k: usize, t: &Held3, d: &[f64]) -> Vec<(&'static str, f64, f64)> {
    let (nh, ny, nl, nx) = extents(t);
    let x0 = nh + ny + nl + 1;
    let y = root_set_y(
        &d[nh..nh + ny],
        &got.base.y,
        &got.roots,
        &got.cd[k * ny..(k + 1) * ny],
        dim,
    );
    vec![
        ("ḣ̄", worst(&t.h, &d[..nh]), largest(&t.h)),
        ("ẏ", worst(&t.y, &y), largest(&t.y)),
        ("Λ̇", worst(&t.lambda, &d[nh + ny..nh + ny + nl]), t.largest),
        ("Ẋ", worst(&t.x, &d[x0..x0 + nx]), largest(&t.x)),
        ("Ȧ", worst(&t.a, &d[x0 + nx..x0 + 2 * nx]), largest(&t.a)),
        (
            "Λ̇'s contraction",
            (t.contraction - d[nh + ny + nl]).abs(),
            t.scale,
        ),
    ]
}

/// Every check of `contraction`'s product at `w` against `test`'s
/// committed difference `reference`, over one run (the module's doc); with
/// a `control` W, the product there too, which must miss the difference by
/// more than ten bars somewhere.
pub(crate) fn check(
    test: &str,
    (contraction, w, control): (Contraction, [f64; 4], Option<[f64; 4]>),
    reference: &fd::Case,
) {
    let plan = water::run(Probe, (false, contraction, w, control));
    let dim = plan.bus().shared.dim();
    let got = &plan.output(Probe).got;
    let moved = fd::guard(test, reference, &guard_value(got), GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    assert_eq!(reference.difference.len(), K, "a difference a direction");
    for (k, report) in got.reports.iter().enumerate() {
        assert!(
            report
                .kets
                .iter()
                .all(|ket| ket.populated.iter().all(Vec::is_empty)),
            "direction {k} populates an empty tuple: {report:?}"
        );
    }
    for (k, lifts) in got.lifts.iter().enumerate() {
        let step = lifts
            .lifts
            .iter()
            .flatten()
            .fold(f64::INFINITY, |s, l| s.min(l.step));
        println!("direction {k}: the smallest t* over every ket and class is {step:.3e}");
    }
    for k in 0..K {
        for (what, off, scale) in misses(got, dim, k, &got.product[k], &reference.difference[k]) {
            println!(
                "direction {k}: {what} off the difference by {off:.2e} of its scale \
                 {scale:.3e} ({:.1e})",
                off / scale
            );
            assert!(
                off <= DIFFERENCE * scale,
                "direction {k}: {what} is {off:e} off the difference, past {:e}",
                DIFFERENCE * scale
            );
        }
    }
    if control.is_some() {
        let bars = (0..K)
            .flat_map(|k| misses(got, dim, k, &got.control[k], &reference.difference[k]))
            .fold(0.0_f64, |most, (_, off, scale)| {
                most.max(off / (DIFFERENCE * scale))
            });
        println!("at the control W the product misses the difference by {bars:.1e} bars");
        assert!(
            bars > 10.0,
            "at the control W the product misses by {bars:e} bars, not past ten: the leg does \
             not tell the W apart"
        );
    }
}

/// The reference of `contraction`'s product at `w`: the five-point
/// difference of `qd_adjoint` plus `zc::adjoint` there, and of X and A,
/// along each direction at `TAKEN.h`, its ladder against `h / 2` printed,
/// and the guard's quantity.
pub(crate) fn generate(contraction: Contraction, w: [f64; 4]) -> fd::Case {
    let plan = water::run(Probe, (true, contraction, w, None));
    let got = &plan.output(Probe).got;
    for k in 0..K {
        let (d, half) = (&got.difference[k], &got.half[k]);
        let (nh, ny, nl, nx) = extents(&got.base);
        let x0 = nh + ny + nl + 1;
        let t = &got.product[k];
        for (what, range, scale) in [
            ("h̄", 0..nh, largest(&t.h)),
            ("y", nh..nh + ny, largest(&d[nh..nh + ny])),
            ("Λ", nh + ny..nh + ny + nl, t.largest),
            ("X", x0..x0 + nx, largest(&t.x)),
            ("A", x0 + nx..x0 + 2 * nx, largest(&t.a)),
        ] {
            let moved = worst(&d[range.clone()], &half[range]);
            println!(
                "direction {k}: {what}'s ladder moves by {moved:.2e} of {scale:.3e} ({:.1e}) \
                 from h to h / 2",
                moved / scale
            );
        }
    }
    fd::Case {
        value: guard_value(got),
        difference: got.difference.clone(),
    }
}

/// Every check of SC-QD's product, over one run (the module's doc).
///
/// Slow: `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_product_is_the_difference_of_the_adjoint() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(
        TEST,
        (Contraction::Sc, W, None),
        &fd::read(TEST, &TAKEN, "qd"),
    );
}

/// The generator of SC-QD's reference ([`generate`]).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let case = generate(Contraction::Sc, W);
    fd::write(TEST, &TAKEN, &BTreeMap::from([("qd".to_owned(), case)]));
}
