//! `fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product` (tier 4,
//! `docs/nevpt2_hessian.md`, "The Hessian-vector product", "Dynamic
//! weights"): SC-QD's product of E\[W\] + Φ^SA in (h, B, {c_r}) and its
//! weight slot ẇ, on `common::water`'s state-averaged point (`Sa`):
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4),
//! all-electron, its SA2 at (0.5, 0.5), the correlated core and the
//! virtuals each mixed on the host by `MIXED_SEEDS`' rotations (h and B
//! carried there; the roots, over the active space, unmoved), as
//! `nevpt2_qd_adjoint_tangent_device.rs`'s point, in `Sa::gauged`'s fixed
//! gauge (seeds `GAUGE`), so the committed difference below holds
//! on every card. W = R Rᵀ at R = (0.8, 0.6), a state's form; the
//! multipliers z seeded on the host, symmetric over the core–core and
//! virtual–virtual pairs, as z^c is laid out. Five directions seeded on
//! the host, ḣ symmetric and each Ḃ_L symmetric in its orbital pair, of
//! unit norm: (ḣ, Ḃ, 0), (0, 0, {ċ_r}), (ḣ, Ḃ, {ċ_r}), (0, 0, 0, ẇ_a) and
//! (ḣ, Ḃ, {ċ_r}, ẇ_b), each ċ_r a unit singlet orthogonal to both roots
//! plus 0.3 c_r + 0.2 c_s (s the other root), so the generators'
//! projection has an in-span share to take off, ẇ_a and ẇ_b of unit norm
//! (`TAKEN.directions`' seeds), each summing to 0 as a dynamic weights'
//! ẇ = W′ ė does (the weights stay an average along it), the first three
//! directions' ẇ zero.
//!
//! - **Along ẇ alone** (`along_w_alone_the_qd_product_is_the_difference`
//!   and `the_qd_product_is_symmetric_and_its_weight_slot_the_difference`):
//!   direction 3's ḣ̄, Λ̇, ẏ, Ẋ and Ȧ and its ṗ against the five-point
//!   difference at w ± h ẇ_a, ± 2h ẇ_a (`TAKEN.h` = 2⁻¹², (h, B, {c_r})
//!   and z held) of `qd_adjoint` (SC's pair walk at W) plus `zc::adjoint`
//!   at the shifted weights, and of N_r = ∂(E\[W\] + Φ^SA)/∂w_r there,
//!   `qd_adjoint`'s ⟨γ̄_SA, γ_r⟩ plus Φ^SA's ⟨c_r, y^c_r⟩ / 2 w_r off the
//!   roots' overlaps with ȳ before and after `zc::adjoint` (the gradient's
//!   route, not the product's ⟨𝒲, γ_r⟩); X = 2 h h̄ + 2 B Λ and A = X − Xᵀ
//!   on the host, the differenced raw ẏ_r taken through `hessian_product`'s
//!   K*(M) on the host (with u = 0 it is the generators' projection). The
//!   committed difference is `tests/data/nevpt2_qd_hessian_product_device_fd.json`
//!   (the generator below): h̄, ȳ, X, A and N whole, Λ at `SAMPLES`
//!   elements and in one contraction with a fixed random weight. Each
//!   within `DIFFERENCE` = 1e-7 of its output's largest element, the
//!   contraction of its term scale, ṗ of N's largest: the milestone's bar
//!   for a product against a five-point difference, the truncation
//!   `h⁴ A⁽⁵⁾ / 30` and the rounding `~ ε |A| / h`, the ladder from h to
//!   h / 2 printed by the generator. The guard: every pair walk element's
//!   class energies, Φ^SA, N and the base adjoint's contractions on fixed
//!   weights, within 1e-9. Written on the RTX 3080: the ladder moved by at
//!   most 8.2e-10 of an output's largest element (A's), and the product
//!   met the difference within 3.7e-10 at worst (ḣ̄).
//! - **Along ẇ alone with a partner** (the same case): direction 3
//!   again, direction 4's (ḣ, Ḃ, {ċ_r}) its partner (a partner takes no
//!   weight slot), against the same committed difference at the same bar, and against
//!   the unpartnered product's direction 3 within 1e-10 of each field's
//!   largest element: off the symmetric point no tuple is empty, so the
//!   walk reads no partner's table and the partner moves nothing.
//! - **One root**:
//!   at root 0 of weight 1, W = \[1\], along the same (ḣ, Ḃ) with ċ that
//!   root's unit singlet ⊥ both roots, h̄, Λ, X and A whole and y's part ⊥
//!   c against `sc_hessian_product`'s, each within 1e-10 of the field's
//!   largest element: the same terms in another order. y's share along c
//!   is the sphere's normalization −c (u·y), which the root set's
//!   exponential parametrization does not have.
//! - **On the step's pool**: every product runs its pair walks' rows on
//!   a `HeldPool` of `qd_sc_hessian_product_pool`'s slabs at the
//!   roots, as `nevpt2_hessian_response` declares it, and every slab is
//!   back in the pool after the products (the pooled walk is the `Vec`
//!   walk to the bit: `nevpt2_qd_hvp_empty_device.rs`).
//! - **Symmetric over pairs** of the five directions, the weight slots
//!   included: ⟨d_a, P d_b⟩ = ⟨d_b, P d_a⟩ over (h, B, every raw ċ_r, ẇ),
//!   ⟨ẇ_a, ṗ_b⟩ the weight row's share, within 1e-9 of the pairings' term
//!   scale, the round-off of the contractions, as `sc_hessian_product`'s
//!   symmetry line; the pairs (3, ·) and (·, 4) mix ẇ with (ḣ, Ḃ, {ċ_r}),
//!   and (3, 4) is ẇ with ẇ.
//! - **Refusals**: root 1 moved by 1e-8 c_0 (an overlap 1e-8 off)
//!   `InvalidConfig`, naming the overlap.
//! - **No empty tuple populated** along any direction, every ket of every
//!   report: the point is off the symmetric one, where a pair that both
//!   populate one is not bilinear (`docs/nevpt2_hessian.md`, "SC").
//!
//! The symmetry and the one-root checks are in one process on the same
//! point. The gate runs the refusal, the pool and direction 3 alone
//! (`along_w_alone_the_qd_product_is_the_difference`); the five
//! directions, the partner and one root are the nightly's
//! (`docs/testing.md`, "Slow cases"). The difference along ẇ is
//! committed, never recomputed in a gate
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"); the fixed weights' difference is
//! `nevpt2_qd_hessian_product_fd_device.rs`'s.
//!
//! # PC-QD
//!
//! `fb_mcscf::nevpt2::hessian_product::qd_pc_hessian_product` on the same
//! point, z, W and five directions (`PcProbe`), every pair at
//! `common::water`'s `SA_PC_FLOOR`, the port of the PC half of
//! `cpp-final:test/gtest/nevpt2_qd_hessian_product_gpu.cpp`
//! (`the_qd_pc_product_is_symmetric_follows_the_root_signs_and_one_root_is_pcs`):
//!
//! - **Symmetric over pairs** of the five directions, the weight slots
//!   included, within 1e-9 of the pairings' term scale, as SC-QD's.
//! - **One root**: at root 0 of weight 1 and W = \[1\], h̄, Λ, X and A
//!   whole and y's part ⊥ c against `pc_hessian_product`'s at the same
//!   floor, within 1e-10 of the field's largest element.
//! - **FollowsTheRootSigns**: along (0, 0, raw ċ) with a partner that
//!   moves nothing (so no block is refused), root 0 negated with its part
//!   of ċ and W's row and column off the diagonal gives the same lifts and
//!   the same product but root 0's ẏ negated, within 1e-10 of the largest
//!   (the C++'s `kGaugeTolerance`, the walk's rounding); the raw ċ at the
//!   negated roots, another direction, moves a lift by more than 1e-6 of
//!   the largest (`kGaugeMoved`).
//! - **RefusesBadInputs**: root 1 moved by 1e-8 c_0 and one partner for
//!   five directions, each `InvalidConfig` naming it and the product.
//!
//! The C++'s `A1B2FixtureRefusesTheExpectedBlocks` needs a converged C2v
//! point at the chain.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product_pool;
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    qd_pc_hessian_product, qd_pc_hessian_product_scratch, qd_sc_hessian_product,
    qd_sc_hessian_product_scratch, sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::qd_adjoint::{adjoint_scratch, arrays_len, qd_adjoint};
use fb_mcscf::nevpt2::qd_hvp::QdEmptyReport;
use fb_mcscf::nevpt2::sc_adjoint::{
    sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::zc;

use crate::common;

use common::water::{self, BATCH, Cas, EriS, MIXED_SEEDS, Run, SA_PC_FLOOR, Sa, Shared};
use common::{fd, singlet};

const TEST: &str = "nevpt2_qd_hessian_product_device";
/// The difference's step, Λ's samples' seed and ẇ_a's and ẇ_b's seeds.
pub(super) const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 40_880,
    directions: [40_881, 40_882],
};
/// The point's gauge (`Sa::gauged`).
pub(super) const GAUGE: [u64; 2] = [40_883, 40_884];
/// The state average's weights, and W = R Rᵀ at R = (0.8, 0.6).
pub(super) const SA2: [f64; 2] = [0.5, 0.5];
pub(super) const W: [f64; 4] = [0.64, 0.48, 0.48, 0.36];
/// The directions' seed.
pub(super) const SEED: u64 = 40_890;
/// The directions of the run: (ḣ, Ḃ, 0), (0, 0, {ċ_r}), (ḣ, Ḃ, {ċ_r}),
/// (0, 0, 0, ẇ_a) and (ḣ, Ḃ, {ċ_r}, ẇ_b).
const K: usize = 5;
/// The direction along ẇ alone.
const ALONG_W: usize = 3;
/// Λ̇'s elements the reference holds.
const SAMPLES: usize = 256;
/// Each tangent against the difference, of its output's largest element.
const DIFFERENCE: f64 = 1e-7;
/// The guard, absolute.
const GUARD: f64 = 1e-9;
/// The one-root comparison, of each field's largest element.
const SAME: f64 = 1e-10;
/// The symmetry, of the pairings' term scale.
const SYMMETRIC: f64 = 1e-9;
/// How far root 1 is moved along root 0 for the refusal.
const SKEW: f64 = 1e-8;
/// PC's root-sign covariance, of each field's or the lifts' largest
/// element: the walk's rounding (`cpp-final`'s `kGaugeTolerance`).
const GAUGE_SAME: f64 = 1e-10;
/// What the raw ċ at the flipped roots must move a lift by, of the largest:
/// the gauge's own effect (`cpp-final`'s `kGaugeMoved`).
const GAUGE_MOVED: f64 = 1e-6;

/// One product, read back field by field over every direction.
#[derive(Default, Clone)]
pub(super) struct Fields {
    pub(super) h: Vec<f64>,
    pub(super) lambda: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) x: Vec<f64>,
    pub(super) a: Vec<f64>,
}

#[derive(Default)]
struct Got {
    /// The SA2 run's directions, raw, and its product and ṗ, under
    /// `Write::AlongW` direction 3's alone.
    hd: Vec<f64>,
    bd: Vec<f64>,
    cd: Vec<f64>,
    wd: Vec<f64>,
    sa: Fields,
    p_dot: Vec<f64>,
    /// The roots, the guard's quantity and the base adjoint, as the
    /// reference holds them; under the generator the difference along ẇ_a
    /// at `TAKEN.h` and at half of it.
    roots: Vec<f64>,
    guard: Vec<f64>,
    base: Held3,
    difference: Vec<f64>,
    half: Vec<f64>,
    /// Root 0 at weight 1, its ċ, and `sc_hessian_product`'s there.
    root: Vec<f64>,
    qd_one: Fields,
    single: Fields,
    reports: Vec<QdEmptyReport>,
    skewed: Option<(ErrorKind, String)>,
    /// Along ẇ alone with direction 4 its partner, its own ẇ_b in its
    /// slot: the product and ṗ.
    partnered: Fields,
    partnered_p_dot: Vec<f64>,
    /// The step's pool (`qd_sc_hessian_product_pool`'s slabs at
    /// the roots): its slabs, and those free after every SA2 product.
    pool: [usize; 2],
    /// PC-QD's (`PcProbe`): the partners of the wrong length refused, and
    /// along the gauge's direction each run's lifts, `[ket][class]` end to
    /// end, and product: at the roots, at root 0 negated with its part of
    /// the direction and W's row and column, and at the negated roots
    /// with the raw ċ.
    partners: Option<(ErrorKind, String)>,
    flips: Vec<(Vec<f64>, Fields)>,
}

pub(super) struct Bufs {
    pub(super) vectors: DeviceBuf<f64>,
    pub(super) skewed: DeviceBuf<f64>,
    pub(super) h_dot: DeviceBuf<f64>,
    pub(super) b_dot: DeviceBuf<f64>,
    pub(super) c_dot: DeviceBuf<f64>,
    pub(super) z: DeviceBuf<f64>,
    pub(super) arrays: DeviceBuf<f64>,
    pub(super) bars: DeviceBuf<f64>,
    pub(super) h_bar: DeviceBuf<f64>,
    pub(super) lambda: DeviceBuf<f64>,
    pub(super) y: DeviceBuf<f64>,
    pub(super) w_act: DeviceBuf<f64>,
    pub(super) product: DeviceBuf<f64>,
    pub(super) work: Vec<f64>,
    pub(super) host: Option<PinnedBuf<f64>>,
    /// PC's solver flag.
    pub(super) info: DeviceBuf<i32>,
    pub(super) host_info: Option<PinnedBuf<i32>>,
    /// The PC products' base walks' slabs; none under SC.
    pub(super) pool: HeldPool,
}

struct ProbeOutput {
    sa: Sa,
    /// h and B at the mixed orbitals.
    mo: [DeviceBuf<f64>; 2],
    scratch: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// The bus's extra: what the probe runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Write {
    /// The base adjoint, the refusal and direction 3 alone, the gate's.
    AlongW,
    /// Every product.
    Whole,
    /// Every product and the difference along ẇ_a.
    Difference,
}

/// One evaluation of the adjoint or its tangent, as the reference holds
/// it: h̄ and y whole (every root's), Λ at the samples and against the
/// weight, X and A whole, and N (a root each).
#[derive(Clone, Default)]
pub(super) struct Held3 {
    pub(super) h: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) lambda: Vec<f64>,
    pub(super) contraction: f64,
    pub(super) x: Vec<f64>,
    pub(super) a: Vec<f64>,
    pub(super) n: Vec<f64>,
}

impl Held3 {
    pub(super) fn of(
        h: &[f64],
        y: &[f64],
        lambda: &[f64],
        (x, a): (&[f64], &[f64]),
        n: &[f64],
    ) -> Held3 {
        let (at, w) = (
            samples(lambda.len()),
            fd::direction(TAKEN.seed + 1, lambda.len()),
        );
        Held3 {
            h: h.to_vec(),
            y: y.to_vec(),
            lambda: at.iter().map(|&i| lambda[i]).collect(),
            contraction: lambda.iter().zip(&w).map(|(a, b)| a * b).sum(),
            x: x.to_vec(),
            a: a.to_vec(),
            n: n.to_vec(),
        }
    }

    /// h̄, y, Λ's samples, the contraction, X, A and N, end to end.
    pub(super) fn flat(&self) -> Vec<f64> {
        let mut v = self.h.clone();
        v.extend(&self.y);
        v.extend(&self.lambda);
        v.push(self.contraction);
        v.extend(&self.x);
        v.extend(&self.a);
        v.extend(&self.n);
        v
    }

    /// The same fields read back out of a [`Held3::flat`] laid out as this.
    pub(super) fn unflat(&self, v: &[f64]) -> Held3 {
        let mut at = 0;
        let mut next = |len: usize| {
            let got = v[at..at + len].to_vec();
            at += len;
            got
        };
        Held3 {
            h: next(self.h.len()),
            y: next(self.y.len()),
            lambda: next(self.lambda.len()),
            contraction: next(1)[0],
            x: next(self.x.len()),
            a: next(self.a.len()),
            n: next(self.n.len()),
        }
    }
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
pub(super) fn samples(len: usize) -> Vec<usize> {
    let mut next = stream(TAKEN.seed);
    (0..SAMPLES)
        .map(|_| (next() % len as u64) as usize)
        .collect()
}

pub(super) fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

pub(super) fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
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

/// The product's y along a direction with no CI part from the raw tangents
/// `y_dot` of every ȳ_r: `hessian_product`'s K*(M) at M = Σ_r ẏ_r c_rᵀ,
/// y_r = ẏ_r − ½ Σ_s c_s (c_s·ẏ_r + c_r·ẏ_s) at orthonormal roots `c`,
/// stacked root by root at `dim`.
pub(super) fn projected(y_dot: &[f64], c: &[f64], dim: usize) -> Vec<f64> {
    let n = c.len() / dim;
    let at = |v: &[f64], r: usize| v[r * dim..(r + 1) * dim].to_vec();
    (0..n)
        .flat_map(|r| {
            let mut y = at(y_dot, r);
            for s in 0..n {
                let k = 0.5 * (dot(&at(c, s), &at(y_dot, r)) + dot(&at(c, r), &at(y_dot, s)));
                y.iter_mut().zip(at(c, s)).for_each(|(y, c)| *y -= k * c);
            }
            y
        })
        .collect()
}

/// `qd_adjoint` over SC's pair walk at `W`, then `zc::adjoint` at the
/// weights onto it, at `(h_mo, b_mo)`, the roots in `bufs.vectors`
/// (`roots` on the host) and `weights`: h̄, Λ and every root's ȳ left in `bufs`; it
/// returns every pair walk element's class energies, Φ^SA and N_r =
/// ⟨γ̄_SA, γ_r⟩ + ⟨c_r, y^c_r⟩ / 2 w_r a root.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the weights and the buffers"
)]
pub(super) fn adjoint(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    roots: &[f64],
    weights: &[f64],
    bufs: &mut Bufs,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<f64>, f64, Vec<f64>)> {
    let (m, q, n) = (f.n_mo(), f.counts.aux, weights.len());
    let (m2, qm2, ny) = (m * m, q * m * m, roots.len());
    let vectors = part(&bufs.vectors, 0, ny);
    let dim = ny / n;
    let (qa, qb) = arrays_len(f, n);
    let counts = f.counts;
    let got = qd_adjoint(
        gpu,
        f,
        weights,
        (h_mo, b_mo),
        sets,
        (&vectors, Parity::None),
        |qd, bars, lambda, transition, host, scratch| {
            sc_effective_hamiltonian_adjoint(
                gpu,
                &counts,
                &qd.blocks(),
                &qd.pairs(),
                &W,
                BATCH,
                bars,
                lambda,
                transition,
                host,
                scratch,
            )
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
    let before = download(gpu, &bufs.y, (0, ny), &mut bufs.host)?;
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, sets),
        (weights, vectors),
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
    let after = download(gpu, &bufs.y, (0, ny), &mut bufs.host)?;
    let n_r = (0..n)
        .map(|r| {
            let run = r * dim..(r + 1) * dim;
            let phi_r = dot(&roots[run.clone()], &after[run.clone()])
                - dot(&roots[run.clone()], &before[run]);
            got.weight_bars[r] + phi_r / (2.0 * weights[r])
        })
        .collect();
    let energies = got
        .walked
        .iter()
        .flat_map(|e| e.classes.iter().map(|c| c.energy))
        .collect();
    Ok((energies, phi, n_r))
}

/// h̄, y and Λ read back from `bufs`, with X and A on the host at `(h, b)`
/// and N.
pub(super) fn held3(
    gpu: &GpuResources,
    bufs: &mut Bufs,
    (h, b): (&[f64], &[f64]),
    (m, q, ny): (usize, usize, usize),
    n_r: &[f64],
) -> Result<Held3> {
    let hb = download(gpu, &bufs.h_bar, (0, m * m), &mut bufs.host)?;
    let y = download(gpu, &bufs.y, (0, ny), &mut bufs.host)?;
    let l = download(gpu, &bufs.lambda, (0, q * m * m), &mut bufs.host)?;
    let (x, a) = host_source((h, &hb), (b, &l), (m, q));
    Ok(Held3::of(&hb, &y, &l, (&x, &a), n_r))
}

/// Direction `seed`'s ḣ (symmetric `m²`) and Ḃ (each Ḃ_L symmetric in its
/// orbital pair, `[p][r][Q]`), each of unit norm.
pub(super) fn direction(seed: u64, m: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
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

/// Seeded multipliers z, symmetric over the core–core and virtual–virtual
/// pairs and zero elsewhere, as z^c is laid out.
pub(super) fn multipliers(m: usize, nc: usize, v0: usize) -> Vec<f64> {
    let r = fd::direction(SEED + 30, m * m);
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

/// A weight direction from `seed`: `n` weights summing to 0, of unit norm,
/// as a dynamic weights' ẇ = W′ ė sums (W′'s columns sum to 0).
pub(super) fn weight_direction(seed: u64, n: usize) -> Vec<f64> {
    let d = fd::direction(seed, n);
    let mean = d.iter().sum::<f64>() / n as f64;
    unit(d.into_iter().map(|x| x - mean).collect())
}

pub(super) fn unit(v: Vec<f64>) -> Vec<f64> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

/// The largest |a − b| over the largest |b|.
pub(super) fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the same stack");
    let scale = b.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
        / scale
}

pub(super) fn download(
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

pub(super) fn upload(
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

/// The product's five fields over `count` directions of `ny` doubles of
/// y.
pub(super) fn fields(
    gpu: &GpuResources,
    (product, count): (&DeviceBuf<f64>, usize),
    (m2, qm2, ny): (usize, usize, usize),
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Fields> {
    let mut at = 0;
    let mut next = |len: usize, end: &mut Option<PinnedBuf<f64>>| {
        let got = download(gpu, product, (at, count * len), end);
        at += count * len;
        got
    };
    Ok(Fields {
        h: next(m2, end)?,
        lambda: next(qm2, end)?,
        y: next(ny, end)?,
        x: next(m2, end)?,
        a: next(m2, end)?,
    })
}

/// ⟨d_a, P d_b⟩ over (h, B, c, w), and its term scale: Σ of each
/// pairing's |terms|.
fn pairing(got: &Got, (a, b): (usize, usize), (m2, qm2, ny): (usize, usize, usize)) -> (f64, f64) {
    let mut value = 0.0;
    let mut scale = 0.0;
    let n = SA2.len();
    for (t, p, n) in [
        (&got.hd, &got.sa.h, m2),
        (&got.bd, &got.sa.lambda, qm2),
        (&got.cd, &got.sa.y, ny),
        (&got.wd, &got.p_dot, n),
    ] {
        for (x, y) in t[a * n..(a + 1) * n].iter().zip(&p[b * n..(b + 1) * n]) {
            value += x * y;
            scale += (x * y).abs();
        }
    }
    (value, scale)
}

/// y's part ⊥ the unit `c`, direction by direction.
fn perpendicular(y: &[f64], c: &[f64]) -> Vec<f64> {
    y.chunks(c.len())
        .flat_map(|yk| {
            let along: f64 = yk.iter().zip(c).map(|(y, c)| y * c).sum();
            yk.iter().zip(c).map(move |(y, c)| y - along * c)
        })
        .collect()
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
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?.gauged(GAUGE);
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH)?;
        let qd = adjoint_scratch(&f, dim, walk)?;
        let phi = zc::adjoint_scratch(&f, n, &spans);
        let all = [
            qd_sc_hessian_product_scratch(&f, &spans, n, K, BATCH)?,
            qd_sc_hessian_product_scratch(&f, &spans, 1, K, BATCH)?,
            sc_hessian_product_scratch(&f, &spans, K, BATCH)?,
            (qd.0, qd.1, 0),
            phi,
        ];
        let (need, host, work) = all.iter().fold((0, 0, 0), |(d, p, w), &(a, b, c)| {
            (d.max(a), p.max(b), w.max(c))
        });
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let len = K * product_len(&f, n * dim);
        let (arrays, bars) = arrays_len(&f, n);
        Ok(ProbeOutput {
            sa,
            scratch: Some(scratch),
            mo: [dev(m2), dev(qm2)],
            bufs: Bufs {
                vectors: dev(n * dim),
                skewed: dev(n * dim),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * n * dim),
                z: dev(m2),
                arrays: dev(arrays),
                bars: dev(bars),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(n * dim),
                w_act: dev(f.counts.act.pow(2)),
                product: dev(len),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(len))),
                info: budget.device(0, 1),
                host_info: Some(budget.pinned(0, 1)),
                pool: HeldPool::new(
                    qd_sc_hessian_product_pool(&f.counts, n)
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
        out.sa.run(s, manager, held, lease, |held, p| {
            let gpu = held.gpu(0);
            let roots = download(gpu, &p.roots, (0, ny), &mut bufs.host)?;
            upload(gpu, &roots, &mut bufs.vectors, &mut bufs.host)?;
            let (host_h, host_b) = mixed(s, p.host_h, p.host_b);
            upload(gpu, &host_h, h_mo, &mut bufs.host)?;
            upload(gpu, &host_b, b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(gpu, &zs, &mut bufs.z, &mut bufs.host)?;
            let ci = |r: usize| ci_direction(s, &roots, SEED + 10 + r as u64);
            let raw: Vec<f64> = (0..n)
                .flat_map(|r| {
                    let (own, other) = (&roots[r * dim..][..dim], &roots[(1 - r) * dim..][..dim]);
                    ci(r)
                        .iter()
                        .zip(own.iter().zip(other))
                        .map(|(u, (c, o))| u + 0.3 * c + 0.2 * o)
                        .collect::<Vec<_>>()
                })
                .collect();
            for k in 0..K {
                let (h, b) = match k {
                    1 | ALONG_W => (vec![0.0; m2], vec![0.0; qm2]),
                    _ => direction(SEED + k as u64, m, q),
                };
                got.hd.extend(h);
                got.bd.extend(b);
                match k {
                    0 | ALONG_W => got.cd.extend(vec![0.0; ny]),
                    _ => got.cd.extend(&raw),
                }
                match k {
                    ALONG_W => got.wd.extend(weight_direction(TAKEN.directions[0], n)),
                    4 => got.wd.extend(weight_direction(TAKEN.directions[1], n)),
                    _ => got.wd.extend(vec![0.0; n]),
                }
            }
            upload(gpu, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(gpu, &got.cd, &mut bufs.c_dot, &mut bufs.host)?;
            let mut skewed = roots.clone();
            for e in 0..dim {
                skewed[dim + e] += SKEW * roots[e];
            }
            upload(gpu, &skewed, &mut bufs.skewed, &mut bufs.host)?;
            let integrals = (part(&*h_mo, 0, m2), part(&*b_mo, 0, qm2));
            let wd = got.wd.clone();
            // The base adjoint and N, the guard's and the difference's.
            let (energies, phi, n_r) = adjoint(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                &roots,
                &SA2,
                bufs,
                &mut scratch,
            )?;
            got.base = held3(gpu, bufs, (&host_h, &host_b), (m, q, ny), &n_r)?;
            got.guard = energies;
            got.guard.push(phi);
            got.guard.extend(&n_r);
            for (seed, of) in [(TAKEN.seed + 2, &got.base.h), (TAKEN.seed + 3, &got.base.y)] {
                let w = fd::direction(seed, of.len());
                got.guard.push(dot(of, &w));
            }
            got.guard.push(got.base.contraction);
            got.roots = roots.clone();

            // The generator: the adjoint and N at w + o ẇ_a, (h, B, {c_r})
            // held; X and A on the host there.
            if s.extra == Write::Difference {
                let w_a = &wd[ALONG_W * n..(ALONG_W + 1) * n];
                let mut at = |o: f64| -> Result<Vec<f64>> {
                    let weights: Vec<f64> = SA2.iter().zip(w_a).map(|(w, d)| w + o * d).collect();
                    let (_, _, n_r) = adjoint(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        &roots,
                        &weights,
                        bufs,
                        &mut scratch,
                    )?;
                    Ok(held3(gpu, bufs, (&host_h, &host_b), (m, q, ny), &n_r)?.flat())
                };
                for (step, into) in [(TAKEN.h, 0), (TAKEN.h / 2.0, 1)] {
                    let mut d = vec![0.0; got.base.flat().len()];
                    for (o, wt) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
                        for (d, x) in d.iter_mut().zip(at(o * step)?) {
                            *d += wt * x / (12.0 * step);
                        }
                    }
                    match into {
                        0 => got.difference = d,
                        _ => got.half = d,
                    }
                }
            }

            let none = part(&bufs.h_dot, 0, 0);
            let len = K * product_len(&f, ny);

            // The skewed roots, refused.
            got.skewed = qd_sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&SA2, part(&bufs.skewed, 0, ny)),
                (&W, part(&bufs.z, 0, m2)),
                BATCH,
                (
                    part(&bufs.h_dot, 0, K * m2),
                    part(&bufs.b_dot, 0, K * qm2),
                    part(&bufs.c_dot, 0, K * ny),
                    None,
                ),
                (none, none, none),
                &mut part_mut(&mut bufs.product, 0, len),
                (&mut bufs.host, &mut bufs.work, &bufs.pool),
                &mut scratch,
            )
            .err()
            .map(|e| (e.kind, e.to_string()));

            // The gate's: direction 3 alone, its ẇ_a in its slot.
            if s.extra == Write::AlongW {
                let result = qd_sc_hessian_product(
                    gpu,
                    &f,
                    integrals,
                    (&mut *p.spare, p.sets),
                    (&SA2, part(&bufs.vectors, 0, ny)),
                    (&W, part(&bufs.z, 0, m2)),
                    BATCH,
                    (
                        part(&bufs.h_dot, ALONG_W * m2, m2),
                        part(&bufs.b_dot, ALONG_W * qm2, qm2),
                        part(&bufs.c_dot, ALONG_W * ny, ny),
                        Some(&wd[ALONG_W * n..(ALONG_W + 1) * n]),
                    ),
                    (none, none, none),
                    &mut part_mut(&mut bufs.product, 0, product_len(&f, ny)),
                    (&mut bufs.host, &mut bufs.work, &bufs.pool),
                    &mut scratch,
                )?;
                got.reports = result.reports;
                got.p_dot = result.p_dot;
                got.pool = [
                    qd_sc_hessian_product_pool(&f.counts, SA2.len()).count(),
                    bufs.pool.free(),
                ];
                got.sa = fields(gpu, (&bufs.product, 1), (m2, qm2, ny), &mut bufs.host)?;
                return Ok(());
            }

            // The SA2 product, every direction with its weight slot.
            let result = qd_sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&SA2, part(&bufs.vectors, 0, ny)),
                (&W, part(&bufs.z, 0, m2)),
                BATCH,
                (
                    part(&bufs.h_dot, 0, K * m2),
                    part(&bufs.b_dot, 0, K * qm2),
                    part(&bufs.c_dot, 0, K * ny),
                    Some(&wd),
                ),
                (none, none, none),
                &mut part_mut(&mut bufs.product, 0, len),
                (&mut bufs.host, &mut bufs.work, &bufs.pool),
                &mut scratch,
            )?;
            got.reports = result.reports;
            got.p_dot = result.p_dot;
            got.sa = fields(gpu, (&bufs.product, K), (m2, qm2, ny), &mut bufs.host)?;

            // Along ẇ alone, direction 4's (ḣ, Ḃ, {ċ_r}) its partner.
            let one = |k: usize| {
                (
                    part(&bufs.h_dot, k * m2, m2),
                    part(&bufs.b_dot, k * qm2, qm2),
                    part(&bufs.c_dot, k * ny, ny),
                )
            };
            let (h3, b3, c3) = one(ALONG_W);
            let result = qd_sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&SA2, part(&bufs.vectors, 0, ny)),
                (&W, part(&bufs.z, 0, m2)),
                BATCH,
                (h3, b3, c3, Some(&wd[ALONG_W * n..(ALONG_W + 1) * n])),
                one(4),
                &mut part_mut(&mut bufs.product, 0, product_len(&f, ny)),
                (&mut bufs.host, &mut bufs.work, &bufs.pool),
                &mut scratch,
            )?;
            got.reports.extend(result.reports);
            got.partnered_p_dot = result.p_dot;
            got.pool = [
                qd_sc_hessian_product_pool(&f.counts, SA2.len()).count(),
                bufs.pool.free(),
            ];
            got.partnered = fields(gpu, (&bufs.product, 1), (m2, qm2, ny), &mut bufs.host)?;

            // One root of weight 1 at W = [1], root 0, its ċ ⊥ both roots.
            let u0 = ci(0);
            let cd_one: Vec<f64> = (0..K)
                .flat_map(|k| match k {
                    0 | ALONG_W => vec![0.0; dim],
                    _ => u0.clone(),
                })
                .collect();
            upload(gpu, &cd_one, &mut bufs.c_dot, &mut bufs.host)?;
            got.root = roots[..dim].to_vec();
            let len = K * product_len(&f, dim);
            let directions = (
                part(&bufs.h_dot, 0, K * m2),
                part(&bufs.b_dot, 0, K * qm2),
                part(&bufs.c_dot, 0, K * dim),
            );
            let result = qd_sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                (&[1.0], part(&bufs.vectors, 0, dim)),
                (&[1.0], part(&bufs.z, 0, m2)),
                BATCH,
                (directions.0, directions.1, directions.2, None),
                (none, none, none),
                &mut part_mut(&mut bufs.product, 0, len),
                (&mut bufs.host, &mut bufs.work, &bufs.pool),
                &mut scratch,
            )?;
            got.reports.extend(result.reports);
            got.qd_one = fields(gpu, (&bufs.product, K), (m2, qm2, dim), &mut bufs.host)?;
            sc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                part(&bufs.vectors, 0, dim),
                part(&bufs.z, 0, m2),
                BATCH,
                directions,
                (none, none, none),
                (&mut part_mut(&mut bufs.product, 0, len), false),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.single = fields(gpu, (&bufs.product, K), (m2, qm2, dim), &mut bufs.host)?;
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

/// PC-QD's probe (`the_qd_pc_product_is_symmetric_follows_the_root_signs_and_one_root_is_pcs`):
/// `Probe`'s point, z and directions, `qd_pc_hessian_product` at
/// [`SA_PC_FLOOR`] in `qd_sc_hessian_product`'s place.
#[derive(Clone, Copy)]
struct PcProbe;

/// PC's scratch for the probe: `(device, pinned, host work)`, the most of
/// the SA2 product over `K` sets, the one-root QD product's and
/// `pc_hessian_product`'s.
fn pc_scratch<E>(s: &Shared<E>, spans: &SigmaSpans) -> Result<(usize, usize, usize)> {
    let f = s.functional();
    let all = [
        qd_pc_hessian_product_scratch(&f, spans, SA2.len(), K, (BATCH, s.lwork))?,
        qd_pc_hessian_product_scratch(&f, spans, 1, K, (BATCH, s.lwork))?,
        pc_hessian_product_scratch(&f, spans, K, (BATCH, s.lwork))?,
    ];
    Ok(all.iter().fold((0, 0, 0), |(d, p, w), &(a, b, c)| {
        (d.max(a), p.max(b), w.max(c))
    }))
}

impl Step<Run<ProbeOutput, Write>> for PcProbe {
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
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?.gauged(GAUGE);
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (need, host, work) = pc_scratch(s, &spans)?;
        let scratch = device.span(need);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let len = K * product_len(&f, n * dim);
        Ok(ProbeOutput {
            sa,
            scratch: Some(scratch),
            mo: [dev(m2), dev(qm2)],
            bufs: Bufs {
                vectors: dev(n * dim),
                skewed: dev(n * dim),
                h_dot: dev(K * m2),
                b_dot: dev(K * qm2),
                c_dot: dev(K * n * dim),
                z: dev(m2),
                arrays: dev(1),
                bars: dev(1),
                h_bar: dev(1),
                lambda: dev(1),
                y: dev(1),
                w_act: dev(1),
                product: dev(len),
                work: vec![0.0; work],
                host: Some(budget.pinned(0, host.max(len))),
                info: budget.device(0, 1),
                host_info: Some(budget.pinned(0, 1)),
                pool: HeldPool::new(
                    pc_hessian_product_pool(&f.counts, n)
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
        out.sa.run(s, manager, held, lease, |held, p| {
            let gpu = held.gpu(0);
            let roots = download(gpu, &p.roots, (0, ny), &mut bufs.host)?;
            upload(gpu, &roots, &mut bufs.vectors, &mut bufs.host)?;
            let (host_h, host_b) = mixed(s, p.host_h, p.host_b);
            upload(gpu, &host_h, h_mo, &mut bufs.host)?;
            upload(gpu, &host_b, b_mo, &mut bufs.host)?;
            let nc = f.counts.core;
            let zs = multipliers(m, nc, nc + f.counts.act);
            upload(gpu, &zs, &mut bufs.z, &mut bufs.host)?;
            let ci = |r: usize| ci_direction(s, &roots, SEED + 10 + r as u64);
            let raw: Vec<f64> = (0..n)
                .flat_map(|r| {
                    let (own, other) = (&roots[r * dim..][..dim], &roots[(1 - r) * dim..][..dim]);
                    ci(r)
                        .iter()
                        .zip(own.iter().zip(other))
                        .map(|(u, (c, o))| u + 0.3 * c + 0.2 * o)
                        .collect::<Vec<_>>()
                })
                .collect();
            for k in 0..K {
                let (h, b) = match k {
                    1 | ALONG_W => (vec![0.0; m2], vec![0.0; qm2]),
                    _ => direction(SEED + k as u64, m, q),
                };
                got.hd.extend(h);
                got.bd.extend(b);
                match k {
                    0 | ALONG_W => got.cd.extend(vec![0.0; ny]),
                    _ => got.cd.extend(&raw),
                }
                match k {
                    ALONG_W => got.wd.extend(weight_direction(TAKEN.directions[0], n)),
                    4 => got.wd.extend(weight_direction(TAKEN.directions[1], n)),
                    _ => got.wd.extend(vec![0.0; n]),
                }
            }
            upload(gpu, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;
            upload(gpu, &got.cd, &mut bufs.c_dot, &mut bufs.host)?;
            let mut skewed = roots.clone();
            for e in 0..dim {
                skewed[dim + e] += SKEW * roots[e];
            }
            upload(gpu, &skewed, &mut bufs.skewed, &mut bufs.host)?;
            let integrals = (part(&*h_mo, 0, m2), part(&*b_mo, 0, qm2));
            let wd = got.wd.clone();
            let lwork = s.lwork;
            // The product at `weights` and `w` over the roots (or the
            // skewed buffer's) along the first `count` directions, the
            // partners `count` directions from `partner`'s `(at, count)`.
            let mut product = |bufs: &mut Bufs,
                               (weights, w, skew): (&[f64], &[f64], bool),
                               count: usize,
                               slot: Option<&[f64]>,
                               partner: Option<(usize, usize)>| {
                let ny = weights.len() * dim;
                let Bufs {
                    vectors,
                    skewed,
                    h_dot,
                    b_dot,
                    c_dot,
                    z,
                    product,
                    work,
                    host,
                    info,
                    host_info,
                    pool,
                    ..
                } = bufs;
                let vectors = if skew { &*skewed } else { &*vectors };
                let (at, len) = partner.unwrap_or((0, 0));
                qd_pc_hessian_product(
                    gpu,
                    &f,
                    integrals,
                    (&mut *p.spare, p.sets),
                    (weights, part(vectors, 0, ny)),
                    (w, part(&*z, 0, m2)),
                    (BATCH, SA_PC_FLOOR, lwork),
                    (
                        part(&*h_dot, 0, count * m2),
                        part(&*b_dot, 0, count * qm2),
                        part(&*c_dot, 0, count * ny),
                        slot,
                    ),
                    (
                        part(&*h_dot, at * m2, len * m2),
                        part(&*b_dot, at * qm2, len * qm2),
                        part(&*c_dot, at * ny, len * ny),
                    ),
                    &mut part_mut(product, 0, count * product_len(&f, ny)),
                    (host, host_info, work, &*pool),
                    &mut scratch,
                    info,
                )
            };

            // The skewed roots and partners not one a direction, refused.
            got.skewed = product(bufs, (&SA2, &W, true), K, None, None)
                .err()
                .map(|e| (e.kind, e.to_string()));
            got.partners = product(bufs, (&SA2, &W, false), K, None, Some((0, 1)))
                .err()
                .map(|e| (e.kind, e.to_string()));

            // The SA2 product, every direction with its weight slot.
            let result = product(bufs, (&SA2, &W, false), K, Some(&wd), None)?;
            got.p_dot = result.p_dot;
            got.sa = fields(gpu, (&bufs.product, K), (m2, qm2, ny), &mut bufs.host)?;
            got.roots = roots.clone();

            // The root signs: along (0, 0, raw ċ) with a still partner,
            // at the roots, at root 0 negated with its ċ and W's row and
            // column, and at the negated roots with the raw ċ.
            let flip = |v: &[f64]| -> Vec<f64> {
                v.iter()
                    .enumerate()
                    .map(|(e, x)| if e < dim { -x } else { *x })
                    .collect()
            };
            let w_flip = [W[0], -W[1], -W[2], W[3]];
            let still = vec![0.0; ny];
            upload(gpu, &vec![0.0; 2 * m2], &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &vec![0.0; 2 * qm2], &mut bufs.b_dot, &mut bufs.host)?;
            for (vectors, cd, w) in [
                (roots.clone(), raw.clone(), W),
                (flip(&roots), flip(&raw), w_flip),
                (flip(&roots), raw.clone(), w_flip),
            ] {
                upload(gpu, &vectors, &mut bufs.skewed, &mut bufs.host)?;
                let mut both = cd.clone();
                both.extend(&still);
                upload(gpu, &both, &mut bufs.c_dot, &mut bufs.host)?;
                let result = product(bufs, (&SA2, &w, true), 1, None, Some((1, 1)))?;
                let lifts: Vec<f64> = result.lifts[0]
                    .lifts
                    .iter()
                    .flatten()
                    .map(|l| l.lift)
                    .collect();
                let fields = fields(gpu, (&bufs.product, 1), (m2, qm2, ny), &mut bufs.host)?;
                got.flips.push((lifts, fields));
            }
            upload(gpu, &got.hd, &mut bufs.h_dot, &mut bufs.host)?;
            upload(gpu, &got.bd, &mut bufs.b_dot, &mut bufs.host)?;

            // One root of weight 1 at W = [1], root 0, its ċ ⊥ both roots.
            let u0 = ci(0);
            let cd_one: Vec<f64> = (0..K)
                .flat_map(|k| match k {
                    0 | ALONG_W => vec![0.0; dim],
                    _ => u0.clone(),
                })
                .collect();
            upload(gpu, &cd_one, &mut bufs.c_dot, &mut bufs.host)?;
            got.root = roots[..dim].to_vec();
            product(bufs, (&[1.0], &[1.0], false), K, None, None)?;
            got.qd_one = fields(gpu, (&bufs.product, K), (m2, qm2, dim), &mut bufs.host)?;
            let len = K * product_len(&f, dim);
            pc_hessian_product(
                gpu,
                &f,
                integrals,
                (&mut *p.spare, p.sets),
                part(&bufs.vectors, 0, dim),
                part(&bufs.z, 0, m2),
                (BATCH, SA_PC_FLOOR, lwork),
                (
                    part(&bufs.h_dot, 0, K * m2),
                    part(&bufs.b_dot, 0, K * qm2),
                    part(&bufs.c_dot, 0, K * dim),
                ),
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
            got.single = fields(gpu, (&bufs.product, K), (m2, qm2, dim), &mut bufs.host)?;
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

/// PC-QD's checks over one run (the module's doc, "PC-QD").
///
/// Slow: `the_qd_product_is_symmetric_and_its_weight_slot_the_difference`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_pc_product_is_symmetric_follows_the_root_signs_and_one_root_is_pcs() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = water::run(PcProbe, Write::Whole);
    let s = &plan.bus().shared;
    let got = &plan.output(PcProbe).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let ny = SA2.len() * dim;

    // RefusesBadInputs.
    for (what, refused, names) in [
        ("roots 1e-8 off orthonormal", &got.skewed, "orthonormal"),
        ("one partner for five directions", &got.partners, "partners"),
    ] {
        let (kind, message) = refused.clone().expect("refused");
        println!("{what}: {message}");
        assert_eq!(kind, ErrorKind::InvalidConfig, "{what}: {message}");
        assert!(message.contains(names), "{what}: {message}");
        assert!(
            message.contains("nevpt2::qd_pc_hessian_product"),
            "{what}: {message}"
        );
    }

    // At one root it is pc_hessian_product's.
    let (qd, one) = (&got.qd_one, &got.single);
    let (y_qd, y_one) = (
        perpendicular(&qd.y, &got.root),
        perpendicular(&one.y, &got.root),
    );
    for (name, x, y) in [
        ("ḣ̄", &qd.h, &one.h),
        ("Λ̇", &qd.lambda, &one.lambda),
        ("Ẋ", &qd.x, &one.x),
        ("Ȧ", &qd.a, &one.a),
        ("ẏ ⊥ c", &y_qd, &y_one),
    ] {
        let off = relative(x, y);
        println!("one root: {name} off pc_hessian_product's by {off:.1e} of its largest");
        assert!(off <= SAME, "{name} is {off:.1e} off the single state's");
    }

    // Symmetric over pairs, the weight slots among them.
    for a in 0..K {
        for b in a + 1..K {
            let (ab, s_ab) = pairing(got, (a, b), (m2, qm2, ny));
            let (ba, s_ba) = pairing(got, (b, a), (m2, qm2, ny));
            let scale = s_ab.max(s_ba);
            let off = (ab - ba).abs();
            println!(
                "pc pair ({a}, {b}): ⟨d_a, P d_b⟩ {ab:.10e} against {ba:.10e}, off by {off:.1e} \
                 of {scale:.3e} ({:.1e})",
                off / scale
            );
            assert!(
                off <= SYMMETRIC * scale,
                "pc pair ({a}, {b}): asymmetric by {off:e}, past {:e}",
                SYMMETRIC * scale
            );
        }
    }

    // FollowsTheRootSigns.
    let [(lifts, at), (lifts_flipped, flipped), (lifts_other, _)] = &got.flips[..] else {
        panic!("three gauge runs");
    };
    let most = largest(lifts);
    assert!(most > 0.0, "no Schur lift along the direction");
    let off = worst(lifts_flipped, lifts);
    println!(
        "root signs: the lifts off by {:.1e} of the largest {most:.3e}",
        off / most
    );
    assert!(
        off <= GAUGE_SAME * most,
        "the lifts move with root 0's sign by {off:e}"
    );
    let moved = worst(lifts_other, lifts);
    println!(
        "root signs: the raw ċ at the flipped roots moves the lifts by {:.1e}",
        moved / most
    );
    assert!(
        moved > GAUGE_MOVED * most,
        "the raw ċ at the flipped roots lifts the same"
    );
    let negated = |y: &[f64]| -> Vec<f64> {
        y.iter()
            .enumerate()
            .map(|(e, x)| if e < dim { -x } else { *x })
            .collect()
    };
    for (name, x, y) in [
        ("ḣ̄", flipped.h.clone(), &at.h),
        ("Λ̇", flipped.lambda.clone(), &at.lambda),
        ("ẏ, root 0 negated", negated(&flipped.y), &at.y),
        ("Ẋ", flipped.x.clone(), &at.x),
        ("Ȧ", flipped.a.clone(), &at.a),
    ] {
        let off = relative(&x, y);
        println!("root signs: {name} off by {off:.1e} of its largest");
        assert!(off <= GAUGE_SAME, "root signs: {name} is {off:.1e} off");
    }
}

/// The module's doc.
/// Root 1 skewed refused, every slab back in the step's pool and no empty
/// tuple populated, of `got`'s products.
fn refused_pooled_and_unpopulated(got: &Got) {
    let (kind, message) = got.skewed.clone().expect("skewed roots are refused");
    println!("roots {SKEW:e} off orthonormal: {message}");
    let [slabs, free] = got.pool;
    println!("the step's pool: {slabs} slabs, {free} free after the products");
    assert!(slabs > 0, "SC-QD's pool has slabs");
    assert_eq!(
        free, slabs,
        "every slab is back in the pool after the products"
    );
    assert_eq!(kind, ErrorKind::InvalidConfig, "{message}");
    assert!(message.contains("orthonormal"), "{message}");

    for (k, report) in got.reports.iter().enumerate() {
        assert!(
            report
                .kets
                .iter()
                .all(|ket| ket.populated.iter().all(Vec::is_empty)),
            "report {k} populates an empty tuple: {report:?}"
        );
    }
}

/// Direction `k` of the product `t` and its ṗ, run `how`, against the
/// committed difference along ẇ_a, after the guard.
fn against_the_difference(
    got: &Got,
    how: &str,
    (t, p_dot): (&Fields, &[f64]),
    k: usize,
    (m2, qm2, ny, dim): (usize, usize, usize, usize),
) {
    let reference = fd::read(TEST, &TAKEN, "weights");
    let moved = fd::guard(TEST, &reference, &got.guard, GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    let d = got.base.unflat(&reference.difference[0]);
    let y = projected(&d.y, &got.roots, dim);
    let at = |v: &[f64], len: usize| v[k * len..(k + 1) * len].to_vec();
    let p_dot = at(p_dot, SA2.len());
    let lambda: Vec<f64> = samples(qm2)
        .iter()
        .map(|&i| t.lambda[k * qm2 + i])
        .collect();
    let (h, ty, x, a) = (at(&t.h, m2), at(&t.y, ny), at(&t.x, m2), at(&t.a, m2));
    let lambda_k = at(&t.lambda, qm2);
    let parts = [
        ("ḣ̄", &h[..], &d.h[..], largest(&h)),
        ("ẏ", &ty[..], &y[..], largest(&ty)),
        ("Λ̇", &lambda[..], &d.lambda[..], largest(&lambda_k)),
        ("Ẋ", &x[..], &d.x[..], largest(&x)),
        ("Ȧ", &a[..], &d.a[..], largest(&a)),
        ("ṗ", &p_dot[..], &d.n[..], largest(&d.n)),
    ];
    for (what, analytic, difference, scale) in parts {
        let off = worst(analytic, difference);
        println!(
            "along ẇ{how}: {what} off the difference by {off:.2e} of its largest {scale:.3e} \
             ({:.1e})",
            off / scale
        );
        assert!(
            off <= DIFFERENCE * scale,
            "along ẇ{how}: {what} is {off:e} off the difference, past {:e}",
            DIFFERENCE * scale
        );
    }
    let w = fd::direction(TAKEN.seed + 1, qm2);
    let contraction = dot(&lambda_k, &w);
    let scale: f64 = lambda_k.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum();
    let off = (contraction - d.contraction).abs();
    println!(
        "along ẇ{how}: Λ̇'s contraction {contraction:.6e} off by {off:.2e} of its scale \
         {scale:.3e} ({:.1e})",
        off / scale
    );
    assert!(
        off <= DIFFERENCE * scale,
        "along ẇ{how}: Λ̇'s contraction is {off:e} off, past {:e}",
        DIFFERENCE * scale
    );
}

/// The gate's: the refusal, the pool, and direction 3 alone, its ẇ_a in
/// its slot, against the committed difference (the module doc's "Along ẇ
/// alone").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn along_w_alone_the_qd_product_is_the_difference() {
    let plan = water::run(Probe, Write::AlongW);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let ny = SA2.len() * dim;
    refused_pooled_and_unpopulated(got);
    against_the_difference(got, "", (&got.sa, &got.p_dot), 0, (m2, qm2, ny, dim));
}

/// Slow (`docs/testing.md`, "Slow cases"): five directions' products, the
/// partner's and one root's; `along_w_alone_the_qd_product_is_the_difference`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_product_is_symmetric_and_its_weight_slot_the_difference() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let plan = water::run(Probe, Write::Whole);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let f = s.functional();
    let (m2, qm2, dim) = (f.n_mo().pow(2), f.counts.aux * f.n_mo().pow(2), s.dim());
    let ny = SA2.len() * dim;
    refused_pooled_and_unpopulated(got);

    let (qd, one) = (&got.qd_one, &got.single);
    let (y_qd, y_one) = (
        perpendicular(&qd.y, &got.root),
        perpendicular(&one.y, &got.root),
    );
    for (name, x, y) in [
        ("ḣ̄", &qd.h, &one.h),
        ("Λ̇", &qd.lambda, &one.lambda),
        ("Ẋ", &qd.x, &one.x),
        ("Ȧ", &qd.a, &one.a),
        ("ẏ ⊥ c", &y_qd, &y_one),
    ] {
        let off = relative(x, y);
        println!("one root: {name} off sc_hessian_product's by {off:.1e} of its largest");
        assert!(off <= SAME, "{name} is {off:.1e} off the single state's");
    }

    for a in 0..K {
        for b in a + 1..K {
            let (ab, s_ab) = pairing(got, (a, b), (m2, qm2, ny));
            let (ba, s_ba) = pairing(got, (b, a), (m2, qm2, ny));
            let scale = s_ab.max(s_ba);
            let off = (ab - ba).abs();
            println!(
                "pair ({a}, {b}): ⟨d_a, P d_b⟩ {ab:.10e} against {ba:.10e}, off by {off:.1e} of \
                 {scale:.3e} ({:.1e})",
                off / scale
            );
            assert!(
                off <= SYMMETRIC * scale,
                "pair ({a}, {b}): asymmetric by {off:e}, past {:e}",
                SYMMETRIC * scale
            );
        }
    }

    let dims = (m2, qm2, ny, dim);
    against_the_difference(got, "", (&got.sa, &got.p_dot), ALONG_W, dims);
    against_the_difference(
        got,
        " with a partner",
        (&got.partnered, &got.partnered_p_dot),
        0,
        dims,
    );

    // The partner changes nothing where no tuple is empty.
    let at = |v: &[f64], len: usize| v[ALONG_W * len..(ALONG_W + 1) * len].to_vec();
    let (t, u) = (&got.partnered, &got.sa);
    for (name, x, y) in [
        ("ḣ̄", t.h.clone(), at(&u.h, m2)),
        ("Λ̇", t.lambda.clone(), at(&u.lambda, qm2)),
        ("ẏ", t.y.clone(), at(&u.y, ny)),
        ("Ẋ", t.x.clone(), at(&u.x, m2)),
        ("Ȧ", t.a.clone(), at(&u.a, m2)),
        ("ṗ", got.partnered_p_dot.clone(), at(&got.p_dot, SA2.len())),
    ] {
        let off = relative(&x, &y);
        println!("with a partner: {name} off the unpartnered by {off:.1e} of its largest");
        assert!(
            off <= SAME,
            "with a partner: {name} is {off:.1e} off the unpartnered"
        );
    }
}

/// The generator: the five-point difference along ẇ_a of `qd_adjoint` plus
/// `zc::adjoint` and of N, X and A, at `TAKEN.h`, its ladder against
/// `h / 2` printed, and the guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let plan = water::run(Probe, Write::Difference);
    let got = &plan.output(Probe).got;
    let (d, half) = (got.base.unflat(&got.difference), got.base.unflat(&got.half));
    for (what, at, h) in [
        ("h̄", &d.h, &half.h),
        ("y", &d.y, &half.y),
        ("Λ", &d.lambda, &half.lambda),
        ("X", &d.x, &half.x),
        ("A", &d.a, &half.a),
        ("N", &d.n, &half.n),
    ] {
        let (moved, scale) = (worst(at, h), largest(at));
        println!(
            "along ẇ: {what}'s ladder moves by {moved:.2e} of {scale:.3e} ({:.1e}) from h to h / 2",
            moved / scale
        );
    }
    let mut cases = BTreeMap::new();
    cases.insert(
        "weights".to_owned(),
        fd::Case {
            value: got.guard.clone(),
            difference: vec![got.difference.clone()],
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
