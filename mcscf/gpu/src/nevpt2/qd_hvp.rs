//! SC-QD-NEVPT2's second order: the Hessian-vector product of the
//! couplings' adjoint, the tangent of
//! [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)'s
//! bars along directions of every pair's inputs, forward over that reverse
//! pass at fixed multipliers. The port of `sc_effective_hamiltonian_hvp`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The
//! SC-QD Hessian-vector product") without its empty tuples, for the QD
//! Hessian (`docs/nevpt2_hessian.md`, "The Hessian-vector product"):
//! [`sc_effective_hamiltonian_hvp`], over the scratch
//! [`sc_effective_hamiltonian_hvp_scratch`] sizes. At one root and W = 1 it
//! is [`class_energies_hvp`](super::sc_hvp::class_energies_hvp).
//!
//! # One finish for every coupling
//!
//! L = Σ_IN W_IN C_IN. Per perturber t of a finished class, the coupling
//! with ket N is g = −T N / d, d = N Δ + H over ket N's own tables (N, H,
//! Δ), T the mean T̄_IN of the two ordered pairs' packed norms, and the
//! diagonal is the same g at T = N. g is linear in T, so with τ = Σ_I W_IN
//! T̄_IN (T̄_NN = N) and c = −N / d ket N's amplitude, the reverse pass's
//! multipliers are
//!
//! ```text
//! P = −τ H / d² + W_NN c     Q = τ N / d²     R = τ N² / d²      on N's own N, H, Δ
//! B_MN = ½ (W_MN c^N + W_NM c^M)                                  on each ordered norm of {M, N}
//! ```
//!
//! exactly what [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
//! seeds (its own walk's Park Eqs. 36–38 at W_NN plus the couplings' share
//! A = Σ_{I≠N} W_IN T̄ c² through D). A one-function class has
//! c = −1 / (Δ + η) whatever the ket's norm, so P = W_NN c, Q = 0, R = τ c² and η̄ = Σ R
//! onto its blocks as `a Y ∂X + (a X + b Y) ∂Y`, a = η̄ / S and b = −2 η a.
//! A perturber the energy's guard drops (|N| ≤ 1e-14) has c = 0 and no
//! multiplier, as the energy leaves it.
//!
//! # The two terms
//!
//! The bars are Σ over the tables of a multiplier times the table's
//! derivative, so their tangent along a direction ẋ is two terms:
//!
//! - **the multipliers' tangent**, written analytically from (Ṫ, Ṅ, Ḣ, Δ̇),
//!   ḋ = Ṅ Δ + N Δ̇ + Ḣ and τ̇ = Σ_I W_IN Ṫ̄_IN (Ṫ̄_NN = Ṅ):
//!
//!   ```text
//!   Ṗ = −(τ̇ H + τ Ḣ) / d² + 2 τ H ḋ / d³ + W_NN ċ,   ċ = −Ṅ / d + N ḋ / d²
//!   Q̇ = (τ̇ N + τ Ṅ) / d² − 2 τ N ḋ / d³
//!   Ṙ = (τ̇ N² + 2 τ N Ṅ) / d² − 2 τ N² ḋ / d³
//!   Ḃ_MN = ½ (W_MN ċ^N + W_NM ċ^M)
//!   ```
//!
//!   (a one-function class's ċ = c² (Δ̇ + η̇), Ṗ = W_NN ċ, Ṙ = τ̇ c² + 2 τ c
//!   ċ, and (ȧ, ḃ) from η̄̇ = Σ Ṙ, η̇ and Ṡ), and one reverse pass at those
//!   multipliers takes them onto every bar: each ket's own walk under
//!   [`Seed::Fixed`](super::sc_adjoint), each ordered pair's norm walk
//!   under `Seed::Transition`;
//! - **the bars at fixed multipliers, differentiated**: the six shifted
//!   passes of each walk at its base multipliers, by
//!   [`super::sc_hvp`]'s weights, which also give Ṫ, Ṅ, Ḣ, Δ̇, ⟨X, Y⟩˙ and
//!   Ṡ from what each pass read.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of a walk's inputs ([`EnergyInputs`] and the five B blocks)
//! at fixed multipliers, every N, H and T table is a polynomial of degree at
//! most six and the bars of degree at most five ([`super::sc_hvp`], "Exact
//! by degree, not a difference"); a transition entry's norm walk reads the
//! same slabs and blocks as an own walk's norm. So the seven-point weights
//! are the derivative exactly, the step chosen for rounding alone, each
//! entry its own (each ordered pair moves its own transition RDMs, and each
//! norm's derivative is exact at any step), and no generated reference
//! holds them. It does not hold for the multipliers, which recompute from
//! the tables, nor for Sijrs along ε̇: those are analytic.
//!
//! # The walk
//!
//! Once a call: each ket's own reads and each ordered pair's norms, at zero
//! multipliers. Then per direction: each ket's six shifted own passes at
//! its base multipliers; each ordered pair's six shifted norm passes at its
//! base B and one at Ḃ, its transition dm1, dm2 and dm3 bars' tangent, which
//! the pair's passes alone write, handed to the callback before the next
//! pair; each ket's own pass at the multipliers' tangent; and Sijrs's,
//! which reads no RDM, as [`super::sc_hvp`]'s at weight tr W (the bars are
//! linear in it). The shared fields' bars land on the direction's first
//! state's set, each state's own RDMs' on its own, as the reverse pass
//! lays them.
//!
//! # Empty perturbers
//!
//! A perturber ket N's guard drops that a direction populates at second
//! order takes the ray's limit in every coupling with ket N, with the
//! coupling defects the QD Hessian's refusal reads: not built (#4033). Such
//! a call is refused `Unsupported`, populated as [`super::sc_hvp`] reads
//! it, N^uu above [`POPULATED`] of the ket's population scale; an empty
//! perturber the direction leaves empty keeps zero multipliers.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `sc_effective_hamiltonian_hvp` without empty tuples, partners or the rounding report | [`sc_effective_hamiltonian_hvp`] |
//! | `sc_effective_hamiltonian_hvp_footprint` | [`sc_effective_hamiltonian_hvp_scratch`] |
//! | `sc_effective_hamiltonian_tangent`'s Ṫ, Ṅ, Ḣ, Δ̇ | the shifted passes' reads, by the exact weights |
//! | `fixed_adjoint`, `pair_fixed_adjoint` | `Seed::Fixed` and `Seed::Transition` through the reverse's own walks |
//! | Eq. qd-scfinish's ten second derivatives | the multipliers' tangent above |
//! | `sijrs_hvp` at Σ_J H̄_JJ | Sijrs's shifted passes at tr W and its analytic walk along tr W ε̇ |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::scope;

use super::integrals::{Counts, MoBlocks};
use super::qd::{eight, states};
use super::qd_adjoint::off_diagonal;
use super::sc::{Batch, Class, ClassEnergies, ClassEnergy, EnergyInputs, NUMERICAL_ZERO, walked};
use super::sc_adjoint::{
    EnergyBars, Report, Seed, fixed, joined, reverse, sijrs_along, transition_len, whole_mut,
};
use super::sc_hvp::{
    LINE, POPULATED, class_energies_hvp_scratch, line_step, moved, rungs, shift, shifted_lens,
};

const WHO: &str = "nevpt2::sc_effective_hamiltonian_hvp";

/// The `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_hvp`] takes over `counts` at `batch`: one
/// ordered pair's transition dm1, dm2 and dm3 bars' tangent, `n_act² +
/// n_act⁴ + n_act⁶`, beside
/// [`class_energies_hvp_scratch`]'s, whose shifted inputs and reverse
/// every walk of the call takes in turn.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_scratch;
/// use fb_mcscf::nevpt2::sc::Batch;
/// use fb_mcscf::nevpt2::sc_hvp::class_energies_hvp_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = class_energies_hvp_scratch(&counts, Batch::Budget).unwrap();
/// let qd = sc_effective_hamiltonian_hvp_scratch(&counts, Batch::Budget).unwrap();
/// assert_eq!(qd, (one.0 + 9 + 81 + 729, one.1));
/// ```
///
/// # Errors
/// [`class_energies_hvp_scratch`]'s.
pub fn sc_effective_hamiltonian_hvp_scratch(
    counts: &Counts,
    batch: Batch,
) -> Result<(usize, usize)> {
    let (device, pinned) = class_energies_hvp_scratch(counts, batch)?;
    Ok((transition_len(counts.act) + device, pinned))
}

/// The tangent of SC-QD-NEVPT2's couplings' bars along each of
/// `directions` (the module's two terms): of every bar
/// [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs`
/// (n × n row-major over the MO blocks `blocks` on gpu0, every entry given),
/// each added onto, as that reverse pass lays them. Direction u is its
/// blocks' tangent and n² entries' tangents in `pairs`' layout (δ's
/// unread, every entry's shared fields the same, a transition's f3ca and
/// f3ac unread); its bars are `bars[u n..(u + 1) n]` (the shared fields'
/// onto the first's, state J's own RDMs' onto the J-th's), its Λ's
/// `lambdas.0[u]` (Λ's layout, the `lambdas.1` frozen orbitals before the
/// correlated frame), and each ordered pair's transition dm1, dm2 and dm3
/// bars' tangent is handed to `transition(u, bra, ket, [dm1, dm2, dm3])`,
/// in `scratch` and queued on `gpu`'s stream, overwritten by the next
/// pair. `scratch` and `host` hold
/// [`sc_effective_hamiltonian_hvp_scratch`]'s doubles. It returns the
/// forward's n² elements, as
/// [`sc_effective_hamiltonian`](super::qd::sc_effective_hamiltonian)
/// gives them, from the base reads.
///
/// Per direction it walks each finished class eight times a ket and eight
/// times an ordered pair, and Sijrs seven, synchronizing a few times a
/// slab.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
/// use fb_mcscf::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp;
/// use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, EnergyInputs};
/// use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
///
/// // Two states' product at W = u uᵀ along one direction, each pair's
/// // transition bars' tangent kept as it comes.
/// #[allow(clippy::too_many_arguments)]
/// fn product(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: &[EnergyInputs<'_>],
///     direction: (&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>]),
///     u: [f64; 2],
///     bars: &mut [EnergyBars<'_>],
///     lambda: &mut [DeviceBuf<f64>],
///     kept: &mut [DeviceBuf<f64>],
///     host: &mut Option<PinnedBuf<f64>>,
///     scratch: &mut DeviceBuf<f64>,
/// ) -> Result<Vec<ClassEnergies>> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     sc_effective_hamiltonian_hvp(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         Batch::Budget,
///         &[direction],
///         bars,
///         (lambda, 0),
///         |_, bra, ket, [_dm1, _dm2, dm3]| gpu.stream().copy_device(&mut kept[bra * 2 + ket], &dm3),
///         host,
///         scratch,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, no direction, a direction not n² entries,
/// `bars` not n a direction, `lambdas` not one a direction, or a `scratch`
/// under one pair's transition bars; `InvalidConfig` naming the class and
/// the state when a ket's tables are not its transitions' perturbers;
/// `Unsupported` when a direction populates a perturber a ket's guard
/// drops (the module's "Empty perturbers", #4033); `Numerical` when a
/// one-function class is one at some rung and not at another; the
/// reverse's errors, the first walk's to fail, and `transition`'s.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    pairs.iter().enumerate().all(|(at, p)| {
        let n = counts.act;
        let own = at % (pairs.len().isqrt() + 1) == 0;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && (!own || (p.f3ca.len() == n.pow(6) && p.f3ac.len() == n.pow(6)))
    }),
    "every entry's orbital energies are n_core and n_virt long, its dm1, dm2 and dm3 n_act², \
     n_act⁴ and n_act⁶, and a state's own f3ca and f3ac n_act⁶"
)]
#[debug_requires(
    directions.iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each direction's blocks and entries are the point's lengths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "sc_effective_hamiltonian_adjoint's and the directions"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the base reads, then per direction the kets, the pairs, the kets' tangents and Sijrs, in order"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the host's tables, multipliers and their tangents, a double a perturber, as the reverse's own finish"
)]
#[allow(
    clippy::type_complexity,
    reason = "each direction's blocks and entries, as the walks take them"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_hvp<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    (lambdas, frozen): (&mut [impl DeviceSliceMut<f64>], usize),
    mut transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<ClassEnergies>> {
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let m = directions.len();
    if w.len() != n * n
        || m == 0
        || bars.len() != m * n
        || lambdas.len() != m
        || directions.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: {n} states take W of {} and, per direction, {} entries, {n} bar sets and one \
             Λ, at least one direction; given W of {}, {m} directions, {} bar sets and {} Λs",
            n * n,
            n * n,
            w.len(),
            bars.len(),
            lambdas.len()
        )));
    }
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let pair_len = transition_len(act);
    if scratch.len() < pair_len {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under one pair's {pair_len} transition bars",
            scratch.len()
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, pair_len);
    let lens = shifted_lens(counts);
    let held_len: usize = lens.iter().sum();
    let at = |i: usize, j: usize| i * n + j;
    let finished: Vec<Class> = Class::ALL
        .iter()
        .copied()
        .filter(|&c| c != Class::Sijrs && walked(c, counts))
        .collect();

    // The base reads, once: each ket's own tables and each ordered pair's
    // norms, at zero multipliers (onto the first direction's bars, nothing).
    let mut own: Vec<Vec<Report>> = Vec::new();
    {
        let (first, rest) = bars[..n].split_at_mut(1);
        for j in 0..n {
            let _ket = scope!("ket reads");
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut reads = Vec::new();
            for &class in &finished {
                reads.push(fixed(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(j, j)],
                    batch,
                    ZERO,
                    &mut on,
                    (&mut lambdas[0], frozen),
                    host,
                    &mut work,
                )?);
            }
            own.push(reads);
        }
    }
    let mut norms: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n * n];
    for (bra, ket) in off_diagonal(n) {
        let _pair = scope!("pair reads");
        let got = with_pair(&mut bars[0], &mut pair_bars, act, |on| {
            let mut out = Vec::new();
            for &class in &finished {
                let e = reverse(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(bra, ket)],
                    batch,
                    Seed::Transition(&[]),
                    on,
                    (&mut lambdas[0], frozen),
                    host,
                    &mut work,
                )?;
                out.push(e.amplitudes);
            }
            Ok(out)
        })?;
        for (x, (t, class)) in got.iter().zip(&finished).enumerate() {
            for state in [ket, bra] {
                if t.len() != own[state][x].norm.len() {
                    return Err(Error::config(format!(
                        "{WHO}: state {state}'s {class:?} ket has {} perturbers, and the \
                         transition ({bra}, {ket}) {}",
                        own[state][x].norm.len(),
                        t.len()
                    )));
                }
            }
        }
        norms[at(bra, ket)] = got;
    }

    // The base multipliers: c per ket, τ, (P, Q, a, b) per ket, B per
    // ordered pair.
    let c: Vec<Vec<Vec<f64>>> = own
        .iter()
        .map(|reads| reads.iter().map(amplitudes).collect())
        .collect();
    let mean = |i: usize, j: usize, x: usize, of: &[Vec<Vec<f64>>]| -> Vec<f64> {
        of[at(i, j)][x]
            .iter()
            .zip(&of[at(j, i)][x])
            .map(|(a, b)| 0.5 * (a + b))
            .collect()
    };
    let weighted = |j: usize, x: usize, diagonal: &[f64], of: &[Vec<Vec<f64>>]| -> Vec<f64> {
        let mut tau: Vec<f64> = diagonal.iter().map(|v| w[at(j, j)] * v).collect();
        for i in (0..n).filter(|&i| i != j) {
            for (t, v) in tau.iter_mut().zip(mean(i, j, x, of)) {
                *t += w[at(i, j)] * v;
            }
        }
        tau
    };
    let tau: Vec<Vec<Vec<f64>>> = (0..n)
        .map(|j| {
            (0..finished.len())
                .map(|x| weighted(j, x, &own[j][x].norm, &norms))
                .collect()
        })
        .collect();
    let base: Vec<Vec<Fixed>> = (0..n)
        .map(|j| {
            (0..finished.len())
                .map(|x| Fixed::at(&own[j][x], &c[j][x], &tau[j][x], w[at(j, j)]))
                .collect()
        })
        .collect();
    let pair_bar = |bra: usize, ket: usize, x: usize, of: &[Vec<Vec<f64>>]| -> Vec<f64> {
        of[ket][x]
            .iter()
            .zip(&of[bra][x])
            .map(|(ck, cb)| 0.5 * (w[at(bra, ket)] * ck + w[at(ket, bra)] * cb))
            .collect()
    };

    let mut sijrs = ClassEnergy::none();
    for (u, &(dot_blocks, dot_entries)) in directions.iter().enumerate() {
        let set = &mut bars[u * n..(u + 1) * n];
        let lambda = &mut lambdas[u];

        // Each ket's shifted own passes at its base multipliers, and the
        // reads' derivatives.
        let mut dots: Vec<Vec<Report>> = Vec::new();
        for j in 0..n {
            let _ket = scope!("ket shifted");
            let point = (blocks, &pairs[at(j, j)]);
            let along = (dot_blocks, &dot_entries[at(j, j)]);
            let step = line_step(gpu, point, along, false, host, &mut work)?;
            let (first, rest) = set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut ket = Vec::new();
            let mut seconds = Vec::new();
            for (x, &class) in finished.iter().enumerate() {
                let read = &own[j][x];
                let Some(s) = step else {
                    ket.push(still(read));
                    continue;
                };
                let b = &base[j][x];
                let rungs = rungs(
                    gpu,
                    class,
                    counts,
                    point,
                    &[(along, 1.0)],
                    (batch, s),
                    Some((&b.p, &b.q, b.eta)),
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
                ket.push(derivative(class, read, &rungs, s)?);
                seconds.push((class, second(&read.norm, &rungs, s)));
            }
            if let Some(s) = step {
                populated(u, j, &own[j], &seconds, s)?;
            }
            dots.push(ket);
        }
        let c_dot: Vec<Vec<Vec<f64>>> = own
            .iter()
            .zip(&dots)
            .map(|(reads, ds)| {
                reads
                    .iter()
                    .zip(ds)
                    .map(|(r, d)| amplitudes_dot(r, d))
                    .collect()
            })
            .collect();

        // Each ordered pair's shifted norm passes at its base B, and one at
        // Ḃ; its transition bars' tangent handed over.
        let mut norm_dots: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n * n];
        for (bra, ket) in off_diagonal(n) {
            let _pair = scope!("pair shifted");
            gpu.stream().zero(&mut pair_bars)?;
            let entry = &pairs[at(bra, ket)];
            let along = (dot_blocks, &dot_entries[at(bra, ket)]);
            let step = line_step(gpu, (blocks, entry), along, false, host, &mut work)?;
            let got = with_pair(&mut set[0], &mut pair_bars, act, |on| {
                let mut out = Vec::new();
                for (x, &class) in finished.iter().enumerate() {
                    let bar = pair_bar(bra, ket, x, &c);
                    let mut t_dot = vec![0.0; bar.len()];
                    if let Some(s) = step {
                        let (mut held, mut rest) = split_at_mut(&mut work, held_len);
                        for (k, weight) in LINE {
                            for sign in [1.0, -1.0] {
                                let t = sign * k * s;
                                let coefficient = sign * weight / (2.0 * k * s);
                                let scaled: Vec<f64> =
                                    bar.iter().map(|b| coefficient * b).collect();
                                let line = [(along, 1.0)];
                                let e_core = moved(entry.e_core, &line, t, |d| d.e_core);
                                let e_virt = moved(entry.e_virt, &line, t, |d| d.e_virt);
                                let (at_inputs, at_blocks) = shift(
                                    gpu,
                                    &lens,
                                    (blocks, entry),
                                    &line,
                                    t,
                                    &mut held,
                                    (&e_core, &e_virt),
                                )?;
                                let read = reverse(
                                    gpu,
                                    class,
                                    counts,
                                    &at_blocks,
                                    &at_inputs,
                                    batch,
                                    Seed::Transition(&scaled),
                                    on,
                                    (&mut *lambda, frozen),
                                    host,
                                    &mut rest,
                                )?;
                                if read.amplitudes.len() != t_dot.len() {
                                    return Err(Error::numerical(format!(
                                        "{WHO}: the transition ({bra}, {ket})'s {class:?} walk \
                                         at the rung {t:e} read {} perturbers where the base \
                                         point read {}",
                                        read.amplitudes.len(),
                                        t_dot.len()
                                    )));
                                }
                                for (d, v) in t_dot.iter_mut().zip(&read.amplitudes) {
                                    *d += coefficient * v;
                                }
                            }
                        }
                    }
                    let bar_dot = pair_bar(bra, ket, x, &c_dot);
                    reverse(
                        gpu,
                        class,
                        counts,
                        blocks,
                        entry,
                        batch,
                        Seed::Transition(&bar_dot),
                        on,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?;
                    out.push(t_dot);
                }
                Ok(out)
            })?;
            norm_dots[at(bra, ket)] = got;
            transition(
                u,
                bra,
                ket,
                [
                    part(&pair_bars, 0, n2),
                    part(&pair_bars, n2, n4),
                    part(&pair_bars, n2 + n4, pair_len - n2 - n4),
                ],
            )?;
        }

        // Each ket's own pass at the multipliers' tangent.
        for j in 0..n {
            let _ket = scope!("ket tangent");
            let (first, rest) = set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            for (x, &class) in finished.iter().enumerate() {
                let tau_dot = weighted(j, x, &dots[j][x].norm, &norm_dots);
                let t = Fixed::tangent(
                    (&own[j][x], &dots[j][x]),
                    (&c[j][x], &c_dot[j][x]),
                    (&tau[j][x], &tau_dot),
                    w[at(j, j)],
                );
                let seed = Seed::Fixed {
                    p: &t.p,
                    q: &t.q,
                    r: &t.r,
                    eta: t.eta,
                };
                fixed(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(j, j)],
                    batch,
                    seed,
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
            }
        }

        // Sijrs at tr W: along Ḃ at fixed ε by the shifted passes, along ε̇
        // analytically.
        if walked(Class::Sijrs, counts) {
            let _sijrs = scope!("sijrs");
            let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
            let inputs = &pairs[0];
            let along = (dot_blocks, &dot_entries[0]);
            let mut on = joined(&mut set[0], None);
            if let Some(s) = line_step(gpu, (blocks, inputs), along, true, host, &mut work)? {
                let (mut held, mut rest) = split_at_mut(&mut work, held_len);
                for (k, weight) in LINE {
                    for sign in [1.0, -1.0] {
                        let t = sign * k * s;
                        let (at_inputs, at_blocks) = shift(
                            gpu,
                            &lens,
                            (blocks, inputs),
                            &[(along, 1.0)],
                            t,
                            &mut held,
                            (inputs.e_core, inputs.e_virt),
                        )?;
                        let seed = Seed::Own {
                            weight: trace * sign * weight / (2.0 * k * s),
                            a: &[],
                        };
                        reverse(
                            gpu,
                            Class::Sijrs,
                            counts,
                            &at_blocks,
                            &at_inputs,
                            batch,
                            seed,
                            &mut on,
                            (&mut *lambda, frozen),
                            host,
                            &mut rest,
                        )?;
                    }
                }
            }
            let scaled = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| trace * v).collect() };
            let (e_core, e_virt) = (scaled(along.1.e_core), scaled(along.1.e_virt));
            sijrs = sijrs_along(
                gpu,
                counts,
                blocks,
                inputs,
                batch,
                (&e_core, &e_virt),
                &mut on,
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
        }
    }

    // The elements, from the base reads: the diagonal's Σ N c, the
    // couplings' Σ T̄ c of their ket.
    let mut out = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let mut classes = Vec::new();
            let mut x = 0;
            for &class in &Class::ALL {
                if class == Class::Sijrs {
                    classes.push(if i == j {
                        sijrs.clone()
                    } else {
                        ClassEnergy::none()
                    });
                    continue;
                }
                if !finished.contains(&class) {
                    classes.push(ClassEnergy::none());
                    continue;
                }
                let t = if i == j {
                    own[j][x].norm.clone()
                } else {
                    mean(i, j, x, &norms)
                };
                classes.push(ClassEnergy {
                    norm: t.iter().sum(),
                    energy: t.iter().zip(&c[j][x]).map(|(t, c)| t * c).sum(),
                    amplitudes: if i == j { c[j][x].clone() } else { Vec::new() },
                });
                x += 1;
            }
            out.push(eight(classes)?);
        }
    }
    Ok(out)
}

/// The fixed seed at no multiplier: the walk's reads alone.
const ZERO: Seed<'static> = Seed::Fixed {
    p: &[],
    q: &[],
    r: &[],
    eta: (0.0, 0.0),
};

/// `f` over the bars a pair's norm walk adds onto: `shared`'s shared
/// fields and the transition dm1, dm2 and dm3 laid in `dms`. No norm term
/// reads h1e, h2e, f3ca or f3ac, so those are never written.
fn with_pair<R>(
    shared: &mut EnergyBars<'_>,
    dms: &mut PartMut<'_, f64>,
    act: usize,
    f: impl FnOnce(&mut EnergyBars<'_>) -> Result<R>,
) -> Result<R> {
    let (mut dm1, mut rest) = split_at_mut(dms, act * act);
    let (mut dm2, mut dm3) = split_at_mut(&mut rest, act.pow(4));
    let mut on = EnergyBars {
        h1e: whole_mut(&mut shared.h1e),
        h2e: whole_mut(&mut shared.h2e),
        h1e_v_sr: whole_mut(&mut shared.h1e_v_sr),
        h1e_v_si: whole_mut(&mut shared.h1e_v_si),
        h1e_v_sir: whole_mut(&mut shared.h1e_v_sir),
        dm1: whole_mut(&mut dm1),
        dm2: whole_mut(&mut dm2),
        dm3: whole_mut(&mut dm3),
        f3ca: whole_mut(&mut shared.f3ca),
        f3ac: whole_mut(&mut shared.f3ac),
        e_core: &mut *shared.e_core,
        e_virt: &mut *shared.e_virt,
    };
    f(&mut on)
}

/// Whether a ket's perturber `t` is one the energy's guard drops: |N| ≤
/// 1e-14, never a one-function class's.
fn guarded(read: &Report, t: usize) -> bool {
    read.eta.is_none() && read.norm[t].abs() <= NUMERICAL_ZERO
}

/// A ket's amplitudes c at what its walk read: −N / d, d = N Δ + H, or a
/// one-function class's −1 / (Δ + η); 0 on a guarded perturber.
#[allow(
    clippy::disallowed_methods,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn amplitudes(read: &Report) -> Vec<f64> {
    (0..read.norm.len())
        .map(|t| match read.eta {
            Some((xy, s)) => -1.0 / (read.delta[t] + xy / s),
            None if guarded(read, t) => 0.0,
            None => {
                let n = read.norm[t];
                -n / (n * read.delta[t] + read.h[t])
            }
        })
        .collect()
}

/// The amplitudes' tangent at `read` along the reads' derivatives `dot`:
/// ċ = −Ṅ / d + N ḋ / d², or a one-function class's c² (Δ̇ + η̇).
#[allow(
    clippy::disallowed_methods,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn amplitudes_dot(read: &Report, dot: &Report) -> Vec<f64> {
    (0..read.norm.len())
        .map(|t| match (read.eta, dot.eta) {
            (Some((xy, s)), Some((xy_dot, s_dot))) => {
                let eta = xy / s;
                let c = -1.0 / (read.delta[t] + eta);
                c * c * (dot.delta[t] + (xy_dot - eta * s_dot) / s)
            }
            _ if guarded(read, t) => 0.0,
            _ => {
                let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
                let d = n * delta + h;
                let d_dot = dot.norm[t] * delta + n * dot.delta[t] + dot.h[t];
                -dot.norm[t] / d + n * d_dot / (d * d)
            }
        })
        .collect()
}

/// A walk's reads that do not move: every derivative zero.
#[allow(
    clippy::disallowed_macros,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn still(read: &Report) -> Report {
    let count = read.norm.len();
    Report {
        norm: vec![0.0; count],
        h: vec![0.0; count],
        delta: vec![0.0; count],
        eta: read.eta.map(|_| (0.0, 0.0)),
    }
}

/// The reads' derivatives along the line, from the shifted passes' reads
/// `rungs` ([`LINE`]'s order, + then −) at the step `s`, by the exact
/// weights; `Numerical` when a rung read another count or form.
#[allow(
    clippy::disallowed_macros,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn derivative(class: Class, read: &Report, rungs: &[Report], s: f64) -> Result<Report> {
    let count = read.norm.len();
    let mut dot = still(read);
    for ((k, weight), pair) in LINE.iter().zip(rungs.chunks(2)) {
        for (sign, r) in [1.0, -1.0].iter().zip(pair) {
            let coefficient = sign * weight / (2.0 * k * s);
            if r.norm.len() != count || r.eta.is_some() != read.eta.is_some() {
                return Err(Error::numerical(format!(
                    "{WHO}: the {class:?} walk at the rung {:e} read {} perturbers{} where the \
                     base point read {count}{}",
                    sign * k * s,
                    r.norm.len(),
                    if r.eta.is_some() {
                        " as one function"
                    } else {
                        ""
                    },
                    if read.eta.is_some() {
                        " as one function"
                    } else {
                        ""
                    },
                )));
            }
            for (to, from) in [
                (&mut dot.norm, &r.norm),
                (&mut dot.h, &r.h),
                (&mut dot.delta, &r.delta),
            ] {
                for (d, x) in to.iter_mut().zip(from) {
                    *d += coefficient * x;
                }
            }
            if let (Some(d), Some(x)) = (dot.eta.as_mut(), r.eta) {
                d.0 += coefficient * x.0;
                d.1 += coefficient * x.1;
            }
        }
    }
    Ok(dot)
}

/// N's second derivative along the line, the seven-point second difference
/// `(Σ_k w_k (N(k s) + N(−k s)) − 490 N(0)) / 180 s²`, `w = (270, −27,
/// 2)`, exact for N of degree at most seven ([`super::sc_hvp`], "Empty
/// perturbers").
#[allow(
    clippy::disallowed_methods,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn second(at: &[f64], rungs: &[Report], s: f64) -> Vec<f64> {
    const W: [f64; 3] = [270.0, -27.0, 2.0];
    let mut out: Vec<f64> = at.iter().map(|x| -490.0 * x).collect();
    for (k, w) in W.iter().enumerate() {
        for r in &rungs[2 * k..2 * k + 2] {
            for (o, x) in out.iter_mut().zip(&r.norm) {
                *o += w * x;
            }
        }
    }
    out.iter_mut().for_each(|o| *o /= 180.0 * s * s);
    out
}

/// `Unsupported` when direction `u` populates a perturber ket `j`'s guard
/// drops: N^uu above [`POPULATED`] of the ket's population scale, the
/// larger of its largest |N^uu| and its largest |N| over (8 s)², over the
/// ket's finished classes `reads` and their second tables `seconds`.
fn populated(
    u: usize,
    j: usize,
    reads: &[Report],
    seconds: &[(Class, Vec<f64>)],
    s: f64,
) -> Result<()> {
    let largest = reads
        .iter()
        .flat_map(|r| &r.norm)
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    let scale = seconds
        .iter()
        .flat_map(|(_, n)| n)
        .fold(largest / (64.0 * s * s), |m, x| m.max(x.abs()));
    for (read, (class, nuu)) in reads.iter().zip(seconds) {
        for (t, &x) in nuu.iter().enumerate() {
            if guarded(read, t) && x > POPULATED * scale {
                return Err(Error::unsupported(format!(
                    "{WHO}: direction {u} populates state {j}'s {class:?} perturber {t}, empty by \
                     the energy's guard (|N| <= 1e-14), N^uu {x:.3e} against the scale \
                     {scale:.3e}; the empty tuples' ray's limit is not built (#4033)"
                )));
            }
        }
    }
    Ok(())
}

/// A ket's multipliers on its own tables, in the amplitudes' order, and a
/// one-function class's block coefficients (a, b), as [`Seed::Fixed`]
/// takes them.
struct Fixed {
    p: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    eta: (f64, f64),
}

impl Fixed {
    /// At what the ket's walk read, its amplitudes `c`, τ and its own
    /// weight `w` (the module's "One finish for every coupling"); zero on a
    /// guarded perturber.
    #[allow(
        clippy::disallowed_macros,
        reason = "a double a perturber, as the reverse's own finish"
    )]
    fn at(read: &Report, c: &[f64], tau: &[f64], w: f64) -> Fixed {
        let count = read.norm.len();
        let mut f = Fixed {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
        };
        if let Some((xy, s)) = read.eta {
            let mut eta_bar = 0.0;
            for t in 0..count {
                f.p[t] = w * c[t];
                f.r[t] = tau[t] * c[t] * c[t];
                eta_bar += f.r[t];
            }
            let a = eta_bar / s;
            f.eta = (a, -2.0 * (xy / s) * a);
            return f;
        }
        for t in (0..count).filter(|&t| !guarded(read, t)) {
            let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
            let d2 = (n * delta + h).powi(2);
            f.p[t] = -tau[t] * h / d2 + w * c[t];
            f.q[t] = tau[t] * n / d2;
            f.r[t] = tau[t] * n * n / d2;
        }
        f
    }

    /// The multipliers' tangent at the reads `read` along their
    /// derivatives `dot`, the amplitudes and their tangent `c`, τ and τ̇ and
    /// the ket's own weight `w` (the module's "The two terms").
    #[allow(
        clippy::disallowed_macros,
        reason = "a double a perturber, as the reverse's own finish"
    )]
    fn tangent(
        (read, dot): (&Report, &Report),
        (c, c_dot): (&[f64], &[f64]),
        (tau, tau_dot): (&[f64], &[f64]),
        w: f64,
    ) -> Fixed {
        let count = read.norm.len();
        let mut f = Fixed {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
        };
        if let (Some((xy, s)), Some((xy_dot, s_dot))) = (read.eta, dot.eta) {
            let eta = xy / s;
            let eta_dot = (xy_dot - eta * s_dot) / s;
            let (mut eta_bar, mut eta_bar_dot) = (0.0, 0.0);
            for t in 0..count {
                f.p[t] = w * c_dot[t];
                f.r[t] = tau_dot[t] * c[t] * c[t] + 2.0 * tau[t] * c[t] * c_dot[t];
                eta_bar += tau[t] * c[t] * c[t];
                eta_bar_dot += f.r[t];
            }
            let a = eta_bar / s;
            let a_dot = eta_bar_dot / s - eta_bar * s_dot / (s * s);
            f.eta = (a_dot, -2.0 * (eta_dot * a + eta * a_dot));
            return f;
        }
        for t in (0..count).filter(|&t| !guarded(read, t)) {
            let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
            let (n_dot, h_dot) = (dot.norm[t], dot.h[t]);
            let d = n * delta + h;
            let d_dot = n_dot * delta + n * dot.delta[t] + h_dot;
            let (d2, d3) = (d * d, d * d * d);
            let (tau, tau_dot) = (tau[t], tau_dot[t]);
            f.p[t] = -(tau_dot * h + tau * h_dot) / d2 + 2.0 * tau * h * d_dot / d3 + w * c_dot[t];
            f.q[t] = (tau_dot * n + tau * n_dot) / d2 - 2.0 * tau * n * d_dot / d3;
            f.r[t] =
                (tau_dot * n * n + 2.0 * tau * n * n_dot) / d2 - 2.0 * tau * n * n * d_dot / d3;
        }
        f
    }
}
