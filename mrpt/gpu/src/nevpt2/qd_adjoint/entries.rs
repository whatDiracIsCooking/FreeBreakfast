//! Runs E\[W\]'s reverse pass from its entries: resident, by orbital
//! rows and streamed, each at one seed or over several.
//!
//! # The reverse pass
//!
//! [`qd_adjoint`] builds the arrays and hands the walk, at H̄ = W, the
//! shared bars (h1e, h2e, the `h1e_v_*`, the orbital energies) on root 0's
//! set, each root's own RDMs' bars on its set, and a hand-off for each
//! transition pair's dm1, dm2 and dm3 bars. Then, in order:
//!
//! 1. **Each transition pair as it is handed over**: dm1's and dm2's bars
//!    folded into dm3's by the traces' adjoint, and
//!    `fb_ci::rdm::trans_rdm3_adjoint` onto ȳ_bra and ȳ_ket. Streamed
//!    ([`qd_adjoint_streamed`]), each pair's bars are held as handed over
//!    and folded in that order once the walk is done, in its room, so the
//!    fold's tile is never beside the walk's ([`streamed_scratch`]).
//! 2. **The shared builders backwards** ([`super::adjoint`], "The reverse
//!    pass", steps 1 and 2): the frame, then the table, the last build
//!    first, but for the traces, which are each root's own. γ̄_SA collects
//!    in the shared dm1 bar.
//! 3. **Each root's own**: its dm1 bar takes w_r γ̄_SA, so every root
//!    carries ε's share through γ_SA, its W_rr zero or not; the traces'
//!    adjoint, and `fb_ci::rdm::rdm3_adjoint` onto ȳ_r and `(tu|vw)`'s bar.
//! 4. **h̄, Λ as [`super::adjoint::sc_adjoint`]'s** (its steps 3 to 6):
//!    B_cc's diagonal, `(tu|vw)` onto h2e onto Λ, the builders' blocks onto
//!    Λ, h̄ and each Λ_L symmetrized. X and A are then
//!    [`super::adjoint::orbital_source`]'s, as for one root.
//!
//! ȳ_r is **raw**, at fixed `(h, B)`, every root's, unprojected. **γ̄_SA is
//! returned** with each root's ⟨γ̄_SA, γ_r⟩ = ∂E\[W\]/∂w_r at fixed `(h, B,
//! c)`, the dynamic weights' explicit derivative's E\[W\] part
//! (`docs/nevpt2_gradient.md`, "Dynamic weights"). **The frozen core** is
//! [`super::adjoint`]'s: the builders over the whole core, the walk over
//! the correlated frame, its Λ at the frame's corner.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part_mut,
};

use super::super::sc_adjoint::EnergyBars;
use super::adjoint::{BMo, BPieces, Functional, LambdaAt, LambdaMo, WalkOnto, other_target};
use super::body::{Out, Rooms, Seeded, Targets, adjoint_at, adjoint_in, adjoint_in_seeds};
use super::forward::{Inputs, QdBuilt};
#[cfg(doc)]
use super::sizes::streamed_scratch;
use crate::integrals::{LambdaRows, MoBlocks, Streamed, StreamedBars};

/// What [`qd_adjoint`] returns beside h̄, Λ and ȳ.
#[derive(Clone, Debug)]
pub struct QdAdjoint<T> {
    /// The walk's: its elements, as the forward gives them.
    pub walked: T,
    /// ε_SA over every orbital, [`QdBuilt::epsilon`]'s.
    pub epsilon: Vec<f64>,
    /// γ̄_SA = ∂E\[W\]/∂γ_SA, `n_act²` row-major: the shared dm1 bar.
    pub gamma_bar: Vec<f64>,
    /// ⟨γ̄_SA, γ_r⟩ a root: ∂E\[W\]/∂w_r at fixed `(h, B, c)`.
    pub weight_bars: Vec<f64>,
}

/// The hand-off a walk is given: `(bra, ket, [dm1, dm2, dm3])`, one
/// ordered pair's transition bars, to take onto ȳ_bra and ȳ_ket.
pub type Handoff<'h> = dyn FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status + 'h;

/// Builds E\[W\]'s adjoint (the module's "The reverse pass").
///
/// It runs [`builders`] into `arrays` over the roots `vectors` at
/// `weights`, then `walk`, a QD walk backwards at H̄ = W, over the
/// [`QdBuilt`] arrays onto the bars it is handed, one [`EnergyBars`] a
/// root (zeroed; root 0's the shared fields' and its own RDMs', every
/// other root's its own RDMs' and empty shared fields), onto Λ at the
/// frame's corner (`(lambda, frozen)`), and each transition pair's bars
/// through the hand-off, with the host end and the scratch; then the
/// builders backwards into `bars`, [`arrays_len`]'s second count. It
/// writes, each overwritten, `h_bar` = h̄ (`n_mo²`), `lambda` = Λ (`n_aux
/// n_mo²` in B_MO's layout), both symmetrized, and `y` = ȳ, `vectors`'
/// layout, every root's raw and unprojected; it returns the walk's result,
/// ε_SA, γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root. `scratch` and the host end hold
/// [`adjoint_scratch`]'s doubles at the walk's.
///
/// SC's walk is
/// [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// at W; PC's
/// [`pc_effective_hamiltonian_adjoint`](super::pc_adjoint::pc_effective_hamiltonian_adjoint)
/// the same way, its floor, `info` and `host_info` captured:
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::rdm::Parity;
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mrpt::nevpt2::adjoint::Functional;
/// # use fb_mrpt::nevpt2::qd_adjoint::{QdAdjoint, qd_adjoint};
/// # use fb_mrpt::class::Batch;
/// # use fb_mrpt::nevpt2::sc::ClassEnergies;
/// # use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint;
/// # #[expect(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vectors: Part<'_, f64>,
/// #     parity: Parity,
/// #     buffers: (PartMut<'_, f64>, PartMut<'_, f64>),
/// #     out: (PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>),
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<QdAdjoint<Vec<ClassEnergies>>> {
/// // Two roots at equal weights, state 0's energy of a 2 × 2 H_eff.
/// let (weights, w) = ([0.5, 0.5], [0.64, 0.48, 0.48, 0.36]);
/// let (mut arrays, mut bars) = buffers;
/// let (mut h_bar, mut lambda, mut y) = out;
/// qd_adjoint(
///     gpu,
///     f,
///     &weights,
///     integrals,
///     strings,
///     (&vectors, parity),
///     |qd, bars, lambda, transition, host, scratch| {
///         sc_effective_hamiltonian_adjoint(
///             gpu, &f.counts, &qd.blocks(), &qd.pairs(), &w, Batch::Budget, bars, lambda,
///             transition, host, scratch,
///         )
///     },
///     (&mut arrays, &mut bars),
///     (&mut h_bar, &mut lambda, &mut y),
///     host,
///     scratch,
/// )
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `bars` under
/// [`arrays_len`]'s, `y` not `vectors`' length, or a `scratch` or a host
/// end under [`adjoint_scratch`]'s beside an empty walk at one
/// determinant; [`builders`]', the walk's, the hand-off's
/// (`trans_rdm3_adjoint`'s), `rdm3_adjoint`'s, and a permute's, an
/// einsum's or a copy's failure.
///
/// # Panics
/// [`builders`]'. If the host end is not home: an earlier read failed and
/// took it.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_adjoint<'b, H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let len = lambda.len();
    let at = Inputs {
        gpu,
        f,
        weights,
        h_mo: integrals.0,
        strings,
        vectors,
        parity,
    };
    adjoint_at(
        &at,
        integrals.1.into(),
        |qd, bars, onto, handoff, host, scratch| match onto {
            WalkOnto::Whole(lambda, frozen) => {
                walk(qd, bars, (lambda, frozen), handoff, host, scratch)
            }
            WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        Rooms {
            arrays: buffers.0,
            bars: buffers.1,
            scratch,
            host,
        },
        Targets {
            h_bar,
            lambda: LambdaAt::Device(part_mut(lambda, 0, len)),
            y,
        },
    )
}

/// Runs [`qd_adjoint`] with Λ on the host, never whole on gpu0, as
/// [`super::adjoint::sc_adjoint_rows`] is [`super::adjoint::sc_adjoint`].
///
/// It runs the walk and h2e's adjoint onto the builders' block bars over
/// the frame, every bar onto `lambda` (`n_aux n_mo²` on the host, B_MO's
/// layout) a run of its orbital rows at a time, and each Λ_L symmetrized
/// on the host. `scratch` and the host end hold one row of Λ, `n_mo
/// n_aux`, too.
///
/// # Errors
/// [`qd_adjoint`]'s, and `InvalidConfig` for a scratch or a host end under
/// one row of Λ.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_adjoint_rows<'b, H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        &mut MoBlocks<PartMut<'_, f64>>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut [f64],
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let at = Inputs {
        gpu,
        f,
        weights,
        h_mo: integrals.0,
        strings,
        vectors,
        parity,
    };
    adjoint_at(
        &at,
        integrals.1.into(),
        |qd, bars, onto, handoff, host, scratch| match onto {
            WalkOnto::Bars(blocks) => walk(qd, bars, blocks, handoff, host, scratch),
            WalkOnto::Whole(..) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        Rooms {
            arrays: buffers.0,
            bars: buffers.1,
            scratch,
            host,
        },
        Targets {
            h_bar,
            lambda: LambdaAt::Rows(lambda.into()),
            y,
        },
    )
}

/// Runs [`qd_adjoint`] at several W̄ in one walk.
///
/// It runs the builders once, then `walk`, the QD walk backwards over
/// every seed, handed each seed's bar sets (as [`qd_adjoint`]'s, one a
/// seed), its Λ target at the frame's corner and the seeded hand-off
/// `(seed, bra, ket, [dm1, dm2, dm3])`, each seed's pairs folded onto its
/// own ȳ; then each seed's builders backwards in turn. `outs` are each
/// seed's h̄, Λ and ȳ, [`qd_adjoint`]'s three outputs; `bars` holds
/// `outs.len()` times [`arrays_len`]'s second count. It returns each
/// seed's [`QdAdjoint`], the walk's result the same in each. The walk is
/// [`sc_effective_hamiltonian_adjoint_seeds`](super::sc_adjoint::sc_effective_hamiltonian_adjoint_seeds)
/// or
/// [`pc_effective_hamiltonian_adjoint_seeds`](super::pc_adjoint::pc_effective_hamiltonian_adjoint_seeds)
/// over every seed's W̄, its scratch theirs at `outs.len()` seeds.
///
/// # Errors
/// [`qd_adjoint`]'s, and `InvalidConfig`, before anything is enqueued, for
/// no seed or `bars` under every seed's.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(
    outs.iter().all(|(h, l, _)| h.len() == f.n_mo() * f.n_mo()
        && l.len() == f.n_mo() * f.n_mo() * f.counts.aux),
    "each seed's h̄ is n_mo² and its Λ n_aux n_mo²"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_adjoint_seeds<'b, H, T: Clone>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [&mut [EnergyBars<'_>]],
        &mut [(&mut PartMut<'_, f64>, usize)],
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [(PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>)],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdAdjoint<T>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut seats: Vec<Out<'_>> = outs
        .iter_mut()
        .map(|(h, l, y)| {
            let (hl, ll, yl) = (h.len(), l.len(), y.len());
            (
                part_mut(h, 0, hl),
                LambdaAt::Device(part_mut(l, 0, ll)),
                part_mut(y, 0, yl),
            )
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (integrals.0, Some(integrals.1.into())),
        strings,
        (vectors, parity),
        |qd, _, sets, ontos, handoff, host, scratch| {
            let mut targets = Vec::new();
            for onto in ontos {
                match onto {
                    WalkOnto::Whole(lambda, frozen) => targets.push((lambda, frozen)),
                    WalkOnto::Bars(_) | WalkOnto::Streamed(_) => return Err(other_target()),
                }
            }
            walk(qd, sets, &mut targets, handoff, host, scratch)
        },
        buffers,
        &mut seats,
        host,
        None,
        scratch,
        None,
    )?;
    Ok(each_seed(got))
}

/// Runs [`qd_adjoint_seeds`] with Λ on the host, as [`qd_adjoint_rows`] is
/// [`qd_adjoint`].
///
/// It runs each seed's walk onto its own builders' block bars over the
/// frame, its every bar onto its own `lambda` (`n_aux n_mo²` on the host,
/// B_MO's layout). `scratch` and the host end hold one row of Λ, `n_mo
/// n_aux`, too.
///
/// # Errors
/// [`qd_adjoint_seeds`]'.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(
    outs.iter().all(|(h, l, _)| h.len() == f.n_mo() * f.n_mo()
        && l.len() == f.n_mo() * f.n_mo() * f.counts.aux),
    "each seed's h̄ is n_mo² and its Λ n_aux n_mo²"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_adjoint_rows_seeds<'b, H, T: Clone>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [&mut [EnergyBars<'_>]],
        &mut [&mut MoBlocks<PartMut<'_, f64>>],
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [(PartMut<'_, f64>, &mut [f64], PartMut<'_, f64>)],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdAdjoint<T>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut seats: Vec<Out<'_>> = outs
        .iter_mut()
        .map(|(h, l, y)| {
            let (hl, yl) = (h.len(), y.len());
            (
                part_mut(h, 0, hl),
                LambdaAt::Rows(LambdaRows::from(&mut **l)),
                part_mut(y, 0, yl),
            )
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (integrals.0, Some(integrals.1.into())),
        strings,
        (vectors, parity),
        |qd, _, sets, ontos, handoff, host, scratch| {
            let mut targets = Vec::new();
            for onto in ontos {
                match onto {
                    WalkOnto::Bars(blocks) => targets.push(blocks),
                    WalkOnto::Whole(..) | WalkOnto::Streamed(_) => return Err(other_target()),
                }
            }
            walk(qd, sets, &mut targets, handoff, host, scratch)
        },
        buffers,
        &mut seats,
        host,
        None,
        scratch,
        None,
    )?;
    Ok(each_seed(got))
}

/// Each seed's [`QdAdjoint`] of [`adjoint_in_seeds`]' answer, the walk's
/// result and ε_SA the same in each.
fn each_seed<T: Clone>(got: Seeded<T>) -> Vec<QdAdjoint<T>> {
    let (walked, epsilon, each) = got;
    each.into_iter()
        .map(|(gamma_bar, weight_bars)| QdAdjoint {
            walked: walked.clone(),
            epsilon: epsilon.clone(),
            gamma_bar,
            weight_bars,
        })
        .collect()
}

/// Runs [`qd_adjoint_rows`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds"), as
/// [`super::adjoint::sc_adjoint_streamed`] is
/// [`super::adjoint::sc_adjoint_rows`].
///
/// `b` is B's pinned host end with its resident pieces, as
/// [`super::adjoint::sc_adjoint_streamed`]'s, the arrays are
/// [`builders_streamed`]' and the bars [`streamed_lens`]' second count.
/// The walk reads B_cv and B_vc from B's host end through the [`Streamed`]
/// source it is handed, over the arrays' B_aa, B_ca and B_va, the first
/// two of `stage`'s four device slots and its first pinned end (each slot
/// and end `fb_mrpt::integrals::streamed_scratch`'s doubles); it adds onto
/// the [`StreamedBars`] target it is handed, B_aa's, B_ca's and B_va's
/// bars on gpu0 and B_cv's and B_vc's through the last two slots and the
/// second end onto Λ's rows, flushed after the walk. `lambda` is Λ by its
/// rows, as [`super::adjoint::sc_adjoint_streamed`]'s. The table's terms
/// over B_cv and B_cc run backwards first, a run of the whole core's rows
/// at a time, their bars on the run's B_cv and B_cc added onto Λ's rows;
/// then everything is [`qd_adjoint_rows`]', B_cc's diagonal's bar added
/// onto Λ's. Each transition pair's bars are held as the walk hands them
/// over and folded onto ȳ after it (the module's "The reverse pass", step
/// 1). `scratch` and the host end hold [`streamed_scratch`]'s doubles at
/// `weights.len()` roots and the walk's.
///
/// # Errors
/// [`qd_adjoint_rows`]', [`builders_streamed`]' in place of [`builders`]',
/// the scratch and host end against [`streamed_scratch`]'s, and
/// `InvalidConfig` for a walk that hands over more pairs than the roots'
/// ordered pairs or for B's host end away or under `n_aux n_mo²`.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux), "Λ is n_aux n_mo²")]
#[debug_requires(
    eq!(stage.0.len(), 4 * crate::integrals::streamed_scratch(&f.counts, f.tile_bytes))
        && le!(crate::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[0].as_ref().map_or(0, HostSlice::len))
        && le!(crate::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[1].as_ref().map_or(0, HostSlice::len)),
    "the stage is four slots of streamed_scratch's and each end holds one"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_adjoint_streamed<'r, 'b, H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b): (Part<'_, f64>, impl Into<BPieces<'r, 'b, H>>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &Streamed<'_, H>,
        &mut [EnergyBars<'_>],
        &mut StreamedBars<'_, H>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, mut lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        impl LambdaMo,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]> + 'r,
{
    let at = Inputs {
        gpu,
        f,
        weights,
        h_mo,
        strings,
        vectors,
        parity,
    };
    adjoint_in(
        &at,
        None,
        |qd, source, bars, onto, handoff, host, scratch| match (onto, source) {
            (WalkOnto::Streamed(target), Some(source)) => {
                walk(qd, source, bars, target, handoff, host, scratch)
            }
            _ => Err(other_target()),
        },
        Rooms {
            arrays: buffers.0,
            bars: buffers.1,
            scratch,
            host,
        },
        Targets {
            h_bar,
            lambda: lambda.at(),
            y,
        },
        Some((stage.0, stage.1, b.into())),
        None,
    )
}

/// Runs [`qd_adjoint_streamed`] at several W̄ in one walk, as
/// [`qd_adjoint_rows_seeds`] is [`qd_adjoint_rows`].
///
/// It runs the streamed builders once, then `walk` over every seed, handed
/// the [`Streamed`] source, each seed's bar sets and [`StreamedBars`]
/// target, one a seed, and the seeded hand-off; then each seed's builders
/// backwards onto its own h̄, Λ (by its rows) and ȳ (`outs`). Each of
/// `stage`'s two bar slots is carved into `outs.len()` sub-slots, seed i's
/// bars on B_cv and B_vc in the i-th of each, so the stage's device bytes
/// are the same at any number of seeds; the source's two slots keep their
/// length, each run of B_cv's or B_vc's rows uploaded once for every seed,
/// and its runs and tiles are capped at a sub-slot's rows. The seeds' bars
/// flush through the one second host end in turn. `bars` holds
/// `outs.len()` times [`streamed_lens`]' second count; `scratch` and the
/// host end hold [`streamed_scratch`]'s at `outs.len()` seeds and the
/// walk's. It returns each seed's [`QdAdjoint`], the walk's result the
/// same in each.
///
/// # Errors
/// [`qd_adjoint_streamed`]'s and [`qd_adjoint_seeds`]', and
/// `InvalidConfig`, before anything is enqueued, for a bar sub-slot under
/// one row of B_cv's or B_vc's.
///
/// # Panics
/// [`qd_adjoint`]'s.
#[debug_requires(
    outs.iter().all(|(h, l, _)| h.len() == f.n_mo() * f.n_mo()
        && l.len() == f.n_mo() * f.n_mo() * f.counts.aux),
    "each seed's h̄ is n_mo² and its Λ n_aux n_mo²"
)]
#[debug_requires(
    eq!(stage.0.len(), 4 * crate::integrals::streamed_scratch(&f.counts, f.tile_bytes))
        && le!(crate::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[0].as_ref().map_or(0, HostSlice::len))
        && le!(crate::integrals::streamed_scratch(&f.counts, f.tile_bytes), stage.1[1].as_ref().map_or(0, HostSlice::len)),
    "the stage is four slots of streamed_scratch's and each end holds one"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn qd_adjoint_streamed_seeds<'r, 'b, H, T: Clone, L: LambdaMo>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b): (Part<'_, f64>, impl Into<BPieces<'r, 'b, H>>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &Streamed<'_, H>,
        &mut [&mut [EnergyBars<'_>]],
        &mut [&mut StreamedBars<'_, H>],
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [(PartMut<'_, f64>, L, PartMut<'_, f64>)],
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<QdAdjoint<T>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]> + 'r,
{
    let mut seats: Vec<Out<'_>> = outs
        .iter_mut()
        .map(|(h, l, y)| {
            let (hl, yl) = (h.len(), y.len());
            (part_mut(h, 0, hl), l.at(), part_mut(y, 0, yl))
        })
        .collect();
    let got = adjoint_in_seeds(
        gpu,
        f,
        weights,
        (h_mo, None),
        strings,
        (vectors, parity),
        |qd, source, sets, ontos, handoff, host, scratch| {
            let source = source.ok_or_else(other_target)?;
            let mut targets = Vec::new();
            for onto in ontos {
                match onto {
                    WalkOnto::Streamed(target) => targets.push(target),
                    WalkOnto::Whole(..) | WalkOnto::Bars(_) => return Err(other_target()),
                }
            }
            walk(qd, source, sets, &mut targets, handoff, host, scratch)
        },
        buffers,
        &mut seats,
        host,
        Some((stage.0, stage.1, b.into())),
        scratch,
        None,
    )?;
    Ok(each_seed(got))
}

/// The hand-off a walk over several seeds is given: `(seed, bra, ket,
/// [dm1, dm2, dm3])`, one seed's ordered pair's transition bars, to take
/// onto that seed's ȳ_bra and ȳ_ket.
pub type SeedHandoff<'h> = dyn FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status + 'h;
