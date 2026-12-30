//! Runs the functional backwards: the builders, a class walk backwards
//! onto its bars and Λ, and then each builder backwards onto h̄, Λ and y.
//!
//! [`sc_adjoint`] holds Λ whole on gpu0, [`sc_adjoint_rows`] by its rows
//! with the rest on the host, and [`sc_adjoint_streamed`] with B_cv, B_vc
//! and B_cc never on gpu0 besides; the steps after the walk are
//! [`builders_backward`]'s.
//!
//! # The reverse pass
//!
//! [`sc_adjoint`] builds the arrays, runs the class walk it is given
//! backwards onto [`EnergyBars`] and Λ, and then each builder backwards,
//! the last first (`docs/nevpt2_gradient.md`, "The reverse pass and the
//! orbital source term"). Every bar lies in a run of the caller's `bars`,
//! `arrays`' own layout, so a builder's bar is the run of its output:
//!
//! 1. **The frame backwards.** The walk's bars on `h1e_v_si` and
//!    `h1e_v_sir` are added at the correlated columns of the whole core's,
//!    its bars on e_core and e_virt go up at their offsets of ε's, the
//!    frozen columns' and elements' zero.
//! 2. **The table backwards**, the last build first, so a bar is whole
//!    before its own terms run: each term's operand bars by the einsum's
//!    adjoint (`super::sc_adjoint`, "The einsum's adjoint": the output and
//!    the operand swapping roles, a trace scattered onto its diagonal
//!    through δ, a batched dot by its pieces), each scaled as forward; then
//!    the output's bar onto h̄ at the block or the diagonal it started
//!    from. dm1 and dm2 fold into dm3 here, by the traces' adjoints.
//! 3. **B_cc's diagonal's bar** onto B_cc's, on its diagonal.
//! 4. **`fb_ci::rdm::rdm3_adjoint`** of dm3's, f3ca's and f3ac's bars onto
//!    y, raw and unprojected, and onto (tu|vw)'s bar; that bar permuted back
//!    onto h2e's, and [`h2e_adjoint`] onto Λ.
//! 5. **The builders' blocks onto Λ** by [`mo_blocks_adjoint`] over the
//!    whole core, frozen 0: B_aa, B_ca, B_va and B_cv at their corners,
//!    **B_cc's bar whole** at the core–core corner, and B_vv's diagonal's.
//!    The walk's blocks went onto Λ in the walk, at the frame's corners.
//! 6. **h̄ and each Λ_L symmetrized**, `(X + Xᵀ) / 2` through a copy in the
//!    scratch, exactly symmetric.
//!
//! **The frozen core backwards** is the split by reader run in reverse:
//! the walk reads the correlated frame and adds its Λ at the whole Λ's
//! corner `(n_f, n_f)` (its `(lambda, frozen)`), its bars at the
//! correlated offsets of the builders'; the builders' bars are over the
//! whole core.
//!
//! [`h2e_adjoint`]: crate::integrals::h2e_adjoint
//! [`mo_blocks_adjoint`]: crate::integrals::mo_blocks_adjoint

use std::cell::Cell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_adjoint, rdm3_adjoint_scratch_len};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::b_read::{BMo, BPieces};
use super::backward::builders_backward;
use super::forward::build;
use super::functional::Functional;
use super::lambda::{LambdaAt, LambdaMo, WalkOnto, frame_bars, frame_streamed, other_target};
use super::layout::{Built, Holds, Shape, cut};
use super::table::{Field, Field as F};
use super::tile::{rows, tile_of};
use crate::integrals::{BHost, HostBlock, MoBlocks, Streamed, StreamedBars, streamed_scratch};
use crate::nevpt2::sc::ClassEnergies;
use crate::nevpt2::sc_adjoint::EnergyBars;

/// The run `read` of `runs` to read and the run `write` to add onto, two
/// different runs.
pub(in crate::nevpt2) fn read_write<'r, 'a>(
    runs: &'r mut [PartMut<'a, f64>],
    read: Field,
    write: Field,
) -> Result<(Part<'r, f64>, &'r mut PartMut<'a, f64>)> {
    let (r, w) = (read as usize, write as usize);
    if r == w {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: {read:?} is a bar onto itself"
        )));
    }
    let (lo, hi) = runs.split_at_mut(r.max(w));
    let (low, high) = (&mut lo[r.min(w)], &mut hi[0]);
    Ok(match r < w {
        true => (part(&*low, 0, low.len()), high),
        false => (part(&*high, 0, high.len()), low),
    })
}

/// The whole of `run`, reborrowed.
pub(in crate::nevpt2) fn whole<'s>(run: &'s mut PartMut<'_, f64>) -> PartMut<'s, f64> {
    let len = run.len();
    part_mut(run, 0, len)
}

/// `x = (x + xᵀ) / 2` over its first two axes, `x` `[n][n][rest]`, through
/// `copy`'s head, a batch of the last axis at a time, as many as `copy`
/// holds and [`rows`] admits under `cap` bytes: exactly symmetric, each
/// pair the same two products summed, so the batches change no element.
pub(in crate::nevpt2) fn symmetrize(
    gpu: &GpuResources,
    x: &mut impl DeviceSliceMut<f64>,
    (n, rest): (usize, usize),
    copy: &mut impl DeviceSliceMut<f64>,
    cap: usize,
) -> Status {
    let nn = n * n;
    let width = rows(cap, nn, rest).min(copy.len() / nn.max(1)).max(1);
    let whole = [n, n, rest];
    let mut at = 0;
    while at < rest {
        let w = width.min(rest - at);
        let (block, packed) = (
            Block::of(&whole, &[0, 0, at], &[n, n, w]),
            Block::whole(&[n, n, w]),
        );
        let mut tmp = part_mut(copy, 0, nn * w);
        permute(
            gpu,
            1.0,
            (&part(&*x, 0, x.len()), &block),
            0.0,
            (&mut tmp, &packed),
        )?;
        let from = packed.permuted(&[1, 0, 2]);
        permute(gpu, 0.5, (&tmp, &from), 0.5, (&mut *x, &block))?;
        at += w;
    }
    Ok(())
}

/// Returns the SC-NEVPT2 correlation energy E(h, B, c) and adds its
/// adjoints onto the caller's bars (the module's "The reverse pass").
///
/// It runs [`builders`] into `arrays`, then `walk`, the class walk
/// backwards, over the [`Built`] arrays onto the bars it is handed
/// (zeroed, the walk's frame, each [`EnergyBars`] field a run of `bars`)
/// and onto Λ at the frame's corner (`(lambda, frozen)`), with the host
/// end and the scratch; then the builders backwards into `bars`,
/// [`Functional::arrays_len`] doubles in `arrays`' layout. It writes, each
/// overwritten, `h_bar` = h̄ = ∂E/∂h_MO, `n_mo²` row-major, and `lambda` =
/// Λ = ∂E/∂B, `n_aux n_mo²` in B_MO's layout, both symmetrized (each Λ_L
/// over its orbital pair), and `y` = ∂E/∂c, the vector's length, raw and
/// unprojected; it returns the walk's energies and ε over every orbital
/// ([`Built::epsilon`]). `scratch` holds the more of
/// [`Functional::adjoint_scratch`]'s doubles and the walk's, and the host
/// end the more of their pinned ones.
///
/// SC's walk is [`class_energies_adjoint`](crate::nevpt2::sc_adjoint::class_energies_adjoint):
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::rdm::Parity;
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mrpt::nevpt2::adjoint::{Functional, sc_adjoint};
/// # use fb_mrpt::class::Batch;
/// # use fb_mrpt::nevpt2::sc::ClassEnergies;
/// # use fb_mrpt::nevpt2::sc_adjoint::class_energies_adjoint;
/// # #[expect(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vector: Part<'_, f64>,
/// #     parity: Parity,
/// #     buffers: (PartMut<'_, f64>, PartMut<'_, f64>),
/// #     out: (PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>),
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<(ClassEnergies, Vec<f64>)> {
/// let (mut arrays, mut bars) = buffers;
/// let (mut h_bar, mut lambda, mut y) = out;
/// sc_adjoint(
///     gpu,
///     f,
///     integrals,
///     strings,
///     (&vector, parity),
///     |built, energy_bars, lambda, host, scratch| {
///         let (blocks, inputs) = (built.blocks(), built.inputs());
///         class_energies_adjoint(
///             gpu, &f.counts, &blocks, &inputs, Batch::Budget, energy_bars, lambda, host,
///             scratch,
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
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::adjoint_scratch`]'s at one determinant or
/// an einsum or its adjoint the lowering refuses; [`builders`]', the
/// walk's, `rdm3_adjoint`'s, and a permute's, a gemm's or a copy's failure.
///
/// # Panics
/// [`builders`]'.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[debug_requires(eq!(y.len(), vector.len()), "y is the vector's length")]
#[debug_requires(le!(f.arrays_len(), bars.len()), "bars holds every array's bar")]
#[expect(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[track_caller]
pub fn sc_adjoint<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &mut EnergyBars<'_>,
        (&mut PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    let len = lambda.len();
    reverse_in(
        gpu,
        f,
        Inputs {
            h_mo: integrals.0,
            b_in: Some(integrals.1.into()),
            ci: CiVector {
                alpha: strings.0,
                beta: strings.1,
                vector,
                parity,
            },
        },
        |built, _, bars, onto, host, scratch| match onto {
            WalkOnto::Whole(lambda, frozen) => walk(built, bars, (lambda, frozen), host, scratch),
            WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        Outputs {
            arrays,
            bars,
            h_bar,
            lambda: LambdaAt::Device(part_mut(lambda, 0, len)),
            y,
        },
        Work {
            host,
            stage: None,
            scratch,
        },
    )
}

/// Runs [`sc_adjoint`] with Λ on the host, never whole on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds").
///
/// The walk adds onto the builders' block bars over the frame
/// ([`LambdaTarget`](crate::integrals::LambdaTarget), a [`MoBlocks`] of
/// them: B_aa's, B_va's and the walk's B_vc's whole, B_ca's and B_cv's
/// rows past the frozen core), and so does h2e's adjoint; then every bar
/// reaches `lambda`, `n_aux n_mo²` on the host in B_MO's layout, a run of
/// its orbital rows at a time (zeroed on gpu0,
/// [`mo_blocks_adjoint_rows`]'s, and down through the host end, the widest
/// run under the tile's cap, [`Functional::tile_bytes`], that the scratch
/// and the host end hold), and each Λ_L is symmetrized on the host, the
/// same two halvings and one add as on gpu0. Everything else is
/// [`sc_adjoint`]'s; each element of Λ takes the same terms in another
/// order. `scratch` and the host end hold one row of Λ, `n_mo n_aux`, too.
///
/// # Errors
/// [`sc_adjoint`]'s, and `InvalidConfig` for a scratch or a host end under
/// one row of Λ.
///
/// # Panics
/// [`sc_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[debug_requires(eq!(y.len(), vector.len()), "y is the vector's length")]
#[debug_requires(le!(f.arrays_len(), bars.len()), "bars holds every array's bar")]
#[expect(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[track_caller]
pub fn sc_adjoint_rows<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &mut EnergyBars<'_>,
        &mut MoBlocks<PartMut<'_, f64>>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut [f64],
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    reverse_in(
        gpu,
        f,
        Inputs {
            h_mo: integrals.0,
            b_in: Some(integrals.1.into()),
            ci: CiVector {
                alpha: strings.0,
                beta: strings.1,
                vector,
                parity,
            },
        },
        |built, _, energy_bars, onto, host, scratch| match onto {
            WalkOnto::Bars(blocks) => walk(built, energy_bars, blocks, host, scratch),
            WalkOnto::Whole(..) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        Outputs {
            arrays,
            bars,
            h_bar,
            lambda: LambdaAt::Rows(lambda.into()),
            y,
        },
        Work {
            host,
            stage: None,
            scratch,
        },
    )
}

/// Runs [`sc_adjoint_rows`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds").
///
/// `b` is B's pinned host end, B over every orbital from its head in
/// [`BMo::Host`]'s layout, which the walk's fetch hands to its copies by
/// value ([`BHost::Owned`]) and which is home again when this returns,
/// with B's resident pieces beside it ([`BPieces`], a run in its corners
/// store copied on gpu0), the arrays are [`builders_streamed`]' and the
/// bars [`Functional::streamed_lens`]' second count. `stage` is four
/// device slots and two pinned ends, each [`streamed_scratch`]'s doubles.
/// The walk reads B_cv and B_vc from B's host end through the [`Streamed`]
/// source it is handed, over B_aa, B_ca and B_va in the arrays, the first
/// two slots and the first end; it adds onto the [`StreamedBars`] target
/// it is handed, B_aa's, B_ca's and B_va's bars on gpu0 and B_cv's and
/// B_vc's through the last two slots and the second end onto Λ's rows,
/// flushed after the walk. `lambda` is Λ by its rows ([`LambdaRows`], or a
/// `&mut [f64]`, all on the host; Λ whole on gpu0 is refused): every
/// writer adds onto a device piece's rows on gpu0 and onto the host rows
/// on the host, and Λ_L's symmetrization pairs them across
/// ([`LambdaRows`]'s device rows' host columns down through the host end
/// and up again), each element taking the same rounded adds in the same
/// order wherever its row lies. The table's terms over B_cv and B_cc run
/// backwards first, a run of the whole core's rows at a time as
/// [`builders_streamed`] ran them forward, their bars on the run's B_cv
/// and B_cc down and added onto Λ's rows; then everything is
/// [`sc_adjoint_rows`]', B_cc's diagonal's bar added onto Λ's on the host.
/// `scratch` and the host end hold [`Functional::streamed_scratch`]'s
/// doubles and the walk's.
///
/// # Errors
/// [`sc_adjoint_rows`]', the scratch and host end against
/// [`Functional::streamed_scratch`]'s at one determinant, and
/// `InvalidConfig` for B's host end away or under `n_aux n_mo²`.
///
/// # Panics
/// [`sc_adjoint`]'s.
///
/// [`builders_streamed`]: super::builders_streamed
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux), "Λ is n_aux n_mo²")]
#[debug_requires(eq!(y.len(), vector.len()), "y is the vector's length")]
#[debug_requires(
    le!(f.streamed_lens().0, arrays.len()) && le!(f.streamed_lens().1, bars.len()),
    "arrays and bars hold the streamed layout's"
)]
#[debug_requires(
    eq!(stage.0.len(), 4 * streamed_scratch(&f.counts, f.tile_bytes))
        && le!(streamed_scratch(&f.counts, f.tile_bytes), stage.1[0].as_ref().map_or(0, HostSlice::len))
        && le!(streamed_scratch(&f.counts, f.tile_bytes), stage.1[1].as_ref().map_or(0, HostSlice::len)),
    "the stage is four slots of streamed_scratch's and each end holds one"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars, the three adjoints and the stage"
)]
#[track_caller]
pub fn sc_adjoint_streamed<'r, 'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]> + 'r>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b): (Part<'_, f64>, impl Into<BPieces<'r, 'b, H>>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &Streamed<'_, H>,
        &mut EnergyBars<'_>,
        &mut StreamedBars<'_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, mut lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        impl LambdaMo,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    reverse_in(
        gpu,
        f,
        Inputs {
            h_mo,
            b_in: None,
            ci: CiVector {
                alpha: strings.0,
                beta: strings.1,
                vector,
                parity,
            },
        },
        |built, source, energy_bars, onto, host, scratch| match (onto, source) {
            (WalkOnto::Streamed(target), Some(source)) => {
                walk(built, source, energy_bars, target, host, scratch)
            }
            _ => Err(other_target()),
        },
        Outputs {
            arrays,
            bars,
            h_bar,
            lambda: lambda.at(),
            y,
        },
        Work {
            host,
            stage: Some(Stage {
                slots: stage.0,
                ends: stage.1,
                b: b.into(),
            }),
            scratch,
        },
    )
}

/// The streamed walk's source over `built`'s B_aa, B_ca (past the frozen
/// core) and B_va, B_cv and B_vc at their corners of the host B `b`, or of
/// its corners store where it holds a run, and the two halves of `slots`
/// with the pinned end `end`.
pub(in crate::nevpt2) fn source<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    s: &Shape,
    built: &'a Built<'_>,
    b: BPieces<'a, 'a, H>,
    slots: &'a mut PartMut<'_, f64>,
    end: &'a mut Option<H>,
) -> Streamed<'a, H> {
    let (q, m, a) = (s.q, s.m(), s.a);
    let get = |field: Field, skip: usize| {
        let (at, len) = s.run(field);
        part(&built.arrays, at + skip, len - skip)
    };
    let half = slots.len() / 2;
    let (s0, s1) = split_at_mut(slots, half);
    let line = m * q;
    let corners = b.resident[0];
    Streamed::new(
        [get(F::Aa, 0), get(F::Ca, s.f * a * q), get(F::Va, 0)],
        (
            BHost::Owned(b.end),
            [
                HostBlock {
                    at: s.f * line + (s.cw + a) * q,
                    strides: [line, q],
                },
                HostBlock {
                    at: (s.cw + a) * line + s.f * q,
                    strides: [line, q],
                },
            ],
        ),
        [s0, s1],
        end,
    )
    .with_corners(corners)
}

/// [`sc_adjoint`]'s and [`sc_adjoint_rows`]' body: the walk onto the whole
/// Λ where Λ is on gpu0, else onto the block bars.
#[expect(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[track_caller]
pub(in crate::nevpt2) fn reverse<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &mut EnergyBars<'_>,
        WalkOnto<'_, '_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    adjoints: (
        &mut impl DeviceSliceMut<f64>,
        LambdaAt<'_>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    reverse_in(
        gpu,
        f,
        Inputs {
            h_mo: integrals.0,
            b_in: Some(integrals.1.into()),
            ci: CiVector {
                alpha: strings.0,
                beta: strings.1,
                vector,
                parity,
            },
        },
        |built, _, bars, onto, host, scratch| walk(built, bars, onto, host, scratch),
        Outputs {
            arrays: buffers.0,
            bars: buffers.1,
            h_bar: adjoints.0,
            lambda: adjoints.1,
            y: adjoints.2,
        },
        Work {
            host,
            stage: None,
            scratch,
        },
    )
}

/// B lent from its pinned host end `b`, its first `len` doubles.
pub(in crate::nevpt2) fn lent<H: DerefMut<Target = [f64]>>(
    b: &Option<H>,
    len: usize,
) -> Result<&[f64]> {
    match b.as_deref() {
        Some(b) if b.len() >= len => Ok(&b[..len]),
        _ => Err(Error::config(format!(
            "nevpt2 streamed builders backwards: B's host end is away or under its {len} doubles"
        ))),
    }
}

/// [`reverse`], or, with a `stage` and B's host end beside it,
/// [`sc_adjoint_streamed`]'s: the walk handed the streamed source over
/// the stage.
#[track_caller]
fn reverse_in<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    from: Inputs<'_, '_, '_, impl DeviceSlice<f64>>,
    walk: impl FnOnce(
        &Built<'_>,
        Option<&Streamed<'_, H>>,
        &mut EnergyBars<'_>,
        WalkOnto<'_, '_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    onto: Outputs<
        '_,
        '_,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
    >,
    work: Work<'_, '_, '_, '_, H, impl DeviceSliceMut<f64>>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    let Inputs { h_mo, b_in, ci } = from;
    let (strings, vector, parity) = ((ci.alpha, ci.beta), ci.vector, ci.parity);
    let (arrays, bars, h_bar, y) = (onto.arrays, onto.bars, onto.h_bar, onto.y);
    let (host, scratch) = (work.host, work.scratch);
    let (mut lambda, mut stage) = (onto.lambda, work.stage);
    let streamed = stage.is_some();
    let (s, (need, pinned)) = match streamed {
        true => (
            Shape::of(f).holding(Holds::Streamed),
            f.streamed_scratch(1, parity)?,
        ),
        false => (Shape::of(f), f.adjoint_scratch(1)?),
    };
    if streamed && !matches!(lambda, LambdaAt::Rows(_)) {
        return Err(Error::config(
            "nevpt2 streamed builders backwards: Λ is whole on gpu0, not by its rows",
        ));
    }
    let b_len = f.counts.aux * f.n_mo() * f.n_mo();
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} a tile of one determinant takes",
            scratch.len()
        )));
    }
    let (m, q) = (s.m(), s.q);
    let total: usize = s.lens().iter().sum();
    let stream = gpu.stream();
    stream.zero(h_bar)?;
    match &mut lambda {
        LambdaAt::Device(lambda) => stream.zero(lambda)?,
        // Streamed, the core's runs add onto Λ before its rows are formed.
        LambdaAt::Rows(lambda) if streamed => lambda.zero(gpu, m * q)?,
        LambdaAt::Rows(_) => {}
    }
    let mut bars = part_mut(bars, 0, total);
    stream.zero(&mut bars)?;
    let mut lens = s.lens().into_iter();
    let mut rest = part_mut(&mut bars, 0, total);
    cut!(rest, lens;
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
        f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
    let mut runs = [
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
        dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
    ];

    // The forward, and the walk backwards onto the frame's bars.
    let b_mo = match (b_in, &stage) {
        (Some(b_mo), _) => b_mo,
        (None, Some(Stage { b, .. })) => BMo::Host(lent(b.end, b_len)?),
        (None, None) => return Err(Error::config("nevpt2 builders backwards: no B")),
    };
    let built = build(
        gpu,
        (f, s, (need, pinned)),
        (h_mo, b_mo),
        strings,
        Some((vector, parity)),
        arrays,
        host,
        scratch,
    )?;
    #[expect(
        clippy::disallowed_macros,
        reason = "the orbital energies' bars, a double an orbital"
    )]
    let (mut e_core, mut e_virt) = (vec![0.0; s.c], vec![0.0; s.v]);
    let frame = WalkBack {
        gpu,
        f,
        built: &built,
        runs: &mut runs,
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    let energies = frame.backwards(walk, &mut stage, &mut lambda, host, scratch)?;

    // The builders backwards; the RDMs' bars onto y and (tu|vw)'s, B
    // home again from the walk's fetches.
    let b_host = match &stage {
        Some(Stage { b, .. }) => Some(lent(b.end, b_len)?),
        None => None,
    };
    builders_backward(
        gpu,
        f,
        (&built, b_host),
        &mut runs,
        (e_core, e_virt),
        (&[], |runs, _, scratch| {
            rdm_bars(gpu, &built, ci, y, runs, scratch)
        }),
        (h_bar, lambda),
        host,
        scratch,
    )?;
    let epsilon = built.epsilon;
    Ok((energies, epsilon))
}

/// What the reverse pass reads: h and B in the MO basis, B absent where
/// the stage lends it, and the CI vector.
struct Inputs<'a, 'b, 's, V> {
    h_mo: Part<'a, f64>,
    b_in: Option<BMo<'b>>,
    ci: CiVector<'a, 's, V>,
}

/// What the reverse pass writes: the builders' arrays and their bars,
/// then h̄, Λ and y.
struct Outputs<'a, 'l, A, R, X, Y> {
    arrays: &'a mut A,
    bars: &'a mut R,
    h_bar: &'a mut X,
    lambda: LambdaAt<'l>,
    y: &'a mut Y,
}

/// What the reverse pass works in: the host end, the streamed walk's
/// stage where B is streamed, and the device scratch.
struct Work<'a, 's, 'p, 'b, H, S> {
    host: &'a mut Option<H>,
    stage: Option<Stage<'s, 'p, 'b, H>>,
    scratch: &'a mut S,
}

/// The streamed walk's stage: the device slots its sources and bars
/// share, B's and the bars' pinned ends, and B's pieces.
struct Stage<'s, 'p, 'b, H> {
    slots: &'s mut PartMut<'p, f64>,
    ends: [&'s mut Option<H>; 2],
    b: BPieces<'s, 'b, H>,
}

/// The CI vector over its strings, of its swap parity.
struct CiVector<'a, 's, V> {
    alpha: &'a DeviceStringSet<'s>,
    beta: &'a DeviceStringSet<'s>,
    vector: &'a V,
    parity: Parity,
}

impl<V> Clone for CiVector<'_, '_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for CiVector<'_, '_, V> {}

/// The RDMs' bars onto y and (tu|vw)'s, the builders' dm3 read in place
/// of summed again.
#[track_caller]
fn rdm_bars<V: DeviceSlice<f64>>(
    gpu: &GpuResources,
    built: &Built<'_>,
    CiVector {
        alpha,
        beta,
        vector,
        parity,
    }: CiVector<'_, '_, V>,
    y: &mut impl DeviceSliceMut<f64>,
    runs: &mut [PartMut<'_, f64>; 27],
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let (s, strings) = (built.shape, (alpha, beta));
    let [
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        eri_b,
        dm3_b,
        f3ca_b,
        f3ac_b,
        ..,
    ] = runs;
    // The builders' dm3 is this vector's: the adjoint reads it in
    // place of summing it again.
    let f3 = (
        part(&*f3ca_b, 0, f3ca_b.len()),
        part(&*f3ac_b, 0, f3ac_b.len()),
        Some(built.get(F::Dm3)),
    );
    rdm3_adjoint(
        gpu,
        strings,
        (vector, parity),
        &built.get(F::Eri),
        &part(&*dm3_b, 0, dm3_b.len()),
        Some(f3),
        y,
        eri_b,
        &mut tile_of(s.tile, scratch, vector.len(), |w| {
            rdm3_adjoint_scratch_len(s.a, vector.len(), w, parity, true)
        }),
    )
}

/// What the walk backwards reads and writes of the frame: the built
/// arrays, their bars' runs and the orbital energies' bars.
struct WalkBack<'r, 'a, 'b> {
    gpu: &'r GpuResources,
    f: &'r Functional,
    built: &'r Built<'b>,
    runs: &'r mut [PartMut<'a, f64>; 27],
    e_core: &'r mut [f64],
    e_virt: &'r mut [f64],
}

impl WalkBack<'_, '_, '_> {
    /// The walk backwards onto the frame's bars and Λ `lambda`: over the
    /// streamed source and onto Λ's rows with a `stage`, else onto Λ whole
    /// or onto the block bars.
    #[track_caller]
    fn backwards<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        self,
        walk: impl FnOnce(
            &Built<'_>,
            Option<&Streamed<'_, H>>,
            &mut EnergyBars<'_>,
            WalkOnto<'_, '_, H>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        stage: &mut Option<Stage<'_, '_, '_, H>>,
        lambda: &mut LambdaAt<'_>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<ClassEnergies> {
        let Self {
            gpu,
            f,
            built,
            runs,
            e_core,
            e_virt,
        } = self;
        let s = built.shape;
        let (m, q) = (s.m(), s.q);
        // The blocks' runs, and those from h2e's on, in `Field`'s order.
        let [
            aa_b,
            ca_b,
            va_b,
            cv_b,
            vc_b,
            ..,
            h2e_b,
            _,
            dm3_b,
            f3ca_b,
            f3ac_b,
            dm2_b,
            dm1_b,
            _,
            _,
            h1e_b,
            sr_b,
            _,
            _,
            _,
            _,
            si_b,
            sir_b,
        ] = runs;
        let mut energy_bars = EnergyBars {
            h1e: whole(h1e_b),
            h2e: whole(h2e_b),
            h1e_v_sr: whole(sr_b),
            h1e_v_si: whole(si_b),
            h1e_v_sir: whole(sir_b),
            dm1: whole(dm1_b),
            dm2: whole(dm2_b),
            dm3: whole(dm3_b),
            f3ca: whole(f3ca_b),
            f3ac: whole(f3ac_b),
            e_core,
            e_virt,
        };
        let mut work = part_mut(scratch, 0, scratch.len());
        Ok(match (stage, lambda) {
            (
                Some(Stage {
                    slots,
                    ends: [end, bars_end],
                    b,
                }),
                LambdaAt::Rows(lambda),
            ) => {
                let slot = slots.len() / 4;
                let (mut from, mut onto) = split_at_mut(*slots, 2 * slot);
                let source = source(&s, built, b.reborrow(), &mut from, end);
                let (cv, vc) = split_at_mut(&mut onto, slot);
                let bars_end = Cell::from_mut(&mut **bars_end);
                let lambda = lambda.reborrow();
                let mut target = frame_streamed(&s, [aa_b, ca_b, va_b], [cv, vc], lambda, bars_end);
                let energies = walk(
                    built,
                    Some(&source),
                    &mut energy_bars,
                    WalkOnto::Streamed(&mut target),
                    host,
                    &mut work,
                )?;
                target.flush(gpu)?;
                energies
            }
            (_, LambdaAt::Device(lambda)) => {
                let mut whole_lambda = part_mut(lambda, 0, m * m * q);
                let onto = WalkOnto::Whole(&mut whole_lambda, f.frozen);
                walk(built, None, &mut energy_bars, onto, host, &mut work)?
            }
            (_, LambdaAt::Rows(_)) => {
                let mut blocks = frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]);
                let onto = WalkOnto::Bars(&mut blocks);
                walk(built, None, &mut energy_bars, onto, host, &mut work)?
            }
        })
    }
}
