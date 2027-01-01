//! Counts the doubles E\[W\]'s arrays, bars and scratch take, resident
//! and streamed.

use fb_ci::rdm::{Parity, rdm3_adjoint_scratch_len};
use fb_core::error_handling::Result;

use super::super::sc_adjoint::transition_len;
use super::adjoint::{Field, Functional};
use super::dm3_traces::trace_spec;
#[cfg(doc)]
use super::entries::{qd_adjoint, qd_adjoint_streamed, qd_adjoint_streamed_seeds};
#[cfg(doc)]
use super::forward::{builders, builders_streamed};
#[cfg(doc)]
use crate::inputs::EnergyBars;
use crate::integrals::capped;
use crate::intermediates::adjoint::einsum_adjoint_scratch;

/// A root's runs of bars: its own dm1, dm2, dm3, f3ca and f3ac, and five
/// empty ones, the shared fields' its [`EnergyBars`] does not read.
pub(super) const OWN_RUNS: usize = 10;

/// The doubles of one root's own RDMs: dm1, dm2, dm3, f3ca and f3ac over
/// `a` active orbitals.
pub(in crate::nevpt2) fn own_len(a: usize) -> usize {
    a * a + a.pow(4) + 3 * a.pow(6)
}

/// One root's own runs' lengths, the RDMs' then the five empty ones.
pub(super) fn own_lens(a: usize) -> [usize; OWN_RUNS] {
    let n6 = a.pow(6);
    [a * a, a.pow(4), n6, n6, n6, 0, 0, 0, 0, 0]
}

/// Returns the doubles of `arrays` and of `bars` [`qd_adjoint`] takes over
/// `roots` roots.
///
/// They are: arrays, [`Functional::arrays_len`]'s shared arrays, each
/// root's own RDMs and each ordered pair's transition dm1, dm2 and dm3;
/// bars, the shared arrays' bars and each root's own RDMs'. [`builders`]
/// takes the first.
///
/// ```
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::adjoint::Functional;
/// use fb_mrpt::nevpt2::qd_adjoint::arrays_len;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 2, virt: 5 },
///     frozen: 0,
///     electrons: 2,
///     tile_bytes: TILE_BYTES,
/// };
/// let own = 4 + 16 + 3 * 64;
/// assert_eq!(arrays_len(&f, 1), (f.arrays_len() + own, f.arrays_len() + own));
/// let (arrays, bars) = arrays_len(&f, 2);
/// assert_eq!((arrays - bars, bars), (2 * (4 + 16 + 64), f.arrays_len() + 2 * own));
/// ```
#[must_use]
pub fn arrays_len(f: &Functional, roots: usize) -> (usize, usize) {
    let a = f.counts.act;
    let bars = f.arrays_len() + roots * own_len(a);
    let pairs = roots * roots.saturating_sub(1);
    (bars + pairs * transition_len(a), bars)
}

/// Returns [`arrays_len`]'s doubles over the streamed builders' layout,
/// [`builders_streamed`]' and [`qd_adjoint_streamed`]'s.
///
/// They are the shared arrays and their bars
/// [`Functional::streamed_lens`]' in place of
/// [`Functional::arrays_len`]'s, each root's own RDMs and each pair's
/// transition ones as they are there.
///
/// ```
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::adjoint::Functional;
/// use fb_mrpt::nevpt2::qd_adjoint::{arrays_len, streamed_lens};
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 2, virt: 5 },
///     frozen: 1,
///     electrons: 2,
///     tile_bytes: TILE_BYTES,
/// };
/// let (shared, shared_bars) = f.streamed_lens();
/// let (whole, whole_bars) = arrays_len(&f, 2);
/// let (arrays, bars) = streamed_lens(&f, 2);
/// assert_eq!(whole - arrays, f.arrays_len() - shared);
/// assert_eq!(whole_bars - bars, f.arrays_len() - shared_bars);
/// ```
#[must_use]
pub fn streamed_lens(f: &Functional, roots: usize) -> (usize, usize) {
    let a = f.counts.act;
    let (arrays, bars) = f.streamed_lens();
    let own = roots * own_len(a);
    let pairs = roots * roots.saturating_sub(1);
    (arrays + own + pairs * transition_len(a), bars + own)
}

/// The hand-off's doubles over `f`'s active orbitals and `n_det`
/// determinants: dm2's and dm3's bars, then [`handoff_work`]'s.
pub(super) fn handoff_len(f: &Functional, n_det: usize) -> Result<usize> {
    let a = f.counts.act;
    Ok(a.pow(4) + a.pow(6) + handoff_work(f, n_det)?)
}

/// The hand-off's doubles past the bars it folds: the bra's and the
/// ket's, and the more of the traces' adjoints' and `trans_rdm3_adjoint`'s
/// at a tile of every determinant, capped as
/// [`Functional::adjoint_scratch`]'s, that tile [`handoff_tile`]'s.
pub(super) fn handoff_work(f: &Functional, n_det: usize) -> Result<usize> {
    Ok(2 * n_det + handoff_tile(f, n_det)?)
}

/// The doubles of the hand-off's tile: the more of the traces' adjoints'
/// and `trans_rdm3_adjoint`'s at a tile of every determinant, capped.
pub(super) fn handoff_tile(f: &Functional, n_det: usize) -> Result<usize> {
    let a = f.counts.act;
    let tile = capped(f.tile_bytes, n_det, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, false)
    });
    Ok(tile.max(trace_scratch(a)?))
}

/// The doubles the streamed hand-off holds through the walk over `roots`
/// roots at one seed: every ordered pair's transition bars as the walk
/// hands them over, dm1's, dm2's and dm3's ([`transition_len`]), folded
/// onto ȳ after it ([`qd_adjoint_streamed`]); k seeds hold k times it.
pub(super) fn held_len(a: usize, roots: usize) -> usize {
    roots * roots.saturating_sub(1) * transition_len(a)
}

/// The doubles of scratch the two traces' adjoints take.
pub(crate) fn trace_scratch(a: usize) -> Result<usize> {
    let dm1 = einsum_adjoint_scratch(trace_spec(Field::Dm1), &[&[a; 4]], 0, &[a, a])?;
    let dm2 = einsum_adjoint_scratch(trace_spec(Field::Dm2), &[&[a; 6]], 0, &[a; 4])?;
    Ok(dm1.max(dm2))
}

/// A root's own reverse's doubles beyond the hand-off: the more of
/// [`Functional::adjoint_scratch`]'s (`streamed`,
/// [`Functional::streamed_scratch`]'s at `parity`) and of `rdm3_adjoint`'s
/// with its two outputs at `parity`, at a tile of `width` determinants of
/// `n_det`, capped as [`Functional::adjoint_scratch`]'s: a build's check
/// at the parity it declares, and the plan's at the one its caller will.
pub(super) fn own_scratch(
    f: &Functional,
    n_det: usize,
    width: usize,
    streamed: bool,
    parity: Parity,
) -> Result<usize> {
    let a = f.counts.act;
    let (adjoint, _) = match streamed {
        true => f.streamed_scratch(width, parity)?,
        false => f.adjoint_scratch(width)?,
    };
    let tile = capped(f.tile_bytes, width, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
    });
    Ok(adjoint.max(n_det + a.pow(4) + tile))
}

/// Returns the `(device, pinned)` doubles of scratch [`qd_adjoint`] takes
/// over CI vectors of `n_det` determinants, the walk's `walk` beside it.
///
/// They are the hand-off, held through the walk, and then the more of the
/// walk's, the forward's ([`Functional::builders_scratch`]) and the
/// reverse's (the builders' adjoints and `rdm3_adjoint`'s with its two
/// outputs), each at a tile of every determinant capped at the tile cap,
/// never under one determinant's, and unfolded, as its callers declare no
/// parity; pinned, the more of the walk's and
/// [`Functional::adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::adjoint::Functional;
/// use fb_mrpt::nevpt2::qd_adjoint::adjoint_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let (device, pinned) = adjoint_scratch(&f, 36, (1000, 7)).unwrap();
/// assert!(device >= 1000 + 4usize.pow(6) && pinned >= 7);
/// assert!(device >= f.adjoint_scratch(36).unwrap().0);
/// ```
///
/// # Errors
/// [`Functional::adjoint_scratch`]'s, and `InvalidConfig` for a trace's
/// adjoint the lowering refuses.
pub fn adjoint_scratch(
    f: &Functional,
    n_det: usize,
    walk: (usize, usize),
) -> Result<(usize, usize)> {
    let (forward, _) = f.builders_scratch(n_det)?;
    let (_, pinned) = f.adjoint_scratch(n_det)?;
    let rest = walk
        .0
        .max(forward)
        .max(own_scratch(f, n_det, n_det, false, Parity::None)?);
    Ok((handoff_len(f, n_det)? + rest, walk.1.max(pinned)))
}

/// Returns [`adjoint_scratch`]'s doubles over the streamed builders
/// ([`qd_adjoint_streamed`], or [`qd_adjoint_streamed_seeds`] over `seeds`
/// seeds) at `roots` roots, each declared `parity`.
///
/// It takes the forward's and the builders' adjoints'
/// [`Functional::streamed_scratch`]'s at `parity`, and a root's
/// `rdm3_adjoint` there, in place of [`Functional::builders_scratch`]'s
/// and [`Functional::adjoint_scratch`]'s, so without Λ's device
/// symmetrization copy, a run of the whole core's rows at a time. The
/// hand-off holds only every seed's ordered pairs' transition bars through
/// the walk (`seeds roots (roots − 1)` of `n_act² + n_act⁴ + n_act⁶`) and
/// folds them onto ȳ after it, in the walk's room: the more of the
/// forward's, the reverse's, and the held bars beside the more of the
/// walk's (at `seeds` seeds) and the fold's. The walk's four stage slots
/// and their two host ends are the caller's,
/// `fb_mrpt::integrals::streamed_scratch`'s each at any number of seeds.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::adjoint::Functional;
/// use fb_mrpt::nevpt2::qd_adjoint::streamed_scratch;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// let none = Parity::None;
/// let (device, pinned) = streamed_scratch(&f, 2, 1, (36, none), (1000, 7)).unwrap();
/// let held = 2 * (4 * 4 + 4usize.pow(4) + 4usize.pow(6));
/// assert!(device >= held + 1000 && pinned >= 7);
/// assert!(device >= f.streamed_scratch(36, none).unwrap().0);
/// // Two seeds hold each seed's pairs.
/// let (two, _) = streamed_scratch(&f, 2, 2, (36, none), (1 << 20, 7)).unwrap();
/// assert_eq!(two, 2 * held + (1 << 20));
/// // One root holds no pair: the walk's room alone, past the reverse's.
/// let (one, _) = streamed_scratch(&f, 1, 1, (36, none), (1 << 20, 7)).unwrap();
/// assert_eq!(one, 1 << 20);
/// ```
///
/// # Errors
/// [`Functional::streamed_scratch`]'s, and `InvalidConfig` for a trace's
/// adjoint the lowering refuses.
pub fn streamed_scratch(
    f: &Functional,
    roots: usize,
    seeds: usize,
    (n_det, parity): (usize, Parity),
    walk: (usize, usize),
) -> Result<(usize, usize)> {
    let a = f.counts.act;
    let (forward, pinned) = f.streamed_scratch(n_det, parity)?;
    let own = own_scratch(f, n_det, n_det, true, parity)?;
    let walked = seeds * held_len(a, roots) + walk.0.max(handoff_work(f, n_det)?);
    Ok((forward.max(own).max(walked), walk.1.max(pinned)))
}
