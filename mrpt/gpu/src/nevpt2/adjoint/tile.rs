//! Sets the tile cap of the functional's scratch and sizes a tile under it.
//!
//! [`TILE_BYTES`] is the compiled default, and [`capped`], [`rows`] and
//! [`tile_of`] give the widest tile of determinants or of rows a cap
//! admits.

use fb_core_gpu::budget::rows_under;
use fb_core_gpu::device::{DeviceSliceMut, PartMut, part_mut};

/// Sets the compiled default of the tile cap, `[nevpt2] tile_mib` unset:
/// the most bytes of a tile a declared scratch holds.
///
/// A tile is of determinants for `rdm3`, its adjoint or the transition
/// one's (the energy step's `rdm3` and `trans_rdm3` among them,
/// `state`'s), and of aux rows or orbital columns for an `n_aux n_mo²`
/// tensor's batch, Λ's copy for its symmetrization, Λ on its way down to
/// the orbital source term, and z^c's two products: the whole where it is
/// under the cap, else the widest tile under it, never under one
/// determinant's, row's or column's (`docs/nevpt2_gradient.md`, "What it
/// holds"). A quarter of the class walk's bound, as the QD adjoint holds
/// two tiles at once, the hand-off's and a root's own, and the cap sits
/// several times in the step's packed peak: at L-RSB's CAS(12,12) the
/// gradient and coupling then fit a 10 GiB card's 8000 MiB cap with rows
/// of B resident (`docs/memory.md`, "Caps and margins"). A bound that
/// suits many cards, not a tuning: a card's measured value is its run's
/// key, and the `n_act⁶` arrays beside the tiles are held whole.
pub const TILE_BYTES: usize = 1 << 28;

/// `len(width)` at the widest tile of `n_det` determinants whose share,
/// `len(width) − len(0)`, is under `cap` bytes, at most `n_det` and at
/// least one: the doubles a scratch length `len` of a tile's width
/// declares.
pub(in crate::nevpt2) fn capped(cap: usize, n_det: usize, len: impl Fn(usize) -> usize) -> usize {
    let per = len(1) - len(0);
    len(rows_under(cap, per.max(1) * size_of::<f64>(), n_det))
}

/// The widest batch of `total` rows of `per` doubles each whose bytes are
/// under `cap`, at most `total` and at least one: an `n_aux n_mo²`
/// tensor's batch of aux rows or orbital columns.
pub(crate) fn rows(cap: usize, per: usize, total: usize) -> usize {
    rows_under(cap, per.max(1) * size_of::<f64>(), total)
}

/// The front of `scratch` an RDM build or adjoint over `n_det`
/// determinants tiles in under `cap` bytes: [`capped`]'s length, or all
/// of `scratch` where that is shorter, so the build refuses a scratch
/// under one determinant's as it would.
pub(in crate::nevpt2) fn tile_of(
    cap: usize,
    scratch: &mut impl DeviceSliceMut<f64>,
    n_det: usize,
    len: impl Fn(usize) -> usize,
) -> PartMut<'_, f64> {
    let l = capped(cap, n_det, len).min(scratch.len());
    part_mut(scratch, 0, l)
}
