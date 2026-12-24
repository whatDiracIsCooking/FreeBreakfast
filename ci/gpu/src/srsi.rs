//! PC-NEVPT2's Srsi reverse walk on the device, a batch at a time: its
//! finish, the energy and the poles from y, and the multipliers'
//! seed-free terms written where the seeds' gemms read them
//! (`docs/nevpt2_gradient.md`; the two host loops they replace are
//! `fb_mcscf::nevpt2`'s). Each written element is the host loop's to the
//! bit; each sum folds in a fixed order, nothing atomic, so it is the same
//! on every run and within `n u Σ|terms|` of the host's.
//!
//! Its home is this crate's kernel library because that library already
//! holds the NEVPT2's device kernels (`rdm`'s 3-RDM): the kernels take
//! plain arrays, and know nothing of the walk that calls them.
//!
//! [`finish`] writes [`FINISH_FIELDS`] doubles: `Σ (2y² − y y_x) / D`, its
//! bar's scale `Σ (2y² + |y y_x|) / |D|`, the live modes' count, the
//! nearest pole's `(D, y / D)`, the strongest amplitude's `(D, y / D)` and
//! the largest `|D|`. [`terms`] adds onto [`sums_len`] doubles: the ket's
//! then each bra's core orbitals' bars, their virtual orbitals', then each
//! bra's coupling, and as many absolute sums after them.

#![forbid(unsafe_code)]

use crate::{FB_CI_SRSI_FINISH_BLOCKS, FB_CI_SRSI_FINISH_FIELDS};

pub use crate::launch::srsi::{finish, terms};

/// The doubles of [`finish`]'s output.
pub const FINISH_FIELDS: usize = FB_CI_SRSI_FINISH_FIELDS as usize;

/// The doubles of [`finish`]'s partials: a row of the fields a block.
pub const FINISH_PARTIALS: usize = FINISH_FIELDS * FB_CI_SRSI_FINISH_BLOCKS as usize;

/// The doubles of [`terms`]' scratch over `tuples` tuples and `nbra` bras.
#[must_use]
pub const fn dots_len(tuples: usize, nbra: usize) -> usize {
    2 * (1 + 2 * nbra) * tuples
}

/// The doubles of [`terms`]' sums over `(nc, nv)` orbitals and `nbra`
/// bras, each sum then each absolute sum.
#[must_use]
pub const fn sums_len((nc, nv): (usize, usize), nbra: usize) -> usize {
    2 * ((1 + nbra) * (nc + nv) + nbra)
}
