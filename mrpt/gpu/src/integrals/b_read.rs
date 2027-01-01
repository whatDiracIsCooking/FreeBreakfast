//! Holds B in the MO basis as the builders and the class walks read it:
//! whole on gpu0, on its host end, or by its resident pieces.
//!
//! [`BMo`] is B whole on gpu0 or on the host alone, [`BPieces`] B's
//! pinned host end with its two resident pieces on gpu0, and [`BRead`]
//! the reader that is either.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, Part};

/// Holds B in the MO basis over every orbital, `[p][q][Q]`, as
/// [`builders`] and [`adjoint_batched`] read it
/// (`docs/nevpt2_gradient.md`, "What it holds").
///
/// Element `(Q, p, q)` is at `Q + n_aux (q + n_mo p)`, the frozen core
/// first. It is whole on gpu0, or on the host alone, its pinned host end,
/// which each reads a batch at a time, the builders a batch of orbital
/// rows `[p0, p1)` (one run of the layout) and z^c a batch of aux rows
/// (gathered on the host), each the widest under the tile's cap
/// ([`Functional::tile_bytes`]), never under one row. A `Part` is the
/// whole on gpu0, so a caller holding it passes it as it is.
///
/// ```
/// use fb_mrpt::integrals::BMo;
///
/// let host = [0.0; 6];
/// assert_eq!(BMo::Host(&host).len(), 6);
/// ```
///
/// [`builders`]: crate::nevpt2::adjoint::builders
/// [`adjoint_batched`]: crate::nevpt2::zc::adjoint_batched
/// [`Functional::tile_bytes`]: crate::nevpt2::adjoint::Functional::tile_bytes
#[derive(Clone, Copy)]
pub enum BMo<'a> {
    /// Whole on gpu0.
    Device(Part<'a, f64>),
    /// On the host alone.
    Host(&'a [f64]),
}

impl BMo<'_> {
    /// Its doubles, `n_aux n_mo²`.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            BMo::Device(b) => b.len(),
            BMo::Host(b) => b.len(),
        }
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'a> From<Part<'a, f64>> for BMo<'a> {
    fn from(b: Part<'a, f64>) -> Self {
        BMo::Device(b)
    }
}

/// Holds B's pinned host end and B's two resident pieces on gpu0.
///
/// The host end is B over every orbital from its head, which the walk's
/// fetches hand to their copies by value ([`BHost::Owned`]) and which is
/// home again whenever a fetch returns, with B's two resident pieces on
/// gpu0 beside it (`docs/nevpt2_gradient.md`, "What it holds"). A bare
/// host end converts with nothing resident.
///
/// ```
/// use fb_core_gpu::budget::PinnedBuf;
/// use fb_mrpt::integrals::BPieces;
///
/// let mut end: Option<PinnedBuf<f64>> = None;
/// let b = BPieces::from(&mut end);
/// assert!(b.resident.iter().all(Option::is_none));
/// ```
///
/// [`BHost::Owned`]: crate::integrals::BHost::Owned
pub struct BPieces<'r, 'b, H> {
    /// B's pinned host end, home again whenever a read returns.
    pub end: &'r mut Option<H>,
    /// The corners store, then B whole. The corners store is B_cv's `n_c`
    /// rows, `n_v n_aux` doubles each, then B_vc's `n_v` rows, `n_c n_aux`
    /// doubles each, packed `[x][y][Q]`: a leading count of those rows, so
    /// a short piece keeps B_cv's before any of B_vc's, and a streamed run
    /// whose rows all lie in it is copied from it on gpu0. B whole is
    /// `[p][q][Q]`, [`BMo`]'s layout, from which z^c copies its batches.
    pub resident: [Option<Part<'b, f64>>; 2],
}

impl<'b, H> BPieces<'_, 'b, H> {
    /// The same pieces for a shorter borrow of the host end.
    pub fn reborrow(&mut self) -> BPieces<'_, 'b, H> {
        BPieces {
            end: &mut *self.end,
            resident: self.resident,
        }
    }
}

impl<'r, H> From<&'r mut Option<H>> for BPieces<'r, '_, H> {
    fn from(end: &'r mut Option<H>) -> Self {
        BPieces {
            end,
            resident: [None, None],
        }
    }
}

/// B as a reader that may walk the streamed source or take B's pieces
/// reads it: lent as a [`BMo`], or B's pinned host end with its resident
/// pieces ([`BPieces`]), a bare host end converting with nothing resident.
///
/// ```
/// use fb_core_gpu::budget::PinnedBuf;
/// use fb_mrpt::integrals::BRead;
///
/// let host = [0.0; 6];
/// let lent: BRead<'_, '_, PinnedBuf<f64>> = BRead::from(&host[..]);
/// assert_eq!(lent.len(), 6);
/// ```
pub enum BRead<'r, 'b, H> {
    /// Lent, on gpu0 or the host.
    Lent(BMo<'b>),
    /// B's pinned host end and its resident pieces.
    Owned(BPieces<'r, 'b, H>),
}

impl<'b, H: DerefMut<Target = [f64]>> BRead<'_, 'b, H> {
    /// The same B for a shorter borrow.
    pub fn reborrow(&mut self) -> BRead<'_, 'b, H> {
        match self {
            BRead::Lent(b) => BRead::Lent(*b),
            BRead::Owned(b) => BRead::Owned(b.reborrow()),
        }
    }

    /// B lent, its first `len` doubles of the host end where it is owned.
    ///
    /// # Errors
    /// `InvalidConfig` for a host end away or under `len` doubles.
    pub fn lent(&self, len: usize) -> Result<BMo<'_>> {
        match self {
            BRead::Lent(b) => Ok(*b),
            BRead::Owned(b) => Ok(BMo::Host(lent(b.end, len)?)),
        }
    }

    /// The doubles it holds: lent B's, or the host end's, none while away.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            BRead::Lent(b) => b.len(),
            BRead::Owned(b) => b.end.as_deref().map_or(0, <[f64]>::len),
        }
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'b, H> From<BMo<'b>> for BRead<'_, 'b, H> {
    fn from(b: BMo<'b>) -> Self {
        BRead::Lent(b)
    }
}

impl<'b, H> From<Part<'b, f64>> for BRead<'_, 'b, H> {
    fn from(b: Part<'b, f64>) -> Self {
        BRead::Lent(BMo::Device(b))
    }
}

impl<'b, H> From<&'b [f64]> for BRead<'_, 'b, H> {
    fn from(b: &'b [f64]) -> Self {
        BRead::Lent(BMo::Host(b))
    }
}

impl<'r, 'b, H> From<BPieces<'r, 'b, H>> for BRead<'r, 'b, H> {
    fn from(b: BPieces<'r, 'b, H>) -> Self {
        BRead::Owned(b)
    }
}

impl<'r, H> From<&'r mut Option<H>> for BRead<'r, '_, H> {
    fn from(b: &'r mut Option<H>) -> Self {
        BRead::Owned(b.into())
    }
}

/// B lent from its pinned host end `b`, its first `len` doubles.
pub(crate) fn lent<H: DerefMut<Target = [f64]>>(b: &Option<H>, len: usize) -> Result<&[f64]> {
    match b.as_deref() {
        Some(b) if b.len() >= len => Ok(&b[..len]),
        _ => Err(Error::config(format!(
            "nevpt2 streamed builders backwards: B's host end is away or under its {len} doubles"
        ))),
    }
}
