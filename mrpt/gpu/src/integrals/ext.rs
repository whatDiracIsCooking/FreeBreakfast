//! Names the ten external four-index blocks and each one's operands, axes,
//! shape and scratch.
//!
//! # The slab table
//!
//! The C++ README's, unchanged: `C[x, y, z, w] = (xy|zw) =
//! Σ_Q X_Q,xy Y_Q,zw` over `x` in the batch, then slab axis `k` is `C`'s
//! axis `axes[k]`. `c` (and `i`, `j`) core, `a` (and `b`, `c`, `p`, `t`,
//! `u`, `v`) active, `r` (and `s`, `x`, `y`) virtual.
//!
//! | block | physicist slab | X | Y | C | axes | batch axis |
//! |---|---|---|---|---|---|---|
//! | Sr | `[r,a,b,c] = (rb\|ac)` | B_va | B_aa | `[r,b,a,c]` | 0 2 1 3 | 0 |
//! | Si | `[t,u,i,v] = (it\|uv)` | B_ca | B_aa | `[i,t,u,v]` | 1 2 0 3 | 2 |
//! | Sijrs | `[i,a,j,b] = (ia\|jb)` | B_cv | B_cv | `[i,a,j,b]` | 0 1 2 3 | 0 |
//! | Sijr | `[r,p,j,i] = (rj\|ip)` | B_vc | B_ca | `[r,j,i,p]` | 0 3 1 2 | 0 |
//! | Srsi | `[x,y,i,t] = (xi\|yt)` | B_vc | B_va | `[x,i,y,t]` | 0 2 1 3 | 0 |
//! | SrsiT | `[y,x,i,t] = (xt\|yi)` | B_va | B_vc | `[x,t,y,i]` | 2 0 3 1 | 1 |
//! | Srs | `[r,s,t,u] = (rt\|su)` | B_va | B_va | `[r,t,s,u]` | 0 2 1 3 | 0 |
//! | Sij | `[t,u,i,j] = (it\|ju)` | B_ca | B_ca | `[i,t,j,u]` | 1 3 0 2 | 2 |
//! | Sir1 | `[r,t,i,u] = (ri\|tu)` | B_vc | B_aa | `[r,i,t,u]` | 0 2 1 3 | 0 |
//! | Sir2 | `[r,u,t,i] = (rt\|iu)` | B_va | B_ca | `[r,t,i,u]` | 0 3 1 2 | 0 |
//!
//! SrsiT is Srsi's whole block batched along its second axis. The batch
//! is always over the **first** orbital of X's pair, which is why B_vc is
//! kept beside B_cv.

#[cfg(doc)]
use super::slab;
use super::{Counts, IDENTITY, Mo};

/// The external two-electron blocks of the eight classes, each in the
/// physicist layout PySCF's `Sxxx` takes from its `eris`; the module's
/// slab table has each one's operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtBlock {
    /// `[r, a, b, c] = (rb|ac)`, v a a a, batched over r.
    Sr,
    /// `[t, u, i, v] = (it|uv)`, a a c a, batched over i.
    Si,
    /// `[i, a, j, b] = (ia|jb)`, c v c v, batched over i.
    Sijrs,
    /// `[r, p, j, i] = (rj|ip)`, v a c c, batched over r.
    Sijr,
    /// `[x, y, i, t] = (xi|yt)`, v v c a, batched over x.
    Srsi,
    /// Srsi again, batched over y: `[y, x, i, t] = (xt|yi)`.
    SrsiT,
    /// `[r, s, t, u] = (rt|su)`, v v a a, batched over r.
    Srs,
    /// `[t, u, i, j] = (it|ju)`, a a c c, batched over i.
    Sij,
    /// `[r, t, i, u] = (ri|tu)`, v a c a, batched over r.
    Sir1,
    /// `[r, u, t, i] = (rt|iu)`, v a a c, batched over r.
    Sir2,
}

impl ExtBlock {
    /// Every block, in the table's order.
    pub const ALL: [Self; 10] = [
        Self::Sr,
        Self::Si,
        Self::Sijrs,
        Self::Sijr,
        Self::Srsi,
        Self::SrsiT,
        Self::Srs,
        Self::Sij,
        Self::Sir1,
        Self::Sir2,
    ];

    /// The table's X and Y.
    pub(super) fn pair(self) -> [Mo; 2] {
        match self {
            Self::Sr => [Mo::Va, Mo::Aa],
            Self::Si => [Mo::Ca, Mo::Aa],
            Self::Sijrs => [Mo::Cv, Mo::Cv],
            Self::Sijr => [Mo::Vc, Mo::Ca],
            Self::Srsi => [Mo::Vc, Mo::Va],
            Self::SrsiT => [Mo::Va, Mo::Vc],
            Self::Srs => [Mo::Va, Mo::Va],
            Self::Sij => [Mo::Ca, Mo::Ca],
            Self::Sir1 => [Mo::Vc, Mo::Aa],
            Self::Sir2 => [Mo::Va, Mo::Ca],
        }
    }

    /// The table's axes: slab axis `k` is `C`'s axis `axes[k]`.
    pub(super) fn axes(self) -> [usize; 4] {
        match self {
            Self::Sijrs => [0, 1, 2, 3],
            Self::Si => [1, 2, 0, 3],
            Self::Sijr | Self::Sir2 => [0, 3, 1, 2],
            Self::SrsiT => [2, 0, 3, 1],
            Self::Sij => [1, 3, 0, 2],
            Self::Sr | Self::Srsi | Self::Srs | Self::Sir1 => [0, 2, 1, 3],
        }
    }

    /// The slab axis a batch restricts: `C`'s first, the first orbital of
    /// X's pair. 0, but Si's and Sij's 2 and SrsiT's 1.
    ///
    /// ```
    /// use fb_mrpt::integrals::ExtBlock;
    ///
    /// assert_eq!(ExtBlock::Sr.batch_axis(), 0);
    /// assert_eq!(ExtBlock::SrsiT.batch_axis(), 1);
    /// assert_eq!(ExtBlock::Sij.batch_axis(), 2);
    /// ```
    #[must_use]
    pub fn batch_axis(self) -> usize {
        let axes = self.axes();
        (0..4).find(|&k| axes[k] == 0).unwrap_or(0)
    }

    /// The whole block's extents, in its physicist order; a slab's are the
    /// same with its [`Self::batch_axis`] the batch's length.
    ///
    /// ```
    /// use fb_mrpt::integrals::{Counts, ExtBlock};
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
    /// assert_eq!(ExtBlock::Sijr.shape(&counts), [4, 3, 2, 2]);
    /// assert_eq!(ExtBlock::SrsiT.shape(&counts), ExtBlock::Srsi.shape(&counts));
    /// ```
    #[must_use]
    pub fn shape(self, counts: &Counts) -> [usize; 4] {
        let c = self.c_dims(counts, None);
        self.axes().map(|k| c[k])
    }

    /// The doubles of scratch [`slab`] takes over a batch of `width`: `C`,
    /// the slab's own count, but none for Sijrs, whose gemm writes the
    /// slab.
    ///
    /// ```
    /// use fb_mrpt::integrals::{Counts, ExtBlock};
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
    /// assert_eq!(ExtBlock::Sr.scratch(&counts, 2), 2 * 3 * 3 * 3);
    /// assert_eq!(ExtBlock::Sijrs.scratch(&counts, 2), 0);
    /// ```
    #[must_use]
    pub fn scratch(self, counts: &Counts, width: usize) -> usize {
        if self.axes() == IDENTITY {
            return 0;
        }
        self.c_dims(counts, Some(width)).iter().product()
    }

    /// `C`'s extents `[n_b, n_y, n_z, n_w]`, `n_b` X's whole first extent
    /// or `width`.
    pub(super) fn c_dims(self, counts: &Counts, width: Option<usize>) -> [usize; 4] {
        let [x, y] = self.pair().map(|m| m.extents(counts));
        [width.unwrap_or(x[0]), x[1], y[0], y[1]]
    }
}
