//! Builds the classes' two-electron integrals over density fitting, the port
//! of `cpp-final:src/nevpt2/density_fitting`.
//!
//! They are the five MO blocks of the fitted B the classes read
//! ([`mo_blocks`]), the active `h2e[t, u, v, w] = (tv|uw)` ([`h2e`]), and
//! the ten external four-index blocks built **slab by slab** ([`slab`]),
//! each over a batch of its batch axis, so no whole external block need
//! exist on the device; and their adjoints onto Λ = ∂E/∂B for the gradient
//! ([`h2e_adjoint`], [`slab_adjoint`], [`mo_blocks_adjoint`]; the module's
//! "The adjoints").
//!
//! `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`, the metric already folded into B.
//! **No `(Q|vv)` block**: no class has two virtuals in one charge
//! distribution. **The frozen core is the caller's column range**: the
//! blocks are built over the orbitals it hands [`mo_blocks`], from the
//! first unfrozen one on, and [`Counts::core`] counts the correlated core
//! alone.
//!
//! # Layouts
//!
//! **Row-major, the last index fastest**, the tree's tensor convention
//! (`fb_recipes::einsum::Block`'s), where the C++ was column-major:
//!
//! - **A B block** `B_xy` is `[x][y][Q]`, element `(Q, x, y)` at
//!   `Q + n_aux (y + n_y x)`: the aux index fastest, as
//!   `EriManager::transform` leaves its slab, so a run of `x` is one
//!   contiguous run of rows. The C++'s `[Q][p][q]` column-major put `p`
//!   between `Q` and `q`; here `q` is.
//! - **A slab** is its block's physicist tensor, the table's first
//!   column, row-major ([`ExtBlock::shape`]), its batch axis
//!   ([`ExtBlock::batch_axis`]) `range.len()` long.
//! - **`h2e`** is `n_act⁴`, `[t][u][v][w]`; it is the same array read
//!   column-major, since `(tv|uw)` is symmetric under the reversal of its
//!   four indices.
//! - **Λ** is `[p][q][Q]`, `n_mo × n_mo × n_aux`, element `(Q, p, q)` at
//!   `Q + n_aux (q + n_mo p)`: B's own layout over every orbital, `p` and
//!   `q` absolute, the frozen core's first, so `n_mo = n_f + n_core +
//!   n_act + n_virt`. A block's bar lies at its corner, the correlated
//!   frame's `n_f` past the whole Λ's.
//!
//! # The adjoints
//!
//! The reverse of the builders, for the nuclear gradient
//! (`docs/nevpt2_gradient.md`, "The reverse pass and the orbital source
//! term"; the adjoints of the README at
//! `cpp-final:src/nevpt2/density_fitting`): bars on the blocks, on `h2e` and on each slab, pulled back
//! onto Λ ("Layouts"). **Every adjoint adds onto Λ**, so the caller zeroes
//! it once and walks the slabs one at a time, a slab's bar consumed by its
//! call. [`h2e_adjoint`] and [`slab_adjoint`] add onto a [`LambdaTarget`]:
//! the whole Λ, or the five block bars, which [`mo_blocks_adjoint_rows`]
//! then adds onto Λ a run of its rows at a time, or the streamed bars
//! ([`StreamedBars`]): B_aa's, B_ca's and B_va's whole, and B_cv's and
//! B_vc's each in a slot over a run of the block's rows, flushed onto Λ's
//! host rows when a run leaves them ([`LambdaTarget::open`], which every
//! adjoint calls before it seats a run). Each is the adjoint of
//! the map **as written**: B_vc is read from Λ's (core, virtual) corner,
//! B_cv's, never its (virtual, core) one; for
//! a symmetric B the symmetric adjoint, `(Λ_Q + Λ_Qᵀ) / 2`, is the
//! consumer's step.
//!
//! A slab is `C = X_b Yᵀ` over the aux index and a permute, so with `C̄`
//! the slab bar permuted back into the scratch (none for Sijrs),
//!
//! ```text
//! X̄_b += C̄ Y        a batch over x (over y for B_vc), Y shared
//! Ȳ   += C̄ᵀ X_b     a batch over z, X_b shared
//! ```
//!
//! at `beta = 1` **straight into the target**, no bar on a block formed:
//! its rows of `n_aux` lie at a fixed stride over one orbital and `n_aux`
//! apart over the other. Each batch is **one gemm** where its members'
//! columns run on (a block's bar, a streamed slot), one strided-batched
//! gemm onto the whole Λ. X's rows are read in place. Where Y is B_vc
//! (SrsiT) it is taken as B_cv with `C`'s last two axes swapped, so Ȳ
//! lands plainly at B_cv's corner. Where X and Y are one block (Sijrs,
//! Srs, Sij, `h2e`) the two add in turn on the stream. The adjoint is the
//! quadratic slab's derivative at `blocks`' B, both terms.
//!
//! [`mo_blocks_adjoint`] adds bars on the five blocks, B_vc's through its
//! pair swapped onto B_cv's corner, and the bars on what the builders
//! read beyond them (`docs/nevpt2_gradient.md`, "The functional E(h, B,
//! c)"): **B_cc whole**, over the whole core, the frozen one's included,
//! at Λ's core–core corner, and **B_vv's diagonal**, `B_Q,aa`, on Λ's
//! diagonal. A bar of no elements adds nothing.
//!
//! # Limits
//!
//! The gemm runs in the BLAS's 32-bit dispatch: a slab whose `(b1 − b0)
//! n_y` or `n_z n_w`, or an aux count, past `i32::MAX` is refused as
//! `InvalidConfig`, before anything is enqueued. An empty slab writes
//! nothing; `n_aux = 0` writes zeros.

mod adjoint;
mod b_read;
mod bars;
#[cfg(test)]
mod beside_tests;
mod build;
mod ext;
mod left_out;
mod rows;
mod source;
mod target;
mod tile;

use std::ops::Range;

use fb_core::primitives::chunk_ranges;
use fb_core_gpu::device::{DeviceSliceMut, PartMut, part_mut};

pub use self::adjoint::{h2e_adjoint, mo_blocks_adjoint, mo_blocks_adjoint_rows, slab_adjoint};
pub(crate) use self::b_read::lent;
pub use self::b_read::{BMo, BPieces, BRead};
pub use self::bars::{Drains, StreamedBars};
pub use self::build::{h2e, h2e_scratch, mo_blocks, mo_blocks_least, mo_blocks_scratch, slab};
pub use self::ext::ExtBlock;
pub use self::rows::LambdaRows;
pub(crate) use self::rows::meet;
pub(crate) use self::source::with_spare;
pub use self::source::{BHost, BlockSource, HostBlock, Streamed, streamed_scratch};
pub use self::target::LambdaTarget;
pub use self::tile::TILE_BYTES;
pub(crate) use self::tile::{capped, rows, tile_of};

/// The counts the blocks and slabs are sized from: aux functions, and
/// the correlated core, active and virtual orbitals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Counts {
    /// Fitting functions, `n_aux`: the fast index of every block.
    pub aux: usize,
    /// Core orbitals past the frozen ones.
    pub core: usize,
    /// Active orbitals.
    pub act: usize,
    /// Virtual orbitals.
    pub virt: usize,
}

impl Counts {
    /// Each block's length in doubles: `n_aux n_x n_y`.
    ///
    /// ```
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
    /// let lens = counts.lens();
    /// assert_eq!((lens.aa, lens.ca, lens.va), (90, 60, 120));
    /// assert_eq!(lens.cv, lens.vc);
    /// ```
    #[must_use]
    pub fn lens(&self) -> MoBlocks<usize> {
        let len = |m: Mo| {
            let [x, y] = m.extents(self);
            self.aux * x * y
        };
        MoBlocks {
            aa: len(Mo::Aa),
            ca: len(Mo::Ca),
            va: len(Mo::Va),
            cv: len(Mo::Cv),
            vc: len(Mo::Vc),
        }
    }
}

/// B in the MO basis over the blocks the classes read, each `[x][y][Q]`
/// row-major (the module's "Layouts"): `T` a device slice for the
/// blocks, or their lengths ([`Counts::lens`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoBlocks<T> {
    /// B_aa, `n_act × n_act × n_aux`.
    pub aa: T,
    /// B_ca, `n_core × n_act × n_aux`.
    pub ca: T,
    /// B_va, `n_virt × n_act × n_aux`.
    pub va: T,
    /// B_cv, `n_core × n_virt × n_aux`.
    pub cv: T,
    /// B_vc, `n_virt × n_core × n_aux`: B_cv with its orbital pair
    /// swapped, since a slab batches over the first orbital of X's pair.
    pub vc: T,
}

impl<T> MoBlocks<T> {
    /// The block `m`.
    fn get(&self, m: Mo) -> &T {
        match m {
            Mo::Aa => &self.aa,
            Mo::Ca => &self.ca,
            Mo::Va => &self.va,
            Mo::Cv => &self.cv,
            Mo::Vc => &self.vc,
        }
    }
}

/// The block names [`LambdaTarget`]'s methods take, public in a private
/// module so the trait is the module's own to implement.
mod seat {
    use std::ops::Range;

    /// One of the MO blocks, as a slab's operand names it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mo {
        /// B_aa.
        Aa,
        /// B_ca.
        Ca,
        /// B_va.
        Va,
        /// B_cv.
        Cv,
        /// B_vc.
        Vc,
    }

    /// A run of one block's rows of its first orbital, the operand a gemm
    /// reads.
    #[derive(Clone, Debug)]
    pub struct Run {
        /// The block.
        pub block: Mo,
        /// Its rows of the first orbital of its pair.
        pub rows: Range<usize>,
    }
}
use seat::{Mo, Run};

impl Mo {
    /// Its orbital pair's extents, `[n_x, n_y]`.
    fn extents(self, c: &Counts) -> [usize; 2] {
        match self {
            Self::Aa => [c.act, c.act],
            Self::Ca => [c.core, c.act],
            Self::Va => [c.virt, c.act],
            Self::Cv => [c.core, c.virt],
            Self::Vc => [c.virt, c.core],
        }
    }

    /// Its corner of Λ over `frozen` frozen orbitals, `[first, second]`,
    /// and whether the pair lies there swapped: B_vc's is B_cv's.
    fn corner(self, c: &Counts, frozen: usize) -> ([usize; 2], bool) {
        let (core, act, virt) = (frozen, frozen + c.core, frozen + c.core + c.act);
        match self {
            Self::Aa => ([act, act], false),
            Self::Ca => ([core, act], false),
            Self::Va => ([virt, act], false),
            Self::Cv => ([core, virt], false),
            Self::Vc => ([core, virt], true),
        }
    }
}

/// Λ's length in doubles over `frozen` frozen orbitals: `n_aux n_mo²`.
fn lambda_len(c: &Counts, frozen: usize) -> usize {
    c.aux * (frozen + c.core + c.act + c.virt).pow(2)
}

/// The identity's axes: `C` is the slab.
const IDENTITY: [usize; 4] = [0, 1, 2, 3];

/// The product one build or one adjoint is over: `C = X_b Yᵀ` and the
/// slab's axes of it.
struct Batch {
    /// X, batched over its first orbital.
    x: Mo,
    /// Y.
    y: Mo,
    /// Slab axis `k` is `C`'s axis `axes[k]`.
    axes: [usize; 4],
    /// X's rows of its first orbital.
    range: Range<usize>,
}

/// Every run of X's rows in `range` and tile of Y's `n_z` rows that one
/// [`BlockSource::operands`] call takes, the runs outer, in the order of
/// the calls: one pair where both are resident or their staging holds them
/// whole.
fn tiles(
    blocks: &impl BlockSource,
    counts: &Counts,
    x: Mo,
    y: Mo,
    range: &Range<usize>,
    nz: usize,
) -> Vec<[Run; 2]> {
    let cut = |r: Range<usize>, w: usize| chunk_ranges(r, w.max(1));
    let pair = |xr: Range<usize>, zr| [Run { block: x, rows: xr }, Run { block: y, rows: zr }];
    cut(range.clone(), blocks.run(counts, x))
        .flat_map(|xr| cut(0..nz, blocks.run(counts, y)).map(move |zr| pair(xr.clone(), zr)))
        .collect()
}

/// `slice` from `offset` on.
fn from(slice: &mut impl DeviceSliceMut<f64>, offset: usize) -> PartMut<'_, f64> {
    let len = slice.len();
    part_mut(slice, offset, len - offset)
}
