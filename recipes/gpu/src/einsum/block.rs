//! Where a tensor's elements lie in a slice of device memory: a dense
//! row-major tensor, a block of a larger one, or either with its axes
//! taken in another order ([`Block`]).

#![forbid(unsafe_code)]

use contracts::requires;
use fb_core::{eq, le};

use crate::FB_RECIPES_PERMUTE_MAX_RANK;

/// The highest rank a [`Block`] has, the permute's.
const MAX_RANK: usize = FB_RECIPES_PERMUTE_MAX_RANK as usize;

/// The elements of a tensor of rank at most six in a slice of device
/// memory, laid out row-major in it or in a larger tensor it is a block
/// of.
///
/// It holds its extents, slowest first, the slice's stride along each, and its
/// first element's offset. Made whole ([`Block::whole`]) or as a block of
/// a whole ([`Block::of`]), and its axes taken in another order
/// ([`Block::permuted`]), so no two of its multi-indices reach one
/// element: a block may be written.
///
/// ```
/// use fb_recipes::einsum::Block;
///
/// // Rows 2 and 3 of a 5 × 4 matrix, then its transpose.
/// let rows = Block::of(&[5, 4], &[2, 0], &[2, 4]);
/// assert_eq!(rows.dims(), [2, 4]);
/// assert_eq!(rows.permuted(&[1, 0]).dims(), [4, 2]);
/// assert_eq!(rows.reach(), 16);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    rank: usize,
    dims: [usize; MAX_RANK],
    strides: [usize; MAX_RANK],
    offset: usize,
}

impl Block {
    /// A dense row-major tensor of extents `dims`, from the slice's first
    /// element; rank 0 is one element.
    #[requires(le!(dims.len(), MAX_RANK), "the rank is at most the permute's")]
    #[must_use]
    pub fn whole(dims: &[usize]) -> Block {
        Block::of(dims, &[0; MAX_RANK][..dims.len()], dims)
    }

    /// The block of extents `dims` from the element `at`, one offset an
    /// axis, of a dense row-major tensor of extents `whole`.
    #[requires(le!(whole.len(), MAX_RANK), "the rank is at most the permute's")]
    #[requires(
        eq!(at.len(), whole.len()) && eq!(dims.len(), whole.len()),
        "an offset and an extent an axis of the tensor"
    )]
    #[debug_requires(inside(whole, at, dims), "the block lies inside the tensor")]
    #[must_use]
    pub fn of(whole: &[usize], at: &[usize], dims: &[usize]) -> Block {
        let rank = whole.len();
        let mut block = Block {
            rank,
            dims: [0; MAX_RANK],
            strides: [0; MAX_RANK],
            offset: 0,
        };
        // Saturating: a tensor past usize elements reaches usize::MAX,
        // which no slice holds, so the launch's contract refuses it.
        let mut stride = 1usize;
        for k in (0..rank).rev() {
            block.dims[k] = dims[k];
            block.strides[k] = stride;
            block.offset = block.offset.saturating_add(at[k].saturating_mul(stride));
            stride = stride.saturating_mul(whole[k]);
        }
        block
    }

    /// The same elements with axis `k` this block's axis `axes[k]`: the
    /// transpose a permute reads or writes through.
    #[requires(
        eq!(axes.len(), self.rank) && permutes(axes),
        "the axes are a permutation of the block's"
    )]
    #[must_use]
    pub fn permuted(&self, axes: &[usize]) -> Block {
        let mut out = *self;
        for (k, &axis) in axes.iter().enumerate() {
            out.dims[k] = self.dims[axis];
            out.strides[k] = self.strides[axis];
        }
        out
    }

    /// The extents, slowest first.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.dims[..self.rank]
    }

    /// The elements of the slice the block reaches into: one past its last
    /// element's offset, so a slice of at least this many holds it, and
    /// for a whole tensor its element count; 0 for an empty block.
    #[must_use]
    pub fn reach(&self) -> usize {
        if self.dims().contains(&0) {
            return 0;
        }
        (0..self.rank).fold(self.offset.saturating_add(1), |end, k| {
            end.saturating_add((self.dims[k] - 1).saturating_mul(self.strides[k]))
        })
    }

    /// The strides along the axes, slowest first, in elements of the
    /// slice: what a launch over the block passes its kernel.
    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides[..self.rank]
    }

    /// The first element's offset in the slice, in elements.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Whether the elements are dense and row-major in this axis order,
    /// from [`Block::offset`]: a gemm's operand as it lies.
    pub(super) fn dense(&self) -> bool {
        let mut stride = 1;
        for k in (0..self.rank).rev() {
            if self.dims[k] > 1 && self.strides[k] != stride {
                return false;
            }
            stride = stride.saturating_mul(self.dims[k]);
        }
        true
    }
}

/// Whether the block of extents `dims` at `at` lies inside a tensor of
/// extents `whole`, every axis.
fn inside(whole: &[usize], at: &[usize], dims: &[usize]) -> bool {
    (0..whole.len()).all(|k| {
        at[k]
            .checked_add(dims[k])
            .is_some_and(|end| end <= whole[k])
    })
}

/// Whether `axes` is a permutation of `0..axes.len()`.
fn permutes(axes: &[usize]) -> bool {
    (0..axes.len()).all(|k| axes.contains(&k))
}
