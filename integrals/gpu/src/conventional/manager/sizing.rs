//! Sizes one GPU's ERI buffer and its pinned staging for the conventional
//! ERI's manager.
//!
//! The plan's widest product, the bytes of the buffer at a rectangle, the
//! widest rectangle a limit holds, and a slab's element in the precisions
//! it is kept in.

use fb_core::primitives::lower_index;
use fb_core_gpu::budget::widest_in;

use super::super::build::build_layout;
use super::super::pass::pass_layout;
use crate::df_eri::{EriDims, PASS_STAGING_BYTES};

/// The widest product a plan asks for, `(with_x, sums)`, as its slabs and
/// sums: through both slabs with `X`, through `G` alone without it, and
/// into `sums` matrices.
pub(super) fn widest_product((with_x, sums): (bool, usize)) -> (usize, usize) {
    (if with_x { 2 } else { 1 }, sums)
}

/// The bytes of one GPU's ERI buffer and of its pinned staging,
/// `(device, pinned)`, at rectangles of `most` elements and a ring of
/// `depth`: the build's ring, or the plan's widest product over the same
/// ring (`(slabs, sums)`: its vectors, products and gpu0's matrices beside
/// the rectangles, and with `fp32` an fp32 pass's vectors and products),
/// whichever is larger.
pub(super) fn buffer_bytes(
    d: &EriDims,
    product: (usize, usize),
    most: usize,
    depth: usize,
    fp32: bool,
) -> (usize, usize) {
    let build = build_layout(d, most, depth);
    let pass = pass_layout(
        (lower_index(d.n_ao, 0), d.n_ao * d.n_ao),
        product,
        most,
        depth,
        fp32,
    );
    (
        build.r.bytes().max(pass.r.bytes()),
        build.p.bytes().max(pass.p.bytes()),
    )
}

/// The widest rectangle a ring buffer holds at `limit` bytes a GPU: the
/// largest whose buffer fits the limit, never under the largest shell
/// row block's (`least`), nor past the whole triangle's square, what one
/// pinned buffer of a pass holds, or an `i32`.
pub(super) fn widest_rectangle(
    d: &EriDims,
    (product, fp32): ((usize, usize), bool),
    least: usize,
    depth: usize,
    limit: u64,
) -> usize {
    let n_pp = lower_index(d.n_ao, 0);
    let most = (n_pp * n_pp)
        .min(PASS_STAGING_BYTES / size_of::<f64>())
        .min(i32::MAX as usize)
        .max(least);
    let fits = |m: usize| buffer_bytes(d, product, m, depth, fp32).0 as u64 <= limit;
    widest_in(least, most, fits).unwrap_or(least)
}

/// The bytes of one element of a slab, in both precisions with the fp32
/// copy.
pub(super) fn element_bytes(fp32: bool) -> usize {
    size_of::<f64>() + if fp32 { size_of::<f32>() } else { 0 }
}
