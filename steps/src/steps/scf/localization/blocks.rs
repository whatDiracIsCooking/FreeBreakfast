//! The localization's blocks of C's columns and each block's layout,
//! beside the step, in a module of its own since `localization.rs` is at
//! its length's ceiling.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Layout, Span};
use fb_localization_sys::{FB_PM_MAX_OCCUPIED, pm_schedule_len};

use super::options::LocalizationTable;
use crate::bus::Dims;

/// One block's layout at `n` AOs, `n_atom` atoms and width `m`, the
/// tenants [`localize_block`](super::localize_block) carves: the device scratch and its pinned
/// ends, after what `dev` and `pin` hold. `mem_budget` declares the
/// layouts' bytes, `compute` carves them.
pub(crate) struct BlockSpans {
    pub(super) w: Span<f64>,
    pub(super) pops: Span<f64>,
    pub(super) pops_pong: Span<f64>,
    pub(super) u: Span<f64>,
    pub(super) u_pong: Span<f64>,
    pub(super) cos: Span<f64>,
    pub(super) sin: Span<f64>,
    pub(super) partner: Span<i32>,
    pub(super) offsets: Span<i32>,
    pub(super) schedule: Span<i32>,
    pub(super) v: Span<f64>,
    /// `L`, then G, `m × m`.
    pub(super) scalars: Span<f64>,
    pub(super) t: Span<f64>,
    pub(super) h_offsets: Span<i32>,
    pub(super) h_schedule: Span<i32>,
    pub(super) h_scalars: Span<f64>,
    pub(super) h_t: Span<f64>,
    pub(super) h_order: Span<i32>,
}

/// What one block's loop measured.
pub(crate) struct BlockInfo {
    pub(super) before: f64,
    pub(super) after: f64,
    pub(super) sweeps: usize,
}

/// The block's inputs as handed to [`localize_block`](super::localize_block), each on gpu0: the
/// options, the overlap, C's block (`n × m`), its `m` orbital energies
/// and the block's place.
pub(crate) struct Block<'a, S, I> {
    pub(crate) options: &'a LocalizationTable,
    pub(crate) s: &'a S,
    pub(crate) c: &'a I,
    pub(crate) epsilon: &'a I,
    /// AOs.
    pub(crate) n: usize,
    /// The block's width.
    pub(crate) m: usize,
}

/// The block layout (the module doc's), appended to `dev` and `pin`.
pub(crate) fn block_layout(
    dev: &mut Layout,
    pin: &mut Layout,
    n: usize,
    n_atom: usize,
    m: usize,
) -> BlockSpans {
    let (nm, m2, tensor) = (n * m, m * m, n_atom * m * m);
    BlockSpans {
        w: dev.span(nm),
        pops: dev.span(tensor),
        pops_pong: dev.span(tensor),
        u: dev.span(m2),
        u_pong: dev.span(m2),
        cos: dev.span(m),
        sin: dev.span(m),
        partner: dev.span(m),
        offsets: dev.span(n_atom + 1),
        schedule: dev.span(pm_schedule_len(m)),
        v: dev.span(m2),
        scalars: dev.span(1 + m2),
        t: dev.span(nm),
        h_offsets: pin.span(n_atom + 1),
        h_schedule: pin.span(pm_schedule_len(m)),
        h_scalars: pin.span(1 + m2),
        h_t: pin.span(nm),
        h_order: pin.span(m),
    }
}

/// The blocks of C's columns, `[b0, b1)`: the doubly occupied
/// `[0, n_beta)`, left out when empty, then an open shell's singly
/// occupied `[n_beta, n_alpha)`.
pub(super) fn blocks(dims: &Dims) -> impl Iterator<Item = (usize, usize)> {
    [(0, dims.n_beta), (dims.n_beta, dims.n_alpha)]
        .into_iter()
        .filter(|(b0, b1)| b1 > b0)
}

/// Refuse what the step cannot localize: no occupied orbital, and a block
/// past the kernels' count or the BLAS's i32.
pub(super) fn check_dims(dims: &Dims) -> Status {
    if dims.n_alpha == 0 {
        return Err(Error::unsupported(
            "localization: no occupied orbital to localize",
        ));
    }
    let n = dims.n_ao;
    let fits = |k: Option<usize>| k.is_some_and(|k| i32::try_from(k).is_ok());
    for (b0, b1) in blocks(dims) {
        let m = b1 - b0;
        if m > FB_PM_MAX_OCCUPIED as usize
            || !fits(n.checked_mul(m))
            || !fits(m.checked_mul(m).and_then(|m2| m2.checked_mul(dims.n_atom)))
        {
            return Err(Error::unsupported(format!(
                "localization: a block of {m} occupied orbitals over {n} AOs and {} atoms, \
                 past the kernels' {FB_PM_MAX_OCCUPIED} or the i32 the products take",
                dims.n_atom
            )));
        }
    }
    Ok(())
}
