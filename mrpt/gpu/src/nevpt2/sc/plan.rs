//! Sizes a class's forward walk at a width, and fits the widest batch to the
//! scratch and the host end.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest_in;

use super::tables::{
    builds, extent, h_terms, h1e_v_dims, norm_terms, one_function, slab_dims, slabs, src_dims,
    table_count, walked, whole_count,
};
use crate::class::Class;
use crate::integrals::{Counts, ExtBlock};
use crate::intermediates::quadratic_scratch;

/// A class's walk, forward or backwards: its step and its scratch.
#[derive(Clone, Copy)]
pub(in crate::nevpt2) struct Plan {
    /// The batch's width, at most the extent.
    pub(in crate::nevpt2) step: usize,
    /// Doubles on gpu0 and pinned.
    pub(in crate::nevpt2) device: usize,
    pub(in crate::nevpt2) pinned: usize,
}

/// The forward walk of `class` at a batch of `width`, 0 the whole extent.
pub(super) fn plan(class: Class, counts: &Counts, width: usize) -> Result<Plan> {
    let (n, nc, nv) = (counts.act, counts.core, counts.virt);
    let extent = extent(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if !walked(class, counts) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let slab_len = |b: ExtBlock| slab_dims(b, counts, step).iter().product::<usize>();
    if class == Class::Sijrs {
        let len = slab_len(ExtBlock::Sijrs);
        return Ok(Plan {
            step,
            device: 2 * len + nc * nv * nv + nc + 2,
            pinned: (nc * nv * nv).max(2),
        });
    }
    let made: usize = builds(class).iter().map(|b| b.len(n)).sum();
    let build = builds(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let whole = whole_count(class, counts);
    let count = table_count(class, counts, step);
    let mut work = 0;
    for &b in slabs(class) {
        work = work.max(b.scratch(counts, step));
    }
    for &(spec, _, srcs) in norm_terms(class).iter().chain(h_terms(class)) {
        let dims: Vec<Vec<usize>> = srcs
            .iter()
            .map(|&s| src_dims(class, counts, step, s))
            .collect();
        let refs: Vec<&[usize]> = dims.iter().map(Vec::as_slice).collect();
        work = work.max(quadratic_scratch(spec, &refs)?);
    }
    let slabs_len: usize = slabs(class).iter().map(|&b| slab_len(b)).sum();
    let walk = slabs_len + h1e_v_dims(class, counts, step).1 + 2 * count + work;
    // Srs and Sij read dm1 and η's two dots back, and permute Srs's Y
    // beside them.
    let (pinned, eta) = match one_function(class) {
        Some(_) => ((2 * count).max(n * n).max(2), n.pow(4) + 2),
        None => (2 * count.max(whole), 0),
    };
    Ok(Plan {
        step,
        device: made + 2 * whole + build.max(walk).max(eta),
        pinned,
    })
}

/// The widest batch whose plan, `plan` of a width, fits `room`, `(device,
/// pinned)` doubles (the module's "The batch"): the forward's [`plan`] or
/// the reverse's.
pub(in crate::nevpt2) fn fit(
    class: Class,
    counts: &Counts,
    room: (usize, usize),
    plan: impl Fn(usize) -> Result<Plan>,
) -> Result<usize> {
    let fits = widest_in(1, extent(class, counts).max(1), |w| {
        plan(w).is_ok_and(|p| p.device <= room.0 && p.pinned <= room.1)
    });
    fits.ok_or_else(|| {
        let least = plan(1).map_or((0, 0), |p| (p.device, p.pinned));
        Error::config(format!(
            "nevpt2 {class:?}: a batch of one row takes {} doubles of scratch and {} of its host \
             end, and the budget holds {} and {}",
            least.0, least.1, room.0, room.1
        ))
    })
}
