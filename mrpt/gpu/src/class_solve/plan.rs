//! Sizes a class's walk: its scratch, and the widest batch a budget holds.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, syevd_lwork};

use super::pass::h1e_v_dims;
use super::{matrices, regroup_scratch, sijrs_scratch};
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::Counts;
use crate::intermediates::einsum_scratch;

/// A class's walk: its step and its scratch.
pub(crate) struct Plan {
    /// The batch's width, at most the extent.
    pub(crate) step: usize,
    /// Doubles on gpu0 and pinned.
    pub(crate) device: usize,
    pub(crate) pinned: usize,
}

/// The `(device, pinned)` doubles of scratch the eight classes' walks take
/// in turn over `counts` at `batch`, each with one bra's T, t1 and `y`
/// beside its own: room for a ket's walk with its bras' couplings and for a
/// [`coupling`](super::coupling) against a held ket. `lwork` is syevd's work
/// at every order up to the largest basis.
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub(crate) fn walks_scratch(counts: &Counts, batch: Batch, lwork: usize) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = if class == Class::Sijrs {
            sijrs_scratch(counts, batch)
        } else {
            let width = match batch {
                Batch::Width(w) => w,
                Batch::Budget => 1,
            };
            let p = plan(class, counts, width, lwork, 1)?;
            (p.device, p.pinned)
        };
        Ok((d.max(cd), p.max(cp)))
    })
}

/// A class's walk at a batch of `width`, 0 the whole extent, with `bras`
/// (0 or 1) bras' T, t1 and `y` beside its own: a ket's walk takes its
/// bras one at a time.
pub(crate) fn plan(
    class: Class,
    counts: &Counts,
    width: usize,
    lwork: usize,
    bras: usize,
) -> Result<Plan> {
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if tuples(class, counts, extent) == 0 {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n1 = n1(class, n);
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let build = matrices(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let work = lwork.max(regroup_scratch(class, n)?);
    let solve = 7 * d * d + 3 * d + d * n1 + work;
    let y = (shares(class) + bras) * tuples(class, counts, step) * d;
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    let y_out = y_dims(class, counts, step, d);
    let (mut slabs_len, mut contract) = (copy, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract.max(block.scratch(counts, step));
        let ops: [&[usize]; 2] = [&dims, &t_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    if let Some(spec) = one_body(class) {
        let ops: [&[usize]; 2] = [&h1e_dims, &t1_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    let walk = slabs_len + y + contract;
    Ok(Plan {
        step,
        device: made + (1 + bras) * (d * d + d * n1) + build.max(solve).max(walk),
        pinned: (d * d).max(y),
    })
}

/// The widest batch whose [`plan`] fits `room`, `(device, pinned)`
/// doubles (SC's "The batch").
pub(crate) fn fit(
    class: Class,
    counts: &Counts,
    (lwork, bras): (usize, usize),
    room: (usize, usize),
) -> Result<usize> {
    let extent = sizes(class, counts).1;
    let fits = widest_in(1, extent.max(1), |w| {
        plan(class, counts, w, lwork, bras).is_ok_and(|p| p.device <= room.0 && p.pinned <= room.1)
    });
    fits.ok_or_else(|| {
        let least = plan(class, counts, 1, lwork, bras).map_or((0, 0), |p| (p.device, p.pinned));
        Error::config(format!(
            "nevpt2 PC {class:?}: a batch of one row takes {} doubles of scratch and {} of its \
             host end, and the budget holds {} and {}",
            least.0, least.1, room.0, room.1
        ))
    })
}

/// The step of `class`'s walk at `batch` with `bras` (0 or 1) bras beside
/// it over `scratch` and `host`, [`plan`]'s at syevd's work over the
/// class's orders.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`plan`]'s, or a
/// contraction past the BLAS's 32-bit dispatch.
pub(crate) fn step<H: HostSliceMut<f64>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    batch: Batch,
    host: &Option<H>,
    scratch: &impl DeviceSliceMut<f64>,
    bras: usize,
) -> Result<usize> {
    let d = sizes(class, counts).0;
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (lwork, bras), (scratch.len(), host_len))?,
    };
    let plan = plan(class, counts, width, lwork, bras)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?}: its scratch is {} doubles and its host end {}, under the {} and \
             {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    Ok(plan.step)
}
