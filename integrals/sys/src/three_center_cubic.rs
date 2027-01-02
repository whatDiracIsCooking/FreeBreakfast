//! The third derivative of the fully spherical three-center integrals on
//! the step layer: one class `(la, lb, lP)`'s share of
//! `Σ Γ_mnP d³(mn|P)/dR_x dR_y dR_z`, `Γ` spherical on all three indices,
//! through the workspace's `ssd3eri3<la, lb, lP>`, over `fb_core_gpu::device`'s
//! stream and slices ([`three_center_cubic_class`]).
//!
//! Its cells are the Hessian's, checked by the Hessian's own check before
//! they are uploaded (`docs/gpu_layer.md`, "The safe wrapper"), so no device
//! table a caller could fill reaches the launch.

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, Pending, ScopedDevice, Stream, launch_status, part_mut,
    write_address,
};

use crate::mmd_records::{RECORD_F64_FIELDS, class_view};
use crate::three_center_gradient::{CellExtents, check_cells};
use crate::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_CUBIC_MAX_MOMENTUM, FB_THREE_CENTER_GRADIENT_CELL_FIELDS,
    fb_three_center_cubic_class, fb_three_center_cubic_stack,
};

/// The fields of one aux record.
const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
/// The fields of one cell.
const CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;
/// The kernel's name, which every refusal here names.
const KERNEL: &str = "fb_three_center_cubic_class";

/// Adds the share of class `(la, lb, lp)` in `Σ_mnP Γ_mnP d³(mn|P)/dR_x dR_y
/// dR_z` into `t` on `stream`.
///
/// `t` is `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z` with `x = 3 A +
/// k`: `cells` uploaded into the head of `cells_dev`, then one
/// [`fb_three_center_cubic_class`] launch, one warp a cell. The upload's
/// [`Pending`] comes back, holding `cells` until its wait.
///
/// Its arguments are
/// [`three_center_hessian_class`](crate::three_center_hessian_class)'s, `h`
/// replaced by `t`, its cells cut toward
/// [`FB_THREE_CENTER_HESSIAN_CELL_TARGET`](crate::FB_THREE_CENTER_HESSIAN_CELL_TARGET).
/// Each cell reduces the 56 sums over its bra's and ket's slots, forms the
/// 109 with an aux slot by `d/dC = −(d/dA + d/dB)`, and adds every ordering
/// of each of the 165, so `t` is the full tensor, symmetric under every
/// permutation of its indices. The aux centre is inferred from the others,
/// so `t` summed over the atoms on an index is zero to the rounding of the
/// kernel's atomic adds. `t` is only added to: zero it
/// before the first class of a sum.
///
/// # Errors
/// The upload's failure, or the launch's, as
/// [`fb_core_gpu::device::launch_status`] maps it; after a failed launch the
/// cells are leaked with the upload's `Pending`.
///
/// # Panics
/// If a cell's bra record range is not inside `[0, n_rec]`, its aux record
/// range not inside `[0, n_aux_rec]`, a shell's spherical block not inside
/// `Γ`'s `n_ao` or `n_aux`, or an atom not inside `[0, n_atom)`, naming the
/// kernel and the cell, before anything is enqueued.
#[expect(clippy::too_many_arguments, reason = "the kernel's arguments")]
#[requires(
    le!(1, n_rec) && fits_i32!(n_rec),
    "fb_three_center_cubic_class: n_rec is a positive i32"
)]
#[requires(
    le!(RECORD_F64_FIELDS * n_rec, records.len()),
    "fb_three_center_cubic_class: records holds 13 fields of n_rec"
)]
#[requires(
    le!(1, n_aux_rec) && fits_i32!(n_aux_rec),
    "fb_three_center_cubic_class: n_aux_rec is a positive i32"
)]
#[requires(
    le!(AUX_FIELDS * n_aux_rec, aux.len()),
    "fb_three_center_cubic_class: aux holds 5 fields of n_aux_rec"
)]
#[requires(
    le!(1, n_cell) && fits_i32!(n_cell),
    "fb_three_center_cubic_class: n_cell is a positive i32"
)]
#[requires(
    eq!(CELL_FIELDS * n_cell, cells.len()),
    "fb_three_center_cubic_class: cells is 10 fields of n_cell"
)]
#[requires(
    le!(cells.len(), cells_dev.len()),
    "fb_three_center_cubic_class: cells_dev holds cells"
)]
#[requires(
    le!(1, n_ao)
        && le!(1, n_aux)
        && fits_i32!(n_ao.checked_mul(n_ao).and_then(|n| n.checked_mul(n_aux))),
    "fb_three_center_cubic_class: n_ao × n_ao × n_aux is a positive i32"
)]
#[requires(
    le!(n_ao * n_ao * n_aux, gamma.len()),
    "fb_three_center_cubic_class: gamma holds n_ao × n_ao × n_aux"
)]
#[requires(
    le!(1, n_atom)
        && fits_i32!(
            n_atom
                .checked_mul(3)
                .and_then(|x| x.checked_mul(x).and_then(|xx| xx.checked_mul(x)))
        ),
    "fb_three_center_cubic_class: (3 n_atom)³ is a positive i32"
)]
#[requires(
    le!(27 * n_atom * n_atom * n_atom, t.len()),
    "fb_three_center_cubic_class: t holds (3 n_atom)³"
)]
// RELEASE: the launcher refuses a class outside its table as
// FB_LAUNCH_UNSUPPORTED, enqueueing nothing.
#[debug_requires(
    0 <= la && la <= lb && lb <= FB_THREE_CENTER_CUBIC_MAX_MOMENTUM,
    "the bra class has a kernel"
)]
// RELEASE: as above.
#[debug_requires(
    (0..=FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM).contains(&lp),
    "the aux momentum has a kernel"
)]
#[track_caller]
pub fn three_center_cubic_class<'s, H: HostSlice<i32>>(
    stream: &'s Stream,
    (la, lb, lp): (i32, i32, i32),
    n_rec: usize,
    records: &impl DeviceSlice<f64>,
    n_aux_rec: usize,
    aux: &impl DeviceSlice<f64>,
    n_cell: usize,
    cells: H,
    cells_dev: &mut impl DeviceSliceMut<i32>,
    (n_ao, n_aux, n_atom): (usize, usize, usize),
    gamma: &impl DeviceSlice<f64>,
    t: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'s, H>> {
    let extents = CellExtents {
        n_cell,
        n_rec,
        n_aux_rec,
        la,
        lb,
        lp,
        n_ao,
        n_aux,
        n_atom,
    };
    check_cells(KERNEL, &cells, &extents);
    let len = cells.len();
    let uploaded = stream.upload(&mut part_mut(cells_dev, 0, len), cells)?;
    let rec = records.as_ptr().on(stream);
    let view = crate::fb_primitive_pair_class_view {
        ea: rec.wrapping_add(11 * n_rec),
        eb: rec.wrapping_add(12 * n_rec),
        ..class_view(stream, la, lb, n_rec, records)
    };
    let _current = ScopedDevice::new(stream.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "three_center_cubic_class's contracts: each count is an i32"
    )]
    // SAFETY: the view's thirteen fields are runs of n_rec doubles inside
    // records, the aux records' five of n_aux_rec inside aux, gamma holds
    // n_ao² n_aux doubles and t (3 n_atom)³ (the contracts, each count a
    // positive i32 and n_ao² n_aux and (3 n_atom)³ too, so the casts are
    // exact); every cell, checked here and then uploaded just before on this
    // stream from host memory the upload's `Pending` holds unwritten until
    // its wait, has its record ranges inside those runs, its three spherical
    // blocks inside gamma and its three atoms inside [0, n_atom)
    // (check_cells), the only indices the kernel follows; t and cells_dev
    // have no other user until the enqueued work finishes (DeviceSliceMut's
    // promise); the view is a host value read before the call returns,
    // which only enqueues.
    let launch = || unsafe {
        fb_three_center_cubic_class(
            stream.raw(),
            &view,
            lp,
            n_aux_rec as i32,
            aux.as_ptr().on(stream),
            n_cell as i32,
            cells_dev.as_ptr().on(stream),
            n_ao as i32,
            n_aux as i32,
            n_atom as i32,
            gamma.as_ptr().on(stream),
            write_address(t, stream),
        )
    };
    launch_status(&format!("{KERNEL} ({la}, {lb}, {lp})"), launch)?;
    Ok(uploaded)
}

/// Returns the per-lane stack, in bytes, of the kernel that
/// [`three_center_cubic_class`] launches for class `(la, lb, lp)` on device
/// `physical`.
///
/// [`fb_three_center_cubic_stack`] reads it, and a pass orders its launches
/// by it as
/// [`three_center_gradient_stack`](crate::three_center_gradient_stack) says.
///
/// # Errors
/// A class with no kernel or the runtime's failure, as
/// [`fb_core_gpu::device::launch_status`] maps it.
#[track_caller]
pub fn three_center_cubic_stack(physical: i32, (la, lb, lp): (i32, i32, i32)) -> Result<usize> {
    let _current = ScopedDevice::new(physical);
    let mut bytes = 0;
    // SAFETY: a host query of one kernel's attributes, writing one local.
    let query = || unsafe { fb_three_center_cubic_stack(la, lb, lp, &mut bytes) };
    launch_status(
        &format!("fb_three_center_cubic_stack ({la}, {lb}, {lp})"),
        query,
    )?;
    Ok(bytes)
}
