//! The first derivative of the fully spherical three-center integrals,
//! uncontracted, on the step layer: one class `(la, lb, lP)`'s blocks of
//! `X[k][m][n][P] = (∇_k m n|P)`, spherical on all three indices, through
//! the workspace's `ssxeri3<la, lb, lP>`, over `fb_core_gpu::device`'s
//! stream and slices ([`three_center_derivative_class`]). The Hessian's
//! cross terms and its derivative J and K read them (`docs/hessian.md`).
//!
//! The kernel follows indices it reads from device memory: each cell's
//! record ranges and its three spherical offsets into `X`. Those come in on
//! the host and are uploaded by the call itself, after each is checked
//! against what it indexes (`docs/gpu_layer.md`, "The safe wrapper"), so no
//! device table a caller could fill reaches the launch.

use std::ops::Range;

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, Pending, ScopedDevice, Stream, launch_status, part_mut,
    write_address,
};

use crate::mmd_records::{RECORD_F64_FIELDS, class_view};
use crate::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS, FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM,
    fb_three_center_derivative_class, fb_three_center_derivative_stack,
};

/// The fields of one aux record.
const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
/// The fields of one cell.
const CELL_FIELDS: usize = FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS as usize;
/// The kernel's name, which every refusal here names.
const KERNEL: &str = "fb_three_center_derivative_class";

/// Writes the first-derivative three-center integrals of class `(la, lb,
/// lp)` into `x` on `stream`.
///
/// They are `x[k][m][n][P] = (∇_k m n|P)`, the derivative on `m`'s centre,
/// `-d(mn|P)/dA_k` (libcint's `int3c2e_ip1`): `cells` uploaded into the head
/// of `cells_dev`, then one [`fb_three_center_derivative_class`] launch. The
/// upload's [`Pending`] comes back, holding `cells` until its wait.
///
/// - `records` is the class's records, field-major, as
///   [`mmd_records`](crate::mmd_records) writes them; all
///   [`RECORD_F64_FIELDS`] are read (ζ, P, PA, PB, s, α, β).
/// - `aux` is the aux records, field-major, [`FB_THREE_CENTER_AUX_FIELDS`]
///   fields of `n_aux_rec`: centre, exponent and weight `c (π/α)^{3/2}`.
/// - `cells` is [`FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS`] fields of
///   `n_cell`, field-major: each cell's bra record range among `records`,
///   its aux record range among `aux`, and the first spherical function of
///   its bra, ket and aux shells, the aux one relative to the block.
/// - `x` is `3 × n_row × n_ao × n_blk` in real solid harmonics, the rows
///   `m` of the window `rows` alone (`n_row` of them), element `(k, m, n,
///   P)` at `((k n_row + m − rows.start) n_ao + n) n_blk + P`: the `n_blk`
///   columns of an aux block, one aux atom's say. `rows` `0..n_ao` is the
///   whole block; a narrower window holds `n_ao / n_row` times the aux
///   columns in the same memory, for a caller that reads a few rows.
///
/// A cell adds into its `(m, n)` and `(n, m)` slots over its aux shell's
/// columns atomically and never zeroes them: the caller zeroes every slot
/// it reads first. A shell's pair with itself adds into its square block
/// once. A cell may be passed as sub-cells, sub-ranges of its bra and aux
/// record ranges with its other fields copied, which sum to it, a launch
/// cut toward
/// [`FB_THREE_CENTER_DERIVATIVE_CELL_TARGET`](crate::FB_THREE_CENTER_DERIVATIVE_CELL_TARGET)
/// (`docs/gpu_layer.md`, "Deep contractions"). The `(n, m)` slot is the
/// derivative on `n`'s centre, and the aux centre's, `-x[k][m][n][P] - x[k][n][m][P]`, is the
/// caller's to form. No slot outside the cells' is written, and of a
/// cell's slots only those on the window's rows: its `(m, n)` slots where
/// its bra shell lies in `rows`, its `(n, m)` slots where its ket shell
/// does, each side otherwise not computed.
///
/// # Errors
/// The upload's failure, or the launch's, as
/// [`fb_core_gpu::device::launch_status`] maps it; after a failed launch the
/// cells are leaked with the upload's `Pending`.
///
/// # Panics
/// If a cell's bra record range is not inside `[0, n_rec]`, its aux record
/// range not inside `[0, n_aux_rec]`, or a shell's spherical block not
/// inside `x`'s `n_ao` or `n_blk`, or cut by the window `rows`, naming the
/// kernel and the cell, before anything is enqueued.
#[expect(clippy::too_many_arguments, reason = "the kernel's arguments")]
#[requires(
    le!(1, n_rec) && fits_i32!(n_rec),
    "fb_three_center_derivative_class: n_rec is a positive i32"
)]
#[requires(
    le!(RECORD_F64_FIELDS * n_rec, records.len()),
    "fb_three_center_derivative_class: records holds 13 fields of n_rec"
)]
#[requires(
    le!(1, n_aux_rec) && fits_i32!(n_aux_rec),
    "fb_three_center_derivative_class: n_aux_rec is a positive i32"
)]
#[requires(
    le!(AUX_FIELDS * n_aux_rec, aux.len()),
    "fb_three_center_derivative_class: aux holds 5 fields of n_aux_rec"
)]
#[requires(
    le!(1, n_cell) && fits_i32!(n_cell),
    "fb_three_center_derivative_class: n_cell is a positive i32"
)]
#[requires(
    eq!(CELL_FIELDS * n_cell, cells.len()),
    "fb_three_center_derivative_class: cells is 7 fields of n_cell"
)]
#[requires(
    le!(cells.len(), cells_dev.len()),
    "fb_three_center_derivative_class: cells_dev holds cells"
)]
#[requires(
    lt!(rows.start, rows.end) && le!(rows.end, n_ao),
    "fb_three_center_derivative_class: rows is a window of n_ao's rows"
)]
#[requires(
    le!(1, n_blk)
        && fits_i32!(
            rows.len().checked_mul(n_ao)
                .and_then(|n| n.checked_mul(n_blk))
                .and_then(|n| n.checked_mul(3))
        ),
    "fb_three_center_derivative_class: 3 × n_row × n_ao × n_blk is a positive i32"
)]
#[requires(
    le!(3 * rows.len() * n_ao * n_blk, x.len()),
    "fb_three_center_derivative_class: x holds 3 × n_row × n_ao × n_blk"
)]
// RELEASE: the launcher refuses a class outside its table as
// FB_LAUNCH_UNSUPPORTED, enqueueing nothing.
#[debug_requires(
    0 <= la && la <= lb && lb <= FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM,
    "the bra class has a kernel"
)]
// RELEASE: as above.
#[debug_requires(
    (0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM).contains(&lp),
    "the aux momentum has a kernel"
)]
#[track_caller]
pub fn three_center_derivative_class<'s, H: HostSlice<i32>>(
    stream: &'s Stream,
    (la, lb, lp): (i32, i32, i32),
    n_rec: usize,
    records: &impl DeviceSlice<f64>,
    n_aux_rec: usize,
    aux: &impl DeviceSlice<f64>,
    n_cell: usize,
    cells: H,
    cells_dev: &mut impl DeviceSliceMut<i32>,
    (n_ao, n_blk, rows): (usize, usize, Range<usize>),
    x: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'s, H>> {
    let extents = WindowExtents {
        n_cell,
        n_rec,
        n_aux_rec,
        la,
        lb,
        lp,
        n_ao,
        n_blk,
        rows: &rows,
    };
    check_cells(&cells, &extents);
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
        reason = "three_center_derivative_class's contracts: each count is an i32"
    )]
    // SAFETY: the view's thirteen fields are runs of n_rec doubles inside
    // records, the aux records' five of n_aux_rec inside aux, and x holds
    // 3 n_row n_ao n_blk doubles, the window inside n_ao's rows (the
    // contracts, each count a positive i32 and 3 n_row n_ao n_blk one too,
    // so the casts are exact); every cell, checked
    // here and then uploaded just before on this stream from host memory
    // the upload's `Pending` holds unwritten until its wait, has its record
    // ranges inside those runs and its three spherical blocks inside x,
    // each orbital block wholly in the window or out of it, and the kernel
    // writes a side only where its block starts in the window (check_cells),
    // the only indices the kernel follows; x and cells_dev
    // have no other user until the enqueued work finishes (DeviceSliceMut's
    // promise); the view is a host value read before the call returns,
    // which only enqueues.
    let launch = || unsafe {
        fb_three_center_derivative_class(
            stream.raw(),
            &view,
            lp,
            n_aux_rec as i32,
            aux.as_ptr().on(stream),
            n_cell as i32,
            cells_dev.as_ptr().on(stream),
            n_ao as i32,
            n_blk as i32,
            rows.start as i32,
            rows.len() as i32,
            write_address(x, stream),
        )
    };
    launch_status(&format!("{KERNEL} ({la}, {lb}, {lp})"), launch)?;
    Ok(uploaded)
}

/// Returns the per-lane stack, in bytes, of the kernel that
/// [`three_center_derivative_class`] launches for class `(la, lb, lp)` on
/// device `physical`.
///
/// [`fb_three_center_derivative_stack`] reads it, and a pass orders its
/// launches by it as
/// [`three_center_gradient_stack`](crate::three_center_gradient_stack) says.
///
/// # Errors
/// A class with no kernel or the runtime's failure, as
/// [`fb_core_gpu::device::launch_status`] maps it.
#[track_caller]
pub fn three_center_derivative_stack(
    physical: i32,
    (la, lb, lp): (i32, i32, i32),
) -> Result<usize> {
    let _current = ScopedDevice::new(physical);
    let mut bytes = 0;
    // SAFETY: a host query of one kernel's attributes, writing one local.
    let query = || unsafe { fb_three_center_derivative_stack(la, lb, lp, &mut bytes) };
    launch_status(
        &format!("fb_three_center_derivative_stack ({la}, {lb}, {lp})"),
        query,
    )?;
    Ok(bytes)
}

/// What a class's cells index, which [`check_cells`] holds each cell
/// inside: the counts of the launch, the class's three momenta and the
/// window.
#[derive(Clone, Copy)]
struct WindowExtents<'r> {
    /// The cells.
    n_cell: usize,
    /// The bra records of the class.
    n_rec: usize,
    /// The aux records.
    n_aux_rec: usize,
    /// The bra shell's momentum.
    la: i32,
    /// The ket shell's.
    lb: i32,
    /// The aux shell's.
    lp: i32,
    /// The spherical AOs.
    n_ao: usize,
    /// The aux functions of the block.
    n_blk: usize,
    /// The window's rows among the AOs.
    rows: &'r Range<usize>,
}

/// Asserts that each of the `n_cell` cells in `cells` (field-major) has its
/// bra record range inside `[0, n_rec]`, its aux record range inside
/// `[0, n_aux_rec]`, and its bra, ket and aux shells' spherical blocks
/// inside `n_ao`, `n_ao` and `n_blk`, each orbital block wholly inside the
/// window `rows` or outside it: what the kernel indexes by. A
/// momentum outside the table gives the block it gives: the launcher
/// refuses that class before reading a cell.
#[track_caller]
fn check_cells(cells: &impl HostSlice<i32>, extents: &WindowExtents<'_>) {
    let WindowExtents {
        n_cell,
        n_rec,
        n_aux_rec,
        la,
        lb,
        lp,
        n_ao,
        n_blk,
        rows,
    } = *extents;
    // SAFETY: `len()` elements of host memory reached only through `cells`
    // (HostSlice's promise), borrowed shared here.
    let cells = unsafe { std::slice::from_raw_parts(cells.as_ptr(), cells.len()) };
    let field = |f: usize, k: usize| i64::from(cells[f * n_cell + k]);
    #[expect(
        clippy::cast_possible_wrap,
        reason = "each end is a count the launch's contracts hold inside an i32"
    )]
    let inside = |lo: i64, hi: i64, end: usize| 0 <= lo && lo <= hi && hi <= end as i64;
    let width = |l: i32| 2 * i64::from(l) + 1;
    #[expect(
        clippy::cast_possible_wrap,
        reason = "the launch's contracts: the window is inside n_ao, an i32"
    )]
    let (r0, r1) = (rows.start as i64, rows.end as i64);
    for k in 0..n_cell {
        let (b0, b1, p0, p1) = (field(0, k), field(1, k), field(2, k), field(3, k));
        assert!(
            inside(b0, b1, n_rec),
            "{KERNEL}: cell {k}'s bra records [{b0}, {b1}) are not inside [0, {n_rec})"
        );
        assert!(
            inside(p0, p1, n_aux_rec),
            "{KERNEL}: cell {k}'s aux records [{p0}, {p1}) are not inside [0, {n_aux_rec})"
        );
        for (f, which, l, end) in [
            (4, "bra", la, n_ao),
            (5, "ket", lb, n_ao),
            (6, "aux", lp, n_blk),
        ] {
            let off = field(f, k);
            assert!(
                inside(off, off + width(l), end),
                "{KERNEL}: cell {k}'s {which} block [{off}, {}) is not inside [0, {end})",
                off + width(l)
            );
            let end = off + width(l);
            assert!(
                f == 6 || end <= r0 || r1 <= off || (r0 <= off && end <= r1),
                "{KERNEL}: cell {k}'s {which} block [{off}, {end}) is cut by the window \
                 [{r0}, {r1})"
            );
        }
    }
}
