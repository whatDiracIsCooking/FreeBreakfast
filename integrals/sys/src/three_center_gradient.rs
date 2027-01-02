//! The gradient of the fully spherical three-center integrals on the step
//! layer: one class `(la, lb, lP)`'s share of `Σ Γ_mnP d(mn|P)/dR`, `Γ`
//! spherical on all three indices, through the workspace's
//! `ssgeri3<la, lb, lP>`, or for several densities a launch its
//! several-density form `ssgeri3_d6`, over `fb_core_gpu::device`'s stream
//! and slices ([`three_center_gradient_class`]).
//!
//! The kernel follows indices it reads from device memory: each cell's
//! record ranges, its three spherical offsets into `Γ` and its three atoms
//! into the accumulator. Those come in on the host and are uploaded by the
//! call itself, after each is checked against what it indexes
//! (`docs/gpu_layer.md`, "The safe wrapper"), so no device table a caller
//! could fill reaches the launch.

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, Pending, ScopedDevice, Stream, launch_status, part_mut,
    write_address,
};

use crate::mmd_records::{RECORD_F64_FIELDS, class_view};
use crate::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM, FB_THREE_CENTER_GRADIENT_CELL_FIELDS,
    FB_THREE_CENTER_GRADIENT_MAX_DENSITIES, fb_three_center_gradient_class,
    fb_three_center_gradient_stack,
};

/// The fields of one aux record.
const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
/// The fields of one cell.
const CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;
/// The kernel's name, which every refusal here names.
const KERNEL: &str = "fb_three_center_gradient_class";

/// Adds the share of class `(la, lb, lp)` in `Σ_mnP Γ_mnP d(mn|P)/dR` into
/// `g` on `stream`, for each of `n_dens` densities.
///
/// `g` is `n_atom × 3` at `3 A + k`, `Γ`'s `d`-th slab into `g`'s: `cells`
/// uploaded into the head of `cells_dev`, then one
/// [`fb_three_center_gradient_class`] launch, whose several-density kernel
/// forms each element's derivative sums once for every density. The upload's
/// [`Pending`] comes back, holding `cells` until its wait.
///
/// - `records` is the class's records, field-major, field `k` of record
///   `r` at `k n_rec + r`, as [`mmd_records`](crate::mmd_records) writes
///   them; all [`RECORD_F64_FIELDS`] are read (ζ, P, PA, PB, s, α, β).
/// - `aux` is the aux records, field-major, [`FB_THREE_CENTER_AUX_FIELDS`]
///   fields of `n_aux_rec`: centre, exponent and weight `c (π/α)^{3/2}`.
/// - `cells` is [`FB_THREE_CENTER_GRADIENT_CELL_FIELDS`] fields of
///   `n_cell`, field-major: each cell's bra record range among `records`,
///   its aux record range among `aux`, the first spherical function of its
///   bra, ket and aux shells, and those shells' atoms.
/// - `gamma` is `Γ`, `n_dens` slabs of `n_ao × n_ao × n_aux` in real solid
///   harmonics, density `d`'s element `(m, n, P)` at `((d n_ao + m) n_ao +
///   n) n_aux + P`: the `n_aux` rows of an aux batch, each cell's aux
///   offset relative to it; `g` the densities' `n_atom × 3` one after the
///   other.
///
/// A cell of two distinct shells stands for both orders, reading
/// `Γ_mnP + Γ_nmP`; a shell's pair with itself reads its square block once.
/// Each of the three centres is differentiated by its own rule, none
/// inferred from the others, so `g` summed over the atoms is zero only to
/// the rounding of the kernel's atomic adds. `g` is only added to: zero it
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
    "fb_three_center_gradient_class: n_rec is a positive i32"
)]
#[requires(
    le!(RECORD_F64_FIELDS * n_rec, records.len()),
    "fb_three_center_gradient_class: records holds 13 fields of n_rec"
)]
#[requires(
    le!(1, n_aux_rec) && fits_i32!(n_aux_rec),
    "fb_three_center_gradient_class: n_aux_rec is a positive i32"
)]
#[requires(
    le!(AUX_FIELDS * n_aux_rec, aux.len()),
    "fb_three_center_gradient_class: aux holds 5 fields of n_aux_rec"
)]
#[requires(
    le!(1, n_cell) && fits_i32!(n_cell),
    "fb_three_center_gradient_class: n_cell is a positive i32"
)]
#[requires(
    eq!(CELL_FIELDS * n_cell, cells.len()),
    "fb_three_center_gradient_class: cells is 10 fields of n_cell"
)]
#[requires(
    le!(cells.len(), cells_dev.len()),
    "fb_three_center_gradient_class: cells_dev holds cells"
)]
#[requires(
    le!(1, n_dens) && le!(n_dens, FB_THREE_CENTER_GRADIENT_MAX_DENSITIES as usize),
    "fb_three_center_gradient_class: n_dens is 1 to FB_THREE_CENTER_GRADIENT_MAX_DENSITIES"
)]
#[requires(
    le!(1, n_ao)
        && le!(1, n_aux)
        && fits_i32!(
            (n_ao.checked_mul(n_ao))
                .and_then(|n| n.checked_mul(n_aux))
                .and_then(|n| n.checked_mul(n_dens))
        ),
    "fb_three_center_gradient_class: n_dens × n_ao × n_ao × n_aux is a positive i32"
)]
#[requires(
    le!(n_dens * n_ao * n_ao * n_aux, gamma.len()),
    "fb_three_center_gradient_class: gamma holds n_dens × n_ao × n_ao × n_aux"
)]
#[requires(
    le!(1, n_atom) && fits_i32!(n_atom.checked_mul(3 * n_dens)),
    "fb_three_center_gradient_class: n_dens × n_atom × 3 is a positive i32"
)]
#[requires(
    le!(3 * n_atom * n_dens, g.len()),
    "fb_three_center_gradient_class: g holds n_dens × n_atom × 3"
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
pub fn three_center_gradient_class<'s, H: HostSlice<i32>>(
    stream: &'s Stream,
    (la, lb, lp): (i32, i32, i32),
    n_rec: usize,
    records: &impl DeviceSlice<f64>,
    n_aux_rec: usize,
    aux: &impl DeviceSlice<f64>,
    n_cell: usize,
    cells: H,
    cells_dev: &mut impl DeviceSliceMut<i32>,
    (n_ao, n_aux, n_atom, n_dens): (usize, usize, usize, usize),
    gamma: &impl DeviceSlice<f64>,
    g: &mut impl DeviceSliceMut<f64>,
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
        reason = "three_center_gradient_class's contracts: each count is an i32"
    )]
    // SAFETY: the view's thirteen fields are runs of n_rec doubles inside
    // records, the aux records' five of n_aux_rec inside aux, gamma holds
    // n_dens n_ao² n_aux doubles and g n_dens n_atom × 3, n_dens at most the
    // launcher's cap (the contracts, each count a positive i32 and both
    // products too, so the casts are exact); every
    // cell, checked here and then uploaded just before on this stream from
    // host memory the upload's `Pending` holds unwritten until its wait, has
    // its record ranges inside those runs, its three spherical blocks inside
    // gamma and its three atoms inside g (check_cells), the only indices the
    // kernel follows, in every density's slab; g and cells_dev have no
    // other user until the enqueued work finishes (DeviceSliceMut's
    // promise); the view is a host value read before the call returns,
    // which only enqueues.
    let launch = || unsafe {
        fb_three_center_gradient_class(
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
            n_dens as i32,
            gamma.as_ptr().on(stream),
            write_address(g, stream),
        )
    };
    launch_status(&format!("{KERNEL} ({la}, {lb}, {lp})"), launch)?;
    Ok(uploaded)
}

/// Returns the per-lane stack, in bytes, of the kernel that
/// [`three_center_gradient_class`] launches for class `(la, lb, lp)` at
/// `n_dens` densities on device `physical`.
///
/// It is what a pass orders its launches by, largest first, read by
/// [`fb_three_center_gradient_stack`], since the runtime grows the device's
/// stack at each launch past the largest so far, at a cost that rises with
/// the size (`docs/memory.md`, "Caps and margins").
///
/// # Errors
/// A class with no kernel, an `n_dens` the launcher refuses, or the runtime's failure, as
/// [`fb_core_gpu::device::launch_status`] maps it.
#[track_caller]
pub fn three_center_gradient_stack(
    physical: i32,
    (la, lb, lp): (i32, i32, i32),
    n_dens: usize,
) -> Result<usize> {
    let _current = ScopedDevice::new(physical);
    let mut bytes = 0;
    // SAFETY: a host query of one kernel's attributes, writing one local.
    let query = || unsafe {
        fb_three_center_gradient_stack(
            la,
            lb,
            lp,
            i32::try_from(n_dens).unwrap_or(i32::MAX),
            &mut bytes,
        )
    };
    launch_status(
        &format!("fb_three_center_gradient_stack ({la}, {lb}, {lp})"),
        query,
    )?;
    Ok(bytes)
}

/// What a class's cells index, which [`check_cells`] holds each cell
/// inside: the counts of the launch and the class's three momenta.
#[derive(Clone, Copy)]
pub(crate) struct CellExtents {
    /// The cells.
    pub(crate) n_cell: usize,
    /// The bra records of the class.
    pub(crate) n_rec: usize,
    /// The aux records.
    pub(crate) n_aux_rec: usize,
    /// The bra shell's momentum.
    pub(crate) la: i32,
    /// The ket shell's.
    pub(crate) lb: i32,
    /// The aux shell's.
    pub(crate) lp: i32,
    /// The spherical AOs of `Γ`.
    pub(crate) n_ao: usize,
    /// Its aux functions.
    pub(crate) n_aux: usize,
    /// The atoms of the accumulator.
    pub(crate) n_atom: usize,
}

/// Asserts that each of the `n_cell` cells in `cells` (field-major) has its
/// bra record range inside `[0, n_rec]`, its aux record range inside
/// `[0, n_aux_rec]`, its bra, ket and aux shells' spherical blocks inside
/// `n_ao`, `n_ao` and `n_aux`, and its three atoms inside `[0, n_atom)`:
/// what `kernel`, which each message names, indexes by.
///
/// A momentum outside the table gives the block it gives: the launcher
/// refuses that class before reading a cell. The second derivative's cells
/// and the third's are these
/// ([`three_center_hessian_class`](crate::three_center_hessian_class),
/// [`three_center_cubic_class`](crate::three_center_cubic_class)).
#[track_caller]
pub(crate) fn check_cells(kernel: &str, cells: &impl HostSlice<i32>, extents: &CellExtents) {
    let CellExtents {
        n_cell,
        n_rec,
        n_aux_rec,
        la,
        lb,
        lp,
        n_ao,
        n_aux,
        n_atom,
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
        reason = "the launch's contracts: n_atom is a positive i32"
    )]
    let atoms = n_atom as i64;
    for k in 0..n_cell {
        let (b0, b1, p0, p1) = (field(0, k), field(1, k), field(2, k), field(3, k));
        assert!(
            inside(b0, b1, n_rec),
            "{kernel}: cell {k}'s bra records [{b0}, {b1}) are not inside [0, {n_rec})"
        );
        assert!(
            inside(p0, p1, n_aux_rec),
            "{kernel}: cell {k}'s aux records [{p0}, {p1}) are not inside [0, {n_aux_rec})"
        );
        for (f, which, l, end) in [
            (4, "bra", la, n_ao),
            (5, "ket", lb, n_ao),
            (6, "aux", lp, n_aux),
        ] {
            let off = field(f, k);
            assert!(
                inside(off, off + width(l), end),
                "{kernel}: cell {k}'s {which} block [{off}, {}) is not inside [0, {end})",
                off + width(l)
            );
        }
        for (f, which) in [(7, "bra"), (8, "ket"), (9, "aux")] {
            let atom = field(f, k);
            assert!(
                0 <= atom && atom < atoms,
                "{kernel}: cell {k}'s {which} atom {atom} is not inside [0, {n_atom})"
            );
        }
    }
}
