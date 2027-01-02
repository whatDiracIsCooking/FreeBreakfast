//! The scatter passes on the device, one class of one pass of `G` into one
//! tile: layout A's [`xsxeri_pass`] and layout B's [`rxsxeri_pass`],
//! through `xsxeri_launch.cu`'s `fb_xsxeri_pass` and `fb_rxsxeri_pass`
//! (its header has the launches), in the shape of
//! `fb_integrals_sys::conventional_eri_pass`: the pair, task and role
//! tables handed in on the host, each index checked inside what it
//! indexes and uploaded by the call before the launch. The kernel follows
//! the packed pair index to its stores, so it is a [`PairIndex`], which
//! only [`pair_index`] writes (`fb_integrals_sys::PairIndex` keeps its
//! device slice private).

use std::ptr::null;

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Pending, ScopedDevice, Stream,
    launch_status, part_mut, write_address,
};
use fb_integrals_sys::{
    Pass, RECORD_F64_FIELDS, fb_launch_status, fb_primitive_pair_class_view, wwr_stream,
};

use crate::cuts::{Layout, Tile, tri};
use crate::records::PAIR_FIELDS;
use crate::tasks::{ROLE_FIELDS, TASK_FIELDS};

/// The largest momentum of a shell with a kernel, f (`FB_XSXERI_MAX_MOMENTUM`).
pub const MAX_MOMENTUM: i32 = 3;
/// The values an element of a layout A tile holds: four slots, three
/// directions each (`FB_XSXERI_VALUES`); layout B's are
/// [`Layout::Square`]'s `values()` (`FB_RXSXERI_VALUES`).
pub const VALUES: usize = 12;

unsafe extern "C" {
    /// `xsxeri_launch.h`.
    fn fb_xsxeri_pass(
        stream: wwr_stream,
        bra: *const fb_primitive_pair_class_view,
        ket: *const fb_primitive_pair_class_view,
        n_bpair: i32,
        bra_pairs: *const i32,
        n_kpair: i32,
        ket_pairs: *const i32,
        n_task: i32,
        tasks: *const i32,
        roles: *const i32,
        n_ao: i32,
        pidx: *const i32,
        row0: i32,
        n_row: i32,
        col0: i32,
        n_col: i32,
        scale: f64,
        out: *mut f64,
    ) -> fb_launch_status;
    /// `xsxeri_launch.h`.
    fn fb_rxsxeri_pass(
        stream: wwr_stream,
        bra: *const fb_primitive_pair_class_view,
        ket: *const fb_primitive_pair_class_view,
        n_bpair: i32,
        bra_pairs: *const i32,
        n_kpair: i32,
        ket_pairs: *const i32,
        n_task: i32,
        tasks: *const i32,
        roles: *const i32,
        n_ao: i32,
        pidx: *const i32,
        row0: i32,
        n_row: i32,
        col0: i32,
        n_col: i32,
        scale: f64,
        out: *mut f64,
    ) -> fb_launch_status;
}

/// The packed pair index on the device, as [`pair_index`] wrote and
/// uploaded it, with the stream every launch through it is enqueued on.
///
/// Only [`pair_index`] makes one, its fields private:
///
/// ```compile_fail,E0451
/// use fb_core_gpu::budget::DeviceTenant;
/// use fb_core_gpu::device::Stream;
/// use fb_full_eri_gradient::launch::PairIndex;
///
/// fn forge<'s>(stream: &'s Stream, dev: DeviceTenant<i32>) -> PairIndex<'s, DeviceTenant<i32>> {
///     PairIndex { stream, dev, n_ao: 1 }
/// }
/// ```
pub struct PairIndex<'s, D> {
    stream: &'s Stream,
    dev: D,
    n_ao: usize,
}

impl<D> PairIndex<'_, D> {
    /// The packed pairs, `n_ao (n_ao + 1) / 2`.
    #[must_use]
    pub fn n_pp(&self) -> usize {
        tri(self.n_ao)
    }
}

/// The packed pair index of `n_ao` spherical AOs, element `m n_ao + n`
/// holding `pidx(m, n)`, written into the head of `host` and uploaded into
/// the head of `dev` on `stream`: `fb_integrals_sys::pair_index`'s.
///
/// # Errors
/// The upload's failure.
#[requires(
    le!(1, n_ao) && fits_i32!(n_ao.checked_add(1).and_then(|n| n.checked_mul(n_ao))),
    "fb_xsxeri_pass: n_ao (n_ao + 1) is a positive i32"
)]
#[requires(le!(n_ao * n_ao, host.len()), "fb_xsxeri_pass: host holds n_ao² indices")]
#[requires(le!(n_ao * n_ao, dev.len()), "fb_xsxeri_pass: dev holds n_ao² indices")]
#[track_caller]
pub fn pair_index<'s, H: HostSliceMut<i32>, D: DeviceSliceMut<i32>>(
    stream: &'s Stream,
    n_ao: usize,
    mut host: H,
    mut dev: D,
) -> Result<(PairIndex<'s, D>, Pending<'s, H>)> {
    {
        // SAFETY: `len()` elements of host memory reached only through
        // `host` (HostSlice's promise), borrowed mutably for this block.
        let h = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr(), host.len()) };
        for m in 0..n_ao {
            for n in 0..n_ao {
                // Below n_ao (n_ao + 1) / 2, an i32 by the contract.
                h[m * n_ao + n] = (tri(m.max(n)) + m.min(n)) as i32;
            }
        }
    }
    let uploaded = stream.upload(&mut part_mut(&mut dev, 0, n_ao * n_ao), host)?;
    Ok((PairIndex { stream, dev, n_ao }, uploaded))
}

/// Class `(la, lb | lc, ld)` of `pass` into `tile` of layout A: `tables`
/// uploaded into the head of `tables_dev`, then one `fb_xsxeri_pass`
/// launch, both on the stream `pidx` was uploaded on. The upload's
/// [`Pending`] comes back, holding `tables` until its wait.
///
/// - `bra` and `ket` are each class's `n_rec` records, field-major, as
///   `fb_integrals_sys::mmd_records` writes them; their first thirteen
///   fields (zeta, P, PA, PB, s and the two exponents) are read.
/// - `tables` is the bra pairs' table, the ket pairs' and the tasks, as
///   `fb_integrals_sys::conventional_eri_pass` takes them:
///   [`PAIR_FIELDS`] fields of `n_bpair`, as many of `n_kpair`, then the
///   two index fields of `n_task`, field-major, and [`ROLE_FIELDS`] roles
///   a task ([`ClassPairTasks::fields`](crate::tasks::ClassPairTasks::fields)).
/// - `out` is the tile's [`VALUES`] rectangles, slot-major then direction,
///   each `rows × cols` row-major.
///
/// Each element a task owns adds `pass.scale` times its derivatives
/// atomically, so `out` is zeroed before the tile's first pass; nothing
/// outside the tile is written, and on a diagonal tile the l and s
/// rectangles are left.
///
/// # Errors
/// The upload's failure, or the launch's, as
/// [`fb_core_gpu::device::launch_status`] maps it (a thread count past
/// `i32` among them).
///
/// # Panics
/// If a pair's record range is not inside its class's records or a shell's
/// block not inside `n_ao`, a task names a pair outside its table, or a
/// task's roles are not a permutation of `0..4` and a `diag` of 0 or 1,
/// naming the launcher and the entry, before anything is enqueued.
#[allow(clippy::too_many_arguments, reason = "the kernel's arguments")]
#[requires(
    le!(1, n_brec) && fits_i32!(n_brec),
    "fb_xsxeri_pass: the bra's n_rec is a positive i32"
)]
#[requires(
    le!(RECORD_F64_FIELDS * n_brec, bra.len()),
    "fb_xsxeri_pass: the bra records hold 13 fields of n_rec"
)]
#[requires(
    le!(1, n_krec) && fits_i32!(n_krec),
    "fb_xsxeri_pass: the ket's n_rec is a positive i32"
)]
#[requires(
    le!(RECORD_F64_FIELDS * n_krec, ket.len()),
    "fb_xsxeri_pass: the ket records hold 13 fields of n_rec"
)]
#[requires(
    le!(1, n_bpair) && fits_i32!(n_bpair) && le!(1, n_kpair) && fits_i32!(n_kpair),
    "fb_xsxeri_pass: each pair count is a positive i32"
)]
#[requires(
    le!(1, n_task) && fits_i32!(n_task),
    "fb_xsxeri_pass: n_task is a positive i32"
)]
#[requires(
    eq!(
        PAIR_FIELDS * (n_bpair + n_kpair) + (TASK_FIELDS + ROLE_FIELDS) * n_task,
        tables.len()
    ),
    "fb_xsxeri_pass: tables is the two pair tables, the tasks and their roles"
)]
#[requires(
    le!(tables.len(), tables_dev.len()),
    "fb_xsxeri_pass: tables_dev holds tables"
)]
#[requires(
    lt!(tile.rows.start, tile.rows.end) && lt!(tile.cols.start, tile.cols.end),
    "fb_xsxeri_pass: the tile has rows and columns"
)]
#[requires(
    le!(tile.rows.end, pidx.n_pp()) && le!(tile.cols.end, pidx.n_pp()),
    "fb_xsxeri_pass: the tile is inside the packed pairs"
)]
#[requires(
    fits_i32!(tile.elements().checked_mul(VALUES)),
    "fb_xsxeri_pass: the tile's 12 rows × cols is an i32"
)]
#[requires(
    le!(VALUES * tile.elements(), out.len()),
    "fb_xsxeri_pass: out holds the tile's 12 rows × cols"
)]
// RELEASE: the launcher refuses a class outside its table as
// FB_LAUNCH_UNSUPPORTED, enqueueing nothing.
#[debug_requires(
    0 <= la && la <= lb && lb <= MAX_MOMENTUM && 0 <= lc && lc <= ld && ld <= MAX_MOMENTUM,
    "both pair classes have a kernel"
)]
#[track_caller]
pub fn xsxeri_pass<'s, H: HostSlice<i32>, D: DeviceSlice<i32>>(
    pidx: &PairIndex<'s, D>,
    pass: Pass,
    (la, lb, lc, ld): (i32, i32, i32, i32),
    (n_brec, bra): (usize, &impl DeviceSlice<f64>),
    (n_krec, ket): (usize, &impl DeviceSlice<f64>),
    (n_bpair, n_kpair, n_task): (usize, usize, usize),
    tables: H,
    tables_dev: &mut impl DeviceSliceMut<i32>,
    tile: &Tile,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'s, H>> {
    scatter_pass(
        Layout::Triangle,
        pidx,
        pass,
        (la, lb, lc, ld),
        (n_brec, bra),
        (n_krec, ket),
        (n_bpair, n_kpair, n_task),
        tables,
        tables_dev,
        tile,
        out,
    )
}

/// [`xsxeri_pass`] in layout B, through `fb_rxsxeri_pass`: the tile
/// anywhere in the whole `n_pp × n_pp`, above the diagonal too, and `out`
/// its 6 rectangles, `M^m`'s three directions then `M^n`'s, each
/// `rows × cols` row-major. Each element a task owns adds at
/// `(pidx(m, n), pidx(l, s))` as its roles name them
/// ([`Task::targets`](crate::tasks::Task::targets)), and nowhere outside
/// the tile; `diag` is not read.
///
/// # Errors
/// As [`xsxeri_pass`].
///
/// # Panics
/// As [`xsxeri_pass`], naming `fb_rxsxeri_pass`.
#[allow(clippy::too_many_arguments, reason = "the kernel's arguments")]
#[requires(
    le!(1, n_brec) && fits_i32!(n_brec),
    "fb_rxsxeri_pass: the bra's n_rec is a positive i32"
)]
#[requires(
    le!(RECORD_F64_FIELDS * n_brec, bra.len()),
    "fb_rxsxeri_pass: the bra records hold 13 fields of n_rec"
)]
#[requires(
    le!(1, n_krec) && fits_i32!(n_krec),
    "fb_rxsxeri_pass: the ket's n_rec is a positive i32"
)]
#[requires(
    le!(RECORD_F64_FIELDS * n_krec, ket.len()),
    "fb_rxsxeri_pass: the ket records hold 13 fields of n_rec"
)]
#[requires(
    le!(1, n_bpair) && fits_i32!(n_bpair) && le!(1, n_kpair) && fits_i32!(n_kpair),
    "fb_rxsxeri_pass: each pair count is a positive i32"
)]
#[requires(
    le!(1, n_task) && fits_i32!(n_task),
    "fb_rxsxeri_pass: n_task is a positive i32"
)]
#[requires(
    eq!(
        PAIR_FIELDS * (n_bpair + n_kpair) + (TASK_FIELDS + ROLE_FIELDS) * n_task,
        tables.len()
    ),
    "fb_rxsxeri_pass: tables is the two pair tables, the tasks and their roles"
)]
#[requires(
    le!(tables.len(), tables_dev.len()),
    "fb_rxsxeri_pass: tables_dev holds tables"
)]
#[requires(
    lt!(tile.rows.start, tile.rows.end) && lt!(tile.cols.start, tile.cols.end),
    "fb_rxsxeri_pass: the tile has rows and columns"
)]
#[requires(
    le!(tile.rows.end, pidx.n_pp()) && le!(tile.cols.end, pidx.n_pp()),
    "fb_rxsxeri_pass: the tile is inside the packed pairs"
)]
#[requires(
    fits_i32!(tile.elements().checked_mul(Layout::Square.values())),
    "fb_rxsxeri_pass: the tile's 6 rows × cols is an i32"
)]
#[requires(
    le!(Layout::Square.values() * tile.elements(), out.len()),
    "fb_rxsxeri_pass: out holds the tile's 6 rows × cols"
)]
// RELEASE: the launcher refuses a class outside its table as
// FB_LAUNCH_UNSUPPORTED, enqueueing nothing.
#[debug_requires(
    0 <= la && la <= lb && lb <= MAX_MOMENTUM && 0 <= lc && lc <= ld && ld <= MAX_MOMENTUM,
    "both pair classes have a kernel"
)]
#[track_caller]
pub fn rxsxeri_pass<'s, H: HostSlice<i32>, D: DeviceSlice<i32>>(
    pidx: &PairIndex<'s, D>,
    pass: Pass,
    (la, lb, lc, ld): (i32, i32, i32, i32),
    (n_brec, bra): (usize, &impl DeviceSlice<f64>),
    (n_krec, ket): (usize, &impl DeviceSlice<f64>),
    (n_bpair, n_kpair, n_task): (usize, usize, usize),
    tables: H,
    tables_dev: &mut impl DeviceSliceMut<i32>,
    tile: &Tile,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'s, H>> {
    scatter_pass(
        Layout::Square,
        pidx,
        pass,
        (la, lb, lc, ld),
        (n_brec, bra),
        (n_krec, ket),
        (n_bpair, n_kpair, n_task),
        tables,
        tables_dev,
        tile,
        out,
    )
}

/// Either pass's body in `layout`, its arguments checked by the caller's
/// contracts but for the tables, checked here.
#[allow(clippy::too_many_arguments, reason = "the kernel's arguments")]
#[track_caller]
fn scatter_pass<'s, H: HostSlice<i32>, D: DeviceSlice<i32>>(
    layout: Layout,
    pidx: &PairIndex<'s, D>,
    pass: Pass,
    (la, lb, lc, ld): (i32, i32, i32, i32),
    (n_brec, bra): (usize, &impl DeviceSlice<f64>),
    (n_krec, ket): (usize, &impl DeviceSlice<f64>),
    (n_bpair, n_kpair, n_task): (usize, usize, usize),
    tables: H,
    tables_dev: &mut impl DeviceSliceMut<i32>,
    tile: &Tile,
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'s, H>> {
    // The two entries' fn items meet in one pointer type.
    let entry = match layout {
        Layout::Triangle => fb_xsxeri_pass,
        Layout::Square => fb_rxsxeri_pass,
    };
    let kernel = match layout {
        Layout::Triangle => "fb_xsxeri_pass",
        Layout::Square => "fb_rxsxeri_pass",
    };
    let (stream, n_ao) = (pidx.stream, pidx.n_ao);
    {
        // SAFETY: `len()` elements of host memory reached only through
        // `tables` (HostSlice's promise), borrowed shared for this block.
        let t = unsafe { std::slice::from_raw_parts(tables.as_ptr(), tables.len()) };
        let (b, rest) = t.split_at(PAIR_FIELDS * n_bpair);
        let (k, rest) = rest.split_at(PAIR_FIELDS * n_kpair);
        let (tasks, roles) = rest.split_at(TASK_FIELDS * n_task);
        check_pairs(kernel, "bra", b, (la, lb), n_brec, n_ao);
        check_pairs(kernel, "ket", k, (lc, ld), n_krec, n_ao);
        check_tasks(kernel, tasks, n_bpair, n_kpair);
        check_roles(kernel, roles);
    }
    let len = tables.len();
    let uploaded = stream.upload(&mut part_mut(tables_dev, 0, len), tables)?;
    let bra_view = view(stream, (la, lb), n_brec, bra);
    let ket_view = view(stream, (lc, ld), n_krec, ket);
    let t = tables_dev.as_ptr().on(stream);
    let _current = ScopedDevice::new(stream.physical());
    // SAFETY: each view's thirteen fields are runs of n_rec doubles inside
    // its records (the contracts, each count a positive i32, so the casts
    // are exact); every pair, checked here and then uploaded just before on
    // this stream from host memory the upload's `Pending` holds unwritten
    // until its wait, has its record range inside its class's records and
    // its two shells' blocks inside n_ao (check_pairs), every task its
    // pairs inside their tables (check_tasks), and every task's roles a
    // permutation of the block positions, so each of the target's four
    // indices is one of the element's four functions, inside n_ao, and each
    // slot one of the four (check_roles); pidx is the n_ao² indices
    // pair_index wrote below n_pp and uploaded on this stream into device
    // bytes the PairIndex alone holds; every store is guarded inside the
    // tile's rows and columns, so it lands inside the layout's values()
    // rows × cols, an i32, which out holds (the callers' contracts); out
    // and tables_dev have no other user until the enqueued work finishes
    // (DeviceSliceMut's promise); the views are host values read before the call returns,
    // which only enqueues.
    let launch = || unsafe {
        entry(
            stream.raw(),
            &bra_view,
            &ket_view,
            n_bpair as i32,
            t,
            n_kpair as i32,
            t.wrapping_add(PAIR_FIELDS * n_bpair),
            n_task as i32,
            t.wrapping_add(PAIR_FIELDS * (n_bpair + n_kpair)),
            t.wrapping_add(PAIR_FIELDS * (n_bpair + n_kpair) + TASK_FIELDS * n_task),
            n_ao as i32,
            pidx.dev.as_ptr().on(stream),
            tile.rows.start as i32,
            tile.rows.len() as i32,
            tile.cols.start as i32,
            tile.cols.len() as i32,
            pass.scale,
            write_address(out, stream),
        )
    };
    launch_status(&format!("{kernel} ({la}, {lb} | {lc}, {ld})"), launch)?;
    Ok(uploaded)
}

/// Class `(la, lb)`'s view of `n_rec` records laid out as `mmd_records`
/// writes them, field `k` of record `r` at `k n_rec + r`: its first
/// thirteen fields pointed into `records`, every other pointer null. The
/// pointers are formed, never read, here.
fn view(
    stream: &Stream,
    (la, lb): (i32, i32),
    n_rec: usize,
    records: &impl DeviceSlice<f64>,
) -> fb_primitive_pair_class_view {
    let rec = records.as_ptr().on(stream);
    let field = |k: usize| rec.wrapping_add(k * n_rec);
    fb_primitive_pair_class_view {
        la,
        lb,
        n_rec: n_rec as i32,
        zeta: field(0),
        p_x: field(1),
        p_y: field(2),
        p_z: field(3),
        pa_x: field(4),
        pa_y: field(5),
        pa_z: field(6),
        pb_x: field(7),
        pb_y: field(8),
        pb_z: field(9),
        s: field(10),
        ea: field(11),
        eb: field(12),
        bound: null(),
        bound_ab: null(),
        bound_ba: null(),
        off_a: null(),
        off_b: null(),
        rank_a: null(),
        rank_b: null(),
    }
}

/// Asserts that each pair of `side`'s table (field-major) has its record
/// range inside `[0, n_rec]` and its two shells' spherical blocks, of `la`
/// and `lb`, inside `[0, n_ao)`: what the kernel indexes by.
#[track_caller]
fn check_pairs(
    kernel: &str,
    side: &str,
    table: &[i32],
    (la, lb): (i32, i32),
    n_rec: usize,
    n_ao: usize,
) {
    let n = table.len() / PAIR_FIELDS;
    let field = |f: usize, k: usize| i64::from(table[f * n + k]);
    let inside = |lo: i64, hi: i64, end: usize| 0 <= lo && lo <= hi && hi <= end as i64;
    for k in 0..n {
        let (r0, r1, a, b) = (field(0, k), field(1, k), field(2, k), field(3, k));
        assert!(
            inside(r0, r1, n_rec),
            "{kernel}: {side} pair {k}'s records [{r0}, {r1}) are not inside [0, {n_rec})"
        );
        for (off, l) in [(a, la), (b, lb)] {
            let to = off + 2 * i64::from(l) + 1;
            assert!(
                inside(off, to, n_ao),
                "{kernel}: {side} pair {k}'s shell [{off}, {to}) is not inside {n_ao} AOs"
            );
        }
    }
}

/// Asserts that each task (field-major) names a bra pair inside
/// `[0, n_bpair)` and a ket pair inside `[0, n_kpair)`.
#[track_caller]
fn check_tasks(kernel: &str, tasks: &[i32], n_bpair: usize, n_kpair: usize) {
    let n = tasks.len() / TASK_FIELDS;
    let below = |i: i32, n: usize| usize::try_from(i).is_ok_and(|i| i < n);
    for k in 0..n {
        let (b, kt) = (tasks[k], tasks[n + k]);
        assert!(
            below(b, n_bpair) && below(kt, n_kpair),
            "{kernel}: task {k} names pairs ({b}, {kt}), outside {n_bpair} and {n_kpair}"
        );
    }
}

/// Asserts that each task's roles (task-major) are a permutation of the
/// block positions `0..4` and a `diag` of 0 or 1: the kernel selects the
/// target's four indices, and the slot each derivative goes to, by them.
#[track_caller]
fn check_roles(kernel: &str, roles: &[i32]) {
    for (k, r) in roles.as_chunks::<ROLE_FIELDS>().0.iter().enumerate() {
        let mut seen = [false; 4];
        for &p in &r[..4] {
            if let Ok(p) = usize::try_from(p)
                && p < 4
            {
                seen[p] = true;
            }
        }
        assert!(
            seen.iter().all(|&s| s) && (0..2).contains(&r[4]),
            "{kernel}: task {k}'s roles {r:?} are not a permutation of 0..4 and a diag of 0 or 1"
        );
    }
}
