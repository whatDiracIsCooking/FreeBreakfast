//! The conventional ERI on the step layer: one class of the full
//! four-index `(mn|ls)`, spherical on all four indices, into a row batch
//! of the packed lower triangle, through FelizJueves's `seri<la, lb, lc,
//! ld>` (#768, #770), over `fb_core_gpu::device`'s stream and slices
//! (`docs/conventional_eri.md`, "The packing", "The layout").
//!
//! - [`pair_index`] writes `pidx(m, n) = m (m + 1) / 2 + n` (symmetric) for
//!   every `m, n < n_ao` and uploads it, into a [`PairIndex`] whose fields
//!   are private: the kernel follows it to its stores, so no table a caller
//!   fills reaches a launch.
//! - [`row_tasks`] is the staging: the tasks of a class pair whose elements
//!   lie in a row batch of whole shell row blocks, each unordered pair of
//!   shell pairs once, so every element of the batch has one owner.
//! - [`conventional_eri_class`] launches one class into a batch: its pair
//!   and task tables handed in on the host, each index checked inside what
//!   it indexes and uploaded by the call itself before the launch
//!   (`docs/gpu_layer.md`, "The safe wrapper").
//!
//! A batch `[start, end)` is the dense `(end − start) × end` rectangle,
//! element `(r, c)`, `c <= r`, at `(r − start) end + c`; the upper half of
//! its diagonal square is neither written nor read. Its element count is
//! a contract within `i32`, so no index reaches `n_pp²`.

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Pending, ScopedDevice, Stream,
    launch_status, part_mut,
};

use crate::mmd_records::{VIEW_FIELDS, class_view};
use crate::{
    FB_CONVENTIONAL_MAX_MOMENTUM, FB_CONVENTIONAL_PAIR_FIELDS, FB_CONVENTIONAL_TASK_FIELDS,
    fb_conventional_eri_class,
};

/// The fields of one shell pair.
const PAIR_FIELDS: usize = FB_CONVENTIONAL_PAIR_FIELDS as usize;
/// The fields of one task.
const TASK_FIELDS: usize = FB_CONVENTIONAL_TASK_FIELDS as usize;
/// The kernel's name, which every refusal here names.
const KERNEL: &str = "fb_conventional_eri_class";

/// `n (n + 1) / 2`, the packed pairs of `n` functions, or the first row
/// of AO `n`'s row block.
const fn tri(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The packed pair index on the device, as [`pair_index`] wrote and
/// uploaded it: the device slice is held here by value, so no one else
/// writes it while [`conventional_eri_class`] trusts it, and so is the
/// stream the upload went on, the one every launch through it is enqueued
/// on.
///
/// Only [`pair_index`] makes one, its fields private:
///
/// ```compile_fail,E0451
/// use fb_core_gpu::budget::DeviceTenant;
/// use fb_core_gpu::device::Stream;
/// use fb_integrals_sys::PairIndex;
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
    /// The spherical AOs the index numbers the pairs of.
    #[must_use]
    pub fn n_ao(&self) -> usize {
        self.n_ao
    }

    /// The packed pairs, `n_ao (n_ao + 1) / 2`: the rows of the triangle.
    #[must_use]
    pub fn n_pp(&self) -> usize {
        tri(self.n_ao)
    }
}

/// The packed pair index of `n_ao` spherical AOs, element `m n_ao + n`
/// holding `pidx(m, n)`, written into the head of `host` and uploaded into
/// the head of `dev` on `stream`. The [`PairIndex`] keeps `dev` and
/// `stream`; the upload's [`Pending`] holds `host` until its wait.
///
/// # Errors
/// The upload's failure.
#[requires(
    le!(1, n_ao) && fits_i32!(n_ao.checked_add(1).and_then(|n| n.checked_mul(n_ao))),
    "fb_conventional_eri_class: n_ao (n_ao + 1) is a positive i32"
)]
#[requires(
    le!(n_ao * n_ao, host.len()),
    "fb_conventional_eri_class: host holds n_ao² indices"
)]
#[requires(
    le!(n_ao * n_ao, dev.len()),
    "fb_conventional_eri_class: dev holds n_ao² indices"
)]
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

/// The tasks of class `(la, lb | lc, ld)` whose elements lie in the row
/// batch `[start, end)`, written field-major into the head of `out`, the
/// bra pairs' indices then the ket pairs' ([`FB_CONVENTIONAL_TASK_FIELDS`]
/// fields of the count returned).
///
/// `bra_pairs` and `ket_pairs` are the class's pair tables as
/// [`conventional_eri_class`] takes them, [`FB_CONVENTIONAL_PAIR_FIELDS`]
/// fields each, field-major; a pair class's table names each unordered
/// shell pair once. The tasks are every bra pair against every ket pair,
/// or, when the bra's pair class is the ket's (the two tables the same),
/// each ket pair at or before the bra pair, so each unordered pair of
/// shell pairs is named once. A task's elements all lie in the row block
/// of its four shells' last, the one with the largest first AO, so it is
/// in the batch exactly when that shell is.
///
/// # Panics
/// If `start` or `end` is not the first row of an AO's row block, a
/// shell of a pair straddles the batch's first or last AO, or `out` holds
/// fewer than twice the tasks, naming the kernel.
#[requires(lt!(start, end), "fb_conventional_eri_class: the batch has rows")]
#[requires(
    eq!(0, bra_pairs.len() % PAIR_FIELDS) && eq!(0, ket_pairs.len() % PAIR_FIELDS),
    "fb_conventional_eri_class: a pair table is whole pairs"
)]
#[debug_requires(
    (la, lb) != (lc, ld) || bra_pairs == ket_pairs,
    "a pair class's one table on both sides"
)]
#[track_caller]
pub fn row_tasks(
    (la, lb, lc, ld): (i32, i32, i32, i32),
    bra_pairs: &[i32],
    ket_pairs: &[i32],
    (start, end): (usize, usize),
    out: &mut [i32],
) -> usize {
    let first_ao = |row: usize| {
        let ao = ((8 * row + 1).isqrt() - 1) / 2;
        assert!(
            tri(ao) == row,
            "{KERNEL}: row {row} is not the first of an AO's row block"
        );
        ao as i64
    };
    let (ao0, ao1) = (first_ao(start), first_ao(end));
    // Each pair's two shells, of l0 and l1, whole on one side of each cut.
    let whole = |table: &[i32], (l0, l1): (i32, i32)| {
        let n = table.len() / PAIR_FIELDS;
        for k in 0..n {
            for (f, l) in [(2, l0), (3, l1)] {
                let (off, to) = (i64::from(table[f * n + k]), 2 * i64::from(l) + 1);
                for cut in [ao0, ao1] {
                    assert!(
                        cut <= off || off + to <= cut,
                        "{KERNEL}: the shell at AO {off} straddles the batch's cut at AO {cut}"
                    );
                }
            }
        }
    };
    whole(bra_pairs, (la, lb));
    whole(ket_pairs, (lc, ld));
    // A pair's last shell's first AO.
    let last = |table: &[i32], k: usize| {
        let n = table.len() / PAIR_FIELDS;
        i64::from(table[2 * n + k].max(table[3 * n + k]))
    };
    let (n_bra, n_ket) = (bra_pairs.len() / PAIR_FIELDS, ket_pairs.len() / PAIR_FIELDS);
    let same = (la, lb) == (lc, ld);
    let kept = |i: usize, j: usize| {
        let top = last(bra_pairs, i).max(last(ket_pairs, j));
        (!same || j <= i) && ao0 <= top && top < ao1
    };
    let n_task = (0..n_bra)
        .map(|i| (0..n_ket).filter(|&j| kept(i, j)).count())
        .sum::<usize>();
    assert!(
        TASK_FIELDS * n_task <= out.len(),
        "{KERNEL}: out holds {} of the {n_task} tasks' {} indices",
        out.len(),
        TASK_FIELDS * n_task
    );
    let mut t = 0;
    for i in 0..n_bra {
        for j in (0..n_ket).filter(|&j| kept(i, j)) {
            // Pair indices below a table's length, an i32 by the launch's
            // contracts.
            out[t] = i as i32;
            out[n_task + t] = j as i32;
            t += 1;
        }
    }
    n_task
}

/// Class `(la, lb | lc, ld)` of the packed `(mn|ls)`, every index a real
/// solid harmonic, into the row batch `[start, end)`: `tables` uploaded
/// into the head of `tables_dev`, then one [`fb_conventional_eri_class`]
/// launch, both on the stream `pidx` was uploaded on. The upload's
/// [`Pending`] comes back, holding `tables` until its wait.
///
/// - `bra` and `ket` are each class's `n_rec` records and their slice,
///   field-major, as `fb_mmd_records` writes them; the first eleven fields
///   (zeta, P, PA, PB, s) are read.
/// - `tables` is the bra pairs' table, the ket pairs' and the tasks, one
///   after the other: [`FB_CONVENTIONAL_PAIR_FIELDS`] fields of `n_bpair`
///   (each pair's record range among the bra records and its two shells'
///   first spherical AOs, the shell of `la` first), as many of `n_kpair`
///   over the ket, and [`FB_CONVENTIONAL_TASK_FIELDS`] of `n_task`, as
///   [`row_tasks`] writes them.
/// - `eri` is the batch's rectangle, `(end − start) × end` doubles.
///
/// Every element of the batch a task owns is a plain store; elements no
/// task owns, and the rows of a task outside the batch, are untouched, so
/// a batch is zeroed first and classes launched into it need no ordering.
///
/// # Errors
/// The upload's failure, or the launch's, as
/// [`fb_core_gpu::device::launch_status`] maps it (a thread count past
/// `i32` among them); after a failed launch the tables are leaked with the
/// upload's `Pending`.
///
/// # Panics
/// If a pair's record range is not inside its class's records or a shell's
/// block not inside `n_ao`, or a task names a pair outside its table,
/// naming the kernel and the entry, before anything is enqueued.
#[allow(clippy::too_many_arguments, reason = "the kernel's arguments")]
#[requires(
    le!(1, n_brec) && fits_i32!(n_brec),
    "fb_conventional_eri_class: the bra's n_rec is a positive i32"
)]
#[requires(
    le!(VIEW_FIELDS * n_brec, bra.len()),
    "fb_conventional_eri_class: the bra records hold 11 fields of n_rec"
)]
#[requires(
    le!(1, n_krec) && fits_i32!(n_krec),
    "fb_conventional_eri_class: the ket's n_rec is a positive i32"
)]
#[requires(
    le!(VIEW_FIELDS * n_krec, ket.len()),
    "fb_conventional_eri_class: the ket records hold 11 fields of n_rec"
)]
#[requires(
    le!(1, n_bpair) && fits_i32!(n_bpair) && le!(1, n_kpair) && fits_i32!(n_kpair),
    "fb_conventional_eri_class: each pair count is a positive i32"
)]
#[requires(
    le!(1, n_task) && fits_i32!(n_task),
    "fb_conventional_eri_class: n_task is a positive i32"
)]
#[requires(
    eq!(PAIR_FIELDS * (n_bpair + n_kpair) + TASK_FIELDS * n_task, tables.len()),
    "fb_conventional_eri_class: tables is the two pair tables and the tasks"
)]
#[requires(
    le!(tables.len(), tables_dev.len()),
    "fb_conventional_eri_class: tables_dev holds tables"
)]
#[requires(lt!(start, end), "fb_conventional_eri_class: the batch has rows")]
#[requires(
    le!(end, pidx.n_pp()),
    "fb_conventional_eri_class: the batch is inside the triangle"
)]
#[requires(
    fits_i32!((end - start).checked_mul(end)),
    "fb_conventional_eri_class: the batch's (end − start) × end is an i32"
)]
#[requires(
    le!((end - start) * end, eri.len()),
    "fb_conventional_eri_class: eri holds the batch's (end − start) × end"
)]
// RELEASE: the launcher refuses a class outside its table as
// FB_LAUNCH_UNSUPPORTED, enqueueing nothing.
#[debug_requires(
    0 <= la && la <= lb && lb <= FB_CONVENTIONAL_MAX_MOMENTUM
        && 0 <= lc && lc <= ld && ld <= FB_CONVENTIONAL_MAX_MOMENTUM,
    "both pair classes have a kernel"
)]
#[track_caller]
pub fn conventional_eri_class<'s, H: HostSlice<i32>, D: DeviceSlice<i32>>(
    pidx: &PairIndex<'s, D>,
    (la, lb, lc, ld): (i32, i32, i32, i32),
    (n_brec, bra): (usize, &impl DeviceSlice<f64>),
    (n_krec, ket): (usize, &impl DeviceSlice<f64>),
    (n_bpair, n_kpair, n_task): (usize, usize, usize),
    tables: H,
    tables_dev: &mut impl DeviceSliceMut<i32>,
    (start, end): (usize, usize),
    eri: &mut impl DeviceSliceMut<f64>,
) -> Result<Pending<'s, H>> {
    let (stream, n_ao) = (pidx.stream, pidx.n_ao);
    {
        // SAFETY: `len()` elements of host memory reached only through
        // `tables` (HostSlice's promise), borrowed shared for this block.
        let t = unsafe { std::slice::from_raw_parts(tables.as_ptr(), tables.len()) };
        let (b, rest) = t.split_at(PAIR_FIELDS * n_bpair);
        let (k, tasks) = rest.split_at(PAIR_FIELDS * n_kpair);
        check_pairs("bra", b, (la, lb), n_brec, n_ao);
        check_pairs("ket", k, (lc, ld), n_krec, n_ao);
        check_tasks(tasks, n_bpair, n_kpair);
    }
    let len = tables.len();
    let uploaded = stream.upload(&mut part_mut(tables_dev, 0, len), tables)?;
    let bra_view = class_view((la, lb), n_brec, bra);
    let ket_view = class_view((lc, ld), n_krec, ket);
    let t = tables_dev.as_ptr();
    let _current = ScopedDevice::new(stream.physical());
    // SAFETY: each view's eleven fields are runs of n_rec doubles inside its
    // records (the contracts, each count a positive i32, so the casts are
    // exact); every pair, checked here and then uploaded just before on this
    // stream from host memory the upload's `Pending` holds unwritten until
    // its wait, has its record range inside its class's records and its two
    // shells' blocks inside n_ao (check_pairs), and every task its pairs
    // inside their tables (check_tasks); pidx is the n_ao² indices
    // pair_index wrote below n_pp and uploaded on this stream into device
    // bytes the PairIndex alone holds, so each store's row r is inside
    // [start, end) and its column at most r, inside the batch's
    // (end − start) × end, an i32, which eri holds (the contracts); eri and
    // tables_dev have no other user until the enqueued work finishes
    // (DeviceSliceMut's promise); the views are host values read before the
    // call returns, which only enqueues.
    let status = unsafe {
        fb_conventional_eri_class(
            stream.raw(),
            &bra_view,
            &ket_view,
            n_bpair as i32,
            t,
            n_kpair as i32,
            t.wrapping_add(PAIR_FIELDS * n_bpair),
            n_task as i32,
            t.wrapping_add(PAIR_FIELDS * (n_bpair + n_kpair)),
            n_ao as i32,
            pidx.dev.as_ptr(),
            start as i32,
            (end - start) as i32,
            end as i32,
            eri.as_mut_ptr(),
        )
    };
    launch_status(&format!("{KERNEL} ({la}, {lb} | {lc}, {ld})"), status)?;
    Ok(uploaded)
}

/// Asserts that each pair of `side`'s table (field-major) has its record
/// range inside `[0, n_rec]` and its two shells' spherical blocks, of `la`
/// and `lb`, inside `[0, n_ao)`: what the kernel indexes by.
#[track_caller]
fn check_pairs(side: &str, table: &[i32], (la, lb): (i32, i32), n_rec: usize, n_ao: usize) {
    let n = table.len() / PAIR_FIELDS;
    let field = |f: usize, k: usize| i64::from(table[f * n + k]);
    let inside = |lo: i64, hi: i64, end: usize| 0 <= lo && lo <= hi && hi <= end as i64;
    for k in 0..n {
        let (r0, r1, a, b) = (field(0, k), field(1, k), field(2, k), field(3, k));
        assert!(
            inside(r0, r1, n_rec),
            "{KERNEL}: {side} pair {k}'s records [{r0}, {r1}) are not inside [0, {n_rec})"
        );
        for (off, l) in [(a, la), (b, lb)] {
            let to = off + 2 * i64::from(l) + 1;
            assert!(
                inside(off, to, n_ao),
                "{KERNEL}: {side} pair {k}'s shell [{off}, {to}) is not inside {n_ao} AOs"
            );
        }
    }
}

/// Asserts that each task (field-major) names a bra pair inside
/// `[0, n_bpair)` and a ket pair inside `[0, n_kpair)`.
#[track_caller]
fn check_tasks(tasks: &[i32], n_bpair: usize, n_kpair: usize) {
    let n = tasks.len() / TASK_FIELDS;
    let below = |i: i32, n: usize| usize::try_from(i).is_ok_and(|i| i < n);
    for k in 0..n {
        let (b, kt) = (tasks[k], tasks[n + k]);
        assert!(
            below(b, n_bpair) && below(kt, n_kpair),
            "{KERNEL}: task {k} names pairs ({b}, {kt}), outside {n_bpair} and {n_kpair}"
        );
    }
}
