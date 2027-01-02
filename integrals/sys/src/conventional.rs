//! The conventional ERI on the step layer: one class of the full
//! four-index `(mn|ls)`, spherical on all four indices, into a row batch
//! of the packed lower triangle, through FelizJueves's `seri<la, lb, lc,
//! ld>`, and one class of a scatter pass of `G` or `X` into
//! one, through its `sxeri<la, lb, lc, ld>`, over
//! `fb_core_gpu::device`'s stream and slices (`docs/conventional_eri.md`,
//! "The packing", "The layout", "The build").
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
//! - [`G_PASSES`] and [`X_PASSES`] are the slabs' scatter passes, each a
//!   [`Pass`]: a [`Term`] and a scale, added onto the batch. [`pass_tasks`]
//!   stages one pass's tasks of a class pair in a batch, one per target
//!   block, each with its roles, and [`conventional_eri_pass`] launches
//!   them, checked and uploaded as [`conventional_eri_class`]'s are.
//!
//! A batch `[start, end)` is the dense `(end − start) × end` rectangle,
//! element `(r, c)`, `c <= r`, at `(r − start) end + c`; the upper half of
//! its diagonal square is neither written nor read. Its element count is
//! a contract within `i32`, so no index reaches `n_pp²`.

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::primitives::{lower_index, triangle_len};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Pending, ScopedDevice, Stream,
    launch_status, part_mut, write_address,
};

use crate::mmd_records::{VIEW_FIELDS, class_view};
use crate::{
    FB_CONVENTIONAL_MAX_MOMENTUM, FB_CONVENTIONAL_PAIR_FIELDS, FB_CONVENTIONAL_ROLE_FIELDS,
    FB_CONVENTIONAL_TASK_FIELDS, fb_conventional_eri_class, fb_conventional_eri_pass,
};

/// The fields of one shell pair.
const PAIR_FIELDS: usize = FB_CONVENTIONAL_PAIR_FIELDS as usize;
/// The fields of one task.
const TASK_FIELDS: usize = FB_CONVENTIONAL_TASK_FIELDS as usize;
/// The roles of one task of a scatter pass.
const ROLE_FIELDS: usize = FB_CONVENTIONAL_ROLE_FIELDS as usize;
/// The kernel's name, which every refusal here names.
const KERNEL: &str = "fb_conventional_eri_class";
/// The scatter pass's.
const PASS_KERNEL: &str = "fb_conventional_eri_pass";

/// Holds the packed pair index on the device, as [`pair_index`] wrote and
/// uploaded it.
///
/// The device slice is held here by value, so no one else writes it while
/// [`conventional_eri_class`] trusts it, and so is the stream the upload
/// went on, the one every launch through it is enqueued on.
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
        triangle_len(self.n_ao)
    }
}

/// Writes the packed pair index of `n_ao` spherical AOs into the head of
/// `host` and uploads it into the head of `dev` on `stream`.
///
/// Element `m n_ao + n` holds `pidx(m, n)`. The [`PairIndex`] keeps `dev`
/// and `stream`; the upload's [`Pending`] holds `host` until its wait.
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
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "pair_index's contract: below n_ao (n_ao + 1) / 2, an i32"
                )]
                let index = lower_index(m.max(n), m.min(n)) as i32;
                h[m * n_ao + n] = index;
            }
        }
    }
    let uploaded = stream.upload(&mut part_mut(&mut dev, 0, n_ao * n_ao), host)?;
    Ok((PairIndex { stream, dev, n_ao }, uploaded))
}

/// Writes the tasks of class `(la, lb | lc, ld)` whose elements lie in the
/// row batch `[start, end)` into the head of `out`, and returns their count.
///
/// They are written field-major, the bra pairs' indices then the ket pairs'
/// ([`FB_CONVENTIONAL_TASK_FIELDS`] fields of the count returned).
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
#[requires(
    fits_i32!(bra_pairs.len()) && fits_i32!(ket_pairs.len()),
    "fb_conventional_eri_class: a pair table's length is an i32"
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
    let bra = Side {
        pairs: bra_pairs,
        l0: la,
        l1: lb,
    };
    let ket = Side {
        pairs: ket_pairs,
        l0: lc,
        l1: ld,
    };
    let kept = quartets(KERNEL, bra, ket, start, end);
    let n_task = kept.clone().count();
    assert!(
        TASK_FIELDS * n_task <= out.len(),
        "{KERNEL}: out holds {} of the {n_task} tasks' {} indices",
        out.len(),
        TASK_FIELDS * n_task
    );
    for (t, (i, j)) in kept.enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "row_tasks' contract: a pair index is below its table's length, an i32"
        )]
        let (i, j) = (i as i32, j as i32);
        out[t] = i;
        out[n_task + t] = j;
    }
    n_task
}

/// One side of a class: its pair table, field-major, and the momenta of
/// each pair's two shells, in the table's order.
#[derive(Clone, Copy)]
struct Side<'t> {
    /// The pair table, [`FB_CONVENTIONAL_PAIR_FIELDS`] fields a pair.
    pairs: &'t [i32],
    /// The momentum of each pair's first shell.
    l0: i32,
    /// Of its second.
    l1: i32,
}

/// The quartets `(bra pair, ket pair)` of the class of `bra` and `ket` in
/// the row batch `[start, end)`, as [`row_tasks`] documents them, after
/// asserting, naming `kernel`, that the batch is cut between shells.
#[track_caller]
fn quartets<'t>(
    kernel: &str,
    bra: Side<'t>,
    ket: Side<'t>,
    start: usize,
    end: usize,
) -> impl Iterator<Item = (usize, usize)> + Clone + 't {
    let (bra_pairs, ket_pairs) = (bra.pairs, ket.pairs);
    let first_ao = |row: usize| {
        let ao = ((8 * row + 1).isqrt() - 1) / 2;
        assert!(
            triangle_len(ao) == row,
            "{kernel}: row {row} is not the first of an AO's row block"
        );
        #[expect(clippy::cast_possible_wrap, reason = "the root of a usize, below 2³³")]
        let ao = ao as i64;
        ao
    };
    let (ao0, ao1) = (first_ao(start), first_ao(end));
    // Each pair's two shells, of l0 and l1, whole on one side of each cut.
    let whole = |side: Side<'_>| {
        let (table, l0, l1) = (side.pairs, side.l0, side.l1);
        let n = table.len() / PAIR_FIELDS;
        for k in 0..n {
            for (f, l) in [(2, l0), (3, l1)] {
                let (off, to) = (i64::from(table[f * n + k]), 2 * i64::from(l) + 1);
                for cut in [ao0, ao1] {
                    assert!(
                        cut <= off || off + to <= cut,
                        "{kernel}: the shell at AO {off} straddles the batch's cut at AO {cut}"
                    );
                }
            }
        }
    };
    whole(bra);
    whole(ket);
    // A pair's last shell's first AO.
    let last = |table: &[i32], k: usize| {
        let n = table.len() / PAIR_FIELDS;
        i64::from(table[2 * n + k].max(table[3 * n + k]))
    };
    let (n_bra, n_ket) = (bra_pairs.len() / PAIR_FIELDS, ket_pairs.len() / PAIR_FIELDS);
    let same = (bra.l0, bra.l1) == (ket.l0, ket.l1);
    (0..n_bra)
        .flat_map(move |i| (0..n_ket).map(move |j| (i, j)))
        .filter(move |&(i, j)| {
            let top = last(bra_pairs, i).max(last(ket_pairs, j));
            (!same || j <= i) && ao0 <= top && top < ao1
        })
}

/// The integral a target element `((m n), (l s))`, `m >= n`, `l >= s`,
/// receives in a scatter pass: the pairing of its four indices, read from
/// the target's side (`docs/conventional_eri.md`, "The build").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    /// `(mn|ls)`, `A`'s own.
    Coulomb,
    /// `(ml|ns)`, the first of `X`'s two.
    ExchangeL,
    /// `(ms|nl)`, the second.
    ExchangeS,
}

impl Term {
    /// The term's two integral pairs, as roles `0..4` = `m, n, l, s`.
    const fn pairs(self) -> [[usize; 2]; 2] {
        match self {
            Self::Coulomb => [[0, 1], [2, 3]],
            Self::ExchangeL => [[0, 2], [1, 3]],
            Self::ExchangeS => [[0, 3], [1, 2]],
        }
    }
}

/// One scatter pass over a row batch: `slab += scale term`, onto a batch
/// zeroed before its slab's first pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pass {
    /// The integral each target element receives.
    pub term: Term,
    /// Its factor.
    pub scale: f64,
}

/// `G = A − ½ X`'s passes, in order: `G += (mn|ls)`, `G += −¼ (ml|ns)`,
/// `G += −¼ (ms|nl)`.
pub const G_PASSES: [Pass; 3] = [
    Pass {
        term: Term::Coulomb,
        scale: 1.0,
    },
    Pass {
        term: Term::ExchangeL,
        scale: -0.25,
    },
    Pass {
        term: Term::ExchangeS,
        scale: -0.25,
    },
];

/// `X = ½ ((ml|ns) + (ms|nl))`'s passes, in order: `X += ½ (ml|ns)`,
/// `X += ½ (ms|nl)`.
pub const X_PASSES: [Pass; 2] = [
    Pass {
        term: Term::ExchangeL,
        scale: 0.5,
    },
    Pass {
        term: Term::ExchangeS,
        scale: 0.5,
    },
];

/// The target blocks of `term` a quartet holds, at most four, each as its
/// roles `(pos_m, pos_n, pos_l, pos_s, diag)`: `off` is the first AO of the
/// shells at the block's positions `a, b, c, d`. Each assignment of the
/// term's two pairs to the quartet's two shell pairs, in either order
/// within each, whose target is oriented (`M >= N`, `L >= S`), once per
/// unordered target block.
fn target_blocks(term: Term, off: [i32; 4]) -> ([[i32; ROLE_FIELDS]; 4], usize) {
    let [first, second] = term.pairs();
    let (mut out, mut seen, mut n) = ([[0; ROLE_FIELDS]; 4], [((0, 0), (0, 0)); 4], 0);
    for [p1, p2] in [[[0u8, 1], [2, 3]], [[2, 3], [0, 1]]] {
        for (swap1, swap2) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut pos = [0u8; 4];
            let (a1, b1) = if swap1 {
                (p1[1], p1[0])
            } else {
                (p1[0], p1[1])
            };
            let (a2, b2) = if swap2 {
                (p2[1], p2[0])
            } else {
                (p2[0], p2[1])
            };
            (pos[first[0]], pos[first[1]]) = (a1, b1);
            (pos[second[0]], pos[second[1]]) = (a2, b2);
            let shell = |role: usize| off[usize::from(pos[role])];
            let (mn, ls) = ((shell(0), shell(1)), (shell(2), shell(3)));
            if mn.0 < mn.1 || ls.0 < ls.1 {
                continue;
            }
            let key = (mn.max(ls), mn.min(ls));
            if seen[..n].contains(&key) {
                continue;
            }
            seen[n] = key;
            out[n] = [
                i32::from(pos[0]),
                i32::from(pos[1]),
                i32::from(pos[2]),
                i32::from(pos[3]),
                i32::from(mn == ls),
            ];
            n += 1;
        }
    }
    (out, n)
}

/// Writes the tasks of the pass of `term` for class `(la, lb | lc, ld)` in
/// the row batch `[start, end)` into the head of `out`, and returns their
/// count.
///
/// They are the bra pairs' indices and the ket pairs'
/// ([`FB_CONVENTIONAL_TASK_FIELDS`] fields of the count returned,
/// field-major), then each task's roles ([`FB_CONVENTIONAL_ROLE_FIELDS`] a
/// task, task-major), as [`conventional_eri_pass`] takes them.
///
/// The quartets are [`row_tasks`']: each unordered pair of shell pairs of
/// the two tables once, kept when its last shell is in the batch. A task
/// is a quartet and one target block it holds, an unordered pair of
/// oriented shell pairs `(M, N)`, `(L, S)` whose `term` integral block the
/// quartet is (`(ML|NS)` for [`Term::ExchangeL`]), at most four a quartet;
/// its roles are the block positions of the target's `m, n, l, s` and
/// whether its row block is its column block. A target block names one
/// quartet, so over every class pair of a basis each target block of the
/// batch has one task, and every element of the batch one owner.
///
/// # Panics
/// As [`row_tasks`], naming `fb_conventional_eri_pass`, and if `out`
/// holds fewer than seven fields of the tasks.
#[requires(lt!(start, end), "fb_conventional_eri_pass: the batch has rows")]
#[requires(
    eq!(0, bra_pairs.len() % PAIR_FIELDS) && eq!(0, ket_pairs.len() % PAIR_FIELDS),
    "fb_conventional_eri_pass: a pair table is whole pairs"
)]
#[requires(
    fits_i32!(bra_pairs.len()) && fits_i32!(ket_pairs.len()),
    "fb_conventional_eri_pass: a pair table's length is an i32"
)]
#[debug_requires(
    (la, lb) != (lc, ld) || bra_pairs == ket_pairs,
    "a pair class's one table on both sides"
)]
#[track_caller]
pub fn pass_tasks(
    term: Term,
    (la, lb, lc, ld): (i32, i32, i32, i32),
    bra_pairs: &[i32],
    ket_pairs: &[i32],
    (start, end): (usize, usize),
    out: &mut [i32],
) -> usize {
    let bra = Side {
        pairs: bra_pairs,
        l0: la,
        l1: lb,
    };
    let ket = Side {
        pairs: ket_pairs,
        l0: lc,
        l1: ld,
    };
    let kept = quartets(PASS_KERNEL, bra, ket, start, end);
    let (n_bra, n_ket) = (bra_pairs.len() / PAIR_FIELDS, ket_pairs.len() / PAIR_FIELDS);
    let blocks = |(i, j): (usize, usize)| {
        let at = |table: &[i32], n: usize, f: usize, k: usize| table[f * n + k];
        target_blocks(
            term,
            [
                at(bra_pairs, n_bra, 2, i),
                at(bra_pairs, n_bra, 3, i),
                at(ket_pairs, n_ket, 2, j),
                at(ket_pairs, n_ket, 3, j),
            ],
        )
    };
    let n_task = kept.clone().map(|q| blocks(q).1).sum::<usize>();
    let fields = TASK_FIELDS + ROLE_FIELDS;
    assert!(
        fields * n_task <= out.len(),
        "{PASS_KERNEL}: out holds {} of the {n_task} tasks' {} fields",
        out.len(),
        fields * n_task
    );
    let mut t = 0;
    for (i, j) in kept {
        let (roles, n) = blocks((i, j));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "pass_tasks' contract: a pair index is below its table's length, an i32"
        )]
        let (i, j) = (i as i32, j as i32);
        for r in &roles[..n] {
            out[t] = i;
            out[n_task + t] = j;
            let at = TASK_FIELDS * n_task + ROLE_FIELDS * t;
            out[at..at + ROLE_FIELDS].copy_from_slice(r);
            t += 1;
        }
    }
    n_task
}

/// Launches class `(la, lb | lc, ld)` of the packed `(mn|ls)`, every index a
/// real solid harmonic, into the row batch `[start, end)`.
///
/// `tables` are uploaded into the head of `tables_dev`, then one
/// [`fb_conventional_eri_class`] launch, both on the stream `pidx` was
/// uploaded on. The upload's [`Pending`] comes back, holding `tables` until
/// its wait.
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
/// Every element of the batch a task owns is added into atomically, so a
/// batch is zeroed first and classes launched into it need no ordering;
/// elements no task owns, and the rows of a task outside the batch, are
/// untouched. A pair may be several rows of its table, each a sub-range
/// of its records (a sub-pair), with a task named once per sub-pair of
/// each side: each adds its share ([`fb_conventional_eri_class`]).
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
#[expect(clippy::too_many_arguments, reason = "the kernel's arguments")]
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
        check_pairs(KERNEL, "bra", b, la, lb, n_brec, n_ao);
        check_pairs(KERNEL, "ket", k, lc, ld, n_krec, n_ao);
        check_tasks(KERNEL, tasks, n_bpair, n_kpair);
    }
    let len = tables.len();
    let uploaded = stream.upload(&mut part_mut(tables_dev, 0, len), tables)?;
    let bra_view = class_view(stream, la, lb, n_brec, bra);
    let ket_view = class_view(stream, lc, ld, n_krec, ket);
    let t = tables_dev.as_ptr().on(stream);
    let _current = ScopedDevice::new(stream.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "conventional_eri_class's contracts: each count is an i32"
    )]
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
    let launch = || unsafe {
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
            pidx.dev.as_ptr().on(stream),
            start as i32,
            (end - start) as i32,
            end as i32,
            write_address(eri, stream),
        )
    };
    launch_status(&format!("{KERNEL} ({la}, {lb} | {lc}, {ld})"), launch)?;
    Ok(uploaded)
}

/// Launches class `(la, lb | lc, ld)` of `pass` into the row batch `[start,
/// end)`.
///
/// `tables` are uploaded into the head of `tables_dev`, then one
/// [`fb_conventional_eri_pass`] launch, both on the stream `pidx` was
/// uploaded on. The upload's [`Pending`] comes back, holding `tables` until
/// its wait.
///
/// Every task's whole quartet block is evaluated and each element placed at
/// the target its roles name, `pass.scale` times the integral added onto
/// the batch's earlier passes. `bra`, `ket`,
/// the counts, `tables_dev` and the batch are [`conventional_eri_class`]'s;
/// `tables` is the bra pairs' table, the ket pairs' and the tasks as
/// [`pass_tasks`] writes them for `pass.term`: the two index fields of
/// `n_task`, field-major, then [`FB_CONVENTIONAL_ROLE_FIELDS`] roles a
/// task, task-major. A slab is its passes ([`G_PASSES`], [`X_PASSES`]) in
/// order on one stream, each over every class pair; within a pass the
/// classes need no ordering, each element of the batch having one owner,
/// and elements outside the batch's lower triangle are untouched.
///
/// # Errors
/// As [`conventional_eri_class`].
///
/// # Panics
/// As [`conventional_eri_class`], naming `fb_conventional_eri_pass`, and if
/// a task's roles are not four block positions in `0..4` and a `diag` of 0
/// or 1, before anything is enqueued.
#[expect(clippy::too_many_arguments, reason = "the kernel's arguments")]
#[requires(
    le!(1, n_brec) && fits_i32!(n_brec),
    "fb_conventional_eri_pass: the bra's n_rec is a positive i32"
)]
#[requires(
    le!(VIEW_FIELDS * n_brec, bra.len()),
    "fb_conventional_eri_pass: the bra records hold 11 fields of n_rec"
)]
#[requires(
    le!(1, n_krec) && fits_i32!(n_krec),
    "fb_conventional_eri_pass: the ket's n_rec is a positive i32"
)]
#[requires(
    le!(VIEW_FIELDS * n_krec, ket.len()),
    "fb_conventional_eri_pass: the ket records hold 11 fields of n_rec"
)]
#[requires(
    le!(1, n_bpair) && fits_i32!(n_bpair) && le!(1, n_kpair) && fits_i32!(n_kpair),
    "fb_conventional_eri_pass: each pair count is a positive i32"
)]
#[requires(
    le!(1, n_task) && fits_i32!(n_task),
    "fb_conventional_eri_pass: n_task is a positive i32"
)]
#[requires(
    eq!(
        PAIR_FIELDS * (n_bpair + n_kpair) + (TASK_FIELDS + ROLE_FIELDS) * n_task,
        tables.len()
    ),
    "fb_conventional_eri_pass: tables is the two pair tables, the tasks and their roles"
)]
#[requires(
    le!(tables.len(), tables_dev.len()),
    "fb_conventional_eri_pass: tables_dev holds tables"
)]
#[requires(lt!(start, end), "fb_conventional_eri_pass: the batch has rows")]
#[requires(
    le!(end, pidx.n_pp()),
    "fb_conventional_eri_pass: the batch is inside the triangle"
)]
#[requires(
    fits_i32!((end - start).checked_mul(end)),
    "fb_conventional_eri_pass: the batch's (end − start) × end is an i32"
)]
#[requires(
    le!((end - start) * end, eri.len()),
    "fb_conventional_eri_pass: eri holds the batch's (end − start) × end"
)]
// RELEASE: the launcher refuses a class outside its table as
// FB_LAUNCH_UNSUPPORTED, enqueueing nothing.
#[debug_requires(
    0 <= la && la <= lb && lb <= FB_CONVENTIONAL_MAX_MOMENTUM
        && 0 <= lc && lc <= ld && ld <= FB_CONVENTIONAL_MAX_MOMENTUM,
    "both pair classes have a kernel"
)]
#[track_caller]
pub fn conventional_eri_pass<'s, H: HostSlice<i32>, D: DeviceSlice<i32>>(
    pidx: &PairIndex<'s, D>,
    pass: Pass,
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
        let (k, rest) = rest.split_at(PAIR_FIELDS * n_kpair);
        let (tasks, roles) = rest.split_at(TASK_FIELDS * n_task);
        check_pairs(PASS_KERNEL, "bra", b, la, lb, n_brec, n_ao);
        check_pairs(PASS_KERNEL, "ket", k, lc, ld, n_krec, n_ao);
        check_tasks(PASS_KERNEL, tasks, n_bpair, n_kpair);
        check_roles(roles);
    }
    let len = tables.len();
    let uploaded = stream.upload(&mut part_mut(tables_dev, 0, len), tables)?;
    let bra_view = class_view(stream, la, lb, n_brec, bra);
    let ket_view = class_view(stream, lc, ld, n_krec, ket);
    let t = tables_dev.as_ptr().on(stream);
    let _current = ScopedDevice::new(stream.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "conventional_eri_pass's contracts: each count is an i32"
    )]
    // SAFETY: each view's eleven fields are runs of n_rec doubles inside its
    // records (the contracts, each count a positive i32, so the casts are
    // exact); every pair, checked here and then uploaded just before on this
    // stream from host memory the upload's `Pending` holds unwritten until
    // its wait, has its record range inside its class's records and its two
    // shells' blocks inside n_ao (check_pairs), every task its pairs inside
    // their tables (check_tasks), and every role a block position, so each
    // of the target's four indices is one of the element's four functions,
    // inside n_ao (check_roles); pidx is the n_ao² indices pair_index wrote
    // below n_pp and uploaded on this stream into device bytes the
    // PairIndex alone holds, so each store's row r is inside [start, end)
    // and its column at most r, inside the batch's (end − start) × end, an
    // i32, which eri holds (the contracts); eri and tables_dev have no
    // other user until the enqueued work finishes (DeviceSliceMut's
    // promise); the views are host values read before the call returns,
    // which only enqueues.
    let launch = || unsafe {
        fb_conventional_eri_pass(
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
            start as i32,
            (end - start) as i32,
            end as i32,
            pass.scale,
            write_address(eri, stream),
        )
    };
    launch_status(&format!("{PASS_KERNEL} ({la}, {lb} | {lc}, {ld})"), launch)?;
    Ok(uploaded)
}

/// Asserts, naming `kernel`, that each pair of `side`'s table (field-major)
/// has its record range inside `[0, n_rec]` and its two shells' spherical
/// blocks, of `la` and `lb`, inside `[0, n_ao)`: what the kernel indexes by.
#[track_caller]
fn check_pairs(
    kernel: &str,
    side: &str,
    table: &[i32],
    la: i32,
    lb: i32,
    n_rec: usize,
    n_ao: usize,
) {
    let n = table.len() / PAIR_FIELDS;
    let field = |f: usize, k: usize| i64::from(table[f * n + k]);
    #[expect(
        clippy::cast_possible_wrap,
        reason = "each end is a count the launch's contracts hold inside an i32"
    )]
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

/// Asserts, naming `kernel`, that each task (field-major) names a bra pair
/// inside `[0, n_bpair)` and a ket pair inside `[0, n_kpair)`.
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

/// Asserts, naming the pass's kernel, that each task's roles (task-major)
/// are block positions `0..4` and a `diag` of 0 or 1: the kernel selects
/// the target's four indices by them.
#[track_caller]
fn check_roles(roles: &[i32]) {
    for (k, r) in roles.as_chunks::<ROLE_FIELDS>().0.iter().enumerate() {
        assert!(
            r[..4].iter().all(|p| (0..4).contains(p)) && (0..2).contains(&r[4]),
            "{PASS_KERNEL}: task {k}'s roles {r:?} are not four positions in 0..4 and a diag of 0 or 1"
        );
    }
}
