//! One GPU's part of the slabs' build by their scatter passes
//! (`docs/conventional_eri.md`, "The build"): its records, their screen
//! bounds carried to the spherical functions, its pair tables, a pair
//! index per ring stream, then each slab's row batches through the ring,
//! each zeroed and its slab's passes launched into it in order, every
//! class pair's tasks of a pass staged and screened, and a streamed batch
//! downloaded and landed in its slab's packed rows when its buffer comes
//! round; with the fp32 copies, each streamed row cast beside it as it
//! lands, and every resident row cast on the GPU after the last batch.
//!
//! `build_layout` is the ERI buffer's and its staging's carving during
//! the build, and `build_scratch` the step scratch it declares; both are
//! [`ConventionalManager::new`](super::ConventionalManager::new)'s sizing
//! too.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{chunk_ranges, lower_index};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Layout, Lease, PinnedBuf, PinnedScratch, PinnedTenant,
    Span,
};
use fb_core_gpu::device::{ForkStream, GpuResources, Pending, part, part_mut};
use fb_core_gpu::flow::GpuStreams;
use fb_integrals_sys::{
    FB_CONVENTIONAL_PAIR_FIELDS, FB_CONVENTIONAL_ROLE_FIELDS, FB_CONVENTIONAL_SPLIT_TARGET,
    FB_CONVENTIONAL_TASK_FIELDS, G_PASSES, PairIndex, Pass, RECORD_F64_FIELDS, RECORD_I32_FIELDS,
    X_PASSES, conventional_eri_pass, pair_index, pass_tasks, shells_len, tables_len,
};

use super::rows::{GpuRows, rectangle};
use crate::df_eri::{EriDims, GpuState, Regions, for_each_pair, rotate};
use crate::records::{BraRecords, RecordsLayout, class_of};

/// The fields of one shell pair, and of one task: its two pair indices
/// and its roles.
const PAIR: usize = FB_CONVENTIONAL_PAIR_FIELDS as usize;
const INDEX: usize = FB_CONVENTIONAL_TASK_FIELDS as usize;
const ROLE: usize = FB_CONVENTIONAL_ROLE_FIELDS as usize;
const TASK: usize = INDEX + ROLE;

/// The most passes a slab has: `G`'s three.
pub(super) const PASSES: usize = if G_PASSES.len() > X_PASSES.len() {
    G_PASSES.len()
} else {
    X_PASSES.len()
};

/// The bytes a launch's tables may be padded by, to the next tenant's
/// 64-byte boundary, as `i32`s.
const PAD: usize = 64 / size_of::<i32>();

/// The sub-tasks a launch's split adds at most, the kernel's target
/// (`docs/gpu_layer.md`, "Deep contractions").
const SPLIT: usize = FB_CONVENTIONAL_SPLIT_TARGET as usize;
/// [`SPLIT`] as the work's `i64`.
const SPLIT_WORK: i64 = FB_CONVENTIONAL_SPLIT_TARGET as i64;

/// One launch's pairs cut into sub-pairs ([`plan_split`]): each table's
/// first sub-pair of each pair, and one past the last pair's last.
pub(super) struct SubPairs {
    first: [Vec<usize>; 2],
}

impl SubPairs {
    /// Empty tables, for a launch's [`plan_split`].
    pub(super) fn new() -> Self {
        Self {
            first: [Vec::new(), Vec::new()],
        }
    }

    /// The sub-pairs of the bra table and the ket table.
    pub(super) fn rows(&self) -> (usize, usize) {
        (
            self.first[0][self.first[0].len() - 1],
            self.first[1][self.first[1].len() - 1],
        )
    }

    /// The sub-tasks of the tasks `(i, j)`.
    pub(super) fn tasks(&self, tasks: impl Iterator<Item = (usize, usize)>) -> usize {
        let n = |side: usize, k: usize| self.first[side][k + 1] - self.first[side][k];
        tasks.map(|(i, j)| n(0, i) * n(1, j)).sum()
    }
}

/// A pair table's `k`-th pair's record count, `n` pairs.
fn records(table: &[i32], n: usize, k: usize) -> i64 {
    i64::from(table[n + k] - table[k])
}

/// The pieces a pair of `n` records is cut into at `cap`.
fn pieces(n: i64, cap: i64) -> i64 {
    ((n + cap - 1) / cap).max(1)
}

/// The split of one launch whose bra and ket tables are `tables` (one
/// table when `same`, the bra's pair class being the ket's) and whose
/// tasks are `tasks`, into `split` (`docs/gpu_layer.md`, "Deep
/// contractions"): over the tasks' work, bra records times ket records,
/// `W = max(1, ⌈Σ work / T⌉)` at the kernel's target `T`, a pair any task
/// names with more than `cap = ⌈√W⌉` records is cut into `⌈n / cap⌉`
/// near-equal sub-pairs, `cap` doubled until the sub-tasks are at most
/// `T` more than the tasks; every other pair is one row. So a task's
/// sub-tasks each do at most `cap²` record pairs, `⌈√W⌉²` unless doubled,
/// and a launch's sub-pairs are at most `T` more than its pairs on each
/// table.
pub(super) fn plan_split(
    tables: (&[i32], &[i32]),
    same: bool,
    tasks: impl Iterator<Item = (usize, usize)> + Clone,
    split: &mut SubPairs,
) {
    let (tx, ty) = tables;
    let (nx, ny) = (tx.len() / PAIR, ty.len() / PAIR);
    let target = SPLIT_WORK;
    let (n_task, work) = tasks.clone().fold((0i64, 0i64), |(n, w), (i, j)| {
        (n + 1, w + records(tx, nx, i) * records(ty, ny, j))
    });
    let w = ((work + target - 1) / target).max(1);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a root of an i64 is inside it, and the loop below corrects its rounding"
    )]
    let mut cap = (w as f64).sqrt().ceil() as i64;
    while cap * cap < w {
        cap += 1;
    }
    let count = |cap: i64| -> i64 {
        tasks
            .clone()
            .map(|(i, j)| pieces(records(tx, nx, i), cap) * pieces(records(ty, ny, j), cap))
            .sum()
    };
    while count(cap) > n_task + target {
        cap *= 2;
    }
    // Each table's pairs a task names, then each pair's first row.
    for (side, n) in [(0, nx), (1, ny)] {
        split.first[side].clear();
        #[expect(
            clippy::disallowed_methods,
            reason = "small scratch: a pair class's pairs and one, reused by every launch"
        )]
        split.first[side].resize(n + 1, 0);
    }
    for (i, j) in tasks {
        split.first[0][i] = 1;
        split.first[1][j] = 1;
    }
    if same {
        for k in 0..nx {
            let named = split.first[0][k] | split.first[1][k];
            split.first[0][k] = named;
            split.first[1][k] = named;
        }
    }
    for (side, (table, n)) in [(tx, nx), (ty, ny)].into_iter().enumerate() {
        let mut at = 0;
        for k in 0..n {
            let rows = if split.first[side][k] == 1 {
                usize::try_from(pieces(records(table, n, k), cap)).unwrap_or(1)
            } else {
                1
            };
            split.first[side][k] = at;
            at += rows;
        }
        split.first[side][n] = at;
    }
}

/// `table`'s pairs cut by `first` (one row a pair, or `first[k + 1] −
/// first[k]` near-equal sub-ranges of its records, its offsets copied),
/// field-major into the head of `out`.
fn write_sub_pairs(table: &[i32], first: &[usize], out: &mut [i32]) {
    let n = table.len() / PAIR;
    let m = first[n];
    for k in 0..n {
        let (r0, r1) = (table[k], table[n + k]);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "plan_split's rows of a pair are at most its records, an i32 difference, or one"
        )]
        let parts = (first[k + 1] - first[k]) as i32;
        let (q, r) = ((r1 - r0) / parts, (r1 - r0) % parts);
        let mut a = r0;
        for (row, p) in (first[k]..first[k + 1]).zip(0..parts) {
            let b = a + q + i32::from(p < r);
            out[row] = a;
            out[m + row] = b;
            out[2 * m + row] = table[2 * n + k];
            out[3 * m + row] = table[3 * n + k];
            a = b;
        }
    }
}

/// The launch's tables as [`conventional_eri_pass`] takes them, written
/// into `out` from `split`: the bra table's sub-pairs, the ket table's,
/// then each of `tasks`, a task's index `t` into `raw` (pairs `raw[t]`,
/// `raw[n_raw + t]`, roles at `INDEX n_raw + ROLE t`), named once per
/// sub-pair of its bra and of its ket with its roles copied.
pub(super) fn write_split(
    (tx, ty): (&[i32], &[i32]),
    split: &SubPairs,
    (raw, n_raw): (&[i32], usize),
    tasks: impl Iterator<Item = usize> + Clone,
    out: &mut [i32],
) {
    let (mx, my) = split.rows();
    write_sub_pairs(tx, &split.first[0], &mut out[..PAIR * mx]);
    write_sub_pairs(ty, &split.first[1], &mut out[PAIR * mx..PAIR * (mx + my)]);
    #[expect(
        clippy::cast_sign_loss,
        reason = "a pair's index into the split's tables, whose bounds check refuses a negative one"
    )]
    let pair = |t: usize| (raw[t] as usize, raw[n_raw + t] as usize);
    let n_sub = split.tasks(tasks.clone().map(pair));
    let base = PAIR * (mx + my);
    let roles = base + INDEX * n_sub;
    let mut u = 0;
    for t in tasks {
        let (i, j) = pair(t);
        let from = INDEX * n_raw + ROLE * t;
        for a in split.first[0][i]..split.first[0][i + 1] {
            for b in split.first[1][j]..split.first[1][j + 1] {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "sub-pair indices below a table's rows, which conventional_eri_pass's contracts hold to an i32 before the launch reads them"
                )]
                let (ai, bi) = (a as i32, b as i32);
                out[base + u] = ai;
                out[base + n_sub + u] = bi;
                out[roles + ROLE * u..roles + ROLE * (u + 1)]
                    .copy_from_slice(&raw[from..from + ROLE]);
                u += 1;
            }
        }
    }
}

/// The ERI buffer's and its pinned staging's regions during the build, at
/// rectangles of `most` elements and a ring of `depth`: per ring buffer,
/// the batch's rectangle and one launch's tables on the device, and in
/// pinned memory the rectangle's host end and every launch's tables of a
/// batch, each of its slab's passes. A task of a pass owns at least one
/// element of its batch, so a pass has at most `most` tasks in a batch,
/// and its pair tables are at most every class pair's; a launch's split
/// ([`plan_split`]) adds at most the kernel's target of sub-tasks to it,
/// and as many sub-pairs to each of its two tables. Both slabs share it,
/// a batch of one at a time on each ring buffer.
pub(super) struct BuildLayout {
    pub(super) r: Regions,
    pub(super) p: Regions,
    rect: Vec<usize>,
    tables: Vec<usize>,
    h_rect: Vec<usize>,
    h_tables: Vec<usize>,
}

/// The class pairs `(x, y)`, `x <= y`, of `d`'s classes.
fn class_pairs(d: &EriDims) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..d.classes.len()).flat_map(move |x| (x..d.classes.len()).map(move |y| (x, y)))
}

/// [`BuildLayout`] at `most` and `depth` over `d`'s classes.
pub(super) fn build_layout(d: &EriDims, most: usize, depth: usize) -> BuildLayout {
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let widest = d.classes.iter().map(|c| c.n_pair).max().unwrap_or(0);
    let launch = PAIR * 2 * (widest + SPLIT) + TASK * (most + SPLIT);
    let launches = class_pairs(d).count();
    let pass = PAIR * (d.classes.len() + 1) * d.n_shell_pair
        + TASK * most
        + ((2 * PAIR + TASK) * SPLIT + PAD) * launches;
    let batch = PASSES * pass;
    let mut l = BuildLayout {
        r: Regions::default(),
        p: Regions::default(),
        rect: Vec::new(),
        tables: Vec::new(),
        h_rect: Vec::new(),
        h_tables: Vec::new(),
    };
    for _ in 0..depth {
        l.rect.push(r.add::<f64>(most));
        l.tables.push(r.add::<i32>(launch));
        l.h_rect.push(p.add::<f64>(most));
        l.h_tables.push(p.add::<i32>(batch));
    }
    (l.r, l.p) = (r, p);
    l
}

/// The build's step scratch on a GPU: the records' (the shell table, each
/// class's tables, records and bounds, the pair prefixes), the pair
/// tables the launches read, a pair index and its host end per ring
/// buffer, and one class pair's staged tasks of a pass at rectangles of
/// `most`.
pub(super) struct BuildScratch {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    records: RecordsLayout,
    pidx: Vec<Span<i32>>,
    h_pidx: Vec<Span<i32>>,
    h_pairs: Span<i32>,
    h_raw: Span<i32>,
}

/// [`BuildScratch`] at `most` and `depth`.
pub(super) fn build_scratch(d: &EriDims, most: usize, depth: usize) -> BuildScratch {
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let n_shells = shells_len(d.n_shell, d.n_prim);
    let table = |n_pair: usize| tables_len(d.n_shell, n_pair);
    let (shells, h_shells) = (dev.span(n_shells), pin.span(n_shells));
    let records = RecordsLayout {
        shells,
        h_shells,
        tables: d
            .classes
            .iter()
            .map(|c| dev.span(table(c.n_pair)))
            .collect(),
        h_tables: d
            .classes
            .iter()
            .map(|c| pin.span(table(c.n_pair)))
            .collect(),
        rec_f: (d.classes.iter())
            .map(|c| dev.span(RECORD_F64_FIELDS * c.n_rec))
            .collect(),
        rec_i: (d.classes.iter())
            .map(|c| dev.span(RECORD_I32_FIELDS * c.n_rec))
            .collect(),
        bounds: d.classes.iter().map(|c| dev.span(c.n_rec)).collect(),
        h_bounds: d.classes.iter().map(|c| pin.span(c.n_rec)).collect(),
        h_prefix: pin.span(d.n_shell_pair + d.classes.len()),
        h_diagonal: pin.span(d.n_shell_pair),
    };
    let n2 = d.n_ao * d.n_ao;
    let pidx = (0..depth).map(|_| dev.span(n2)).collect();
    let h_pidx = (0..depth).map(|_| pin.span(n2)).collect();
    let h_pairs = pin.span(PAIR * d.n_shell_pair);
    let h_raw = pin.span(TASK * most);
    BuildScratch {
        device: dev,
        pinned: pin,
        records,
        pidx,
        h_pidx,
        h_pairs,
        h_raw,
    }
}

/// A layout at the first byte of region `at` of `r`: the next span laid
/// out in it starts there.
fn layout_at(r: &Regions, at: usize) -> Layout {
    let mut l = Layout::new();
    for &b in &r.0[..at] {
        let _ = l.span::<u8>(b);
    }
    l
}

/// One slab's part of one GPU's build: its passes, its resident rows on
/// the GPU (its resident batches' rectangles back to back), and the
/// packed rows of the GPU's run on the host, from the run's first row on;
/// with the fp32 copy, the copy's resident rows and packed rows alike.
pub(super) struct GpuSlab<'a> {
    pub(super) passes: &'static [Pass],
    pub(super) resident: &'a mut DeviceBuf<f64>,
    pub(super) host: &'a mut [f64],
    pub(super) copy: Option<(&'a mut DeviceBuf<f32>, &'a mut [f32])>,
}

/// What a batch leaves in flight on its ring buffer: its slab, the batch,
/// its rectangle's download when it streams, and its launches' table
/// uploads.
struct Flight<'s> {
    slab: usize,
    batch: Range<usize>,
    down: Option<Pending<'s, PinnedTenant<f64>, false>>,
    ups: Vec<Pending<'s, PinnedTenant<i32>>>,
}

/// What one GPU's build reads ([`gpu_build`]).
///
/// The dimensions and the basis, the screen's `threshold` and the
/// classes' `factors`
/// ([`spherical_factors`](crate::records::spherical_factors)), the GPU
/// and its ring's streams, the step scratch, the rectangles' `most`
/// elements and the ring's `depth`, and the GPU's rows.
#[derive(Clone, Copy)]
pub(super) struct GpuBuild<'a, 'l> {
    pub(super) d: &'a EriDims,
    pub(super) basis: &'a BasisSet,
    pub(super) threshold: f64,
    pub(super) factors: &'a [f64],
    pub(super) gpu: &'a GpuResources,
    pub(super) streams: &'a GpuStreams,
    pub(super) scratch: &'l Lease<'l>,
    pub(super) most: usize,
    pub(super) depth: usize,
    pub(super) rows: &'a GpuRows,
}

/// What a launch reads of the records: every class's pair table, and the
/// pairs' bounds with the screen's `threshold` and the classes' `factors`.
#[derive(Clone, Copy)]
struct Tables<'a, 'l> {
    d: &'a EriDims,
    records: &'a BraRecords<'l>,
    pairs: &'a [i32],
    threshold: f64,
    factors: &'a [f64],
}

impl<'a> Tables<'a, '_> {
    /// Class `c`'s pair table.
    fn table(&self, c: usize) -> &'a [i32] {
        let (first, n) = (self.records.first_pair[c], self.d.classes[c].n_pair);
        &self.pairs[PAIR * first..PAIR * (first + n)]
    }

    /// A pair's spherical bound, at its class and index; 0 when none is
    /// formed.
    fn bound(&self, c: usize, k: i32) -> f64 {
        self.records
            .bounds
            .get(self.records.first_pair[c] + usize::try_from(k).unwrap_or(usize::MAX))
            .map_or(0.0, |b| b * self.factors[c])
    }
}

/// Each class's pair table, field-major as the launch reads it, into
/// `pairs`: each pair's record range and its two shells' first spherical
/// AOs, the shell of `la` first.
fn launch_tables(d: &EriDims, basis: &BasisSet, records: &BraRecords<'_>, pairs: &mut [i32]) {
    let mut filled: Vec<usize> = d.classes.iter().map(|_| 0).collect();
    for_each_pair(basis, |la, lb, bra, ket| {
        let c = class_of(&d.classes, la, lb);
        let (k, n, first) = (filled[c], d.classes[c].n_pair, records.first_pair[c]);
        let t = &mut pairs[PAIR * first..PAIR * (first + n)];
        let prefix = first + c + k;
        t[k] = records.prefix[prefix];
        t[n + k] = records.prefix[prefix + 1];
        #[expect(
            clippy::cast_possible_wrap,
            reason = "BraRecords::form's check: an AO's offset is below the basis's functions, an i32"
        )]
        let (off_a, off_b) = (
            basis.ao_offset_sphe(bra) as i32,
            basis.ao_offset_sphe(ket) as i32,
        );
        t[2 * n + k] = off_a;
        t[3 * n + k] = off_b;
        filled[c] += 1;
    });
}

/// The pair index on each ring buffer's stream, which its launches go
/// on, in the spans `pidx` and their host ends `h_pidx`.
fn pair_indices<'s, 'l>(
    ring: &'s [ForkStream],
    d: &EriDims,
    scratch: &'l Lease<'_>,
    g: usize,
    pidx: Vec<Span<i32>>,
    h_pidx: Vec<Span<i32>>,
) -> Result<Vec<PairIndex<'s, DeviceScratch<'l, i32>>>> {
    let mut indices = Vec::new();
    for (s, (span, h_span)) in pidx.into_iter().zip(h_pidx).enumerate() {
        let (index, up) = pair_index(
            ring[s].stream(),
            d.n_ao,
            scratch.pinned(g, h_span),
            scratch.device(g, span),
        )?;
        drop(up);
        indices.push(index);
    }
    Ok(indices)
}

/// The class pairs in a turn's launch order, largest momentum first: the
/// first launch on each ring stream is the largest of its batch
/// (`docs/memory.md`, "Caps and margins").
fn launch_order(d: &EriDims) -> Vec<(usize, usize)> {
    let mut order: Vec<(usize, usize)> = class_pairs(d).collect();
    let l = |x: usize| d.classes[x].la + d.classes[x].lb;
    order.sort_by_key(|&(x, y)| std::cmp::Reverse((l(x) + l(y), l(y))));
    order
}

/// What a ring's turns share: the launches' tables and their order, the
/// ring's streams, pair indices and layout, each buffer's rectangle and
/// device tables, the manager's pinned staging, the staged tasks and
/// their split, each slab's passes and resident rows with the resident
/// batches' count and the elements written so far, and the tasks the
/// screen dropped.
struct Turns<'a, 's, 'l> {
    tables: Tables<'a, 'l>,
    order: &'a [(usize, usize)],
    ring: &'s [ForkStream],
    indices: &'a [PairIndex<'s, DeviceScratch<'l, i32>>],
    layout: &'a BuildLayout,
    pinned: &'a mut PinnedBuf<u8>,
    rects: Vec<DeviceTenant<f64>>,
    tables_dev: Vec<DeviceTenant<i32>>,
    raw: PinnedScratch<'l, i32>,
    sub: SubPairs,
    passes: Vec<&'static [Pass]>,
    residents: Vec<&'a mut DeviceBuf<f64>>,
    resident_count: usize,
    at_resident: [usize; 2],
    dropped: [[(usize, f64); PASSES]; 2],
}

impl<'s> Turns<'_, 's, '_> {
    /// Slab `k`'s batch `b`, its `i`-th, on ring buffer `s`: its
    /// rectangle zeroed, each of the slab's passes' launches in order,
    /// then, when it streams, the rectangle's download into the buffer's
    /// pinned end of `homes`.
    fn enqueue(
        &mut self,
        homes: &mut [Option<PinnedTenant<f64>>],
        s: usize,
        k: usize,
        i: usize,
        b: Range<usize>,
    ) -> Result<Flight<'s>> {
        let (tables, ring, bl, order) = (self.tables, self.ring, self.layout, self.order);
        let (d, records, threshold) = (tables.d, tables.records, tables.threshold);
        let stream = ring[s].stream();
        let (start, end) = (b.start, b.end);
        let n = rectangle(&b);
        let mut rect = if i < self.resident_count {
            self.at_resident[k] += n;
            part_mut(&mut *self.residents[k], self.at_resident[k] - n, n)
        } else {
            part_mut(&mut self.rects[s], 0, n)
        };
        stream.zero(&mut rect)?;
        let mut layout = layout_at(&bl.p, bl.h_tables[s]);
        let mut ups = Vec::new();
        for (p, pass) in self.passes[k].iter().enumerate() {
            for &(x, y) in order {
                let (cx, cy) = (&d.classes[x], &d.classes[y]);
                let classes = (cx.la, cx.lb, cy.la, cy.lb);
                let (tx, ty) = (tables.table(x), tables.table(y));
                let n_raw = pass_tasks(pass.term, classes, tx, ty, (start, end), &mut self.raw);
                if n_raw == 0 {
                    continue;
                }
                let product =
                    |t: usize| tables.bound(x, self.raw[t]) * tables.bound(y, self.raw[n_raw + t]);
                let kept = |t: usize| {
                    let product = product(t);
                    threshold <= 0.0 || product.is_nan() || product >= threshold
                };
                let n_task = (0..n_raw).filter(|&t| kept(t)).count();
                if n_task < n_raw {
                    let block = (cx.sph() * cy.sph()) as f64 * pass.scale.abs();
                    for t in (0..n_raw).filter(|&t| !kept(t)) {
                        self.dropped[k][p].0 += 1;
                        self.dropped[k][p].1 += product(t) * block;
                    }
                }
                if n_task == 0 {
                    continue;
                }
                // The kept tasks, their deep pairs cut into sub-pairs.
                let tasks = (0..n_raw).filter(|&t| kept(t));
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "a pair's index into its table, whose bounds check refuses a negative one"
                )]
                let pair = |t: usize| (self.raw[t] as usize, self.raw[n_raw + t] as usize);
                plan_split((tx, ty), x == y, tasks.clone().map(pair), &mut self.sub);
                let (mx, my) = self.sub.rows();
                let n_sub = self.sub.tasks(tasks.clone().map(pair));
                let mut h = self
                    .pinned
                    .tenant(&layout.span::<i32>(PAIR * (mx + my) + TASK * n_sub));
                write_split((tx, ty), &self.sub, (&self.raw, n_raw), tasks, &mut h);
                ups.push(conventional_eri_pass(
                    &self.indices[s],
                    *pass,
                    classes,
                    (cx.n_rec, &records.rec_f[x]),
                    (cy.n_rec, &records.rec_f[y]),
                    (mx, my, n_sub),
                    h,
                    &mut self.tables_dev[s],
                    (start, end),
                    &mut rect,
                )?);
            }
        }
        let down = if i < self.resident_count {
            None
        } else {
            // INVARIANT: the ring lands a buffer's last download,
            // bringing its pinned end home, before the buffer's next
            // batch.
            let h = homes[s].take().expect("the buffer's pinned end is home");
            Some(stream.download(h, &part(&self.rects[s], 0, n))?)
        };
        Ok(Flight {
            slab: k,
            batch: b,
            down,
            ups,
        })
    }
}

/// Where the streamed batches land: each slab's packed rows on the
/// host, from the row whose first element is `base`, and its fp32
/// copy's resident rows and packed rows.
struct Hosts<'a> {
    base: usize,
    rows: Vec<&'a mut [f64]>,
    copies: Vec<Option<(&'a mut DeviceBuf<f32>, &'a mut [f32])>>,
}

impl Hosts<'_> {
    /// Ring buffer `s`'s flight landed: its download's rows copied to
    /// their packed places, and cast into the fp32 copy's, and the
    /// buffer's pinned end home again in `homes`.
    fn land(
        &mut self,
        homes: &mut [Option<PinnedTenant<f64>>],
        s: usize,
        flight: Flight<'_>,
    ) -> Status {
        let Flight {
            slab: k,
            batch: b,
            down,
            ups,
        } = flight;
        let base = self.base;
        // The host waits on the buffer's download and its tables'
        // uploads, joined, its stream alone.
        let mut ups = ups.into_iter();
        match (down, ups.next()) {
            (Some(down), first) => {
                let (h, _) = ring_wait!(down.join_all(first.into_iter().chain(ups).collect())?)?;
                let host = &mut *self.rows[k];
                for r in b.clone() {
                    let from = (r - b.start) * b.end;
                    host[lower_index(r, 0) - base..=lower_index(r, r) - base]
                        .copy_from_slice(&h[from..=from + r]);
                }
                if let Some((_, host32)) = self.copies[k].as_mut() {
                    for r in b.clone() {
                        let from = (r - b.start) * b.end;
                        let row = &h[from..=from + r];
                        let to = &mut host32[lower_index(r, 0) - base..=lower_index(r, r) - base];
                        for (to, &x) in to.iter_mut().zip(row) {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "the fp32 copy: each element rounds to nearest"
                            )]
                            {
                                *to = x as f32;
                            }
                        }
                    }
                }
                homes[s] = Some(h);
            }
            (None, Some(first)) => drop(ring_wait!(first.join_all(ups.collect())?)?),
            (None, None) => {}
        }
        Ok(())
    }
}

/// The fp32 copy's resident rows: one cast of each slab's on the GPU's
/// stream behind every ring stream's batches, in launches of at most
/// `u32::MAX` elements.
fn cast_residents(
    gpu: &GpuResources,
    ring: &[ForkStream],
    rows: &GpuRows,
    residents: &[&mut DeviceBuf<f64>],
    copies: &mut [Option<(&mut DeviceBuf<f32>, &mut [f32])>],
) -> Status {
    let len = rows.resident_len();
    if len > 0 && copies.iter().any(Option::is_some) {
        for fork in ring {
            fork.record_join()?;
            fork.join_into(gpu.stream())?;
        }
        for (resident, copy) in residents.iter().zip(copies.iter_mut()) {
            let Some((resident32, _)) = copy.as_mut() else {
                continue;
            };
            let step = u32::MAX as usize;
            for cut in chunk_ranges(0..len, step) {
                let (at, n) = (cut.start, cut.len());
                fb_recipes::cast(
                    gpu,
                    &part(&**resident, at, n),
                    &mut part_mut(&mut **resident32, at, n),
                )?;
            }
        }
    }
    Ok(())
}

/// One GPU's part of the build of `slabs`: its `rows`, every slab's
/// batches in turn, the resident ones into their rectangles in the slab's
/// resident rows and the rest through the ring into the slab's host rows.
/// The records and their bounds are formed on the first ring stream,
/// which every other forks from; each ring buffer has a stream, its pair
/// index and its regions, and a batch goes round as: its rectangle
/// zeroed, then each of its slab's passes in order, for each class pair,
/// largest momentum first, the tasks [`pass_tasks`] stages for the batch,
/// each kept when its two pairs' bounds' product, carried to the
/// spherical functions by `factors` ([`spherical_factors`](crate::records::spherical_factors)), is at least
/// `threshold` (all at 0), written with the two pair tables into the
/// buffer's pinned tables, each deep pair cut into sub-pairs and each
/// task named once per sub-pair of its two ([`plan_split`]), and launched
/// ([`conventional_eri_pass`]), its adds onto the zeroed rectangle; then,
/// when it streams, the rectangle's download, landed when the buffer comes
/// round: row `r`'s `r + 1` elements copied to its packed place, and with
/// the fp32 copy cast to `f32` into the copy's, as the GPU's cast rounds
/// (to nearest, ties to even). After the last batch, with the fp32 copy,
/// the ring's streams are joined into `gpu`'s and each slab's resident
/// rows are cast whole into the copy's on it ([`fb_recipes::cast`]).
/// Returns,
/// for each slab and each of its passes, the tasks the screen dropped and
/// their bound: each dropped task's bound product times its block's
/// elements times the pass's scale's magnitude, summed.
pub(super) fn gpu_build(
    build: &GpuBuild<'_, '_>,
    st: &mut GpuState,
    slabs: &mut [GpuSlab<'_>],
) -> Result<[[(usize, f64); PASSES]; 2]> {
    let GpuBuild {
        d,
        basis,
        threshold,
        factors,
        gpu,
        streams,
        scratch,
        most,
        depth,
        rows,
    } = *build;
    let g = streams.gpu();
    let sl = build_scratch(d, most, depth);
    let ring = &streams.streams()[..depth];
    let s0 = ring[0].stream();
    let records = BraRecords::form(
        basis,
        (d.n_shell, d.n_prim),
        &d.classes,
        threshold,
        s0,
        scratch,
        g,
        sl.records,
    )?;
    for fork in &ring[1..] {
        // A ring buffer's stream reads the records the first one formed.
        fork.fork_from(s0)?;
    }
    let mut pairs = scratch.pinned(g, sl.h_pairs);
    launch_tables(d, basis, &records, &mut pairs);
    let indices = pair_indices(ring, d, scratch, g, sl.pidx, sl.h_pidx)?;
    let order = launch_order(d);
    let bl = build_layout(d, most, depth);
    let GpuState { buf, pinned, .. } = st;
    let rects: Vec<DeviceTenant<f64>> = (bl.rect.iter())
        .map(|&at| buf.tenant(&bl.r.span::<f64>(at, most)))
        .collect();
    let tables_dev: Vec<DeviceTenant<i32>> = (bl.tables.iter())
        .map(|&at| {
            let len = bl.r.0[at] / size_of::<i32>();
            buf.tenant(&bl.r.span::<i32>(at, len))
        })
        .collect();
    let mut homes: Vec<Option<PinnedTenant<f64>>> = (bl.h_rect.iter())
        .map(|&at| Some(pinned.tenant(&bl.p.span::<f64>(at, most))))
        .collect();
    let base = lower_index(rows.run().start, 0);
    let passes: Vec<&'static [Pass]> = slabs.iter().map(|s| s.passes).collect();
    // The resident rows the turns write, and the host rows the landings,
    // with their fp32 copy's.
    let mut residents = Vec::new();
    let mut hosts = Vec::new();
    let mut copies = Vec::new();
    for s in slabs.iter_mut() {
        residents.push(&mut *s.resident);
        hosts.push(&mut *s.host);
        copies.push(s.copy.as_mut().map(|(r, h)| (&mut **r, &mut **h)));
    }
    let turns = (0..passes.len())
        .flat_map(|k| (rows.batches.iter().cloned().enumerate()).map(move |(i, b)| (k, i, b)));
    let mut on = Turns {
        tables: Tables {
            d,
            records: &records,
            pairs: &pairs,
            threshold,
            factors,
        },
        order: &order,
        ring,
        indices: &indices,
        layout: &bl,
        pinned,
        rects,
        tables_dev,
        raw: scratch.pinned(g, sl.h_raw),
        sub: SubPairs::new(),
        passes,
        residents,
        resident_count: rows.resident,
        at_resident: [0; 2],
        dropped: [[(0usize, 0.0f64); PASSES]; 2],
    };
    let mut landed = Hosts {
        base,
        rows: hosts,
        copies,
    };
    rotate(
        depth,
        turns,
        &mut homes,
        |homes, s, (k, i, b)| on.enqueue(homes, s, k, i, b),
        |homes, s, flight| landed.land(homes, s, flight),
    )?;
    cast_residents(gpu, ring, rows, &on.residents, &mut landed.copies)?;
    Ok(on.dropped)
}
