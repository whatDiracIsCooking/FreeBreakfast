//! The ledger: caps, counters, the `over` flag, the per-step table, the
//! final node and, after it, the scratch slabs. The [`Budget`] handle a
//! step's `mem_budget` allocates through is `handle`'s, and the table's
//! text `table`'s.

mod handle;
mod table;

pub use handle::Budget;
use std::any::Any;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, Weak};

use contracts::{debug_ensures, debug_invariant, debug_requires};
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core::pack::{self, Packed, Region};

use crate::budget::buffers::{DeviceBuf, Grant, HeapBuf, Plain, Resident};
use crate::budget::lease::{Lease, LeaseRegion};
use crate::budget::raw::{Mem, RawBuf};
use crate::budget::{Backing, Caps, Kind, LockId};

/// The handle workspace per gpu, in the counters' unit.
const WORKSPACE: u64 = crate::device::HANDLE_WORKSPACE_BYTES as u64;

/// A column of the table: what a counter sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Column {
    Device(usize),
    Pinned(usize),
    Heap,
}

impl Column {
    /// The column of `gpu`'s scratch of `kind`.
    fn scratch(gpu: usize, kind: Kind) -> Column {
        match kind {
            Kind::Device => Column::Device(gpu),
            Kind::Pinned => Column::Pinned(gpu),
        }
    }

    /// A scratch column's gpu and kind: a slab's, a region's, a lease's.
    fn gpu_kind(self) -> (usize, Kind) {
        match self {
            Column::Device(gpu) => (gpu, Kind::Device),
            Column::Pinned(gpu) => (gpu, Kind::Pinned),
            Column::Heap => unreachable!("no scratch is declared on the heap"),
        }
    }
}

/// A step's bytes in one column: what its `Output`s hold, or the scratch
/// it declared.
#[derive(Clone, Copy, Debug)]
struct Row {
    step: &'static str,
    column: Column,
    bytes: u64,
}

/// A step's claim on what a gpu's device cap leaves, and what the final
/// node granted it.
struct Remainder {
    step: &'static str,
    gpu: usize,
    /// The bytes of one unit, and the most units the step can use.
    unit: u64,
    most: u64,
    /// A claim in unequal units ([`Budget::remainder_steps`]): each
    /// unit's bytes and what it is home to, in order; empty for one in
    /// equal units of `unit` bytes.
    steps: Vec<(u64, u64)>,
    /// The units granted: none before the final node.
    granted: u64,
    /// Their memory, on an accepted plan that is not dry, until the step's
    /// lease takes it.
    buf: Option<RawBuf>,
}

#[debug_invariant(
    self.granted <= self.most && (self.steps.is_empty() || self.most == self.steps.len() as u64),
    "a claim is granted at most its most, which counts its unequal units"
)]
impl Remainder {
    /// The device bytes of its first `n` units.
    fn bytes(&self, n: u64) -> u64 {
        if self.steps.is_empty() {
            n * self.unit
        } else {
            self.steps[..n as usize].iter().map(|s| s.0).sum()
        }
    }

    /// The rows of a slab past its placed rows its first `n` units are
    /// home to ([`Budget::heap_past`]): a row an equal unit.
    fn rows(&self, n: u64) -> u64 {
        if self.steps.is_empty() {
            n
        } else {
            self.steps[..n as usize].iter().map(|s| s.1).sum()
        }
    }

    /// The heap bytes given back its first `n` units are home to
    /// ([`Budget::give_back`]): an equal unit's own bytes.
    fn home(&self, n: u64) -> u64 {
        if self.steps.is_empty() {
            self.bytes(n)
        } else {
            self.rows(n)
        }
    }

    /// The whole units `left` bytes hold, at most its most: the leading
    /// ones in order where they are unequal.
    fn fits(&self, left: u64) -> u64 {
        if self.steps.is_empty() {
            return (left / self.unit).min(self.most);
        }
        let mut sum = 0u64;
        (self.steps.iter())
            .take_while(|s| {
                sum = sum.saturating_add(s.0);
                sum <= left
            })
            .count() as u64
    }

    /// Whether every unit's bytes are whole elements of `size` bytes.
    fn whole_in(&self, size: u64) -> bool {
        if self.steps.is_empty() {
            self.unit.is_multiple_of(size)
        } else {
            self.steps.iter().all(|s| s.0.is_multiple_of(size))
        }
    }
}

/// Heap bytes a step declared its body gives back, and how many of them
/// the final node found the plan lets it.
struct Give {
    step: &'static str,
    bytes: u64,
    given: u64,
}

/// A heap slab whose first rows a device holds ([`Budget::heap_past`]):
/// the rows placed, decided by the final node, and the slab it made.
pub(crate) struct Past {
    pub(crate) step: &'static str,
    /// The slab's elements, an element's bytes, a row's elements and the
    /// rows placed at the call.
    pub(crate) len: usize,
    pub(crate) size: usize,
    pub(crate) row: usize,
    pub(crate) rows: usize,
    /// The leading elements a device holds: none before the final node.
    pub(crate) placed: usize,
    pub(crate) make: fn(usize, usize) -> Box<dyn Any + Send>,
    /// The slab, on an accepted plan that allocates, until the step's
    /// lease takes it.
    pub(crate) slab: Option<Box<dyn Any + Send>>,
}

/// A step's claim on a gpu's remainder in a list of units
/// ([`Budget::claim`]), and the leading units finish granted.
pub(crate) struct UnitClaim {
    pub(crate) step: &'static str,
    pub(crate) gpu: usize,
    /// The first element of the gpu's run in the step's resident heap
    /// buffers.
    pub(crate) at: usize,
    /// Each unit's device bytes and the heap elements it makes resident,
    /// in order.
    pub(crate) units: Vec<(u64, usize)>,
    pub(crate) granted: usize,
    /// The claim's handle, until finish fills it.
    pub(crate) grant: Option<Weak<OnceLock<Grant>>>,
}

impl UnitClaim {
    /// The granted units' device bytes.
    fn bytes(&self) -> u64 {
        self.units[..self.granted].iter().map(|u| u.0).sum()
    }

    /// The granted units' resident elements, from `at`, inside `len`.
    fn range(&self, len: usize) -> Range<usize> {
        let elements: usize = self.units[..self.granted].iter().map(|u| u.1).sum();
        self.at.min(len)..self.at.saturating_add(elements).min(len)
    }
}

/// The leading units of `units` whose device bytes together `left` holds.
#[debug_ensures(
    ret <= units.len() && units[..ret].iter().map(|u| u.0).sum::<u64>() <= left,
    "the units granted are the claim's, within what the cap leaves"
)]
fn fits(units: &[(u64, usize)], left: u64) -> usize {
    let mut sum = 0u64;
    (units.iter())
        .take_while(|u| {
            sum = sum.saturating_add(u.0);
            sum <= left
        })
        .count()
}

/// Makes a [`Budget::heap_resident`] buffer, given its resident ranges and
/// whether to allocate, and fills its handle: whether it allocated.
type Fill = Box<dyn FnOnce(&[Range<usize>], bool) -> bool + Send>;

/// A heap buffer whose resident rows a device holds
/// ([`Budget::heap_resident`]): the ranges finish decided by the step's
/// claims, and what fills its handle.
pub(crate) struct ResidentHeap {
    pub(crate) step: &'static str,
    /// The buffer's elements and an element's bytes.
    pub(crate) len: usize,
    pub(crate) size: usize,
    pub(crate) resident: Resident,
    /// Sorted and apart: none before finish.
    pub(crate) ranges: Vec<Range<usize>>,
    pub(crate) fill: Option<Fill>,
}

/// The resident ranges of a buffer of `len` elements of `step`'s, from
/// its granted `claims`: sorted, and those that meet joined.
fn resident_ranges(claims: &[UnitClaim], step: &str, len: usize) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = (claims.iter())
        .filter(|c| c.step == step)
        .map(|c| c.range(len))
        .filter(|r| !r.is_empty())
        .collect();
    ranges.sort_by_key(|r| r.start);
    let mut joined: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for r in ranges {
        match joined.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => joined.push(r),
        }
    }
    joined
}

/// One packed slab: a device or pinned column's scratch.
struct ScratchPool {
    column: Column,
    /// The declaring steps, in name order, with their declared bytes and
    /// their offsets in `packed`.
    steps: Vec<(&'static str, u64, u64)>,
    packed: Packed,
    buf: Option<RawBuf>,
}

/// One step's region of a slab, for a test or a figure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionInfo {
    /// The declaring step.
    pub step: &'static str,
    /// The gpu.
    pub gpu: usize,
    /// Device or pinned.
    pub kind: Kind,
    /// The region's first byte in the slab.
    pub offset: u64,
    /// Its bytes, as declared and aligned.
    pub bytes: u64,
}

/// The caps, the counters, the `over` flag, the per-step table and, after
/// the final node, the scratch slabs: one per run, held by the bus.
pub struct Ledger {
    caps: Caps,
    backing: Backing,
    /// Each gpu's physical device.
    pub(crate) physical: Vec<i32>,
    nan_fill: bool,
    device: Vec<AtomicU64>,
    pinned: Vec<AtomicU64>,
    heap: AtomicU64,
    over: AtomicBool,
    sealed: AtomicBool,
    allocations: AtomicU64,
    rows: Mutex<Vec<Row>>,
    scratch: Mutex<Vec<Row>>,
    locks: Mutex<Vec<(&'static str, LockId)>>,
    slabs: OnceLock<Vec<ScratchPool>>,
    workspaces: Mutex<Vec<Option<DeviceBuf<u8>>>>,
    remainders: Mutex<Vec<Remainder>>,
    gives: Mutex<Vec<Give>>,
    pasts: Mutex<Vec<Past>>,
    claims: Mutex<Vec<UnitClaim>>,
    heaps: Mutex<Vec<ResidentHeap>>,
    /// The steps holding a lease now.
    pub(crate) leased: Mutex<Vec<String>>,
    /// The last execute's peak heap growth, `u64::MAX` before one was
    /// measured.
    heap_growth: AtomicU64,
}

/// `m`'s guard, poisoned or not. Every critical section of the budget
/// leaves its vector whole, and a step that panicked in the flow fails the
/// run (`RunError::Panicked`), so what it left behind is never read as a
/// result.
pub(crate) fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Ledger {
    /// An empty ledger over `caps`, one gpu per entry of `physical` (the
    /// device each gpu is on; two gpus may name one device). With
    /// `nan_fill`, the wrapper fills each lease with NaN before the body.
    #[debug_requires(eq!(caps.device.len(), physical.len()), "one device cap per gpu")]
    #[must_use]
    pub fn new(caps: Caps, backing: Backing, physical: Vec<i32>, nan_fill: bool) -> Ledger {
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        let n = physical.len();
        Ledger {
            caps,
            backing,
            physical,
            nan_fill,
            device: zeros(n),
            pinned: zeros(n),
            heap: AtomicU64::new(0),
            over: AtomicBool::new(false),
            sealed: AtomicBool::new(false),
            allocations: AtomicU64::new(0),
            rows: Mutex::new(Vec::new()),
            scratch: Mutex::new(Vec::new()),
            locks: Mutex::new(Vec::new()),
            slabs: OnceLock::new(),
            workspaces: Mutex::new(Vec::new()),
            remainders: Mutex::new(Vec::new()),
            gives: Mutex::new(Vec::new()),
            pasts: Mutex::new(Vec::new()),
            claims: Mutex::new(Vec::new()),
            heaps: Mutex::new(Vec::new()),
            leased: Mutex::new(Vec::new()),
            heap_growth: AtomicU64::new(u64::MAX),
        }
    }

    /// Where the bytes come from.
    #[must_use]
    pub fn backing(&self) -> Backing {
        self.backing
    }

    /// The gpus.
    #[must_use]
    pub fn gpus(&self) -> usize {
        self.physical.len()
    }

    /// The caps.
    #[must_use]
    pub fn caps(&self) -> &Caps {
        &self.caps
    }

    /// Whether the wrapper fills each lease with NaN before the body.
    #[must_use]
    pub fn nan_fill(&self) -> bool {
        self.nan_fill
    }

    /// Whether some charge went over its cap.
    #[must_use]
    pub fn over(&self) -> bool {
        self.over.load(Ordering::Acquire)
    }

    /// Whether [`Ledger::finish`] has run: nothing is budgeted after it.
    #[must_use]
    pub(crate) fn sealed(&self) -> bool {
        self.sealed.load(Ordering::Acquire)
    }

    /// The allocations this ledger has made: the same before and after an
    /// execute, since a body has no `Budget`.
    #[must_use]
    pub fn allocations(&self) -> u64 {
        self.allocations.load(Ordering::Acquire)
    }

    /// The device bytes charged to `gpu` so far; after the final node, the
    /// packed scratch, the handle workspace and the remainder granted
    /// ([`Ledger::remainder`]) are in it.
    #[must_use]
    pub fn device_total(&self, gpu: usize) -> u64 {
        self.device[gpu].load(Ordering::Acquire)
    }

    /// The pinned bytes charged for `gpu` so far.
    #[must_use]
    pub(crate) fn pinned_total(&self, gpu: usize) -> u64 {
        self.pinned[gpu].load(Ordering::Acquire)
    }

    /// The budgeted heap so far: the plan's peak, what is held against the
    /// host cap, whatever a run gives back ([`Ledger::given_back`]).
    #[must_use]
    pub fn heap_total(&self) -> u64 {
        self.heap.load(Ordering::Acquire)
    }

    /// The heap bytes the final node found `step`'s body gives back: what
    /// it declared ([`Budget::give_back`]), or, where it claimed
    /// remainders ([`Budget::remainder`]), at most the bytes they were
    /// granted; and its [`Resident::ViaHost`] buffers' resident ranges,
    /// which its body releases ([`HeapResident::release_resident`]). The
    /// same on a dry budget as on the run held to the same caps; zero
    /// before the final node.
    ///
    /// [`HeapResident::release_resident`]: crate::budget::HeapResident::release_resident
    #[must_use]
    pub fn given_back(&self, step: &str) -> u64 {
        let declared: u64 = (locked(&self.gives).iter())
            .filter(|g| g.step == step)
            .map(|g| g.given)
            .sum();
        let released: usize = (locked(&self.heaps).iter())
            .filter(|h| h.step == step && h.resident == Resident::ViaHost)
            .map(|h| h.size * h.ranges.iter().map(ExactSizeIterator::len).sum::<usize>())
            .sum();
        declared + released as u64
    }

    fn host_total(&self) -> u64 {
        self.heap_total() + (0..self.gpus()).map(|c| self.pinned_total(c)).sum::<u64>()
    }

    /// Whether the host total, the heap with every gpu's pinned bytes, is
    /// over the host cap: after the final node, whether a refusal is the
    /// host cap's, whatever the device caps say.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// let caps = Caps { device: vec![cap(1 << 30)], host: cap(1 << 20) };
    /// let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    /// let _slab = ledger.budget("a").heap::<u8>(2 << 20);
    /// assert!(ledger.over_host());
    /// ```
    #[must_use]
    pub fn over_host(&self) -> bool {
        self.host_total() > self.caps.host.used
    }

    /// Run `execute`, an execute of the plan over this ledger, and keep
    /// the plain heap's peak growth during it, as the
    /// [`AllocationRecord`](crate::budget::AllocationRecord) saw it, for the
    /// table's unbudgeted row: nothing when the binary does not install
    /// the record. The growth is the largest rise of the heap above the
    /// least it was before that rise, so at least the largest single
    /// allocation made during the execute. Process wide, so another
    /// plan's allocations meanwhile count too, but its frees cannot pull
    /// the growth under one of this execute's allocations; and its start
    /// does not reset this one's: an execute that starts while this one
    /// runs leaves the rise it reads alone.
    ///
    /// ```
    /// use std::sync::mpsc::channel;
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// #[global_allocator]
    /// static RECORD: fb_core_gpu::budget::AllocationRecord = fb_core_gpu::budget::AllocationRecord;
    ///
    /// let ledger = || {
    ///     let cap = Cap { written: Some(1 << 30), used: 1 << 30, reading: None };
    ///     Ledger::new(Caps { device: vec![cap], host: cap }, Backing::Host, vec![0], false)
    /// };
    /// let (first, second) = (ledger(), ledger());
    /// let (freed, on_freed) = channel();
    /// let (ended, on_ended) = channel();
    /// std::thread::scope(|s| {
    ///     let first = &first;
    ///     s.spawn(move || {
    ///         first.measure_execute(|| {
    ///             drop(std::hint::black_box(vec![0u8; 512 << 10]));
    ///             freed.send(()).unwrap();
    ///             on_ended.recv().unwrap();
    ///         })
    ///     });
    ///     // The second execute begins after the first's allocation is
    ///     // freed, and ends before the first does.
    ///     on_freed.recv().unwrap();
    ///     second.measure_execute(|| ());
    ///     ended.send(()).unwrap();
    /// });
    /// assert!(first.heap_growth().unwrap() >= 512 << 10);
    ///
    /// // A free during the execute, of a 4 MiB block made before it, does
    /// // not hide a later allocation: the growth is its rise.
    /// let held = std::hint::black_box(vec![0u8; 4 << 20]);
    /// first.measure_execute(|| {
    ///     drop(held);
    ///     drop(std::hint::black_box(vec![0u8; 512 << 10]));
    /// });
    /// assert!(first.heap_growth().unwrap() >= 512 << 10);
    /// ```
    pub fn measure_execute<R>(&self, execute: impl FnOnce() -> R) -> R {
        let (value, grown) = crate::budget::record::growth(execute);
        if let Some(grown) = grown {
            self.heap_growth.store(grown, Ordering::Release);
        }
        value
    }

    /// The last execute's peak heap growth, if one was measured
    /// ([`Ledger::measure_execute`]).
    #[must_use]
    pub fn heap_growth(&self) -> Option<u64> {
        Some(self.heap_growth.load(Ordering::Acquire)).filter(|&g| g != u64::MAX)
    }

    /// The locks `step` declared, in rank order: every manager first, then
    /// the GPUs by index.
    #[must_use]
    pub(crate) fn locks_of(&self, step: &str) -> Vec<LockId> {
        let mut locks: Vec<LockId> = locked(&self.locks)
            .iter()
            .filter(|(s, _)| *s == step)
            .map(|&(_, l)| l)
            .collect();
        locks.sort_unstable();
        locks.dedup();
        locks
    }

    /// `gpu`'s handle workspace, once the final node has allocated it on
    /// an accepted real plan, moved out for its `GpuResources` to own
    /// (`bind_workspace`); `None` before, after the first take, or on a
    /// host-backed, dry or refused plan.
    #[must_use]
    pub fn take_workspace(&self, gpu: usize) -> Option<DeviceBuf<u8>> {
        locked(&self.workspaces).get_mut(gpu)?.take()
    }

    /// The bytes of `gpu`'s device cap the final node granted the step
    /// that claimed its remainder ([`Budget::remainder`],
    /// [`Budget::claim`]): whole units, the same on a dry budget as on
    /// the run held to the same cap. Zero before the final node, or with
    /// no claim.
    #[must_use]
    pub fn remainder(&self, gpu: usize) -> u64 {
        let remainder = (locked(&self.remainders).iter())
            .find(|r| r.gpu == gpu)
            .map_or(0, |r| r.bytes(r.granted));
        let claim = (locked(&self.claims).iter())
            .find(|c| c.gpu == gpu)
            .map_or(0, UnitClaim::bytes);
        remainder + claim
    }

    /// `step`'s remainder on `gpu`, moved out for its `Output` to own:
    /// [`Lease::remainder`]'s body.
    ///
    /// # Panics
    /// If the claim's unit is not a whole number of `T`.
    pub(crate) fn take_remainder<T: Plain>(&self, step: &str, gpu: usize) -> Option<DeviceBuf<T>> {
        let mut claims = locked(&self.remainders);
        let claim = claims.iter_mut().find(|r| r.step == step && r.gpu == gpu)?;
        assert!(
            claim.whole_in(size_of::<T>() as u64),
            "step '{step}' takes its remainder on gpu {gpu}, units of {} bytes, as elements of \
             {} bytes",
            if claim.steps.is_empty() {
                format!("{}", claim.unit)
            } else {
                format!("{:?}", claim.steps.iter().map(|s| s.0).collect::<Vec<_>>())
            },
            size_of::<T>()
        );
        let raw = claim.buf.take()?;
        let len = raw.bytes / size_of::<T>();
        Some(DeviceBuf::new(Some(raw), len))
    }

    /// `step`'s next slab of `T` the final node made
    /// ([`Budget::heap_past`]), in the order declared, moved out for its
    /// `Output` to own: [`Lease::heap`]'s body.
    pub(crate) fn take_heap<T: Plain>(&self, step: &str) -> Option<HeapBuf<T>> {
        let mut pasts = locked(&self.pasts);
        let past = pasts
            .iter_mut()
            .find(|p| p.step == step && p.slab.as_ref().is_some_and(|s| s.is::<HeapBuf<T>>()))?;
        past.slab.take()?.downcast().ok().map(|slab| *slab)
    }

    /// What `step`'s heap row holds less what it already declared it gives
    /// back: the most a further [`Budget::give_back`] may declare.
    fn heap_kept(&self, step: &str) -> u64 {
        let charged = locked(&self.rows)
            .iter()
            .find(|r| r.step == step && r.column == Column::Heap)
            .map_or(0, |r| r.bytes);
        let declared: u64 = locked(&self.gives)
            .iter()
            .filter(|g| g.step == step)
            .map(|g| g.bytes)
            .sum();
        charged.saturating_sub(declared)
    }

    /// # Panics
    /// After the final node.
    fn assert_open(&self, step: &str) {
        assert!(
            !self.sealed(),
            "step '{step}' budgets after the budget DAG's final node"
        );
    }

    /// Count `bytes` against the column's cap. Whether to allocate. The
    /// row, the counter and the flag move under the rows' lock, so a
    /// reader holding it on another worker sees them agree.
    #[debug_ensures(self.tallies(column), "the column's counter is its rows' sum")]
    fn charge(&self, step: &'static str, column: Column, bytes: u64) -> bool {
        self.assert_open(step);
        let mut rows = locked(&self.rows);
        match rows
            .iter_mut()
            .find(|r| r.step == step && r.column == column)
        {
            Some(row) => row.bytes += bytes,
            None => rows.push(Row {
                step,
                column,
                bytes,
            }),
        }
        let over = match column {
            Column::Device(c) => {
                self.device[c].fetch_add(bytes, Ordering::AcqRel) + bytes > self.caps.device[c].used
            }
            // The host is checked at every call, before the pages are
            // touched: heap and pinned bytes are one counter against it.
            Column::Pinned(c) => {
                self.pinned[c].fetch_add(bytes, Ordering::AcqRel);
                self.host_total() > self.caps.host.used
            }
            Column::Heap => {
                self.heap.fetch_add(bytes, Ordering::AcqRel);
                self.host_total() > self.caps.host.used
            }
        };
        if over {
            self.over.store(true, Ordering::Release);
        }
        drop(rows);
        !self.over() && self.backing.allocates() && bytes > 0
    }

    /// The counter of `column`.
    fn counter(&self, column: Column) -> u64 {
        match column {
            Column::Device(c) => self.device_total(c),
            Column::Pinned(c) => self.pinned_total(c),
            Column::Heap => self.heap_total(),
        }
    }

    /// Whether `column`'s counter is what its rows charged and, once the
    /// final node has made its slabs, what it added: the column's packed
    /// scratch and, on a gpu's device column, the handle workspace and
    /// the remainder granted. Read under the rows' lock, which every
    /// charge holds.
    fn tallies(&self, column: Column) -> bool {
        let rows = locked(&self.rows);
        let charged: u64 = (rows.iter())
            .filter(|r| r.column == column)
            .map(|r| r.bytes)
            .sum();
        let added = self.slabs.get().map_or(0, |slabs| {
            let packed: u64 = (slabs.iter())
                .filter(|s| s.column == column)
                .map(|s| s.packed.peak)
                .sum();
            match column {
                Column::Device(gpu) => packed + WORKSPACE + self.remainder(gpu),
                Column::Pinned(_) | Column::Heap => packed,
            }
        });
        self.counter(column) == charged + added
    }

    /// Every column of the ledger.
    fn columns(&self) -> impl Iterator<Item = Column> {
        (0..self.gpus())
            .flat_map(|c| [Column::Device(c), Column::Pinned(c)])
            .chain([Column::Heap])
    }

    /// Whether every gpu's device counter is within its cap, and the host
    /// total within the host's.
    fn within(&self) -> bool {
        (0..self.gpus()).all(|c| self.device_total(c) <= self.caps.device[c].used)
            && self.host_total() <= self.caps.host.used
    }

    fn mem(&self, gpu: usize, kind: Kind) -> Mem {
        match (self.backing, kind) {
            (Backing::Real, Kind::Device) => Mem::Device(self.physical[gpu]),
            (Backing::Real, Kind::Pinned) => Mem::Pinned,
            _ => Mem::Heap,
        }
    }

    #[track_caller]
    fn take(&self, mem: Mem, bytes: usize) -> RawBuf {
        self.allocations.fetch_add(1, Ordering::AcqRel);
        RawBuf::new(mem, bytes)
    }

    /// The budget DAG's final node, over the steps `names` and, for each,
    /// the steps it reads (`preds[i]`, indices into `names`). Packs each
    /// gpu and kind's scratch rows by the closure and the locks the steps
    /// declared, the managers' and the GPUs', the holders of one lock
    /// sharing on every slab as an ordered
    /// pair would ([`fb_core::pack::share_lock`]), adds each packed peak
    /// and the handle workspace to its counter and makes the same check,
    /// grants each gpu's claimed remainder ([`Budget::remainder`],
    /// [`Budget::claim`]) from what its device cap then leaves, in whole
    /// units and never past the cap, charges each slab whose first rows a
    /// device holds the rest of it, by those grants ([`Budget::heap_past`]),
    /// and each resident heap buffer its ranges by them
    /// ([`Budget::heap_resident`]), decides which declared
    /// heap bytes a run gives back ([`Budget::give_back`]), holds the host
    /// total with the packed pinned scratch against the host cap, and then
    /// either refuses the plan or allocates the slabs, each gpu's
    /// workspace, each remainder granted and each such heap slab, fills
    /// every claim's and resident heap buffer's handle, and logs the table
    /// at `info`.
    ///
    /// # Errors
    /// The refusal, an `Allocation` error carrying the whole table, the
    /// same whatever order the steps budgeted in.
    ///
    /// # Panics
    /// If called twice, if a step outside `names` declared scratch, or if
    /// the packer placed a region past its slab.
    #[debug_requires(eq!(names.len(), preds.len()), "one predecessor list per step")]
    #[debug_ensures(
        self.columns().all(|c| self.tallies(c)),
        "every counter is its rows' sum, its packed scratch, its workspace and its grant"
    )]
    #[debug_ensures(self.over() || self.within(), "an accepted plan is within every cap")]
    #[track_caller]
    pub fn finish(&self, names: &[&'static str], preds: &[Vec<usize>]) -> Status {
        let mut reach = pack::closure(preds);
        // A lock's holders, a manager's or a GPU's, never run at once: the
        // wrapper releases a step's locks only after its step-end sync, so
        // they may share.
        let declared = locked(&self.locks).clone();
        let mut locks: Vec<LockId> = declared.iter().map(|&(_, l)| l).collect();
        locks.sort_unstable();
        locks.dedup();
        for lock in locks {
            let holders: Vec<usize> = (0..names.len())
                .filter(|&i| declared.contains(&(names[i], lock)))
                .collect();
            pack::share_lock(&mut reach, &holders);
        }
        let rows = locked(&self.scratch).clone();
        let mut slabs = Vec::new();
        for gpu in 0..self.gpus() {
            for (column, counter) in [
                (Column::Device(gpu), &self.device[gpu]),
                (Column::Pinned(gpu), &self.pinned[gpu]),
            ] {
                let mut of: Vec<&Row> = rows.iter().filter(|r| r.column == column).collect();
                // Name order: the table and the offsets are the same
                // whatever order the steps declared in.
                of.sort_by_key(|r| r.step);
                let regions: Vec<Region> = of
                    .iter()
                    .map(|r| Region {
                        step: names
                            .iter()
                            .position(|n| *n == r.step)
                            .unwrap_or_else(|| panic!("step '{}' is not in the plan", r.step)),
                        name: r.step,
                        bytes: r.bytes,
                    })
                    .collect();
                let packed = pack::pack(&reach, &regions);
                // Every region inside its slab, whatever the packer's
                // quality: a lease's slices rest on it.
                for (r, &offset) in of.iter().zip(&packed.offsets) {
                    let end = offset.checked_add(r.bytes);
                    assert!(
                        end.is_some_and(|end| end <= packed.peak),
                        "step '{}' was packed past its slab",
                        r.step
                    );
                }
                counter.fetch_add(packed.peak, Ordering::AcqRel);
                slabs.push(ScratchPool {
                    column,
                    steps: of
                        .iter()
                        .zip(&packed.offsets)
                        .map(|(r, &o)| (r.step, r.bytes, o))
                        .collect(),
                    packed,
                    buf: None,
                });
            }
            let total = self.device[gpu].fetch_add(WORKSPACE, Ordering::AcqRel) + WORKSPACE;
            if total > self.caps.device[gpu].used {
                self.over.store(true, Ordering::Release);
            }
            // The remainder, last: every other charge of the gpu is in
            // `total`, so the grant is what the cap leaves and cannot
            // take the gpu over it.
            let left = self.caps.device[gpu].used.saturating_sub(total);
            if let Some(claim) = locked(&self.remainders).iter_mut().find(|r| r.gpu == gpu) {
                claim.granted = claim.fits(left);
                self.device[gpu].fetch_add(claim.bytes(claim.granted), Ordering::AcqRel);
            }
            if let Some(claim) = locked(&self.claims).iter_mut().find(|c| c.gpu == gpu) {
                claim.granted = fits(&claim.units, left);
                self.device[gpu].fetch_add(claim.bytes(), Ordering::AcqRel);
            }
        }
        // A slab whose first rows a device holds is charged the rest, by
        // the grants just made.
        let held: Vec<(&'static str, u64)> = {
            let claims = locked(&self.remainders);
            let mut pasts = locked(&self.pasts);
            pasts
                .iter_mut()
                .map(|p| {
                    let units: u64 = (claims.iter().filter(|r| r.step == p.step))
                        .map(|r| r.rows(r.granted))
                        .sum();
                    let rows = (p.rows as u64).saturating_add(units);
                    let placed = (p.row as u64).saturating_mul(rows).min(p.len as u64);
                    p.placed = placed as usize;
                    (p.step, ((p.len - p.placed) * p.size) as u64)
                })
                .collect()
        };
        for (step, bytes) in held {
            self.charge(step, Column::Heap, bytes);
        }
        // A resident heap buffer's ranges, by the grants just made: under
        // `Direct` it is charged the rest.
        let held: Vec<(&'static str, u64)> = {
            let claims = locked(&self.claims);
            let mut heaps = locked(&self.heaps);
            (heaps.iter_mut())
                .filter_map(|h| {
                    h.ranges = resident_ranges(&claims, h.step, h.len);
                    let resident: usize = h.ranges.iter().map(ExactSizeIterator::len).sum();
                    (h.resident == Resident::Direct)
                        .then(|| (h.step, ((h.len - resident) * h.size) as u64))
                })
                .collect()
        };
        for (step, bytes) in held {
            self.charge(step, Column::Heap, bytes);
        }
        if self.over_host() {
            self.over.store(true, Ordering::Release);
        }
        // What a run gives back, decided here and nowhere later, by the
        // grants just made.
        {
            let claims = locked(&self.remainders);
            // A step's declared bytes are at home in what its claims were
            // granted: so many of them go, in the order declared, and the
            // rest stay. A step that claimed nothing gives back all.
            let mut gives = locked(&self.gives);
            for i in 0..gives.len() {
                let step = gives[i].step;
                let mut home = if claims.iter().any(|r| r.step == step) {
                    (claims.iter().filter(|r| r.step == step))
                        .map(|r| r.home(r.granted))
                        .sum()
                } else {
                    u64::MAX
                };
                home -= (gives[..i].iter().filter(|g| g.step == step))
                    .map(|g| g.given)
                    .sum::<u64>();
                gives[i].given = gives[i].bytes.min(home);
            }
        }
        self.sealed.store(true, Ordering::Release);
        let refused = self.over();
        let mut workspaces = Vec::new();
        if !refused && self.backing.allocates() {
            for slab in &mut slabs {
                if slab.packed.peak > 0 {
                    let peak = usize::try_from(slab.packed.peak).expect("a slab fits the host");
                    let (gpu, kind) = slab.column.gpu_kind();
                    slab.buf = Some(self.take(self.mem(gpu, kind), peak));
                }
            }
            for gpu in 0..self.gpus() {
                // A host-backed plan has no handle to give a workspace.
                workspaces.push((self.backing == Backing::Real).then(|| {
                    let raw = self.take(self.mem(gpu, Kind::Device), WORKSPACE as usize);
                    DeviceBuf::new(Some(raw), WORKSPACE as usize)
                }));
            }
            for past in locked(&self.pasts).iter_mut() {
                past.slab = Some((past.make)(past.len, past.placed));
                self.allocations.fetch_add(1, Ordering::AcqRel);
            }
            for claim in locked(&self.remainders).iter_mut() {
                // Fits: `Budget::remainder` held `most` units to an
                // allocation's bytes.
                let granted = claim.bytes(claim.granted) as usize;
                if granted > 0 {
                    claim.buf = Some(self.take(self.mem(claim.gpu, Kind::Device), granted));
                }
            }
        }
        // Every claim's and resident heap buffer's handle is filled, its
        // memory made on an accepted plan that allocates, and only where
        // the handle is still held.
        let make = !refused && self.backing.allocates();
        for claim in locked(&self.claims).iter_mut() {
            let Some(cell) = claim.grant.take().and_then(|g| g.upgrade()) else {
                continue;
            };
            // Fits: `Budget::claim` held the units' bytes to an
            // allocation's.
            let bytes = claim.bytes() as usize;
            let buf = (make && bytes > 0).then(|| {
                let raw = self.take(self.mem(claim.gpu, Kind::Device), bytes);
                DeviceBuf::new(Some(raw), bytes)
            });
            let _ = cell.set(Grant {
                units: claim.granted,
                buf,
            });
        }
        for heap in locked(&self.heaps).iter_mut() {
            if let Some(fill) = heap.fill.take()
                && fill(&heap.ranges, make)
            {
                self.allocations.fetch_add(1, Ordering::AcqRel);
            }
        }
        assert!(
            self.slabs.set(slabs).is_ok(),
            "the budget DAG's final node ran twice"
        );
        *locked(&self.workspaces) = workspaces;
        if refused {
            // The caps that refused it, by name: a caller tells the host's
            // from a device's ([`Ledger::over_host`]), a reader too.
            let mut over: Vec<String> = (0..self.gpus())
                .filter(|&c| self.device_total(c) > self.caps.device[c].used)
                .map(|c| format!("gpu {c}'s device cap"))
                .collect();
            if self.over_host() {
                over.push("the host cap".to_owned());
            }
            return Err(Error::allocation(format!(
                "the plan is over its memory budget, past {}; nothing was run\n{}",
                over.join(" and "),
                self.table()
            )));
        }
        log::info!("{}", self.table());
        Ok(())
    }

    /// Every step's scratch region, after the final node: by gpu, kind and
    /// step name.
    #[must_use]
    pub fn regions(&self) -> Vec<RegionInfo> {
        let mut out = Vec::new();
        for slab in self.slabs.get().map_or(&[][..], Vec::as_slice) {
            let (gpu, kind) = slab.column.gpu_kind();
            for &(step, bytes, offset) in &slab.steps {
                out.push(RegionInfo {
                    step,
                    gpu,
                    kind,
                    offset,
                    bytes,
                });
            }
        }
        out
    }

    /// `step`'s lease: its region of every slab, for the length of one
    /// body. The wrapper makes it; a step is handed a reference.
    ///
    /// # Panics
    /// Before the final node, on a dry or refused budget, or while `step`
    /// already holds a lease.
    #[must_use]
    pub fn lease(&self, step: &str) -> Lease<'_> {
        let slabs = self.slabs.get().expect("a lease is made after budget mode");
        let mut regions = Vec::new();
        for slab in slabs {
            let Some(&(_, bytes, offset)) = slab.steps.iter().find(|(s, ..)| *s == step) else {
                continue;
            };
            if bytes == 0 {
                continue;
            }
            let buf = slab
                .buf
                .as_ref()
                .expect("a lease is made on an accepted budget with real bytes");
            let (gpu, kind) = slab.column.gpu_kind();
            regions.push(LeaseRegion {
                gpu,
                kind,
                // In range: `finish` checked every region against its slab.
                ptr: buf.ptr.wrapping_add(offset as usize),
                bytes: bytes as usize,
                host: buf.is_host(),
            });
        }
        {
            let mut leased = locked(&self.leased);
            assert!(
                !leased.iter().any(|s| s == step),
                "step '{step}' already holds a lease"
            );
            leased.push(step.to_owned());
        }
        Lease {
            ledger: self,
            step: step.to_owned(),
            regions,
            carved: Mutex::new(Vec::new()),
        }
    }
}
