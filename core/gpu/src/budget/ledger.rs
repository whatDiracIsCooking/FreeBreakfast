//! The ledger: caps, counters, the `over` flag, the per-step table,
//! [`Ledger::finish`] and, after it, the scratch pools. The [`Budget`]
//! handle a step's `mem_budget` allocates through is `handle`'s, and the
//! table's text `table`'s.

mod handle;
mod table;

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, Weak};

use contracts::{debug_ensures, debug_requires};
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core::pack::{self, Packed, Reach, Region};
pub use handle::Budget;

use crate::budget::buffers::{DeviceBuf, Grant, Resident};
use crate::budget::lease::{Lease, LeaseRegion};
use crate::budget::raw::{Mem, RawBuf};
use crate::budget::{Backing, Caps, Kind, LockId, Rank};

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
    fn scratch(gpu: usize, kind: Kind) -> Self {
        match kind {
            Kind::Device => Self::Device(gpu),
            Kind::Pinned => Self::Pinned(gpu),
        }
    }

    /// A scratch column's gpu and kind: a scratch pool's, a region's, a lease's.
    fn gpu_kind(self) -> (usize, Kind) {
        match self {
            Self::Device(gpu) => (gpu, Kind::Device),
            Self::Pinned(gpu) => (gpu, Kind::Pinned),
            Self::Heap => unreachable!("no scratch is declared on the heap"),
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

/// A step's claim on a gpu's remainder at a rank, a list of units
/// ([`Budget::claim`]), and the leading units finish granted.
pub(crate) struct UnitClaim {
    pub(crate) step: &'static str,
    pub(crate) gpu: usize,
    pub(crate) rank: Rank,
    /// The first element of the gpu's run in the step's
    /// [`Budget::heap_resident`] buffers.
    pub(crate) at: usize,
    /// Each unit's device bytes and the heap elements it makes resident,
    /// in order.
    pub(crate) units: Vec<(u64, usize)>,
    pub(crate) granted: usize,
    /// The claim's handle, until finish fills it.
    pub(crate) grant: Option<Weak<OnceLock<Grant>>>,
}

impl UnitClaim {
    /// Whether finish granted every unit.
    fn whole(&self) -> bool {
        self.granted == self.units.len()
    }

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

/// The leading units of `units` whose device bytes together fit in `left`.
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

/// A [`Budget::heap_resident`] buffer: its resident ranges, which finish
/// decides by the step's claims, and what fills its handle.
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

/// One packed pool: a device or pinned column's scratch.
struct ScratchPool {
    column: Column,
    /// The declaring steps, in name order, with their declared bytes and
    /// their offsets in `packed`.
    steps: Vec<(&'static str, u64, u64)>,
    packed: Packed,
    buf: Option<RawBuf>,
}

/// One step's region of a scratch pool, for a test or a figure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionInfo {
    /// The declaring step.
    pub step: &'static str,
    /// The gpu.
    pub gpu: usize,
    /// Device or pinned.
    pub kind: Kind,
    /// The region's first byte in the scratch pool.
    pub offset: u64,
    /// Its bytes, as declared and aligned.
    pub bytes: u64,
}

impl RegionInfo {
    /// The byte past the region's last: no overflow, since finish checked
    /// it against its pool.
    fn end(&self) -> u64 {
        self.offset + self.bytes
    }

    /// Whether the two hold a byte of one scratch pool in common.
    fn meets(&self, other: &Self) -> bool {
        (self.gpu, self.kind) == (other.gpu, other.kind)
            && self.offset < other.end()
            && other.offset < self.end()
    }
}

/// The caps, the counters, the `over` flag, the per-step table and, after
/// finish, the scratch pools: one per run, owned by the bus.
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
    pools: OnceLock<Vec<ScratchPool>>,
    workspaces: Mutex<Vec<Option<DeviceBuf<u8>>>>,
    claims: Mutex<Vec<UnitClaim>>,
    heaps: Mutex<Vec<ResidentHeap>>,
    /// The live leases: each one's step and its regions, no two meeting.
    pub(crate) leased: Mutex<Vec<(String, Vec<RegionInfo>)>>,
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
    pub fn new(caps: Caps, backing: Backing, physical: Vec<i32>, nan_fill: bool) -> Self {
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        let n = physical.len();
        Self {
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
            pools: OnceLock::new(),
            workspaces: Mutex::new(Vec::new()),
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

    /// The device bytes charged to `gpu` so far; after finish, the packed
    /// scratch, the handle workspace and the remainder granted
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

    /// The budgeted heap so far: the plan's peak, what is checked against
    /// the host cap, whatever a run releases ([`Ledger::released`]).
    #[must_use]
    pub fn heap_total(&self) -> u64 {
        self.heap.load(Ordering::Acquire)
    }

    /// The heap bytes `step`'s body releases: its [`Resident::ViaHost`]
    /// buffers' resident ranges ([`HeapResident::release_resident`]). The
    /// same on a dry budget as on the run checked against the same caps; zero
    /// while open.
    ///
    /// [`HeapResident::release_resident`]: crate::budget::HeapResident::release_resident
    #[must_use]
    pub fn released(&self, step: &str) -> u64 {
        let released: usize = (locked(&self.heaps).iter())
            .filter(|h| h.step == step && h.resident == Resident::ViaHost)
            .map(|h| h.size * h.ranges.iter().map(ExactSizeIterator::len).sum::<usize>())
            .sum();
        released as u64
    }

    fn host_total(&self) -> u64 {
        self.heap_total() + (0..self.gpus()).map(|c| self.pinned_total(c)).sum::<u64>()
    }

    /// Whether the host total, the heap with every gpu's pinned bytes, is
    /// over the host cap: after finish, whether a refusal is the
    /// host cap's, whatever the device caps say.
    ///
    /// ```
    /// use fb_core_gpu::budget::{Backing, Cap, Caps, Ledger};
    ///
    /// let cap = |bytes| Cap { written: Some(bytes), used: bytes, reading: None };
    /// let caps = Caps { device: vec![cap(1 << 30)], host: cap(1 << 20) };
    /// let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    /// let _heap = ledger.budget("a").heap::<u8>(2 << 20);
    /// assert!(ledger.over_host());
    /// ```
    #[must_use]
    pub fn over_host(&self) -> bool {
        self.host_total() > self.caps.host.used
    }

    /// Run `execute`, an execute of the plan over this ledger, and keep
    /// the plain heap's peak growth during it, as the
    /// [`AllocationRecord`](crate::budget::AllocationRecord) saw it, for the
    /// table's unbudgeted line: nothing when the binary does not install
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
    /// let block = std::hint::black_box(vec![0u8; 4 << 20]);
    /// first.measure_execute(|| {
    ///     drop(block);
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

    /// `gpu`'s handle workspace, once finish has allocated it on
    /// an accepted real plan, moved out for its `GpuResources` to own
    /// (`bind_workspace`); `None` before, after the first take, or on a
    /// host-backed, dry or refused plan.
    #[must_use]
    pub fn take_workspace(&self, gpu: usize) -> Option<DeviceBuf<u8>> {
        locked(&self.workspaces).get_mut(gpu)?.take()
    }

    /// The bytes of `gpu`'s device cap finish granted the claims on its
    /// remainder ([`Budget::claim`]), summed over them: whole units, the
    /// same on a dry budget as on the run checked against the same cap.
    /// Zero while open, or with no claim.
    #[must_use]
    pub fn remainder(&self, gpu: usize) -> u64 {
        (locked(&self.claims).iter())
            .filter(|c| c.gpu == gpu)
            .map(UnitClaim::bytes)
            .sum()
    }

    /// Whether every claim granted a unit has each lower-ranked claim on
    /// its gpu granted whole.
    fn ranked(&self) -> bool {
        let claims = locked(&self.claims);
        (claims.iter()).all(|c| {
            c.granted == 0
                || (claims.iter())
                    .filter(|d| d.gpu == c.gpu && d.rank < c.rank)
                    .all(UnitClaim::whole)
        })
    }

    /// # Panics
    /// On a sealed ledger.
    fn assert_open(&self, step: &str) {
        assert!(!self.sealed(), "step '{step}' budgets on a sealed ledger");
    }

    /// Count `bytes` against the column's cap. Whether to allocate. The
    /// step's line, the counter and the flag move under the lines' lock, so
    /// a reader holding it on another worker sees them agree.
    #[debug_ensures(self.tallies(column), "the column's counter is its lines' sum")]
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

    /// Whether `column`'s counter is what its lines charged and, once
    /// finish has made its scratch pools, what it added: the column's
    /// packed scratch and, on a gpu's device column, the handle workspace
    /// and the remainder granted. Read under the lines' lock, which every
    /// charge holds.
    fn tallies(&self, column: Column) -> bool {
        let rows = locked(&self.rows);
        let charged: u64 = (rows.iter())
            .filter(|r| r.column == column)
            .map(|r| r.bytes)
            .sum();
        let added = self.pools.get().map_or(0, |pools| {
            let packed: u64 = (pools.iter())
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

    /// The budget DAG's last call, over the steps `names` and, for each,
    /// the steps it reads (`preds[i]`, indices into `names`).
    ///
    /// It packs each gpu and kind's scratch by the closure and by the
    /// locks the steps declared, the managers' and the GPUs'. The holders
    /// of one lock overlap in every scratch pool as an ordered pair would
    /// ([`fb_core::pack::share_lock`]). It adds each packed peak and the
    /// handle workspace to its counter and makes the same check. It grants
    /// each gpu's claims ([`Budget::claim`]) in rank order the leading
    /// units its device cap then holds, never past the cap, and a claim
    /// none once a lower rank was cut short. By those grants it gives each
    /// [`Budget::heap_resident`] buffer its resident ranges, and charges a
    /// [`Resident::Direct`] one its streamed elements. It checks the host
    /// total, the packed pinned scratch included, against the host cap.
    /// Then it either refuses the plan, or allocates the scratch pools and
    /// each gpu's workspace, fills every claim's and resident heap
    /// buffer's handle, and logs the table at `info`.
    ///
    /// # Errors
    /// The refusal, an `Allocation` error carrying the whole table, the
    /// same whatever order the steps budgeted in.
    ///
    /// # Panics
    /// If called twice, if a step outside `names` declared scratch, or if
    /// the packer put a region past its scratch pool.
    #[debug_requires(eq!(names.len(), preds.len()), "one predecessor list per step")]
    #[debug_ensures(
        self.columns().all(|c| self.tallies(c)),
        "every counter is its lines' sum, its packed scratch, its workspace and its grant"
    )]
    #[debug_ensures(self.over() || self.within(), "an accepted plan is within every cap")]
    #[debug_ensures(
        self.ranked(),
        "a claim granted a unit has every lower rank on its gpu granted whole"
    )]
    #[track_caller]
    pub fn finish(&self, names: &[&'static str], preds: &[Vec<usize>]) -> Status {
        let reach = self.shared_reach(names, preds);
        let rows = locked(&self.scratch).clone();
        let mut pools = Vec::new();
        for gpu in 0..self.gpus() {
            for (column, counter) in [
                (Column::Device(gpu), &self.device[gpu]),
                (Column::Pinned(gpu), &self.pinned[gpu]),
            ] {
                pools.push(self.packed_pool(names, &reach, &rows, column, counter));
            }
            self.grant_claims(gpu);
        }
        self.charge_streamed();
        if self.over_host() {
            self.over.store(true, Ordering::Release);
        }
        self.sealed.store(true, Ordering::Release);
        let refused = self.over();
        let make = !refused && self.backing.allocates();
        let workspaces = if make {
            self.allocate(&mut pools)
        } else {
            Vec::new()
        };
        self.fill_handles(make);
        assert!(self.pools.set(pools).is_ok(), "finish ran twice");
        *locked(&self.workspaces) = workspaces;
        if refused {
            return Err(self.refusal());
        }
        log::info!("{}", self.table());
        Ok(())
    }

    /// The steps' closure over `preds`, the holders of each declared lock
    /// made to overlap as an ordered pair would.
    ///
    /// A lock's holders, a manager's or a GPU's, never run at once: the
    /// wrapper releases a step's locks only after its step-end sync, so
    /// their scratch may overlap.
    fn shared_reach(&self, names: &[&'static str], preds: &[Vec<usize>]) -> Vec<Reach> {
        let mut reach = pack::closure(preds);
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
        reach
    }

    /// `column`'s scratch packed by `reach`, its peak added to `counter`.
    ///
    /// # Panics
    /// If a step outside `names` declared scratch, or if the packer put a
    /// region past its scratch pool.
    #[track_caller]
    fn packed_pool(
        &self,
        names: &[&'static str],
        reach: &[Reach],
        rows: &[Row],
        column: Column,
        counter: &AtomicU64,
    ) -> ScratchPool {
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
        let packed = pack::pack(reach, &regions);
        // Every region inside its scratch pool, whatever the packer's
        // quality: a lease's slices rest on it.
        for (r, &offset) in of.iter().zip(&packed.offsets) {
            let end = offset.checked_add(r.bytes);
            assert!(
                end.is_some_and(|end| end <= packed.peak),
                "step '{}' was packed past its pool",
                r.step
            );
        }
        counter.fetch_add(packed.peak, Ordering::AcqRel);
        ScratchPool {
            column,
            steps: of
                .iter()
                .zip(&packed.offsets)
                .map(|(r, &o)| (r.step, r.bytes, o))
                .collect(),
            packed,
            buf: None,
        }
    }

    /// `gpu`'s handle workspace charged, then its claims granted in rank
    /// order what its device cap leaves.
    fn grant_claims(&self, gpu: usize) {
        let total = self.device[gpu].fetch_add(WORKSPACE, Ordering::AcqRel) + WORKSPACE;
        if total > self.caps.device[gpu].used {
            self.over.store(true, Ordering::Release);
        }
        // The claims, last: every other charge of the gpu is in
        // `total`, so the grants are what the cap leaves and cannot
        // take the gpu over it. They are kept in rank order, and once
        // one is cut short every later rank is granted nothing.
        let mut left = self.caps.device[gpu].used.saturating_sub(total);
        let mut whole = true;
        for claim in locked(&self.claims).iter_mut().filter(|c| c.gpu == gpu) {
            claim.granted = if whole { fits(&claim.units, left) } else { 0 };
            whole = whole && claim.whole();
            left -= claim.bytes();
            self.device[gpu].fetch_add(claim.bytes(), Ordering::AcqRel);
        }
    }

    /// Each resident heap buffer's ranges, by the grants just made, and a
    /// `Direct` one charged its streamed elements.
    fn charge_streamed(&self) {
        let streamed: Vec<(&'static str, u64)> = {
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
        for (step, bytes) in streamed {
            self.charge(step, Column::Heap, bytes);
        }
    }

    /// An accepted plan's scratch pools allocated into `pools`, and each
    /// gpu's handle workspace, none on a host-backed plan.
    #[track_caller]
    fn allocate(&self, pools: &mut [ScratchPool]) -> Vec<Option<DeviceBuf<u8>>> {
        let mut workspaces = Vec::new();
        for pool in pools {
            if pool.packed.peak > 0 {
                let peak = usize::try_from(pool.packed.peak).expect("a pool fits the host");
                let (gpu, kind) = pool.column.gpu_kind();
                pool.buf = Some(self.take(self.mem(gpu, kind), peak));
            }
        }
        for gpu in 0..self.gpus() {
            // A host-backed plan has no handle to give a workspace.
            workspaces.push((self.backing == Backing::Real).then(|| {
                let bytes = crate::device::HANDLE_WORKSPACE_BYTES;
                let raw = self.take(self.mem(gpu, Kind::Device), bytes);
                DeviceBuf::new(Some(raw), bytes)
            }));
        }
        workspaces
    }

    /// Every claim's and resident heap buffer's handle filled, its memory
    /// made where `make`, an accepted plan that allocates, and only where
    /// the handle is still alive.
    #[track_caller]
    fn fill_handles(&self, make: bool) {
        for claim in locked(&self.claims).iter_mut() {
            let Some(cell) = claim.grant.take().and_then(|g| g.upgrade()) else {
                continue;
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Budget::claim checked the units' bytes against an allocation's"
            )]
            let bytes = claim.bytes() as usize;
            let buf = (make && bytes > 0).then(|| {
                let raw = self.take(self.mem(claim.gpu, Kind::Device), bytes);
                DeviceBuf::new(Some(raw), bytes)
            });
            #[expect(
                clippy::let_underscore_must_use,
                reason = "a claim's cell is set once: one already granted keeps its grant"
            )]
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
    }

    /// A refused plan's error: the caps that refused it, by name, so a
    /// caller tells the host's from a device's ([`Ledger::over_host`]), a
    /// reader too, and the whole table.
    fn refusal(&self) -> Error {
        let mut over: Vec<String> = (0..self.gpus())
            .filter(|&c| self.device_total(c) > self.caps.device[c].used)
            .map(|c| format!("gpu {c}'s device cap"))
            .collect();
        if self.over_host() {
            over.push("the host cap".to_owned());
        }
        Error::allocation(format!(
            "the plan is over its memory budget, past {}; nothing was run\n{}",
            over.join(" and "),
            self.table()
        ))
    }

    /// Every step's scratch region, after finish: by gpu, kind and
    /// step name.
    #[must_use]
    pub fn regions(&self) -> Vec<RegionInfo> {
        let mut out = Vec::new();
        for pool in self.pools.get().map_or(&[][..], Vec::as_slice) {
            let (gpu, kind) = pool.column.gpu_kind();
            for &(step, bytes, offset) in &pool.steps {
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

    /// `step`'s lease, made by hand where a run's wrapper makes it: a test
    /// build's alone (feature `test-support`).
    ///
    /// # Panics
    /// As the wrapper's: on an open ledger, on a dry or refused budget, or
    /// while a live lease is `step`'s or meets one of its regions.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn lease(&self, step: &str) -> Lease<'_> {
        self.lend(step)
    }

    /// `step`'s lease: its region of every scratch pool, for the length of one
    /// body. The wrapper makes it; a step is handed a reference.
    ///
    /// # Panics
    /// On an open ledger, on a dry or refused budget, while `step` already
    /// holds a lease, or while another step's lease holds bytes of one of
    /// its regions: two steps the DAG orders, or that share a lock, may be
    /// packed onto the same bytes, and one's lease is dropped before the
    /// other's is made.
    #[must_use]
    pub(crate) fn lend(&self, step: &str) -> Lease<'_> {
        let pools = self.pools.get().expect("a lease is made after budget mode");
        let (mut regions, mut records) = (Vec::new(), Vec::new());
        for pool in pools {
            let Some(&(name, bytes, offset)) = pool.steps.iter().find(|(s, ..)| *s == step) else {
                continue;
            };
            if bytes == 0 {
                continue;
            }
            let buf = pool
                .buf
                .as_ref()
                .expect("a lease is made on an accepted budget with real bytes");
            let (gpu, kind) = pool.column.gpu_kind();
            records.push(RegionInfo {
                step: name,
                gpu,
                kind,
                offset,
                bytes,
            });
            #[expect(
                clippy::cast_possible_truncation,
                reason = "finish checked every region against its pool"
            )]
            let (offset, bytes) = (offset as usize, bytes as usize);
            regions.push(LeaseRegion {
                gpu,
                kind,
                ptr: buf.ptr.wrapping_add(offset),
                bytes,
                host: buf.is_host(),
            });
        }
        {
            let mut leased = locked(&self.leased);
            assert!(
                !leased.iter().any(|(s, _)| s == step),
                "step '{step}' already holds a lease"
            );
            for r in &records {
                if let Some(held) = leased
                    .iter()
                    .flat_map(|(_, held)| held)
                    .find(|h| r.meets(h))
                {
                    panic!(
                        "step '{step}' leases bytes {}..{} of the {:?} scratch on gpu {}, which \
                         meet bytes {}..{} that step '{}' holds a lease of",
                        r.offset,
                        r.end(),
                        r.kind,
                        r.gpu,
                        held.offset,
                        held.end(),
                        held.step
                    );
                }
            }
            leased.push((step.to_owned(), records));
        }
        Lease {
            ledger: self,
            step: step.to_owned(),
            regions,
            carved: Mutex::new(Vec::new()),
        }
    }
}
