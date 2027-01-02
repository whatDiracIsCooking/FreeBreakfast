//! The step wrapper on a card (tier 4): a real plan over device 0, where
//! the wrapper makes the step's stream, takes its declared locks in rank
//! order, binds gpu0's handle workspace, fills its device scratch with NaN
//! in the ledger's test mode, and syncs before it releases, once per GPU
//! and never before the body. The allocation record is installed, as in the steps' test binaries,
//! so the wrapper watches each body here too (`docs/memory.md`, "The budget").

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::sync::{Arc, Mutex, PoisonError};

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, Span,
};
use fb_core_gpu::device::sync_meter;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};

/// Held by each test for its whole length: the host-wait count is the
/// process's, so no other test may wait while one counts.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The allocation record: every body the wrapper calls in this binary is
/// watched, and each execute's heap growth measured.
#[global_allocator]
static RECORD: fb_core_gpu::budget::AllocationRecord = fb_core_gpu::budget::AllocationRecord;

const N: usize = 1024;

/// The bytes W's body fills again and again ahead of its upload.
const BUSY: usize = 64 << 20;

struct Card {
    ledger: Ledger,
    locks: Locks,
    x: Slot<Out>,
    y: Slot<Out>,
    w: Slot<Written>,
    /// [`Bus::writes`].
    writes: bool,
    /// [`Bus::sync_stages`].
    sync_stages: bool,
}

#[derive(Default)]
struct Out {
    /// The step's device scratch as each body found it.
    found: Vec<f64>,
    /// The locks the body was handed, as the wrapper took them.
    taken: Vec<LockId>,
}

impl Bus for Card {
    type Shared = ();
    fn shared(&self) -> &() {
        &()
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
    fn sync_stages(&self) -> bool {
        self.sync_stages
    }
    fn writes(&self, _: &'static str) -> bool {
        self.writes
    }
}

fn layout() -> (Layout, Span<f64>, Span<f64>) {
    let mut l = Layout::new();
    let device = l.span::<f64>(N);
    let staged = l.span::<f64>(N);
    (l, device, staged)
}

#[derive(Clone, Copy)]
struct X;
impl Step<Card> for X {
    const NAME: &'static str = "x";
    type Output = Out;
    type Reads = ();
    type Request = ();
    fn slot(bus: &Card) -> &Slot<Out> {
        &bus.x
    }
    fn placement(_: &()) -> Placement {
        Placement::Gpu0
    }
    fn mem_budget(_: &(), budget: &Budget<'_>) -> Result<Out> {
        let bytes = layout().0.bytes();
        budget.scratch(0, Kind::Device, bytes);
        budget.scratch(0, Kind::Pinned, bytes);
        // Declared highest first: the wrapper takes them by rank.
        budget.locks([LockId::Gpu(0), LockId::Manager(ManagerId::Eri)]);
        Ok(Out::default())
    }
    fn compute(
        out: &mut Out,
        _: &View<'_, Card, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        out.taken = held.taken().to_vec();
        let (_, device, staged) = layout();
        let mut device = scratch.device(0, device);
        let host = scratch.pinned(0, staged);
        let stream = streams.gpus()[0].streams()[0].stream();
        // A test reading back: the `Pending`'s sync, before the wrapper's.
        let host = stream.download(host, &device)?.sync()?;
        out.found.push(host[0]);
        out.found.push(host[N - 1]);
        // Something of its own for the next run to find under the fill,
        // on gpu0's stream, which the wrapper syncs too: a stage.
        let stage = fb_core_gpu::scope!("stage");
        held.gpu(0).stream().fill(&mut device, 0)?;
        stage.end([held.gpu(0).stream()])
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Card, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Card, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// X on three streams of its own: its scratch read back on its last
/// stream, which the wrapper forks from the fill on its first, and its
/// own write left on the second, which the wrapper joins.
#[derive(Clone, Copy)]
struct Y;
impl Step<Card> for Y {
    const NAME: &'static str = "y";
    const STREAMS: usize = 3;
    type Output = Out;
    type Reads = ();
    type Request = ();
    fn slot(bus: &Card) -> &Slot<Out> {
        &bus.y
    }
    fn placement(_: &()) -> Placement {
        Placement::Gpu0
    }
    fn mem_budget(_: &(), budget: &Budget<'_>) -> Result<Out> {
        let bytes = layout().0.bytes();
        budget.scratch(0, Kind::Device, bytes);
        budget.scratch(0, Kind::Pinned, bytes);
        budget.locks([LockId::Gpu(0)]);
        Ok(Out::default())
    }
    fn compute(
        out: &mut Out,
        _: &View<'_, Card, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (_, device, staged) = layout();
        let mut device = scratch.device(0, device);
        let host = scratch.pinned(0, staged);
        let streams = streams.gpus()[0].streams();
        // The step's one host wait: its read, before the wrapper's.
        let host = streams[2].stream().download(host, &device)?.sync()?;
        out.found.push(host[0]);
        out.found.push(host[N - 1]);
        // Left in flight on a stream the wrapper must join.
        streams[1].stream().fill(&mut device, 0)?;
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Card, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Card, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What W's body left on the device, and what its write read of it.
struct Written {
    /// The body's upload, from the staging the write then reads into.
    up: DeviceBuf<f64>,
    /// Filled with zeros by the body.
    zero: DeviceBuf<f64>,
    /// The write's two reads, `zero` then `up`.
    read: Mutex<Vec<f64>>,
}

/// A step over two GPUs of one card whose body uploads gpu0's staging on
/// gpu1's own stream, behind enough work that it is in flight when the
/// body returns, and whose write reads into that staging.
#[derive(Clone, Copy)]
struct W;
impl Step<Card> for W {
    const NAME: &'static str = "w";
    const STREAMS: usize = 2;
    type Output = Written;
    type Reads = ();
    type Request = ();
    fn slot(bus: &Card) -> &Slot<Written> {
        &bus.w
    }
    fn placement(_: &()) -> Placement {
        Placement::AllGpus
    }
    fn mem_budget(_: &(), budget: &Budget<'_>) -> Result<Written> {
        budget.scratch(0, Kind::Pinned, layout().0.bytes());
        budget.scratch(1, Kind::Device, BUSY);
        budget.locks([LockId::Gpu(0), LockId::Gpu(1)]);
        Ok(Written {
            up: budget.device(0, N),
            zero: budget.device(0, N),
            read: Mutex::default(),
        })
    }
    fn compute(
        out: &mut Written,
        _: &View<'_, Card, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let mut staged = scratch.pinned(0, layout().2);
        staged.fill(7.0);
        let mut busy = scratch.device(1, Layout::new().span::<u8>(BUSY));
        let own = held.gpu(1).stream();
        for _ in 0..64 {
            own.fill(&mut busy, 0)?;
        }
        // Left in flight, its host end leaked until the lease drops.
        drop(own.upload(&mut out.up, staged)?);
        streams.gpus()[0].streams()[1].stream().zero(&mut out.zero)
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Card, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        out: &Written,
        _: &View<'_, Card, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        let end = scratch.end(held, streams, 0)?;
        let mut read = out.read.lock().unwrap_or_else(PoisonError::into_inner);
        let staged = end.read(end.staging(layout().2), &out.zero)?;
        read.extend_from_slice(&staged);
        let staged = end.read(staged.into(), &out.up)?;
        read.extend_from_slice(&staged);
        Ok(())
    }
}

/// A write's reads run behind the step's work on every stream it has and
/// on the own stream of every GPU it holds ([`WriteScratch::end`]): the
/// body's upload of the staging, left in flight on another GPU's own
/// stream, took the body's bytes and not the write's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_writes_read_waits_for_a_copy_of_its_staging_on_another_gpus_stream() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    let caps = Caps::read(&[0, 0], &[None, None], None, Backing::Real).unwrap();
    let bus = Arc::new(Card {
        ledger: Ledger::new(caps, Backing::Real, vec![0, 0], false),
        locks: Locks::new(&[0, 0]),
        x: Slot::new(),
        y: Slot::new(),
        w: Slot::new(),
        writes: true,
        sync_stages: false,
    });
    let mut dag = Dag::new();
    dag.add(W);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let w = plan.output(W);
    let read = w.read.lock().unwrap();
    assert_eq!(read[..N], [0.0; N], "the first read");
    assert_eq!(read[N..], [7.0; N], "the body's upload");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_wrapper_takes_the_locks_by_rank_and_fills_device_scratch_with_nan() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Card {
        ledger: Ledger::new(caps, Backing::Real, vec![0], true),
        locks: Locks::new(&[0]),
        x: Slot::new(),
        y: Slot::new(),
        w: Slot::new(),
        writes: false,
        sync_stages: false,
    });
    let mut dag = Dag::new();
    dag.add(X);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan.execute(&executor).unwrap();
    assert!(
        plan.bus().ledger.take_workspace(0).is_none(),
        "the wrapper bound gpu0's workspace"
    );
    let x = plan.output(X);
    assert_eq!(x.taken, [LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
    // NaN on entry both runs, though the first left zeros behind.
    assert_eq!(x.found.len(), 4);
    assert!(x.found.iter().all(|v| v.is_nan()), "{:?}", x.found);
    // Under the record: each execute's growth measured, and no body
    // past its threshold, or the execute above would have failed.
    assert!(
        plan.bus().ledger.heap_growth().is_some(),
        "the record is installed"
    );
}

/// The wrapper's host waits, exactly, over a step on three streams of
/// gpu0 in the ledger's NaN mode: none before the body (the fill's stream
/// joined into gpu0's and the other two forked from it) and one after
/// (each stream joined into gpu0's, then gpu0's synced), so each execute
/// counts the step's own read and that one. Its read, on its third
/// stream, finds the fill made on its first: NaN both runs, though the
/// first left zeros behind on its second.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_wrapper_waits_once_per_gpu_and_never_before_run() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Card {
        ledger: Ledger::new(caps, Backing::Real, vec![0], true),
        locks: Locks::new(&[0]),
        x: Slot::new(),
        y: Slot::new(),
        w: Slot::new(),
        writes: false,
        sync_stages: false,
    });
    let mut dag = Dag::new();
    dag.add(Y);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    for _ in 0..2 {
        let (before, _) = sync_meter();
        plan.execute(&executor).unwrap();
        let (after, _) = sync_meter();
        assert_eq!(
            after - before,
            2,
            "the step's read and the wrapper's one wait for gpu0"
        );
    }
    let y = plan.output(Y);
    assert_eq!(y.found.len(), 4);
    assert!(y.found.iter().all(|v| v.is_nan()), "{:?}", y.found);
}

/// A stage's end syncs only under the run's `sync_stages`: X's `stage`
/// row, ended over gpu0's stream, counts no host wait without it, so the
/// execute's are X's read and the wrapper's, and one with it, its own.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_stage_syncs_at_its_end_only_under_sync_stages() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    for sync_stages in [false, true] {
        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        let bus = Arc::new(Card {
            ledger: Ledger::new(caps, Backing::Real, vec![0], false),
            locks: Locks::new(&[0]),
            x: Slot::new(),
            y: Slot::new(),
            w: Slot::new(),
            writes: false,
            sync_stages,
        });
        let mut dag = Dag::new();
        dag.add(X);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        let (before, _) = sync_meter();
        let times = plan.execute(&executor).unwrap();
        let (after, _) = sync_meter();
        let stage = (times[0].scopes.iter())
            .find(|r| r.name == "stage")
            .unwrap();
        let own = u64::from(sync_stages);
        assert_eq!(
            (stage.count, stage.syncs),
            (1, own),
            "sync_stages {sync_stages}"
        );
        assert_eq!(
            after - before,
            2 + own,
            "X's read, the wrapper's, and the stage's"
        );
    }
}
