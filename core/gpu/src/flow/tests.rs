//! The flow, device-free: the cases that run a DAG.
//! Five fake steps over a small bus on the plain heap ([`Backing::Host`])
//! and no GPU: `a`; `b` and `c`, which read `a`; `d`, which reads `b` and
//! `c`; and `e`, which reads nothing. What each does comes from the bus,
//! so one graph serves every case. The allocation record is installed, so
//! the wrapper watches every body and measures each execute.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use fb_core::error_handling::{Error, ErrorKind, Result, Status};

use crate::budget::{
    Backing, Budget, Cap, Caps, Demand, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId,
    Span,
};
use crate::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Reading, Request, Slot, Step,
    StepStreams, View, locked,
};

/// The allocation record: every body the wrapper calls in this binary is
/// watched, and each execute's heap growth measured.
#[global_allocator]
static RECORD: crate::budget::AllocationRecord = crate::budget::AllocationRecord;

const MIB: u64 = 1 << 20;
const N: usize = 5;
const NAMES: [&str; N] = ["a", "b", "c", "d", "e"];
const ROOMY: u64 = 1 << 40;

/// What the fake steps are told to do.
#[derive(Clone, Default)]
struct Spec {
    /// The steps whose body fails.
    fails: Vec<usize>,
    /// The steps that declare the `EriManager`'s lock.
    manager: Vec<usize>,
    /// The steps that declare gpu0's lock.
    gpu0: Vec<usize>,
    /// The steps placed on gpu0; the rest are host steps.
    on_gpu0: Vec<usize>,
    /// The steps whose body opens scopes ([`scoped_work`]).
    scoped: Vec<usize>,
    /// The steps whose body panics.
    panics: Vec<usize>,
    /// The steps whose body fans out over three GPUs ([`fan_out_work`]).
    fans_out: Vec<usize>,
    /// The GPU index of that fan-out whose child panics.
    child_panics: Option<usize>,
    /// The steps whose body makes one 2 MiB allocation on the plain heap.
    allocates: Vec<usize>,
    /// The steps whose body runs a staged pass over three GPUs ([`staged_work`]).
    staged: Vec<usize>,
}

struct Out {
    device: DeviceBuf<f64>,
    /// How many times the body ran.
    runs: usize,
    /// The first double of the step's scratch as each body found it.
    found: Vec<f64>,
    /// The address of the step's scratch in each body.
    address: Vec<usize>,
    /// The locks the body was handed, as the wrapper took them.
    taken: Vec<LockId>,
    /// `a`'s runs as [`Maybe`]'s optional read found them: `None` where
    /// `a` is not planned, or for any other step.
    seen_a: Option<usize>,
    /// The demand `mem_budget` found on its `Budget`.
    demand: Demand,
    /// The request `mem_budget` found on its `Budget`.
    request: Parts,
}

/// The fake steps' request type: the readers that asked, kept by union,
/// and the tightest of their ceilings.
#[derive(Clone, Debug, Default, PartialEq)]
struct Parts {
    kept: Vec<&'static str>,
    ceiling: Option<u32>,
}

impl Request for Parts {
    fn fold(&mut self, other: Self) {
        for k in other.kept {
            if !self.kept.contains(&k) {
                self.kept.push(k);
            }
        }
        self.kept.sort_unstable();
        self.ceiling = match (self.ceiling, other.ceiling) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }
}

struct TestBus {
    spec: Spec,
    ledger: Ledger,
    locks: Locks,
    slots: [Slot<Out>; N],
    /// The steps in the order their bodies began.
    order: Mutex<Vec<usize>>,
    /// Each fake step's own folded request as its `demands` found it.
    requested: Mutex<Vec<(&'static str, Parts)>>,
    /// Steps inside their body now, and the most there ever were; the same for
    /// the holders of the manager's lock.
    running: AtomicUsize,
    most: AtomicUsize,
    holding: AtomicUsize,
    most_holding: AtomicUsize,
    /// Each fan-out child of [`fan_out_work`]: its GPU index, whether it ran
    /// on a worker of the step's executor, and its thread.
    children: Mutex<Vec<(usize, bool, std::thread::ThreadId)>>,
    /// A fan-out's start and end in its step's body and each step's
    /// body, in the order they happened, each with its step and thread.
    events: Mutex<Vec<(&'static str, usize, std::thread::ThreadId)>>,
}

impl Bus for TestBus {
    type Shared = TestBus;
    fn shared(&self) -> &TestBus {
        self
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// Step `i`'s device scratch bytes: `d` and `a` the largest, on one path.
const SCRATCH: [u64; N] = [4 * MIB, 3 * MIB, 2 * MIB, 6 * MIB, MIB];

fn span(i: usize) -> (Layout, Span<f64>) {
    let mut l = Layout::new();
    let span = l.span::<f64>(SCRATCH[i] as usize / 8);
    (l, span)
}

fn budget_of(i: usize, bus: &TestBus, budget: &Budget<'_>) -> Result<Out> {
    budget.scratch(0, Kind::Device, span(i).0.bytes());
    if bus.spec.manager.contains(&i) {
        budget.locks([LockId::Manager(ManagerId::Eri)]);
    }
    if bus.spec.gpu0.contains(&i) {
        budget.locks([LockId::Gpu(0)]);
    }
    Ok(Out {
        device: budget.device(0, MIB as usize / 8),
        runs: 0,
        found: Vec::new(),
        address: Vec::new(),
        taken: Vec::new(),
        seen_a: None,
        demand: budget.demand(),
        request: budget.request::<Parts>(),
    })
}

fn bump(now: &AtomicUsize, most: &AtomicUsize) {
    let n = now.fetch_add(1, Ordering::AcqRel) + 1;
    most.fetch_max(n, Ordering::AcqRel);
}

fn run_of(i: usize, out: &mut Out, bus: &TestBus, held: &Held<'_>, scratch: &Lease<'_>) -> Status {
    assert!(!bus.spec.panics.contains(&i), "told to panic");
    locked(&bus.order).push(i);
    bump(&bus.running, &bus.most);
    let holds = held.taken().contains(&LockId::Manager(ManagerId::Eri));
    if holds {
        bump(&bus.holding, &bus.most_holding);
    }
    out.taken = held.taken().to_vec();
    if bus.spec.scoped.contains(&i) {
        scoped_work()?;
    }
    let thread = std::thread::current().id();
    locked(&bus.events).push(("body", i, thread));
    if bus.spec.allocates.contains(&i) {
        std::hint::black_box(vec![0u8; 2 * MIB as usize]);
    }
    if bus.spec.staged.contains(&i) {
        staged_work(bus)?;
    }
    if bus.spec.fans_out.contains(&i) {
        locked(&bus.events).push(("fan-out", i, thread));
        assert_eq!(fan_out_work(bus)?, [0, 10, 20], "in GPU order");
        locked(&bus.events).push(("joined", i, thread));
    }
    let mut mine = scratch.device(0, span(i).1);
    let bytes = mine.host().expect("a host-backed plan");
    out.address.push(bytes.as_ptr() as usize);
    out.found.push(bytes.first().copied().unwrap_or(0.0));
    // Fill the region with the step's own value, give an unordered step
    // time to stomp on it, and look again.
    let value = (i + 1) as f64;
    bytes.fill(value);
    std::thread::sleep(std::time::Duration::from_millis(2));
    let intact = bytes.iter().all(|&x| x == value);
    out.device.host().expect("host-backed").fill(value);
    out.runs += 1;
    if holds {
        bus.holding.fetch_sub(1, Ordering::AcqRel);
    }
    bus.running.fetch_sub(1, Ordering::AcqRel);
    assert!(
        intact,
        "step '{}' had its scratch written under it",
        NAMES[i]
    );
    if bus.spec.fails.contains(&i) {
        return Err(Error::numerical("told to fail"));
    }
    Ok(())
}

/// A staged pass over three GPUs under a `phase` scope: `first` multiplies
/// each item by ten, each GPU's task records into `bus.children` as
/// [`fan_out_work`]'s children do and adds one, the one at
/// [`Spec::child_panics`] panicking instead, naming its GPU, and `last`
/// ends the middle stage and checks every item; each stage opens a scope
/// of its name and pushes it onto `bus.events`.
fn staged_work(bus: &TestBus) -> Status {
    let _phase = crate::scope!("phase");
    let thread = || std::thread::current().id();
    crate::flow::fan_out_staged(
        ["first", "middle", "last"],
        vec![0usize, 1, 2],
        |all| {
            let _first = crate::scope!("first");
            locked(&bus.events).push(("first", 0, thread()));
            all.iter_mut().for_each(|x| **x *= 10);
            Ok(())
        },
        |x| {
            let _gpu = crate::scope!("per gpu");
            let gpu = *x / 10;
            let worker = crate::flow::scope::current()
                .is_some_and(|c| c.executor().this_worker_id().is_some());
            locked(&bus.children).push((gpu, worker, thread()));
            locked(&bus.events).push(("gpu", gpu, thread()));
            std::thread::sleep(std::time::Duration::from_millis(2));
            assert_ne!(
                bus.spec.child_panics,
                Some(gpu),
                "gpu {gpu}'s task panicked"
            );
            *x += 1;
            Ok(())
        },
        |all, middle| {
            middle.end([])?;
            let _last = crate::scope!("last");
            locked(&bus.events).push(("last", 0, thread()));
            assert_eq!(all.iter().map(|x| **x).collect::<Vec<_>>(), [1, 11, 21]);
            Ok(())
        },
    )
}

/// A fan-out over three GPUs, each child recording into `bus.children`
/// its index, whether it ran on a worker of the step's executor, and its
/// thread, and handing back ten times its index; the child at
/// [`Spec::child_panics`] panics instead, naming its GPU.
fn fan_out_work(bus: &TestBus) -> Result<Vec<usize>> {
    crate::flow::fan_out(vec![0, 1, 2], |gpu| {
        let worker =
            crate::flow::scope::current().is_some_and(|c| c.executor().this_worker_id().is_some());
        locked(&bus.children).push((gpu, worker, std::thread::current().id()));
        // Room for the waiting worker to pick up another ready task.
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert_ne!(
            bus.spec.child_panics,
            Some(gpu),
            "gpu {gpu}'s child panicked"
        );
        Ok(10 * gpu)
    })
}

/// A scoped step's scopes: `phase` at `info`, holding three `batch`es at
/// `trace` and a fan-out over two GPUs, each GPU's `per gpu` holding an
/// `inner`; then a one-GPU fan-out's `alone`; then a scope on a thread the
/// step layer did not make, with no step context.
fn scoped_work() -> Status {
    {
        let _phase = crate::scope!(info, "phase");
        for _ in 0..3 {
            let _batch = crate::scope!(trace, "batch");
        }
        crate::flow::fan_out(vec![0, 1], |_| {
            let _gpu = crate::scope!("per gpu");
            let _inner = crate::scope!(trace, "inner");
            Ok(())
        })?;
    }
    crate::flow::fan_out(vec![0], |_| {
        let _alone = crate::scope!("alone");
        Ok(())
    })?;
    #[allow(
        clippy::disallowed_methods,
        reason = "a thread the step layer does not own, as the host integrals' pool's are"
    )]
    std::thread::scope(|s| {
        s.spawn(|| {
            let _elsewhere = crate::scope!("elsewhere");
        });
    });
    Ok(())
}

macro_rules! fake {
    ($name:ident, $index:expr, $reads:ty) => {
        #[derive(Clone, Copy)]
        struct $name;
        impl Step<TestBus> for $name {
            const NAME: &'static str = NAMES[$index];
            type Output = Out;
            type Reads = $reads;
            type Request = Parts;
            fn slot(bus: &TestBus) -> &Slot<Out> {
                &bus.slots[$index]
            }
            fn demands(bus: &TestBus, _: usize, on: &mut Demands<'_, TestBus, Self>) {
                locked(&bus.requested).push((Self::NAME, on.requested()));
            }
            fn placement(bus: &TestBus) -> Placement {
                if bus.spec.on_gpu0.contains(&$index) {
                    Placement::Gpu0
                } else {
                    Placement::Host
                }
            }
            fn mem_budget(bus: &TestBus, budget: &Budget<'_>) -> Result<Out> {
                budget_of($index, bus, budget)
            }
            fn compute(
                out: &mut Out,
                view: &View<'_, TestBus, Self>,
                held: &mut Held<'_>,
                _: &StepStreams,
                scratch: &Lease<'_>,
            ) -> Status {
                run_of($index, out, view.shared(), held, scratch)
            }
            fn load(
                _: &mut Self::Output,
                _: &View<'_, TestBus, Self>,
                _: &mut Held<'_>,
                _: &StepStreams,
                _: &Lease<'_>,
            ) -> Status {
                unreachable!("the bus never loads {}", Self::NAME)
            }
            fn write(
                _: &Self::Output,
                _: &View<'_, TestBus, Self>,
                _: &mut Held<'_>,
                _: &StepStreams,
                _: &Lease<'_>,
            ) -> Status {
                Ok(())
            }
        }
    };
}

fake!(A, 0, ());
fake!(B, 1, (A,));
fake!(C, 2, (A,));
fake!(D, 3, (B, C));
fake!(E, 4, ());
// Two steps that read each other, under a's and b's names.
fake!(F, 0, (G,));
fake!(G, 1, (F,));

const PREDS: [&[usize]; N] = [&[], &[0], &[0], &[1, 2], &[]];

/// `Option<S>` an optional read of the test bus's steps.
impl<S: Step<TestBus>> Reading<TestBus> for Option<S> {
    type Step = S;
    const OPTIONAL: bool = true;
}

/// A step in `e`'s slot that reads `a` optionally, and keeps what it found
/// in [`Out::seen_a`].
#[derive(Clone, Copy)]
struct Maybe;
impl Step<TestBus> for Maybe {
    const NAME: &'static str = "maybe";
    type Output = Out;
    type Reads = (Option<A>,);
    type Request = ();
    fn slot(bus: &TestBus) -> &Slot<Out> {
        &bus.slots[4]
    }
    fn mem_budget(bus: &TestBus, budget: &Budget<'_>) -> Result<Out> {
        budget_of(4, bus, budget)
    }
    /// Three MiB of device memory and one pinned of `a`, an optional read.
    fn demands(_: &TestBus, _: usize, on: &mut Demands<'_, TestBus, Self>) {
        on.bytes(Some(A), 3 * MIB as usize, MIB as usize);
        let kept = Vec::from(["maybe"]);
        on.request(
            Some(A),
            Parts {
                kept,
                ceiling: Some(7),
            },
        );
    }
    fn compute(
        out: &mut Out,
        view: &View<'_, TestBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        out.seen_a = view.read_optional(A).map(|a| a.runs);
        run_of(4, out, view.shared(), held, scratch)
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, TestBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, TestBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A step in `b`'s slot that reads `a` and demands two MiB of device
/// memory and four pinned of it.
#[derive(Clone, Copy)]
struct Wants;
impl Step<TestBus> for Wants {
    const NAME: &'static str = "wants";
    type Output = Out;
    type Reads = (A,);
    type Request = ();
    fn slot(bus: &TestBus) -> &Slot<Out> {
        &bus.slots[1]
    }
    fn mem_budget(bus: &TestBus, budget: &Budget<'_>) -> Result<Out> {
        budget_of(1, bus, budget)
    }
    fn demands(_: &TestBus, gpus: usize, on: &mut Demands<'_, TestBus, Self>) {
        assert_eq!(gpus, 1, "the run's GPU count");
        on.bytes(A, 2 * MIB as usize, 4 * MIB as usize);
        let kept = Vec::from(["wants"]);
        on.request(
            A,
            Parts {
                kept,
                ceiling: Some(3),
            },
        );
    }
    fn compute(
        out: &mut Out,
        view: &View<'_, TestBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        run_of(1, out, view.shared(), held, scratch)
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, TestBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, TestBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

fn bus_with(spec: Spec, backing: Backing, nan_fill: bool) -> Arc<TestBus> {
    let cap = Cap {
        written: Some(ROOMY),
        used: ROOMY,
        reading: None,
    };
    Arc::new(TestBus {
        spec,
        ledger: Ledger::new(
            Caps {
                device: vec![cap],
                host: cap,
            },
            backing,
            vec![0],
            nan_fill,
        ),
        locks: Locks::new(&[]),
        slots: std::array::from_fn(|_| Slot::new()),
        order: Mutex::new(Vec::new()),
        requested: Mutex::new(Vec::new()),
        running: AtomicUsize::new(0),
        most: AtomicUsize::new(0),
        holding: AtomicUsize::new(0),
        most_holding: AtomicUsize::new(0),
        children: Mutex::new(Vec::new()),
        events: Mutex::new(Vec::new()),
    })
}

fn bus(spec: Spec) -> Arc<TestBus> {
    bus_with(spec, Backing::Host, false)
}

/// The plan with the steps added in `order`.
fn plan_in(bus: Arc<TestBus>, order: [usize; N]) -> Plan<TestBus> {
    let mut dag = Dag::new();
    for i in order {
        match i {
            0 => dag.add(A),
            1 => dag.add(B),
            2 => dag.add(C),
            3 => dag.add(D),
            _ => dag.add(E),
        };
    }
    dag.build(bus).expect("the steps close")
}

fn plan(bus: Arc<TestBus>) -> Plan<TestBus> {
    plan_in(bus, [0, 1, 2, 3, 4])
}

fn runs(plan: &Plan<TestBus>) -> [usize; N] {
    [
        plan.output(A).runs,
        plan.output(B).runs,
        plan.output(C).runs,
        plan.output(D).runs,
        plan.output(E).runs,
    ]
}

#[test]
fn a_missing_declared_read_is_refused_when_the_dag_is_built() {
    // d reads b and c, b reads a; the config asks for neither a nor c.
    let mut dag = Dag::new();
    dag.add(D).add(B);
    let error = dag
        .build(bus(Spec::default()))
        .err()
        .expect("the steps do not close");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert_eq!(
        error.message,
        "step 'd' reads step 'c', which the config does not ask for"
    );
    // With c asked for, b's read of a is the one refused.
    let mut dag = Dag::new();
    dag.add(D).add(C).add(B);
    let error = dag.build(bus(Spec::default())).err().expect("a is missing");
    assert_eq!(
        error.message,
        "step 'c' reads step 'a', which the config does not ask for"
    );
}

/// The check of `docs/rules.md`'s optional-read row, the flow's part: an
/// optional read is an edge where its step is planned, run after it and
/// read; and alone it plans nothing, no edge and no refusal, the read
/// `None`.
/// The check of `docs/rules.md`'s demands row, the planner's part: each
/// reader's demand on `a`, a required and an optional read, folded into
/// `a`'s `Budget`, the largest device and the largest pinned bytes each
/// with the reader that set it; a step no reader demands of has none.
#[test]
fn the_planner_folds_each_producers_demands_into_its_budget() {
    let executor = Executor::new(2);
    let mut dag = Dag::new();
    dag.add(Maybe).add(Wants).add(A);
    let plan = dag.build(bus(Spec::default())).expect("the steps close");
    plan.budget(&executor).unwrap();
    let folded = Demand {
        device: 3 * MIB as usize,
        pinned: 4 * MIB as usize,
        device_by: Some("maybe"),
        pinned_by: Some("wants"),
    };
    assert_eq!(plan.output(A).demand, folded);
    assert_eq!(plan.output(Wants).demand, Demand::default());
    assert_eq!(plan.output(Maybe).demand, Demand::default());
    assert_eq!(
        plan.demands(),
        [
            ("maybe", Demand::default()),
            ("wants", Demand::default()),
            ("a", folded)
        ]
    );

    // A demand on an optional read whose step is not planned is folded
    // onto nothing.
    let mut dag = Dag::new();
    dag.add(Maybe);
    let plan = dag.build(bus(Spec::default())).expect("nothing is refused");
    assert_eq!(plan.demands(), [("maybe", Demand::default())]);
}

/// The check of `docs/rules.md`'s request row, the planner's part: two
/// readers' requests of `a`, a required and an optional read, folded by
/// the type's own fold, the kept parts' union and the tightest ceiling,
/// into `a`'s `Budget` and `Plan::request`; `a`'s own `demands` finds the
/// fold whole, the readers visited first; a request made by hand
/// (`Dag::request`) joins the fold; a step no reader asked of has the
/// `Default`.
#[test]
fn the_planner_folds_each_producers_requests_into_its_budget() {
    let executor = Executor::new(2);
    let mut dag = Dag::new();
    dag.add(A).add(Maybe).add(Wants);
    let test_bus = bus(Spec::default());
    let plan = dag.build(Arc::clone(&test_bus)).expect("the steps close");
    plan.budget(&executor).unwrap();
    let folded = Parts {
        kept: Vec::from(["maybe", "wants"]),
        ceiling: Some(3),
    };
    assert_eq!(plan.output(A).request, folded);
    assert_eq!(plan.request(A), folded);
    let requested = locked(&test_bus.requested).clone();
    // Once a fold: the budget's and `Plan::request`'s.
    let whole = ("a", folded.clone());
    assert_eq!(
        requested,
        [whole.clone(), whole],
        "a's demands saw the fold"
    );
    assert_eq!(plan.output(Wants).request, Parts::default());

    let mut dag = Dag::new();
    let by_hand = Parts {
        kept: Vec::from(["hand"]),
        ceiling: Some(1),
    };
    dag.add(A).add(Wants).request(A, by_hand);
    let plan = dag.build(bus(Spec::default())).expect("the steps close");
    let joined = Parts {
        kept: Vec::from(["hand", "wants"]),
        ceiling: Some(1),
    };
    assert_eq!(plan.request(A), joined);
}

#[test]
fn an_optional_read_is_an_edge_where_its_step_is_planned_and_nothing_elsewhere() {
    let executor = Executor::new(2);
    let mut dag = Dag::new();
    dag.add(Maybe).add(A);
    let plan = dag.build(bus(Spec::default())).expect("the steps close");
    assert_eq!(plan.edges(), [("maybe", vec!["a"]), ("a", Vec::new())]);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    assert_eq!(plan.output(Maybe).seen_a, Some(1), "a ran first");

    let mut dag = Dag::new();
    dag.add(Maybe);
    let plan = dag.build(bus(Spec::default())).expect("nothing is refused");
    assert_eq!(plan.edges(), [("maybe", Vec::new())]);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    assert_eq!(plan.output(Maybe).seen_a, None, "a is not planned");
    assert_eq!(plan.output(Maybe).runs, 1);
}

#[test]
fn a_cycle_of_reads_is_refused() {
    let mut dag = Dag::new();
    dag.add(F).add(G).add(E);
    let error = dag.build(bus(Spec::default())).err().expect("a cycle");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert_eq!(error.message, "the steps' reads make a cycle through a, b");
}

#[test]
fn a_step_added_twice_is_refused() {
    let mut dag = Dag::new();
    dag.add(A).add(A);
    let error = dag.build(bus(Spec::default())).err().expect("a twice");
    assert_eq!(error.message, "step 'a' is in the plan twice");
}

#[test]
fn every_node_runs_once_in_a_topological_order() {
    // On eight workers, over a replay: each execute runs every node once,
    // each after every step it reads.
    for order in [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 4, 0, 3, 1]] {
        let plan = plan_in(bus(Spec::default()), order);
        let executor = Executor::new(8);
        plan.budget(&executor).unwrap();
        for replay in 1..=3 {
            locked(&plan.bus().order).clear();
            plan.execute(&executor).unwrap();
            let ran = locked(&plan.bus().order).clone();
            let mut sorted = ran.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                [0, 1, 2, 3, 4],
                "{order:?}, replay {replay}: {ran:?}"
            );
            let at = |s: usize| ran.iter().position(|&r| r == s).unwrap();
            for (s, preds) in PREDS.iter().enumerate() {
                for &p in *preds {
                    assert!(
                        at(p) < at(s),
                        "{order:?}: {} before {}: {ran:?}",
                        NAMES[s],
                        NAMES[p]
                    );
                }
            }
            assert_eq!(runs(&plan), [replay; N]);
        }
        // Under the record: each execute's growth measured, and no body
        // past its threshold, or an execute above would have failed.
        assert!(
            plan.bus().ledger.heap_growth().is_some(),
            "the record is installed"
        );
    }
}

#[test]
fn a_failed_step_fails_its_successors_and_nothing_else() {
    // b fails: d, which reads it, is skipped; a, c and e run.
    let plan = plan(bus(Spec {
        fails: vec![1],
        ..Spec::default()
    }));
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    let error = plan.execute(&executor).expect_err("b fails");
    assert_eq!(error.kind, ErrorKind::Numerical);
    assert_eq!(error.message, "told to fail");
    assert_eq!(error.context, ["step 'b'"]);
    assert_eq!(runs(&plan), [1, 1, 1, 0, 1]);
    // a fails: everything but e is skipped.
    let plan = self::plan(bus(Spec {
        fails: vec![0],
        ..Spec::default()
    }));
    plan.budget(&executor).unwrap();
    plan.execute(&executor).expect_err("a fails");
    assert_eq!(runs(&plan), [1, 0, 0, 0, 1]);
}

/// A step whose body panics is the execute's error, its message the
/// panic's, and the caller's thread does not unwind. Catches a task's
/// panic lost by the executor's wait, or raised again on the caller.
#[test]
fn a_panicking_step_is_the_executes_error() {
    let plan = plan(bus(Spec {
        panics: vec![4],
        ..Spec::default()
    }));
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    let error = plan.execute(&executor).expect_err("e panics");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(error.message.starts_with("a task panicked: "), "{error}");
    assert!(error.message.contains("told to panic"), "{error}");
}

#[test]
fn the_first_error_is_the_first_in_topological_order() {
    // e and c fail; c comes first in the one order (a, b, c, d, e),
    // whichever finishes first, and e's failure is on its context.
    for workers in [1, 4, 8] {
        let plan = plan(bus(Spec {
            fails: vec![4, 2],
            ..Spec::default()
        }));
        let executor = Executor::new(workers);
        plan.budget(&executor).unwrap();
        let error = plan.execute(&executor).expect_err("c and e fail");
        assert_eq!(error.context[0], "step 'c'", "{workers} workers");
        assert!(
            error.context[1].starts_with("and also: told to fail"),
            "{error}"
        );
        assert!(error.context[1].contains("step 'e'"), "{error}");
        assert_eq!(runs(&plan), [1, 1, 1, 0, 1]);
    }
}

#[test]
fn unordered_steps_overlap_in_time_and_never_in_bytes() {
    // Every step checks its scratch was not written under it; b and c, and
    // e with everyone, are free to run at once on eight workers.
    let mut overlapped = 0;
    for _ in 0..20 {
        let plan = plan(bus(Spec::default()));
        let executor = Executor::new(8);
        plan.budget(&executor).unwrap();
        plan.execute(&executor)
            .expect("no step's scratch is stomped");
        overlapped += usize::from(plan.bus().most.load(Ordering::Acquire) > 1);
    }
    assert!(
        overlapped > 0,
        "no run had two steps at once: nothing was tested"
    );
}

#[test]
fn the_wrapper_takes_a_declared_lock_and_its_holders_never_overlap() {
    // b, c and e declare the manager's lock: unordered, they may be ready
    // together, and run one at a time; each is handed the guard. b and c
    // share their scratch's bytes under it (`fb_core::pack::share_lock`),
    // and each run checks its region was not written under it.
    let plan = plan(bus(Spec {
        manager: vec![1, 2, 4],
        ..Spec::default()
    }));
    let executor = Executor::new(8);
    plan.budget(&executor).unwrap();
    for _ in 0..10 {
        plan.execute(&executor)
            .expect("no holder's scratch is stomped");
    }
    assert_eq!(plan.bus().most_holding.load(Ordering::Acquire), 1);
    assert_eq!(
        plan.output(B).address,
        plan.output(C).address,
        "b and c share their scratch"
    );
    let eri = [LockId::Manager(ManagerId::Eri)];
    assert_eq!(plan.output(B).taken, eri);
    assert_eq!(plan.output(E).taken, eri);
    assert_eq!(plan.output(A).taken, []);
}

#[test]
fn the_execute_records_each_acquisition_and_no_take_is_contended() {
    // b and c declare the manager's lock and are ready together, once a
    // is done; each holds it for its 2 ms sleep. The lock is a semaphore
    // on each step's task, so the executor parks the second before its
    // body: each execute's record has the lock in each holder's row and
    // in no other, the holders' tasks disjoint, and the wrapper's take of
    // the lock never contended.
    let plan = plan(bus(Spec {
        manager: vec![1, 2],
        ..Spec::default()
    }));
    let executor = Executor::new(8);
    plan.budget(&executor).unwrap();
    let eri = [LockId::Manager(ManagerId::Eri)];
    for _ in 0..10 {
        let times = plan.execute(&executor).unwrap();
        let holders: Vec<_> = times.iter().filter(|t| !t.locks.is_empty()).collect();
        assert_eq!(
            holders.iter().map(|t| t.name).collect::<Vec<_>>(),
            ["b", "c"],
            "{times:?}"
        );
        for t in &times {
            assert!(t.began <= t.held && t.held <= t.released && t.released <= t.ended);
        }
        let (x, y) = (holders[0], holders[1]);
        assert_eq!((&x.locks[..], &y.locks[..]), (&eri[..], &eri[..]));
        assert!(
            x.ended <= y.began || y.ended <= x.began,
            "{x:?} and {y:?} ran at once"
        );
    }
    assert_eq!(plan.bus().locks.contended_takes(), 0, "a contended take");
}

/// Two steps on gpu0's lock and nothing else, `x` and `y`, unordered, on
/// a real plan over device 0: each body holds the lock until the other
/// has asked for it, the bus's contended takes past zero, or a second has
/// passed.
struct Pair {
    ledger: Ledger,
    locks: Locks,
    slots: [Slot<()>; 2],
}

impl Bus for Pair {
    type Shared = Pair;
    fn shared(&self) -> &Pair {
        self
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

#[derive(Clone, Copy)]
struct OnGpu0<const I: usize>;
impl<const I: usize> Step<Pair> for OnGpu0<I> {
    const NAME: &'static str = ["x", "y"][I];
    type Output = ();
    type Reads = ();
    type Request = ();
    fn slot(bus: &Pair) -> &Slot<()> {
        &bus.slots[I]
    }
    fn placement(_: &Pair) -> Placement {
        Placement::Gpu0
    }
    fn mem_budget(_: &Pair, budget: &Budget<'_>) -> Result<()> {
        budget.locks([LockId::Gpu(0)]);
        Ok(())
    }
    fn compute(
        (): &mut (),
        view: &View<'_, Pair, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while view.shared().locks.contended_takes() == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Pair, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Pair, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The check of `docs/rules.md`'s semaphore row: two steps on one GPU
/// lock, ready together on two workers. With the semaphores, the second
/// is parked before its body, so neither check trips: no take is
/// contended and the two tasks' spans are disjoint, whatever the timing,
/// each body holding the lock its whole second. Without them (the
/// plan's negative control) both trip by construction: the holder's body
/// waits until the other's take has found the lock held, so that take is
/// counted, and the other's task began before the holder's ended, two
/// steps on gpu0 at once.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_steps_on_one_gpu_lock_never_run_at_once_and_without_the_semaphores_they_do() {
    for semaphores in [true, false] {
        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        let bus = Arc::new(Pair {
            ledger: Ledger::new(caps, Backing::Real, vec![0], false),
            locks: Locks::new(&[0]),
            slots: std::array::from_fn(|_| Slot::new()),
        });
        let mut dag = Dag::new();
        dag.add(OnGpu0::<0>).add(OnGpu0::<1>);
        let plan = dag.build(bus).unwrap();
        let plan = if semaphores {
            plan
        } else {
            plan.without_semaphores()
        };
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        let times = plan.execute(&executor).unwrap();
        let (x, y) = (&times[0], &times[1]);
        assert_eq!(
            (&x.locks[..], &y.locks[..]),
            (&[LockId::Gpu(0)][..], &[LockId::Gpu(0)][..])
        );
        let apart = x.ended <= y.began || y.ended <= x.began;
        let contended = plan.bus().locks.contended_takes();
        if semaphores {
            assert_eq!(contended, 0, "a contended take");
            assert!(apart, "{x:?} and {y:?} ran at once");
        } else {
            assert_eq!(contended, 1, "the control's take was not contended");
            assert!(!apart, "the control's {x:?} and {y:?} ran apart");
        }
    }
}

#[test]
fn a_lock_of_a_gpu_the_step_does_not_run_on_is_refused() {
    // a is a host step, and declares gpu0's lock.
    let plan = plan(bus(Spec {
        gpu0: vec![0],
        ..Spec::default()
    }));
    let error = plan
        .budget(&Executor::new(2))
        .expect_err("a runs on no gpu");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert_eq!(
        error.message,
        "step 'a' declares the lock of gpu 0, which it does not run on"
    );
}

#[test]
fn a_device_free_plan_budgets_a_gpu_locked_step_and_refuses_to_run_it() {
    // a runs on gpu0 and declares its lock; no device is behind the plan.
    let spec = Spec {
        gpu0: vec![0],
        on_gpu0: vec![0],
        ..Spec::default()
    };
    let executor = Executor::new(2);
    let dry = plan(bus_with(spec.clone(), Backing::Dry, false));
    dry.budget(&executor).unwrap();
    assert_eq!(dry.bus().ledger.locks_of("a"), [LockId::Gpu(0)]);
    // On the heap it budgets too, and its body is refused, not indexed past.
    let host = plan(bus_with(spec, Backing::Host, false));
    host.budget(&executor).unwrap();
    let error = host.execute(&executor).expect_err("no device behind gpu 0");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(
        error
            .message
            .contains("takes the lock of gpu 0, which has no device in this run"),
        "{}",
        error.message
    );
}

#[test]
fn the_budget_is_the_same_under_any_order_on_several_workers() {
    let reference = {
        let plan = plan(bus(Spec::default()));
        plan.budget(&Executor::new(1)).unwrap();
        (plan.bus().ledger.regions(), plan.bus().ledger.table())
    };
    for order in [[4, 3, 2, 1, 0], [2, 4, 0, 3, 1], [3, 0, 4, 1, 2]] {
        let plan = plan_in(bus(Spec::default()), order);
        plan.budget(&Executor::new(4)).unwrap();
        assert_eq!(plan.bus().ledger.regions(), reference.0, "{order:?}");
        assert_eq!(plan.bus().ledger.table(), reference.1, "{order:?}");
    }
}

#[test]
fn a_replay_allocates_nothing_and_keeps_its_addresses_and_nan_fill_shows_stale_reads() {
    let plan = plan(bus_with(Spec::default(), Backing::Host, true));
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    let allocations = plan.bus().ledger.allocations();
    for _ in 0..3 {
        plan.execute(&executor).unwrap();
    }
    assert_eq!(plan.bus().ledger.allocations(), allocations);
    let a = plan.output(A);
    assert_eq!(a.runs, 3);
    assert!(a.address.windows(2).all(|w| w[0] == w[1]));
    // NaN on entry every run, though the step wrote its value there the
    // run before.
    assert!(a.found.iter().all(|x| x.is_nan()), "{:?}", a.found);
    drop(a);
    // Without the fill, a step whose region nobody shares finds its old
    // data: the contents are undefined, not cleared.
    let plain = self::plan(bus(Spec::default()));
    plain.budget(&executor).unwrap();
    plain.execute(&executor).unwrap();
    plain.execute(&executor).unwrap();
    assert_eq!(plain.output(E).found, [0.0, 5.0]);
}

/// A dry budget, with no card or on cards (whose caps the ledger is given
/// here), allocates nothing and refuses to execute.
#[test]
fn a_dry_budget_counts_and_cannot_run() {
    for backing in [Backing::Dry, Backing::Cards] {
        let plan = plan(bus_with(Spec::default(), backing, false));
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        assert_eq!(plan.bus().ledger.allocations(), 0, "{backing:?}");
        let error = plan.execute(&executor).expect_err("nothing behind it");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{backing:?}");
    }
}

#[test]
fn fan_out_returns_in_gpu_order_and_the_first_error() {
    let squares = crate::flow::fan_out(vec![1, 2, 3, 4], |x| Ok(x * x)).unwrap();
    assert_eq!(squares, [1, 4, 9, 16]);
    let error = crate::flow::fan_out(vec![1, 2, 3], |x| {
        if x >= 2 {
            Err(Error::numerical(format!("gpu {x}")))
        } else {
            Ok(x)
        }
    })
    .expect_err("two fail");
    assert_eq!(error.message, "gpu 2");
}

/// Under a step, `fan_out`'s children run on workers of the step's
/// executor, the results in GPU order; off a worker (the test's own
/// thread, with no step context) they run one after another on the caller,
/// in GPU order.
#[test]
fn fan_out_runs_on_the_steps_executor_and_in_order_off_a_worker() {
    let bus = bus(Spec {
        fans_out: vec![1],
        ..Spec::default()
    });
    let plan = plan(Arc::clone(&bus));
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let children = std::mem::take(&mut *locked(&bus.children));
    let mut gpus: Vec<usize> = children.iter().map(|c| c.0).collect();
    gpus.sort_unstable();
    assert_eq!(gpus, [0, 1, 2], "one child a GPU");
    assert!(
        children.iter().all(|c| c.1),
        "each child on a worker of the step's executor: {children:?}"
    );
    assert_eq!(fan_out_work(&bus).unwrap(), [0, 10, 20]);
    let caller = std::thread::current().id();
    let children = std::mem::take(&mut *locked(&bus.children));
    assert_eq!(
        children,
        [(0, false, caller), (1, false, caller), (2, false, caller)],
        "off a worker, the GPUs in order on the caller"
    );
}

/// Whether `e`'s body ran inside `b`'s fan-out, on its thread, while it
/// waited: between `b`'s `fan-out` and `joined` events.
fn e_ran_inside_bs_wait(bus: &TestBus) -> bool {
    let events = locked(&bus.events);
    let at = |what: &str, step: usize| events.iter().position(|e| (e.0, e.1) == (what, step));
    let (Some(start), Some(end), Some(e)) = (at("fan-out", 1), at("joined", 1), at("body", 4))
    else {
        return false;
    };
    start < e && e < end && events[start].2 == events[e].2
}

/// What the wait of a fan-out charges a step for (the graph spike's first
/// addition): `fan_out`'s caller coruns while it waits, so a ready step
/// can run on the waiting step's own stack, inside its step context and
/// its allocation record. On one worker, `e` (independent of everything)
/// does so in some trials. When it does, its 2 MiB allocation fails the
/// execute naming `e`, never `b`, and its scopes are `e`'s rows, not
/// `b`'s: the record and the context are saved and restored around each
/// body. What `b` is charged is time: its `run` holds `e`'s.
#[test]
fn a_step_run_inside_a_fan_outs_wait_is_charged_to_itself() {
    let executor = Executor::new(1);
    let (mut nested, mut trials, mut allocated) = (0, 0, 0);
    while nested < 5 && trials < 200 {
        trials += 1;
        let first = bus(Spec {
            fans_out: vec![1],
            allocates: vec![4],
            ..Spec::default()
        });
        let ran = plan(Arc::clone(&first));
        ran.budget(&executor).unwrap();
        let error = ran.execute(&executor).expect_err("e allocated 2 MiB");
        allocated += usize::from(e_ran_inside_bs_wait(&first));
        assert!(
            error.message.contains("step 'e' made one allocation")
                && !error.message.contains("'b'"),
            "{}",
            error.message
        );
        let bus = bus(Spec {
            fans_out: vec![1],
            scoped: vec![4],
            ..Spec::default()
        });
        let ran = plan(Arc::clone(&bus));
        ran.budget(&executor).unwrap();
        let times = ran.execute(&executor).unwrap();
        if !e_ran_inside_bs_wait(&bus) {
            continue;
        }
        nested += 1;
        let (b, e) = (&times[1], &times[4]);
        assert!(b.scopes.is_empty(), "b's rows: {:?}", b.scopes);
        assert!(
            e.scopes.iter().any(|r| r.name == "phase"),
            "e's rows: {:?}",
            e.scopes
        );
        assert!(
            b.run >= e.run,
            "b's run holds e's: {:?} < {:?}",
            b.run,
            e.run
        );
    }
    println!(
        "e ran inside b's wait in {nested} of {trials} trials, and allocated there in {allocated}"
    );
    assert!(
        nested > 0,
        "never nested in {trials} trials: the case shows nothing"
    );
}

/// SPIKE (the parked join): how often `e` runs inside `b`'s fan-out wait on
/// two workers, the fewest a parked join can run on (one is parked, the
/// other runs the children). Printed either way; with rustflow's
/// `RUSTFLOW_PARK_JOINS=1` the waiter runs nothing, so never.
#[test]
fn spike_a_parked_fan_out_runs_no_other_step() {
    let executor = Executor::new(2);
    let trials = 200;
    let mut nested = 0;
    for _ in 0..trials {
        let bus = bus(Spec {
            fans_out: vec![1],
            scoped: vec![4],
            ..Spec::default()
        });
        let ran = plan(Arc::clone(&bus));
        ran.budget(&executor).unwrap();
        ran.execute(&executor).unwrap();
        nested += usize::from(e_ran_inside_bs_wait(&bus));
    }
    let parked = std::env::var_os("RUSTFLOW_PARK_JOINS").is_some_and(|v| v == "1");
    println!("parked {parked}: e ran inside b's wait in {nested} of {trials} trials");
    if parked {
        assert_eq!(nested, 0, "a parked join ran another step");
    }
}

/// A staged pass under a step is a scoped graph on its executor: `first`
/// before every GPU's task, each on a worker, `last` after them; its
/// scopes rows of the step, `first`, `middle` and `last` under the scope
/// open at the call in that order, each GPU's under `middle`, tagged with
/// its index. Off a worker the stages run in order on the caller.
#[test]
fn a_staged_pass_is_a_graph_on_the_steps_executor_and_in_order_off_a_worker() {
    let bus = bus(Spec {
        staged: vec![1],
        ..Spec::default()
    });
    let plan = plan(Arc::clone(&bus));
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    let times = plan.execute(&executor).unwrap();
    let stages: Vec<&str> = (locked(&bus.events).iter())
        .filter(|e| e.0 != "body")
        .map(|e| e.0)
        .collect();
    assert_eq!(
        stages,
        ["first", "gpu", "gpu", "gpu", "last"],
        "the edges: first, every GPU's task, last"
    );
    let children = std::mem::take(&mut *locked(&bus.children));
    assert!(children.iter().all(|c| c.1), "{children:?}");
    let mut gpus: Vec<usize> = children.iter().map(|c| c.0).collect();
    gpus.sort_unstable();
    assert_eq!(gpus, [0, 1, 2]);
    let rows = &times[1].scopes;
    let at = |name: &str, gpu: Option<usize>| {
        rows.iter()
            .position(|r| r.name == name && r.gpu == gpu)
            .unwrap_or_else(|| panic!("no row '{name}' on {gpu:?}: {rows:?}"))
    };
    let phase = at("phase", None);
    let stages: Vec<_> = (rows.iter())
        .filter(|r| r.parent == Some(phase) && r.gpu.is_none())
        .map(|r| (r.name, r.count))
        .collect();
    assert_eq!(stages, [("first", 1), ("middle", 1), ("last", 1)]);
    for gpu in 0..3 {
        let row = &rows[at("per gpu", Some(gpu))];
        assert_eq!((row.parent, row.count), (Some(at("middle", None)), 1));
    }
    locked(&bus.events).clear();
    staged_work(&bus).unwrap();
    let caller = std::thread::current().id();
    let children = std::mem::take(&mut *locked(&bus.children));
    assert_eq!(
        children,
        [(0, false, caller), (1, false, caller), (2, false, caller)]
    );
    let events: Vec<_> = locked(&bus.events).iter().map(|e| (e.0, e.2)).collect();
    let order = ["first", "gpu", "gpu", "gpu", "last"].map(|s| (s, caller));
    assert_eq!(
        events, order,
        "off a worker, the stages in order on the caller"
    );
}

/// A panic in one GPU's task of a staged pass surfaces as that panic, its
/// payload the task's, under a step (the execute's error carries its
/// message) and off a worker (it unwinds the caller); the later stage
/// never runs.
#[test]
fn a_panic_in_a_staged_pass_gpu_task_surfaces_as_that_panic() {
    let bus = bus(Spec {
        staged: vec![1],
        child_panics: Some(1),
        ..Spec::default()
    });
    let plan = plan(Arc::clone(&bus));
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    let error = plan.execute(&executor).expect_err("gpu 1's task panicked");
    assert!(
        error.message.contains("gpu 1's task panicked"),
        "{}",
        error.message
    );
    assert!(!locked(&bus.events).iter().any(|e| e.0 == "last"));
    let payload = std::panic::catch_unwind(|| staged_work(&bus)).expect_err("off a worker");
    let what = payload.downcast_ref::<String>().expect("a String payload");
    assert!(what.contains("gpu 1's task panicked"), "{what}");
}

/// A panic in one GPU's child of `fan_out` surfaces as that panic, its
/// payload the child's, once every child is joined: under a step it fails
/// the execute with the child's message, and off a worker it unwinds the
/// caller with it.
#[test]
fn a_panic_in_a_fan_out_child_surfaces_as_that_panic() {
    let bus = bus(Spec {
        fans_out: vec![1],
        child_panics: Some(1),
        ..Spec::default()
    });
    let plan = plan(Arc::clone(&bus));
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    let error = plan.execute(&executor).expect_err("gpu 1's child panicked");
    assert!(
        error.message.contains("gpu 1's child panicked"),
        "the child's own payload: {}",
        error.message
    );
    let payload = std::panic::catch_unwind(|| fan_out_work(&bus)).expect_err("off a worker");
    let what = payload
        .downcast_ref::<String>()
        .expect("assert_ne!'s payload is a String");
    assert!(what.contains("gpu 1's child panicked"), "{what}");
}

#[test]
fn a_steps_scopes_nest_accumulate_and_carry_across_a_fan_out() {
    // b opens scoped_work's scopes; a scope of the test's own thread, with
    // no step context, records nothing and does not fail.
    let _outside = crate::scope!("outside");
    let bus = bus(Spec {
        scoped: vec![1],
        ..Spec::default()
    });
    let plan = plan(bus);
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    for _ in 0..2 {
        let times = plan.execute(&executor).unwrap();
        for t in times.iter().filter(|t| t.name != "b") {
            assert!(t.scopes.is_empty(), "step '{}': {:?}", t.name, t.scopes);
        }
        let b = times.iter().find(|t| t.name == "b").unwrap();
        let rows = &b.scopes;
        let find = |name: &str, gpu: Option<usize>| {
            rows.iter()
                .position(|r| r.name == name && r.gpu == gpu)
                .unwrap_or_else(|| panic!("no row '{name}' on {gpu:?}: {rows:?}"))
        };
        let phase = find("phase", None);
        assert_eq!(
            (rows[phase].parent, rows[phase].level, rows[phase].count),
            (None, log::Level::Info, 1)
        );
        let batch = find("batch", None);
        assert_eq!(
            (rows[batch].parent, rows[batch].level, rows[batch].count),
            (Some(phase), log::Level::Trace, 3),
            "a loop's scope is one row, its count and its total"
        );
        for gpu in [0, 1] {
            let per = find("per gpu", Some(gpu));
            assert_eq!(
                (rows[per].parent, rows[per].level, rows[per].count),
                (Some(phase), log::Level::Debug, 1),
                "a fan-out's scope under the scope open at the call, per GPU"
            );
            let inner = find("inner", Some(gpu));
            assert_eq!((rows[inner].parent, rows[inner].count), (Some(per), 1));
        }
        let alone = find("alone", Some(0));
        assert_eq!(
            rows[alone].parent, None,
            "a one-GPU fan-out is tagged gpu 0"
        );
        assert!(
            !rows
                .iter()
                .any(|r| r.name == "elsewhere" || r.name == "outside")
        );
        assert_eq!(rows.len(), 7, "{rows:?}");
        for (i, row) in rows.iter().enumerate() {
            assert!(
                row.parent.is_none_or(|p| p < i),
                "a parent before its children"
            );
        }
        // The top-level rows of the step's own thread sum to no more than
        // its body's time.
        let top: std::time::Duration = rows
            .iter()
            .filter(|r| r.parent.is_none() && r.gpu.is_none())
            .map(|r| r.total)
            .sum();
        assert!(top <= b.run, "{top:?} > {:?}", b.run);
    }
}

/// One step, `called`, over a bus that says whether it loads and writes
/// and whether its body fails; the step records each of its calls, `write`
/// with whether it found the manager's lock, which it declared, still
/// held.
struct Calls {
    ledger: Ledger,
    locks: Locks,
    slot: Slot<Mutex<Vec<&'static str>>>,
    loads: bool,
    writes: bool,
    fails: bool,
}

impl Bus for Calls {
    type Shared = Calls;
    fn shared(&self) -> &Calls {
        self
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
    fn loads(&self, step: &'static str) -> bool {
        self.loads && step == Called::NAME
    }
    fn writes(&self, step: &'static str) -> bool {
        self.writes && step == Called::NAME
    }
}

#[derive(Clone, Copy)]
struct Called;

/// `called`'s body: its record, the whole of its scratch carved, and the
/// bus's failure.
fn body(
    call: &'static str,
    out: &Mutex<Vec<&'static str>>,
    bus: &Calls,
    scratch: &Lease<'_>,
) -> Status {
    locked(out).push(call);
    let _carved = scratch.device(0, span(0).1);
    if bus.fails {
        return Err(Error::numerical("told to fail"));
    }
    Ok(())
}

impl Step<Calls> for Called {
    const NAME: &'static str = "called";
    type Output = Mutex<Vec<&'static str>>;
    type Reads = ();
    type Request = ();
    fn slot(bus: &Calls) -> &Slot<Mutex<Vec<&'static str>>> {
        &bus.slot
    }
    fn mem_budget(_: &Calls, budget: &Budget<'_>) -> Result<Mutex<Vec<&'static str>>> {
        budget.scratch(0, Kind::Device, span(0).0.bytes());
        budget.locks([LockId::Manager(ManagerId::Eri)]);
        Ok(Mutex::new(Vec::new()))
    }
    fn compute(
        out: &mut Mutex<Vec<&'static str>>,
        view: &View<'_, Calls, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body("compute", out, view.shared(), scratch)
    }
    fn load(
        out: &mut Mutex<Vec<&'static str>>,
        view: &View<'_, Calls, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body("load", out, view.shared(), scratch)
    }
    /// Its record, then the scratch carved again, which a lease the body
    /// carved would refuse, then a millisecond, so its time shows.
    fn write(
        out: &Mutex<Vec<&'static str>>,
        view: &View<'_, Calls, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let held = view.shared().locks.managers[0].try_lock().is_err();
        locked(out).push(if held { "write" } else { "write, released" });
        let _carved = scratch.device(0, span(0).1);
        std::thread::sleep(std::time::Duration::from_millis(1));
        Ok(())
    }
}

/// The wrapper's pick and its order (`docs/rules.md`, "The step
/// contract", the wrapper's row): `load` where the bus says the step
/// loads, else `compute`; then `write` where it writes, on a lease taken
/// again, while the step's locks are held, so before the step-end sync
/// and the release; a failed body writes nothing; and
/// [`StepTime::write`](crate::flow::StepTime::write) is nonzero for a
/// step that writes and zero for any other.
#[test]
fn the_wrapper_loads_or_computes_then_writes_before_the_sync() {
    let cases: [(bool, bool, bool, &[&str]); 6] = [
        (false, false, false, &["compute"]),
        (false, true, false, &["compute", "write"]),
        (true, false, false, &["load"]),
        (true, true, false, &["load", "write"]),
        (false, true, true, &["compute"]),
        (true, true, true, &["load"]),
    ];
    for (loads, writes, fails, calls) in cases {
        let cap = Cap {
            written: Some(ROOMY),
            used: ROOMY,
            reading: None,
        };
        let caps = Caps {
            device: vec![cap],
            host: cap,
        };
        let bus = Arc::new(Calls {
            ledger: Ledger::new(caps, Backing::Host, vec![0], false),
            locks: Locks::new(&[]),
            slot: Slot::new(),
            loads,
            writes,
            fails,
        });
        let mut dag = Dag::new();
        dag.add(Called);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(1);
        plan.budget(&executor).unwrap();
        let case = format!("loads {loads}, writes {writes}, fails {fails}");
        let times = plan.execute(&executor);
        assert_eq!(&locked(&plan.output(Called))[..], calls, "{case}");
        if fails {
            assert!(times.is_err(), "{case}");
            continue;
        }
        let time = &times.unwrap()[0];
        assert_eq!(time.write > std::time::Duration::ZERO, writes, "{case}");
    }
}
