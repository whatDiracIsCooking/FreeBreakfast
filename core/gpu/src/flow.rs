//! `core::flow`: the step layer's steps and the one step DAG, built twice
//! on rustflow (`docs/programming_model.md`, "Steps on rustflow").
//!
//! It holds the steps, the slots that hold their
//! `Output`s, the View a step's `compute` reads through, and the DAG,
//! built once calling each step's `mem_budget` and once its `compute`.
//!
//! A step's acquire and release are the one step wrapper, here rather than
//! on the `MainBus`.
//!
//! - [`Step`]: one config table, one slot, `mem_budget`, `compute`, `load`
//!   and `write`; [`Slot`], its `Output` behind a lock used plainly, and its
//!   [`StepStreams`], the streams the wrapper made for it.
//! - [`View`]: what `compute` reads, the shared setup and the `Output`s of the
//!   steps its [`Step::Reads`] names, and nothing else.
//! - [`Bus`]: the run's shared object, its ledger and its [`Locks`], each
//!   GPU's `GpuResources` and each manager's lock, which a step reaches
//!   only as the guards in its [`Held`].
//! - [`Dag`], [`Plan`]: the steps a config asks for, checked to close
//!   and built over rustflow's [`Executor`], [`Plan::budget`] then
//!   [`Plan::execute`], which a replay calls again.
//! - [`WriteScratch`]: a `write`'s scratch, the staging of its downloads.
//! - [`fan_out`]: an all-GPU step's inner work, one scoped thread per GPU.
//! - [`Scope`], what [`scope!`](crate::scope) opens: a step's timed span,
//!   recorded into its [`StepTime::scopes`] as a [`ScopeTime`] row.
//!
//! **The declaration is the edge.** The builder makes the DAG's edges from
//! each step's `Reads` and from nothing else, and [`View::read`] compiles
//! only for a step in it, so a read with no edge behind it cannot be
//! written. An optional read, `Option<S>` in `Reads` ([`Reading`]), is an
//! edge where `S` is planned and nothing where it is not, and
//! [`View::read_optional`] says which (`docs/step.md`, "Reads and the
//! optional read").
//!
//! **The locks are semaphores on the step's task.** Each lock a step's
//! `mem_budget` declared is a rustflow semaphore of one, which the step's
//! task takes all or none, in rank order, before its body, and gives back
//! after it: the executor parks a step whose lock is held, so no worker
//! waits on a lock.
//!
//! **The wrapper.** Every body is entered and left by one function a step
//! cannot skip: make the step's device current, take the locks its
//! `mem_budget` declared in rank order ([`crate::budget::LockId`]), never
//! contended, since the task holds their semaphores, bind
//! a GPU's handle workspace the first time, fill the lease in the ledger's
//! NaN mode (no host wait: the fill's stream joined into the GPU's and the
//! step's other streams forked from it), call [`Step::load`] where the bus
//! says the step loads and [`Step::compute`] where it does not, with the
//! held guards, then, where that returned without error and the bus says
//! the step writes, [`Step::write`], timed apart
//! ([`StepTime::write`]); join every stream the step has into its GPU's
//! stream and synchronize that one, once per GPU, failed or not, and only
//! then release the locks (`docs/step.md`, "The wrapper and the
//! locks"). So a finished node is finished device work and complete
//! files, and the DAG's edges order everything between steps.
//!
//! ```
//! use std::sync::Arc;
//! use fb_core_gpu::budget::{Backing, Budget, Cap, Caps, Lease, Ledger};
//! use fb_core::error_handling::{Result, Status};
//! use fb_core_gpu::flow::{Bus, Dag, Executor, Held, Locks, Slot, Step, StepStreams, View, WriteScratch};
//!
//! struct Run { ledger: Ledger, locks: Locks, n: Slot<usize>, twice: Slot<usize> }
//! impl Bus for Run {
//!     type Shared = ();
//!     fn shared(&self) -> &() { &() }
//!     fn ledger(&self) -> &Ledger { &self.ledger }
//!     fn locks(&self) -> &Locks { &self.locks }
//! }
//!
//! #[derive(Clone, Copy)]
//! struct N;
//! impl Step<Run> for N {
//!     const NAME: &'static str = "n";
//!     type Output = usize;
//!     type Reads = ();
//!     type Request = ();
//!     fn slot(bus: &Run) -> &Slot<usize> { &bus.n }
//!     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<usize> { Ok(0) }
//!     fn compute(n: &mut usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
//!         *n = 21;
//!         Ok(())
//!     }
//! #     fn load(_: &mut usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
//! #     fn write(_: &usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
//! }
//!
//! #[derive(Clone, Copy)]
//! struct Twice;
//! impl Step<Run> for Twice {
//!     const NAME: &'static str = "twice";
//!     type Output = usize;
//!     type Reads = (N,);
//!     type Request = ();
//!     fn slot(bus: &Run) -> &Slot<usize> { &bus.twice }
//!     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<usize> { Ok(0) }
//!     fn compute(out: &mut usize, view: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
//!         *out = 2 * *view.read(N);
//!         Ok(())
//!     }
//! #     fn load(_: &mut usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
//! #     fn write(_: &usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
//! }
//!
//! let cap = Cap { written: None, used: 1 << 30, reading: None };
//! let caps = Caps { device: vec![cap], host: cap };
//! let bus = Arc::new(Run {
//!     ledger: Ledger::new(caps, Backing::Host, vec![0], false),
//!     locks: Locks::new(&[]),
//!     n: Slot::new(),
//!     twice: Slot::new(),
//! });
//! let mut dag = Dag::new();
//! dag.add(Twice).add(N);
//! let plan = dag.build(bus).unwrap();
//! let executor = Executor::new(2);
//! plan.budget(&executor).unwrap();
//! plan.execute(&executor).unwrap();
//! assert_eq!(*plan.output(Twice), 42);
//! ```

#![forbid(unsafe_code)]

mod dag;
mod fan_out;
mod scope;
#[cfg(test)]
mod tests;
mod upload;
mod wrapper;
mod write;

use std::any::Any;
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError, RwLock, RwLockReadGuard};

use contracts::debug_requires;
pub use dag::{Dag, Plan, StepTime};
pub use fan_out::fan_out;
use fb_core::error_handling::{Result, Status};
use fb_core::lt;
/// A scope's level, [`ScopeTime::level`]'s type: re-exported so that
/// [`scope!`](crate::scope)'s expansion names it, and a caller needs no
/// `log` edge for its scopes.
pub use log::Level;
/// rustflow's executor, the one both modes run on: one per process, its
/// thread count fixed at init from the config, its stealing moving which
/// worker runs a step, never the GPUs it runs on. Re-exported so that no
/// member but this one names rustflow (`docs/programming_model.md`, "CPU
/// workers").
pub use rustflow::Executor;
pub use scope::{Scope, ScopeTime};
pub use upload::{staging, upload, upload_triangle};
/// The step-end sync's negative control, for a dependent's tests alone.
#[cfg(feature = "test-support")]
pub use wrapper::controls;
pub use wrapper::{GpuStreams, Held, StepStreams};
pub use write::{Staging, WriteEnd, WriteScratch};

use crate::budget::{Budget, Demand, Ledger, ManagerId, locked};
use crate::device::GpuResources;

/// Where a step runs, fixed before budget mode: stealing moves which thread
/// runs a step, never this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// On no GPU.
    Host,
    /// On gpu0, the privileged GPU.
    Gpu0,
    /// On every GPU of the run: its data split across them and its result
    /// reduced onto gpu0.
    AllGpus,
}

/// The managers there are, for [`Locks`]: one lock each.
const MANAGERS: usize = 1;

/// Manager `id`'s lock in [`Locks`]. A match, so a new `ManagerId` does
/// not build until it has a lock.
const fn manager_index(id: ManagerId) -> usize {
    match id {
        ManagerId::Eri => 0,
    }
}

/// The run's locks: each GPU's `GpuResources` inside its `Mutex`, and each
/// manager's lock.
///
/// The wrapper alone takes them, in rank order, before a
/// `compute`; a step reaches a GPU's handles only through the guards in its
/// [`Held`], and `compute` can reach no `Mutex` here, even when the bus puts
/// the locks where its View can see them:
///
/// ```compile_fail,E0616
/// fn run_reaching_for_a_lock(locks: &fb_core_gpu::flow::Locks) {
///     let _gpu0 = locks.gpus[0].lock();
/// }
/// ```
///
/// The one method that locks, [`Locks::query`], takes a [`Budget`], which
/// only `mem_budget` is given.
pub struct Locks {
    physical: Vec<i32>,
    gpus: Vec<Mutex<GpuResources>>,
    managers: [Mutex<()>; MANAGERS],
    /// The wrapper's takes that found their lock held.
    contended: AtomicU64,
}

impl Locks {
    /// The locks of a run over GPUs on the devices `physical`, GPU `i` on
    /// `physical[i]`, its `GpuResources` made there, which aborts at the
    /// caller's line if the runtime refuses, as every create does. Over
    /// two or more distinct devices the GPUs are joined in the run's
    /// clique, a rank of the collectives library each
    /// ([`GpuResources::in_clique`]). A run of no GPU, a device-free
    /// test's, passes none.
    #[track_caller]
    #[must_use]
    pub fn new(physical: &[i32]) -> Self {
        let mut gpus: Vec<_> = physical
            .iter()
            .enumerate()
            .map(|(gpu, &p)| GpuResources::new(gpu, p))
            .collect();
        crate::device::join_clique(&mut gpus);
        Self {
            physical: physical.to_vec(),
            gpus,
            managers: std::array::from_fn(|_| Mutex::new(())),
            contended: AtomicU64::new(0),
        }
    }

    /// [`GpuResources::emulate_fp64`] on every GPU of the run, at setup,
    /// before any step holds one. Returns whether every GPU's `f64`
    /// syrks are emulated: not on a backend with no emulation (HIP),
    /// whose syrks stay native fp64.
    ///
    /// # Errors
    /// The first GPU's refusal; the GPUs before it are left emulated.
    pub fn emulate_fp64(&self, bits: u8) -> Result<bool> {
        let mut all = true;
        for gpu in &self.gpus {
            all &= locked(gpu).emulate_fp64(bits)?;
        }
        Ok(all)
    }

    /// The wrapper's takes of these locks that found one held by another
    /// step, over every execute so far. The step's task holds each lock's
    /// semaphore before the wrapper takes the lock, so the count is zero;
    /// one that is not is a hole in the semaphores, logged where it
    /// happened, and the take blocked as a plain lock's would.
    #[must_use]
    pub fn contended_takes(&self) -> u64 {
        self.contended.load(Ordering::Relaxed)
    }

    /// The device each GPU is on.
    #[must_use]
    pub fn physical(&self) -> &[i32] {
        &self.physical
    }

    /// Call `f` with GPU `gpu`'s resources under its lock, in budget mode: a
    /// size query, which needs the live handles (`syevd_lwork`). `budget`
    /// is the proof of the mode, and `compute` is never given one. A query
    /// only reads the guard, so `f` is handed it shared.
    #[debug_requires(lt!(gpu, self.gpus.len()), "gpu is a GPU of the run")]
    pub fn query<R>(
        &self,
        budget: &Budget<'_>,
        gpu: usize,
        f: impl FnOnce(&GpuResources) -> R,
    ) -> R {
        let _mode = budget;
        f(&locked(&self.gpus[gpu]))
    }
}

/// The shared object of a run: what setup filled, the ledger, and the
/// locks. A step's `compute` is handed a [`View`], never the bus.
pub trait Bus: Send + Sync + Sized + 'static {
    /// What setup fills and every step may read without declaring it: the
    /// config, the dimensions.
    type Shared;

    /// What setup filled.
    fn shared(&self) -> &Self::Shared;
    /// The caps, counters and table.
    fn ledger(&self) -> &Ledger;
    /// Each GPU's resources and each manager's lock, for the wrapper.
    fn locks(&self) -> &Locks;
    /// Whether a scope ended as a stage ([`Scope::end`]) syncs the streams
    /// it is given, so its time is the device's: a measurement for the
    /// whole run, off by default (`docs/diagnostics.md`, "Scopes"). With
    /// it off a run takes no sync a stage would.
    fn sync_stages(&self) -> bool {
        false
    }
    /// Whether the step named `step` loads its files in this execute
    /// ([`Step::load`] in place of [`Step::compute`]); false by default.
    fn loads(&self, _step: &'static str) -> bool {
        false
    }
    /// Whether the step named `step` writes its files ([`Step::write`]
    /// after its body); false by default.
    fn writes(&self, _step: &'static str) -> bool {
        false
    }
}

/// One step's place in the bus: its `Output` behind a lock used plainly,
/// and beside it the [`StepStreams`] the wrapper made for it. Empty until budget
/// mode fills it.
pub struct Slot<O> {
    output: RwLock<Option<O>>,
    streams: Mutex<Option<StepStreams>>,
}

impl<O> Default for Slot<O> {
    fn default() -> Self {
        Self {
            output: RwLock::new(None),
            streams: Mutex::new(None),
        }
    }
}

impl<O> Slot<O> {
    /// An empty slot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn fill(&self, output: O, streams: StepStreams) {
        *self.output.write().unwrap_or_else(PoisonError::into_inner) = Some(output);
        *locked(&self.streams) = Some(streams);
    }

    /// # Panics
    /// If budget mode has not filled the slot.
    fn read(&self, step: &'static str) -> Read<'_, O> {
        self.read_optional()
            .unwrap_or_else(|| panic!("step '{step}' is read before it was budgeted"))
    }

    /// The `Output`, or `None` where budget mode never filled the slot.
    fn read_optional(&self) -> Option<Read<'_, O>> {
        let guard = self.output.read().unwrap_or_else(PoisonError::into_inner);
        guard.is_some().then(|| Read(guard))
    }
}

/// A reader's hold on another step's `Output`.
pub struct Read<'a, O>(RwLockReadGuard<'a, Option<O>>);

impl<O> Deref for Read<'_, O> {
    type Target = O;
    fn deref(&self) -> &O {
        // INVARIANT: `Slot::read` made this guard only over a filled slot,
        // and nothing empties one.
        self.0.as_ref().expect("checked when the guard was taken")
    }
}

/// What a step's readers may ask of it beyond bytes, a [`Step::Request`]:
/// the parts of its `Output` they need kept, a tolerance they need
/// tightened.
///
/// The planner folds the planned readers' requests of a
/// producer with [`Request::fold`], from the `Default`, the request of no
/// reader; `()` is the request of a step with nothing to ask
/// (`docs/step.md`, "Demands and requests"). `Clone`, since the producer
/// reads its fold by value.
///
/// ```
/// use fb_core_gpu::flow::Request;
///
/// /// Kept parts, folded by union.
/// #[derive(Clone, Debug, Default, PartialEq)]
/// struct Kept(bool);
/// impl Request for Kept {
///     fn fold(&mut self, other: Self) {
///         self.0 |= other.0;
///     }
/// }
///
/// let mut kept = Kept::default();
/// kept.fold(Kept(true));
/// kept.fold(Kept(false));
/// assert_eq!(kept, Kept(true));
/// ```
///
/// Stable Rust has no default for an associated type, so a step that does
/// not write its request type does not compile:
///
/// ```compile_fail,E0046
/// # use fb_core_gpu::budget::{Budget, Lease, Ledger};
/// # use fb_core::error_handling::{Result, Status};
/// # use fb_core_gpu::flow::{Bus, Held, Locks, Slot, Step, StepStreams, View, WriteScratch};
/// # struct Run { ledger: Ledger, locks: Locks, a: Slot<f64> }
/// # impl Bus for Run {
/// #     type Shared = ();
/// #     fn shared(&self) -> &() { &() }
/// #     fn ledger(&self) -> &Ledger { &self.ledger }
/// #     fn locks(&self) -> &Locks { &self.locks }
/// # }
/// #[derive(Clone, Copy)]
/// struct A;
/// impl Step<Run> for A { // no `type Request = ();`
///     const NAME: &'static str = "a";
///     type Output = f64;
///     type Reads = ();
///     fn slot(bus: &Run) -> &Slot<f64> { &bus.a }
///     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
///     fn compute(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
///         Ok(())
///     }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// }
/// ```
pub trait Request: Default + Clone + Send + Sync + 'static {
    /// Fold `other`, one more reader's request, into this one.
    fn fold(&mut self, other: Self);
}

impl Request for () {
    fn fold(&mut self, (): ()) {}
}

/// A step: one config table, one slot, one function that counts and
/// allocates and one that runs, loads or writes. A unit struct, named by
/// value: `view.read(EriStep)`.
///
/// Its load and its write are items with no default, so a step without
/// them does not compile (`docs/step.md`, "compute, load and write"):
///
/// ```compile_fail,E0046
/// # use fb_core_gpu::budget::{Budget, Lease, Ledger};
/// # use fb_core::error_handling::{Result, Status};
/// # use fb_core_gpu::flow::{Bus, Held, Locks, Slot, Step, StepStreams, View, WriteScratch};
/// # struct Run { ledger: Ledger, locks: Locks, a: Slot<f64> }
/// # impl Bus for Run {
/// #     type Shared = ();
/// #     fn shared(&self) -> &() { &() }
/// #     fn ledger(&self) -> &Ledger { &self.ledger }
/// #     fn locks(&self) -> &Locks { &self.locks }
/// # }
/// #[derive(Clone, Copy)]
/// struct A;
/// impl Step<Run> for A { // no `fn load` and no `fn write`
///     const NAME: &'static str = "a";
///     type Output = f64;
///     type Reads = ();
///     type Request = ();
///     fn slot(bus: &Run) -> &Slot<f64> { &bus.a }
///     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
///     fn compute(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
///         Ok(())
///     }
/// }
/// ```
pub trait Step<B: Bus>: Copy + Send + Sync + 'static {
    /// The step's name: its row of the budget table and its node.
    const NAME: &'static str;
    /// What outlives the step's `compute`: what other steps read, or what
    /// carries over a replay. `'static`, so it cannot hold a lease.
    type Output: Send + Sync + 'static;
    /// The steps whose `Output`s `compute` reads: a tuple of steps, each `S`
    /// or `Option<S>` ([`Reading`]), `()` for none. The DAG's edges are
    /// exactly these, an optional one's where its step is planned.
    type Reads: ReadSet<B>;
    /// What the step's readers may ask of it beyond bytes, folded over the
    /// planned readers by the type's [`Request::fold`] and read in
    /// `mem_budget` from [`Budget::request`]: `()` for a step with nothing
    /// to ask (`docs/step.md`, "Demands and requests").
    type Request: Request;

    /// The streams of its own the step has on each GPU it spans.
    const STREAMS: usize = 1;

    /// The step's slot in the bus.
    fn slot(bus: &B) -> &Slot<Self::Output>;

    /// Where the step runs.
    fn placement(_shared: &B::Shared) -> Placement {
        Placement::Host
    }

    /// Charge what the step's `Output` holds and allocate it, declare the
    /// step's scratch and the locks its `compute` takes, and return the
    /// `Output`; the wrapper puts it in the slot. Budget mode calls it once.
    /// It reads the dimensions, the step's options and the caps, never
    /// another step's `Output`.
    ///
    /// # Errors
    /// A size it cannot ask for: a limit too small for one batch.
    fn mem_budget(shared: &B::Shared, budget: &Budget<'_>) -> Result<Self::Output>;

    /// State the least bytes, device and pinned, the step needs of each
    /// step it reads and calls into, once per producer with the largest
    /// over the calls it makes ([`Demands::bytes`]), and what it requests
    /// of a producer ([`Demands::request`]): a function of what setup
    /// filled, the run's `gpus` and the request the step's own readers
    /// made of it ([`Demands::requested`]), never of the planned set.
    /// Budget mode calls it for every planned step before any
    /// `mem_budget`, readers before the steps they read, and the producer
    /// reads the fold from its [`Budget::demand`] and
    /// [`Budget::request`] (`docs/memory.md`, "Demands"). Nothing by
    /// default.
    fn demands(_shared: &B::Shared, _gpus: usize, _on: &mut Demands<'_, B, Self>) {}

    /// The step's work, into the buffers `mem_budget` made and the scratch
    /// it declared, on its `streams`'s streams and its held GPUs' streams. It
    /// has no `Budget`, so it allocates nothing budgeted; `scratch` is a
    /// borrow, so it keeps none of it; and it has no bus, so it takes no
    /// lock. The wrapper calls it, or [`Step::load`] in its place, never
    /// both (`docs/step.md`, "compute, load and write").
    ///
    /// # Errors
    /// The step's failure: the steps that read it are then skipped.
    fn compute(
        out: &mut Self::Output,
        view: &View<'_, B, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &crate::budget::Lease<'_>,
    ) -> Status;

    /// The step's files read in place of its work, into the buffers
    /// [`Step::compute`] fills, so a loaded `Output` equals a computed
    /// one: called where [`Bus::loads`] says so, on a plan's first execute
    /// alone. Required, as [`Step::write`] is: a step without its load
    /// does not compile.
    ///
    /// # Errors
    /// A file's failure, or that of the work a load rebuilds.
    fn load(
        out: &mut Self::Output,
        view: &View<'_, B, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &crate::budget::Lease<'_>,
    ) -> Status;

    /// The step's files written from what its `Output` holds, after
    /// [`Step::compute`] or [`Step::load`] returned without error, where
    /// [`Bus::writes`] says so, under the step's locks and before the
    /// step-end sync: nothing the body returns reaches it. `scratch` is
    /// the pinned staging of its downloads, on the step's region leased
    /// again, nothing carved; what the body enqueued is still in flight,
    /// and may read those bytes, so the write has a slice of them only from
    /// a download behind the step's every stream ([`WriteScratch`]).
    /// Required: a step with no file writes nothing in it.
    ///
    /// # Errors
    /// A file that cannot be written, or a download's failure.
    fn write(
        out: &Self::Output,
        view: &View<'_, B, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status;
}

/// A tuple of [`Reading`]s: what a step declares it reads.
pub trait ReadSet<B: Bus> {
    /// The name of each step in the tuple, and whether its read is
    /// optional.
    fn names() -> Vec<(&'static str, bool)>;
}

impl<B: Bus> ReadSet<B> for () {
    fn names() -> Vec<(&'static str, bool)> {
        Vec::new()
    }
}

/// One element of a step's `Reads`: a step `S`, a required read, or
/// `Option<S>`, an optional one.
///
/// [`View::read`] reads a required read, and the plan refuses without `S`;
/// [`View::read_optional`] reads an optional one, an edge where
/// `S` is planned and nothing where it is not (`docs/step.md`, "Reads
/// and the optional read").
///
/// A step is a required read by the blanket impl here. `Option<S>` is an
/// optional one by one impl beside each bus that has an optional read,
/// over every step of that bus: coherence refuses the two blanket impls
/// side by side here, since a crate may make `Option<X>` a step of a bus
/// of its own, and refuses nothing in the bus's crate:
///
/// ```
/// # use fb_core_gpu::budget::Ledger;
/// # use fb_core_gpu::flow::{Bus, Locks};
/// use fb_core_gpu::flow::{Reading, Step};
/// # struct Run { ledger: Ledger, locks: Locks }
/// # impl Bus for Run {
/// #     type Shared = ();
/// #     fn shared(&self) -> &() { &() }
/// #     fn ledger(&self) -> &Ledger { &self.ledger }
/// #     fn locks(&self) -> &Locks { &self.locks }
/// # }
/// impl<S: Step<Run>> Reading<Run> for Option<S> {
///     type Step = S;
///     const OPTIONAL: bool = true;
/// }
/// ```
pub trait Reading<B: Bus> {
    /// The step read.
    type Step: Step<B>;
    /// Whether the plan may leave the step out.
    const OPTIONAL: bool;
}

impl<B: Bus, S: Step<B>> Reading<B> for S {
    type Step = S;
    const OPTIONAL: bool = false;
}

/// `S` is in this tuple, at position `I`: the bound [`View::read`] puts on
/// a step's `Reads`, and [`View::read_optional`] at `Option<S>`. `I` is
/// inferred and never written.
#[diagnostic::on_unimplemented(
    message = "this step reads a step its `Reads` does not name",
    label = "not in the reading step's `Reads`",
    note = "the DAG's edges are made from `Reads`: add this step to that tuple"
)]
pub trait Has<S, I> {}

/// A position in a tuple, for [`Has`].
pub struct At<const N: usize>;

/// `Has` at each position, and `ReadSet`, for one tuple of readings.
macro_rules! tuple {
    ($($t:ident $i:tt),+) => {
        tuple!(@has [$($t),+] $($t $i),+);
        impl<B: Bus, $($t: Reading<B>),+> ReadSet<B> for ($($t,)+) {
            fn names() -> Vec<(&'static str, bool)> {
                vec![$((<$t::Step as Step<B>>::NAME, $t::OPTIONAL)),+]
            }
        }
    };
    (@has $all:tt $($t:ident $i:tt),+) => {
        $(tuple!(@one $all $t $i);)+
    };
    (@one [$($a:ident),+] $t:ident $i:tt) => {
        impl<$($a),+> Has<$t, At<$i>> for ($($a,)+) {}
    };
}

tuple!(T0 0);
tuple!(T0 0, T1 1);
tuple!(T0 0, T1 1, T2 2);
tuple!(T0 0, T1 1, T2 2, T3 3);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10);
tuple!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11);

/// Where a step's [`Step::demands`] states its demands, and nothing else:
/// the planner's fold of every planned reader's, one [`Demand`] a
/// producer.
///
/// A demand on a step the reader's `Reads` does not name does
/// not compile, by the bound [`View::read`] puts on it:
///
/// ```compile_fail,E0277
/// # use fb_core_gpu::budget::{Budget, Lease, Ledger};
/// # use fb_core::error_handling::{Result, Status};
/// # use fb_core_gpu::flow::{Bus, Demands, Held, Locks, Slot, Step, StepStreams, View, WriteScratch};
/// # struct Run { ledger: Ledger, locks: Locks, a: Slot<f64>, b: Slot<f64> }
/// # impl Bus for Run {
/// #     type Shared = ();
/// #     fn shared(&self) -> &() { &() }
/// #     fn ledger(&self) -> &Ledger { &self.ledger }
/// #     fn locks(&self) -> &Locks { &self.locks }
/// # }
/// # #[derive(Clone, Copy)]
/// # struct A;
/// # impl Step<Run> for A {
/// #     const NAME: &'static str = "a";
/// #     type Output = f64;
/// #     type Reads = ();
/// #     type Request = ();
/// #     fn slot(bus: &Run) -> &Slot<f64> { &bus.a }
/// #     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
/// #     fn compute(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { Ok(()) }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// # }
/// #[derive(Clone, Copy)]
/// struct B;
/// impl Step<Run> for B {
///     const NAME: &'static str = "b";
///     type Output = f64;
///     type Reads = (); // A is not named
///     type Request = ();
///     fn slot(bus: &Run) -> &Slot<f64> { &bus.b }
///     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
///     fn demands(_: &(), _: usize, on: &mut Demands<'_, Run, Self>) {
///         on.bytes(A, 1 << 20, 0);
///     }
///     fn compute(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
///         Ok(())
///     }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// }
/// ```
pub struct Demands<'a, B: Bus, S: Step<B>> {
    /// Each producer's fold of the demands and requests on it so far.
    fold: &'a mut Vec<Folded>,
    step: PhantomData<(fn() -> B, S)>,
}

/// One producer's fold: its name, the readers' [`Demand`] and their
/// requests, `None` where no reader made one, else its [`Step::Request`].
pub(crate) struct Folded {
    pub(crate) name: &'static str,
    pub(crate) demand: Demand,
    pub(crate) request: Option<Box<dyn Any + Send + Sync>>,
}

/// The fold of the producer named `name` in `fold`, made empty where no
/// reader declared on it yet.
fn entry<'f>(fold: &'f mut Vec<Folded>, name: &'static str) -> &'f mut Folded {
    let at = if let Some(at) = fold.iter().position(|f| f.name == name) {
        at
    } else {
        fold.push(Folded {
            name,
            demand: Demand::default(),
            request: None,
        });
        fold.len() - 1
    };
    &mut fold[at]
}

/// `request` of producer `P` folded into `fold` ([`Request::fold`]).
pub(crate) fn fold_request<B: Bus, P: Step<B>>(fold: &mut Vec<Folded>, request: P::Request) {
    let entry = entry(fold, P::NAME);
    match entry.request.as_mut() {
        None => entry.request = Some(Box::new(request)),
        Some(folded) => {
            // INVARIANT: a fold is one producer's, by its name, so only
            // that step's request type is ever put in it.
            if let Some(folded) = folded.downcast_mut::<P::Request>() {
                folded.fold(request);
            }
        }
    }
}

impl<B: Bus, S: Step<B>> Demands<'_, B, S> {
    /// `device` and `pinned` bytes, per GPU, the least this step needs of
    /// `step`, which its `Reads` names: `step` itself for a required read,
    /// `Some(step)` for an optional one (`Option<T>`). The planner keeps
    /// the largest over the readers of `step`, each kind apart, with the
    /// reader's name ([`Demand::fold`]).
    pub fn bytes<R: Reading<B>, I>(&mut self, _step: R, device: usize, pinned: usize)
    where
        S::Reads: Has<R, I>,
    {
        let name = <R::Step as Step<B>>::NAME;
        entry(self.fold, name).demand.fold(S::NAME, device, pinned);
    }

    /// `request`, what this step asks of `step` beyond bytes, `step` named
    /// as [`Self::bytes`] names it. The planner folds it into the other
    /// planned readers' with [`Request::fold`], and `step` reads the fold
    /// from its [`Budget::request`].
    pub fn request<R: Reading<B>, I>(&mut self, _step: R, request: <R::Step as Step<B>>::Request)
    where
        S::Reads: Has<R, I>,
    {
        fold_request::<B, R::Step>(self.fold, request);
    }

    /// The fold of the requests this step's own planned readers made of
    /// it, the `Default` where none did: whole, since the planner calls
    /// every reader's [`Step::demands`] before its producer's. A step whose
    /// least bytes depend on what it keeps reads it here.
    #[must_use]
    pub fn requested(&self) -> S::Request {
        request_of::<B, S>(self.fold.iter().find(|f| f.name == S::NAME))
    }
}

/// `S`'s request in `folded`, its `Default` where no reader asked.
pub(crate) fn request_of<B: Bus, S: Step<B>>(folded: Option<&Folded>) -> S::Request {
    (folded.and_then(|f| f.request.as_ref()))
        .and_then(|r| r.downcast_ref::<S::Request>())
        .cloned()
        .unwrap_or_default()
}

/// What a step's `compute` is handed: what setup filled, and the `Output`s of
/// the steps it declared. Not the bus.
///
/// A read of a step its `Reads` does not name does not compile:
///
/// ```compile_fail,E0277
/// # use fb_core_gpu::budget::{Budget, Lease, Ledger};
/// # use fb_core::error_handling::{Result, Status};
/// # use fb_core_gpu::flow::{Bus, Held, Locks, Slot, Step, StepStreams, View, WriteScratch};
/// # struct Run { ledger: Ledger, locks: Locks, a: Slot<f64>, b: Slot<f64> }
/// # impl Bus for Run {
/// #     type Shared = ();
/// #     fn shared(&self) -> &() { &() }
/// #     fn ledger(&self) -> &Ledger { &self.ledger }
/// #     fn locks(&self) -> &Locks { &self.locks }
/// # }
/// # #[derive(Clone, Copy)]
/// # struct A;
/// # impl Step<Run> for A {
/// #     const NAME: &'static str = "a";
/// #     type Output = f64;
/// #     type Reads = ();
/// #     type Request = ();
/// #     fn slot(bus: &Run) -> &Slot<f64> { &bus.a }
/// #     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
/// #     fn compute(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { Ok(()) }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// # }
/// #[derive(Clone, Copy)]
/// struct B;
/// impl Step<Run> for B {
///     const NAME: &'static str = "b";
///     type Output = f64;
///     type Reads = (); // A is not named
///     type Request = ();
///     fn slot(bus: &Run) -> &Slot<f64> { &bus.b }
///     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
///     fn compute(out: &mut f64, view: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
///         *out = *view.read(A);
///         Ok(())
///     }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// }
/// ```
///
/// Nor does a required read of a step its `Reads` names as optional,
/// `Option<A>`, which [`View::read_optional`] reads:
///
/// ```compile_fail,E0277
/// # use fb_core_gpu::budget::{Budget, Lease, Ledger};
/// # use fb_core::error_handling::{Result, Status};
/// # use fb_core_gpu::flow::{Bus, Held, Locks, Reading, Slot, Step, StepStreams, View, WriteScratch};
/// # struct Run { ledger: Ledger, locks: Locks, a: Slot<f64>, b: Slot<f64> }
/// # impl Bus for Run {
/// #     type Shared = ();
/// #     fn shared(&self) -> &() { &() }
/// #     fn ledger(&self) -> &Ledger { &self.ledger }
/// #     fn locks(&self) -> &Locks { &self.locks }
/// # }
/// # impl<S: Step<Run>> Reading<Run> for Option<S> {
/// #     type Step = S;
/// #     const OPTIONAL: bool = true;
/// # }
/// # #[derive(Clone, Copy)]
/// # struct A;
/// # impl Step<Run> for A {
/// #     const NAME: &'static str = "a";
/// #     type Output = f64;
/// #     type Reads = ();
/// #     type Request = ();
/// #     fn slot(bus: &Run) -> &Slot<f64> { &bus.a }
/// #     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
/// #     fn compute(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { Ok(()) }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// # }
/// #[derive(Clone, Copy)]
/// struct B;
/// impl Step<Run> for B {
///     const NAME: &'static str = "b";
///     type Output = f64;
///     type Reads = (Option<A>,);
///     type Request = ();
///     fn slot(bus: &Run) -> &Slot<f64> { &bus.b }
///     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
///     fn compute(out: &mut f64, view: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
///         *out = *view.read(A); // view.read_optional(A) compiles
///         Ok(())
///     }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// }
/// ```
///
/// Nor does a `compute` that reaches through its View for the bus, and so for
/// a GPU's `Mutex`:
///
/// ```compile_fail,E0616
/// # use fb_core_gpu::budget::{Budget, Lease, Ledger};
/// # use fb_core::error_handling::{Result, Status};
/// # use fb_core_gpu::flow::{Bus, Held, Locks, Slot, Step, StepStreams, View, WriteScratch};
/// # struct Run { ledger: Ledger, locks: Locks, b: Slot<f64> }
/// # impl Bus for Run {
/// #     type Shared = ();
/// #     fn shared(&self) -> &() { &() }
/// #     fn ledger(&self) -> &Ledger { &self.ledger }
/// #     fn locks(&self) -> &Locks { &self.locks }
/// # }
/// #[derive(Clone, Copy)]
/// struct B;
/// impl Step<Run> for B {
///     const NAME: &'static str = "b";
///     type Output = f64;
///     type Reads = ();
///     type Request = ();
///     fn slot(bus: &Run) -> &Slot<f64> { &bus.b }
///     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<f64> { Ok(0.0) }
///     fn compute(_: &mut f64, view: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
///         let _gpu0 = view.bus.locks().gpus[0].lock();
///         Ok(())
///     }
/// #     fn load(_: &mut f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
/// #     fn write(_: &f64, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
/// }
/// ```
pub struct View<'a, B: Bus, S: Step<B>> {
    bus: &'a B,
    step: PhantomData<S>,
}

impl<'a, B: Bus, S: Step<B>> View<'a, B, S> {
    /// What setup filled.
    pub fn shared(&self) -> &'a B::Shared {
        self.bus.shared()
    }

    /// The `Output` of `step`, which this step's `Reads` names, a
    /// required read.
    ///
    /// # Panics
    /// If `step`'s slot is empty, which the builder's refusal of a read
    /// the config did not ask for, and the edge, rule out.
    pub fn read<T: Step<B>, I>(&self, _step: T) -> Read<'a, T::Output>
    where
        S::Reads: Has<T, I>,
    {
        T::slot(self.bus).read(T::NAME)
    }

    /// The `Output` of `step`, which this step's `Reads` names as
    /// `Option<T>`, an optional read: `None` where `step`'s slot was never
    /// budgeted, which is where the plan does not hold it. Where it does,
    /// the edge orders `step` first.
    pub fn read_optional<T: Step<B>, I>(&self, _step: T) -> Option<Read<'a, T::Output>>
    where
        S::Reads: Has<Option<T>, I>,
    {
        T::slot(self.bus).read_optional()
    }
}
