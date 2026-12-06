//! The step wrapper's halves: the [`StepStreams`] budget mode makes for a
//! step, and what is done around every `run` ([`acquire`], [`release`]),
//! with the guards it hands `run` as a [`Held`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Instant;

use fb_core::error_handling::{Error, Result, Status};

use crate::budget::{Lease, LockId};
use crate::device::{ForkStream, GpuResources, ScopedDevice, Stream};
use crate::flow::{Bus, Placement, locked, manager_index};

/// A step's streams on one GPU it spans.
pub struct GpuStreams {
    gpu: usize,
    streams: Vec<ForkStream>,
}

impl GpuStreams {
    /// The GPU.
    #[must_use]
    pub fn gpu(&self) -> usize {
        self.gpu
    }

    /// The step's streams there: its kernels and copies go on them, each
    /// forked from and joined into the others, or the GPU's stream, as the
    /// step's work needs.
    #[must_use]
    pub fn streams(&self) -> &[ForkStream] {
        &self.streams
    }
}

/// A step's streams, per GPU it spans, gpu0 first: made by the wrapper in
/// budget mode and kept in the step's slot. None for a host step, or on a
/// plan with no device behind it.
pub struct StepStreams {
    gpus: Vec<GpuStreams>,
}

impl StepStreams {
    /// The GPUs the step spans, ascending, each with its streams.
    #[must_use]
    pub fn gpus(&self) -> &[GpuStreams] {
        &self.gpus
    }
}

/// What `run` receives of the locks: the guards the wrapper took, in rank
/// order, before `run`, and the step's device made current. `run` never
/// sees a `Mutex`, so nothing takes a lock inside it.
pub struct Held<'a> {
    _current: Option<ScopedDevice>,
    managers: Vec<MutexGuard<'a, ()>>,
    gpus: Vec<Option<MutexGuard<'a, GpuResources>>>,
    taken: Vec<LockId>,
    /// Whether a lock was found held by another step.
    pub(crate) waited: bool,
    /// When the last lock was taken.
    pub(crate) held_at: Instant,
}

impl Held<'_> {
    /// GPU `gpu`'s resources.
    ///
    /// # Panics
    /// If the step did not declare that GPU's lock.
    #[track_caller]
    pub fn gpu(&mut self, gpu: usize) -> &mut GpuResources {
        self.gpus
            .get_mut(gpu)
            .and_then(Option::as_mut)
            .unwrap_or_else(|| panic!("the step did not declare the lock of gpu {gpu}"))
    }

    /// Every GPU's resources, gpu0 first, for a fan-out across them
    /// ([`crate::flow::fan_out`]).
    ///
    /// # Panics
    /// If the step did not declare every GPU's lock.
    #[track_caller]
    pub fn all_gpus(&mut self) -> Vec<&mut GpuResources> {
        self.gpus
            .iter_mut()
            .enumerate()
            .map(|(gpu, g)| {
                &mut **g
                    .as_mut()
                    .unwrap_or_else(|| panic!("the step did not declare the lock of gpu {gpu}"))
            })
            .collect()
    }

    /// The locks held, in the order the wrapper took them: the rank.
    #[must_use]
    pub fn taken(&self) -> &[LockId] {
        &self.taken
    }
}

/// `m`'s guard, and whether another holder had it, so that taking it
/// waited: the lock acquisition the execute records ([`crate::flow::StepTime`]).
///
/// SPIKE: the step's task holds the lock's semaphore, so the take is never
/// contended; one that is is counted ([`contended_takes`]) and logged, and
/// then blocks as before.
fn take<T>(m: &Mutex<T>) -> (MutexGuard<'_, T>, bool) {
    match m.try_lock() {
        Ok(guard) => (guard, false),
        Err(TryLockError::Poisoned(guard)) => (guard.into_inner(), false),
        Err(TryLockError::WouldBlock) => {
            CONTENDED.fetch_add(1, Ordering::Relaxed);
            log::warn!("spike: a contended lock take: the semaphores have a hole");
            (locked(m), true)
        }
    }
}

/// SPIKE: the takes the semaphores should have made uncontended.
static CONTENDED: AtomicU64 = AtomicU64::new(0);

/// SPIKE: the contended lock takes in the process so far.
#[must_use]
pub fn contended_takes() -> u64 {
    CONTENDED.load(Ordering::Relaxed)
}

/// The GPUs a step at `placement` spans, of `n`.
fn spans(placement: Placement, n: usize) -> std::ops::Range<usize> {
    match placement {
        Placement::Host => 0..0,
        Placement::Gpu0 => 0..n.min(1),
        Placement::AllGpus => 0..n,
    }
}

/// Budget mode's half, after the step's `mem_budget`: check the GPU locks
/// it declared are GPUs it runs on, of the plan's (the ledger's, so a
/// device-free plan is checked as a real one), and make its `count`
/// streams on each of them that has a device behind it, on a plan that
/// allocates: a dry budget, with cards or without, makes none.
///
/// # Errors
/// `InvalidConfig` for a declared GPU lock outside the step's GPUs.
pub(crate) fn make_streams<B: Bus>(
    bus: &B,
    step: &'static str,
    placement: Placement,
    count: usize,
) -> Result<StepStreams> {
    let physical = if bus.ledger().backing().allocates() {
        bus.locks().physical()
    } else {
        &[]
    };
    let spanned = spans(placement, bus.ledger().gpus());
    for lock in bus.ledger().locks_of(step) {
        if let LockId::Gpu(g) = lock
            && !spanned.contains(&g)
        {
            return Err(Error::config(format!(
                "step '{step}' declares the lock of gpu {g}, which it does not run on"
            )));
        }
    }
    Ok(StepStreams {
        gpus: spanned
            .filter(|&gpu| gpu < physical.len())
            .map(|gpu| GpuStreams {
                gpu,
                streams: (0..count).map(|_| ForkStream::new(physical[gpu])).collect(),
            })
            .collect(),
    })
}

/// Before every `run`: make the step's device current on this thread (gpu0's;
/// a fan-out's threads make their own current), take the step's declared
/// locks in rank order, bind a GPU's handle workspace the first time its
/// lock is taken, and in the ledger's NaN mode fill the lease, its host
/// regions and, on the step's first stream on each GPU, its device ones,
/// that stream joined into the GPU's when the step holds it and the step's
/// other streams forked from it: no host wait. A fill that fails is
/// synchronized and the locks released ([`release`]) before the error
/// returns.
///
/// # Errors
/// A workspace bind, a fill or its fork or join failing; `InvalidConfig`
/// for a declared GPU lock with no device behind it, on a host-backed plan.
pub(crate) fn acquire<'a, B: Bus>(
    bus: &'a B,
    step: &'static str,
    placement: Placement,
    streams: &StepStreams,
    lease: &mut Lease<'_>,
) -> Result<Held<'a>> {
    let locks = bus.locks();
    let ledger = bus.ledger();
    let current = (placement != Placement::Host)
        .then(|| locks.physical.first())
        .flatten()
        .map(|&p| ScopedDevice::new(p));
    let mut held = Held {
        _current: current,
        managers: Vec::new(),
        gpus: (0..locks.gpus.len()).map(|_| None).collect(),
        taken: Vec::new(),
        waited: false,
        held_at: Instant::now(),
    };
    // The declared set, in rank order: managers, then GPUs by index. A
    // step that holds a higher lock never waits for a lower one.
    for lock in ledger.locks_of(step) {
        match lock {
            LockId::Manager(id) => {
                let (guard, waited) = take(&locks.managers[manager_index(id)]);
                held.managers.push(guard);
                held.waited |= waited;
            }
            LockId::Gpu(g) => {
                // `make_streams` held every GPU lock to the plan's GPUs; a
                // host-backed plan has no device behind them.
                let Some(gpu) = locks.gpus.get(g) else {
                    return Err(Error::config(format!(
                        "step '{step}' takes the lock of gpu {g}, which has no device in this run"
                    )));
                };
                let (mut guard, waited) = take(gpu);
                held.waited |= waited;
                if let Some(workspace) = ledger.take_workspace(g) {
                    guard.bind_workspace(workspace)?;
                }
                held.gpus[g] = Some(guard);
            }
        }
        held.taken.push(lock);
    }
    held.held_at = Instant::now();
    if ledger.nan_fill()
        && let Err(e) = fill(lease, streams, &held)
    {
        // A fill already enqueued is finished before the locks go: the
        // next holder of a manager's lock may share these bytes.
        let _ = release(streams, held);
        return Err(e);
    }
    // A host step, the one kind that takes no lock: the delay control's
    // copies ahead of its uploads, when a test set it.
    #[cfg(feature = "test-support")]
    if held.taken.is_empty() {
        controls::delay(streams)?;
    }
    Ok(held)
}

/// The NaN fill of `lease`: its host regions, and on the step's first
/// stream on each GPU its device ones, that stream joined into the GPU's
/// when the step holds it and the step's other streams forked from it.
fn fill(lease: &mut Lease<'_>, streams: &StepStreams, held: &Held<'_>) -> Status {
    lease.fill_host();
    for gpu in &streams.gpus {
        if let Some((first, rest)) = gpu.streams.split_first() {
            lease.fill_device(gpu.gpu, first.stream())?;
            // The step's other streams, and the GPU's, find the fill
            // done: a join and forks, no host wait.
            if let Some(guard) = &held.gpus[gpu.gpu] {
                first.record_join()?;
                first.join_into(guard.stream())?;
            }
            for side in rest {
                side.fork_from(first.stream())?;
            }
        }
    }
    Ok(())
}

/// After every `run`, failed or not: join every stream the step has on a
/// GPU into that GPU's stream when the step holds it, else into its first
/// stream there, and synchronize that one stream, one host wait per GPU,
/// so that a finished node is finished device work; only then release the
/// locks. A stream whose join fails is synchronized itself. The first
/// failure, after every join and sync was tried, and the moment the
/// release began.
#[allow(
    clippy::disallowed_methods,
    reason = "the step wrapper's sync after `run`, one per GPU, the step layer's edge (docs/programming_model.md, \"Steps on rustflow\")"
)]
pub(crate) fn release(streams: &StepStreams, held: Held<'_>) -> (Status, Instant) {
    let mut status = Ok(());
    let mut note = |synced: Status| {
        if status.is_ok() {
            status = synced;
        }
    };
    if !controls::skipping() {
        // Each stream joined into `into`; one that cannot be is synced
        // itself, so nothing of the step is left in flight.
        let mut join = |sides: &[ForkStream], into: &Stream| {
            for side in sides {
                if let Err(e) = side.record_join().and_then(|()| side.join_into(into)) {
                    note(Err(e));
                    note(side.stream().sync());
                }
            }
        };
        let mut ends: Vec<&Stream> = Vec::new();
        for (g, guard) in held.gpus.iter().enumerate() {
            let sides = streams
                .gpus
                .iter()
                .find(|l| l.gpu == g)
                .map_or(&[][..], |l| &l.streams[..]);
            match (guard, sides.split_first()) {
                (Some(guard), _) => {
                    join(sides, guard.stream());
                    ends.push(guard.stream());
                }
                (None, Some((first, rest))) => {
                    join(rest, first.stream());
                    ends.push(first.stream());
                }
                (None, None) => {}
            }
        }
        // Every GPU the step has streams on is in the held list:
        // `make_streams` makes them on the plan's devices alone, which are
        // the locks' GPUs.
        for end in ends {
            note(end.sync());
        }
    }
    // Only now the locks: the next holder finds no call in flight.
    let released = Instant::now();
    drop(held);
    (status, released)
}

/// The negative control of the step-end sync, for a dependent's tests
/// alone (feature `test-support`): two switches. One makes the wrapper
/// skip every sync and release the locks with the step's work still in
/// flight; the other enqueues a long device-side delay on a host step's
/// first stream on each GPU before its `run`, ahead of its uploads, so
/// that with the sync skipped the next step always runs before those
/// copies, and with it kept always after. With the sync skipped in the
/// ledger's NaN mode the wrapper also refills a step's host scratch with
/// NaN as soon as it releases, as the next holder of those bytes would,
/// so a host step's delayed upload carries NaN. A run with both set must
/// fail under the NaN fill, which is what shows the sync is load-bearing.
/// Without the feature neither exists and the wrapper always syncs.
#[cfg(feature = "test-support")]
pub mod controls {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, PoisonError};

    use crate::budget::{Backing, Cap, Caps, DeviceBuf, Ledger};
    use fb_core::error_handling::Status;

    use crate::flow::StepStreams;

    static SKIP: AtomicBool = AtomicBool::new(false);

    /// The bytes of each of the delay's two buffers.
    const DELAY_BYTES: usize = 64 << 20;

    /// The device copies of [`DELAY_BYTES`] each delay enqueues: on an RTX
    /// 3080 at about 700 GB/s, 400 copies of 64 MiB read and write 51 GB,
    /// some 75 ms, against the microseconds between a step's release and
    /// the next step's NaN fill.
    const DELAY_COPIES: usize = 400;

    /// One device's delay buffers, and the ledger of the control's own
    /// that made them.
    struct Buffers {
        physical: i32,
        to: DeviceBuf<u8>,
        from: DeviceBuf<u8>,
        _ledger: Ledger,
    }

    /// Each device's delay buffers, kept until the delay is turned off.
    static DELAY: Mutex<Vec<Buffers>> = Mutex::new(Vec::new());

    /// Skip the step-end sync in every execute of the process from now on
    /// (`true`), or sync again (`false`).
    pub fn skip_step_end_sync(skip: bool) {
        SKIP.store(skip, Ordering::SeqCst);
    }

    pub(crate) fn skipping() -> bool {
        SKIP.load(Ordering::SeqCst)
    }

    /// Delay every host step's uploads on the devices `physical` from now
    /// on, its two buffers made on each of them here; `&[]` turns the delay
    /// off and frees them. Call it between executes, never during one.
    #[track_caller]
    pub fn delay_host_steps(physical: &[i32]) {
        let mut delay = DELAY.lock().unwrap_or_else(PoisonError::into_inner);
        delay.clear();
        let cap = Cap {
            written: None,
            used: u64::MAX,
            reading: None,
        };
        for &p in physical {
            let caps = Caps {
                device: vec![cap],
                host: cap,
            };
            let ledger = Ledger::new(caps, Backing::Real, vec![p], false);
            let budget = ledger.budget("delay");
            let (to, from) = (
                budget.device::<u8>(0, DELAY_BYTES),
                budget.device::<u8>(0, DELAY_BYTES),
            );
            delay.push(Buffers {
                physical: p,
                to,
                from,
                _ledger: ledger,
            });
        }
    }

    /// The delay on the step's first stream on each GPU whose device has
    /// buffers.
    pub(crate) fn delay(streams: &StepStreams) -> Status {
        let mut delay = DELAY.lock().unwrap_or_else(PoisonError::into_inner);
        for gpu in &streams.gpus {
            let Some(stream) = gpu.streams.first().map(crate::device::ForkStream::stream) else {
                continue;
            };
            if let Some(d) = delay.iter_mut().find(|d| d.physical == stream.physical()) {
                for _ in 0..DELAY_COPIES {
                    stream.copy_device(&mut d.to, &d.from)?;
                }
            }
        }
        Ok(())
    }
}

/// Without the feature, the step-end sync is never skipped.
#[cfg(not(feature = "test-support"))]
mod controls {
    pub(crate) const fn skipping() -> bool {
        false
    }
}
