//! The loop's meter: its wall time and syncs ([`LoopMeter`]), and with
//! `[scf] stage_sync` its turn by stage ([`StageTimes`]).

use std::time::{Duration, Instant};

use fb_core::error_handling::Result;
use fb_core_gpu::device::{GpuResources, sync_meter};
use fb_integrals::df_eri::PassTimes;

/// `[scf] stage_sync`'s stage end on a GPU: with a clock, its stream
/// synced, and the time since the clock, which moves to now; with none,
/// nothing.
pub(crate) fn stage_end(gpu: &GpuResources, clock: &mut Option<Instant>) -> Result<Duration> {
    let Some(last) = clock.as_mut() else {
        return Ok(Duration::ZERO);
    };
    #[allow(
        clippy::disallowed_methods,
        reason = "[scf] stage_sync, a measurement off by default, syncs a GPU's stream where a stage of the turn ends, so the stage's time is the device's (docs/gpu_layer.md, \"The runtime\")"
    )]
    gpu.stream().sync()?;
    let now = Instant::now();
    Ok(now.duration_since(std::mem::replace(last, now)))
}

/// What the last run's loop took: a measurement, not a product.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopMeter {
    /// The loop's wall time, from its first J/K build to the converged
    /// orbitals on the host.
    pub wall: Duration,
    /// The stream syncs inside it, on every GPU.
    pub syncs: u64,
    /// The time blocked in them, summed over the GPUs' threads.
    pub blocked: Duration,
    /// With `[scf] stage_sync`, the loop's wall time by stage; `None`
    /// without it.
    pub stages: Option<StageTimes>,
}

/// `[scf] stage_sync`'s report: the loop's wall time by stage, each stage
/// summed over the loop's turns. The stages are consecutive, each ended by
/// a sync of the streams it ran on, so they sum to [`LoopMeter::wall`]
/// exactly and each is the device's time, not its enqueueing's. The syncs
/// end the overlap a turn otherwise has (the next stage enqueued behind
/// the last), so the sum is a measured run's, at or above an unmeasured
/// one's.
///
/// The J/K pass's three stages are every GPU's, each to the slowest GPU's
/// end ([`PassTimes`]). The rest are gpu0's.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageTimes {
    /// The pass's densities crossing from gpu0 to the other GPUs.
    pub broadcast: Duration,
    /// The pass's contractions, B's rows through each GPU's ring, with the
    /// turn's host bookkeeping before them.
    pub jk: Duration,
    /// The fragments' reduce onto gpu0.
    pub reduce: Duration,
    /// F, its energy, the residual and its norm.
    pub fock: Duration,
    /// The DIIS step.
    pub diis: Duration,
    /// The Roothaan step: `X F X`, its eigensolve and `C = X C'`.
    pub eigensolve: Duration,
    /// The next density from C.
    pub density: Duration,
    /// The turn's read on the host.
    pub read: Duration,
    /// Once a loop, not a turn: the converged F's orbitals and density and
    /// their read on the host.
    pub publish: Duration,
}

impl StageTimes {
    /// Each stage by its name, in the turn's order, `publish` last.
    #[must_use]
    pub fn each(&self) -> [(&'static str, Duration); 9] {
        [
            ("broadcast", self.broadcast),
            ("jk", self.jk),
            ("reduce", self.reduce),
            ("fock", self.fock),
            ("diis", self.diis),
            ("eigensolve", self.eigensolve),
            ("density", self.density),
            ("read", self.read),
            ("publish", self.publish),
        ]
    }
}

/// gpu0's turn after the pass, by stage, and where its last stage
/// ended; zeros and `None` without `[scf] stage_sync`.
#[derive(Clone, Copy, Default)]
pub(crate) struct TurnTimes {
    pub(crate) fock: Duration,
    pub(crate) diis: Duration,
    pub(crate) eigensolve: Duration,
    pub(crate) density: Duration,
    pub(crate) end: Option<Instant>,
}

impl LoopMeter {
    /// The loop's meter at its end: its wall time from `start`, the syncs
    /// and blocked time since the meter read `before` there, and with
    /// `[scf] stage_sync` its `stages`, `publish` the time since the last
    /// turn's read, `stage_clock`.
    pub(crate) fn since(
        start: Instant,
        before: (u64, Duration),
        mut stages: Option<StageTimes>,
        stage_clock: Instant,
    ) -> Self {
        let (syncs, blocked) = before;
        let (now_syncs, now_blocked) = sync_meter();
        let end = Instant::now();
        if let Some(s) = stages.as_mut() {
            s.publish = end.duration_since(stage_clock);
        }
        LoopMeter {
            wall: end.duration_since(start),
            syncs: now_syncs - syncs,
            blocked: now_blocked.saturating_sub(blocked),
            stages,
        }
    }
}

impl StageTimes {
    /// One turn's stages added, from the last turn's read (`clock`, which
    /// moves to now) to this one's, cut at the pass's end, `after_pass`,
    /// and at gpu0's last stage's, `end`.
    pub(crate) fn add_turn(
        &mut self,
        pass: &PassTimes,
        after_pass: Instant,
        end: Instant,
        turn: &TurnTimes,
        clock: &mut Instant,
    ) {
        let now = Instant::now();
        let (broadcast, reduce) = (pass.broadcast, pass.reduce);
        self.broadcast += broadcast;
        self.jk += (after_pass.duration_since(*clock)).saturating_sub(broadcast + reduce);
        self.reduce += reduce;
        self.fock += turn.fock;
        self.diis += turn.diis;
        self.eigensolve += turn.eigensolve;
        self.density += turn.density;
        self.read += now.duration_since(end);
        *clock = now;
    }
}
