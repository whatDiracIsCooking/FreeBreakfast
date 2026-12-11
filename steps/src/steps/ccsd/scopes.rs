//! The `ccsd` step's scopes (`docs/diagnostics.md`, "Scopes"): `start`,
//! holding the start's `dress`; a `turn` each iteration, holding `dress`
//! (from the second on), on each GPU's thread `upload` (F̃'s blocks and
//! the slabs, and on another GPU than gpu0 the amplitudes and their `u`),
//! `ladder`, `residual` and `download` (on another GPU than gpu0 the
//! residual's rows, read; on gpu0 the upload's host end), then on gpu0
//! `sum` (the other GPUs' slices and rows up and placed, and Ω); and its
//! `update` on gpu0, holding
//! `jacobi` (with `‖Δt‖²`), `diis`, `energy` (`u`, the energy and Φ) and
//! `download` (the scalars, the amplitudes and the ring's flag, read).
//! Each but `update`, whose last stage reads, is a stage ended over the
//! streams it ran on, so under `sync_stages` its row is the device's
//! time. [`timed`] is the binary's line of them, and
//! `steps/tests/device/ccsd_scopes_device.rs` keeps the rows.

use fb_core::error_handling::Status;
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{Held, Scope, ScopeTime, StepStreams};

use crate::bus::Shared;

/// `stage` ended over every GPU's stream and ring: a stage of the step's
/// thread whose work ran on all of them.
///
/// # Errors
/// A sync's, under `sync_stages`.
pub(super) fn everywhere(stage: Scope, held: &mut Held<'_>, streams: &StepStreams) -> Status {
    let gpus = held.all_gpus();
    let rings = (streams.gpus().iter())
        .flat_map(|its| its.streams())
        .map(ForkStream::stream);
    stage.end(gpus.iter().map(|gpu| gpu.stream()).chain(rings))
}

/// The binary's lines of the step's scopes (the module doc's): the
/// start, a turn's and an update's means and their host waits, and under
/// `sync_stages` each of their stages' means; none for a load, which has
/// no scopes.
pub(super) fn timed(shared: &Shared, scopes: &[ScopeTime]) -> Vec<String> {
    let top = |name: &str| {
        (scopes.iter().enumerate()).find(|(_, r)| r.parent.is_none() && r.name == name)
    };
    let (Some((_, start)), Some((turn_at, turn)), Some((update_at, update))) =
        (top("start"), top("turn"), top("update"))
    else {
        return Vec::new();
    };
    let mean = |r: &ScopeTime| r.total / u32::try_from(r.count.max(1)).unwrap_or(u32::MAX);
    let mut lines = Vec::from([format!(
        "ccsd: the start took {:.3?}; a turn {:.3?} and its update {:.3?}, each the mean of {}; \
         {} stream syncs, {:.3?} blocked in them",
        start.total,
        mean(turn),
        mean(update),
        turn.count,
        turn.syncs + update.syncs,
        turn.blocked + update.blocked
    )]);
    if shared.config.sync_stages {
        for (what, at) in [("a turn", turn_at), ("an update", update_at)] {
            // Each GPU's in turn, then the step thread's.
            let mut rows: Vec<&ScopeTime> = (scopes.iter())
                .filter(|r| r.parent == Some(at) && r.count > 0)
                .collect();
            rows.sort_by_key(|r| r.gpu.unwrap_or(usize::MAX));
            let stages: Vec<String> = (rows.iter())
                .map(|r| {
                    let gpu = r.gpu.map(|g| format!(" (gpu{g})")).unwrap_or_default();
                    format!("{}{gpu} {:.3?} ×{}", r.name, mean(r), r.count)
                })
                .collect();
            lines.push(format!(
                "ccsd: {what} by stage, each its mean: {}",
                stages.join(", ")
            ));
        }
    }
    lines
}
