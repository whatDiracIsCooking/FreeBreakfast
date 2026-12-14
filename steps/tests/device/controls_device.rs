//! The step-end sync's negative control (tier 4, device 0): the wrapper
//! made to release a step's locks with its work still in flight, so that
//! a finished node is no longer finished device work
//! (`fb_core_gpu::flow::controls`, fb-core-gpu's `test-support` feature,
//! which only this crate's dev-dependency turns on).
//!
//! The case: water's DF-RHF, NaN-filled. Every host step (the overlap, the
//! core Hamiltonian, the guess, the metric) uploads its pinned staging on
//! its own stream and drops the copies' `Pending`, since the staging is a
//! tenant of the step's lease and the step-end sync covers the copies. The
//! control's hold keeps each host step's enqueues on its first stream back
//! from the device until a point the wrapper picks, so the order is fixed
//! by a dependency, not by a race:
//!
//! - With the sync skipped, the wrapper refills the step's host scratch
//!   with NaN as it releases, as the next holder of those bytes would, and
//!   only then puts the held copies on the device, so they carry NaN
//!   whatever the host's or the card's load, and waits for them before the
//!   step's node ends. A reader, which starts only after that, finds each
//!   host step's output NaN, never what its buffer held before, which in
//!   this binary may be an earlier case's water; and nothing the hold put
//!   on the device outlives the run that made it, so the run fails as a
//!   value, an `Err` or a wrong energy, never a fault of the process.
//! - With the sync kept, the held work goes to the device before the sync,
//!   so the hold changes nothing: the run gives water's energy to 1e-9 Eh
//!   (`chain_device.rs`'s bar).
//!
//! The control asserts the failure. No step of the chain writes, since a
//! write waits on its stream, which a hold refuses.

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::controls;
use fb_steps::{ScfStep, run};

use common::{ENERGY_BAR, WATER_ENERGY as WATER};

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `[scf]` at its defaults,
/// NaN-filled.
fn config() -> fb_steps::Config {
    let mut config = common::chain("h2o.xyz");
    config.resources.nan_fill = true;
    config
}

/// Without the step-end sync, a failed run; with it, under the same
/// hold, water's energy.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skipping_the_step_end_sync_fails_under_the_nan_fill() {
    controls::hold_host_steps(&[0]);
    controls::skip_step_end_sync(true);
    let skipped = run(config(), Backing::Real);
    controls::skip_step_end_sync(false);
    let skipped = skipped.map(|run| {
        let scf = run.plan.output(ScfStep);
        (scf.converged(), scf.energy())
    });
    println!("without the step-end sync: {skipped:?}");
    let restored = run(config(), Backing::Real);
    controls::hold_host_steps(&[]);
    assert!(
        !matches!(skipped, Ok((true, e)) if (e - WATER).abs() < ENERGY_BAR),
        "the run is right without the step-end sync"
    );
    let restored = restored.expect("the chain runs with the sync");
    let scf = restored.plan.output(ScfStep);
    println!(
        "with it: E = {:.12} in {} iterations, |E - recorded| = {:.1e}",
        scf.energy(),
        scf.iterations(),
        (scf.energy() - WATER).abs()
    );
    assert!(scf.converged() && (scf.energy() - WATER).abs() < ENERGY_BAR);
}
