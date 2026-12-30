//! A run's budgeted peak (tier 4, device 0; `docs/memory.md`, "The
//! budget"): the most bytes the budget's buffers held on each card at
//! once, which the run's table reports beside the card's charge. Every
//! device byte the budget allocates is charged first, so the peak is at
//! most the charge; and a run on a card allocates there, so it is more
//! than zero.
//!
//! The case is alone in its binary: the peak is the whole process's, and
//! a case beside it would move it.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::float_cmp,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{ScfStep, run};

/// Water's energy chain reports each card's budgeted peak, nonzero and at
/// or under the card's charge.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_runs_budgeted_peak_is_nonzero_and_within_its_charge() {
    let _card = common::hold_the_card();
    let aux = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/basis/sto-3g.json");
    let mut config = common::config("h2o.xyz", "sto-3g", Some(aux));
    config.set_table("scf", "").unwrap();
    let run = run(config, Backing::Real).expect("the chain runs");
    assert!(run.plan.output(ScfStep).converged());
    let peaks = run.plan.bus().ledger().device_peaks();
    println!("{}", run.table);
    assert!(!peaks.is_empty(), "the run is on a card");
    for (device, peak, charge) in peaks {
        assert!(
            0 < peak && peak <= charge,
            "device {device}: a budgeted peak of {peak} bytes against a charge of {charge}"
        );
        assert!(
            run.table
                .contains(&format!("budgeted peak, device {device}: ")),
            "the table reports device {device}'s peak"
        );
    }
}
