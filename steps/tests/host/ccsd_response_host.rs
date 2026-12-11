//! `[ccsd]` with `[gradient]` to `ccsd_response` with no device (tier 3,
//! `docs/ccsd_gradient.md`, "Steps", "Config", "What it holds"): the plan
//! to `ccsd_response` and its dry budget, and the refusal of a tolerance
//! that is not positive.
//!
//! - The plan holds `ccsd_response` (the whole chain's plan is
//!   `ccsd_gradient_host.rs`'s): gpu0's
//!   device and pinned scratch, and on the heap Γ3_rel, `n_aux n_mo²`.
//!   The example's budget and report lines are
//!   `steps/tests/data/dry/ccsd_gradient.budget.txt`'s and `ccsd_gradient.report.txt`'s
//!   (`examples/ccsd_gradient.toml`).
//! - `[ccsd_response] tolerance` at 0, below it or not a number,
//!   `InvalidConfig` at setup naming the key.

use crate::common;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, Run, run};

/// Water's `[ccsd]` with `[gradient]` in cc-pVDZ, `tables` appended.
fn text(tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \
         \"cc-pvdz-jkfit\"\n[ccsd]\n[gradient]\n{tables}"
    )
}

/// `text` parsed and run on a dry budget.
fn dry(text: &str) -> Result<Run> {
    let mut config = Config::parse(text, &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// Water's chain plans to `ccsd_response` and budgets dry: gpu0's device
/// and pinned scratch (the locks are `dry/ccsd_gradient.budget.txt`'s line), and
/// Γ3_rel on the heap.
#[test]
fn waters_gradient_plans_to_ccsd_response() {
    let run = dry(&text("")).expect("water's response budgets");
    assert!(run.table.contains("ccsd_response"), "{}", run.table);
    let ledger = run.plan.bus().ledger();
    let regions: Vec<_> = (ledger.regions().into_iter())
        .filter(|r| r.step == "ccsd_response")
        .map(|r| (r.gpu, r.kind == Kind::Pinned))
        .collect();
    assert_eq!(regions, [(0, false), (0, true)], "gpu0's device and pinned");
    // Γ3_rel beside ccsd_density's Γ3, 116 × 24² each, among the heap's.
    assert!(ledger.heap_total() >= 2 * 8 * 116 * 576);
}

/// A tolerance that is not a positive finite number is refused at setup,
/// naming the key.
#[test]
fn a_tolerance_that_is_not_positive_is_refused() {
    for value in ["0.0", "-1e-10", "nan"] {
        let Err(error) = dry(&text(&format!("[ccsd_response]\ntolerance = {value}\n"))) else {
            panic!("tolerance = {value} is refused");
        };
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[ccsd_response] tolerance = ")
                && error
                    .message
                    .ends_with("which is not a positive finite number"),
            "{error}"
        );
    }
}
