//! `[ccsd]` with `[gradient]`, the whole chain, with no device (tier 3,
//! `docs/ccsd_gradient.md`, "Steps", "Config", "What it holds"): the plan
//! by its steps' names and its dry budget, and setup's refusals, each an
//! `Error` value naming its table.
//!
//! - The plan is `scf`'s chain, `mo_store`, `ccsd` and the gradient's
//!   five steps, with CCSD's `densities` and `one_electron_gradient` and no
//!   `df_gradient`;
//!   `ccsd_df_gradient` declares the manager's tenants on every GPU and
//!   the store and its partner, `n_aux n_mo²` each, on the heap. The
//!   example's budget and report lines are
//!   `steps/tests/data/dry/ccsd_gradient.budget.txt`'s and `ccsd_gradient.report.txt`'s
//!   (`examples/ccsd_gradient.toml`).
//! - `[gradient] load` or `write` beside `[ccsd]`, `InvalidConfig` at the
//!   table's line naming `[ccsd_gradient]`, whose files they are.
//! - `[ccsd_df_gradient]`'s write beside `[gradient] terms`,
//!   `InvalidConfig` naming the step's table: its files hold the fused
//!   terms alone.

use crate::common;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, Run, run};

/// Water's `[ccsd]` with `[gradient]` in cc-pVDZ, `eri` in `[eri]` and
/// `tables` appended.
fn text(eri: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \
         \"cc-pvdz-jkfit\"\n{eri}[ccsd]\n[gradient]\n{tables}"
    )
}

/// `text` parsed and run on a dry budget.
fn dry(text: &str) -> Result<Run> {
    let mut config = Config::parse(text, &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// `result`, refused, of `kind`, its message holding each of `holds`.
fn refused(result: Result<Run>, kind: ErrorKind, holds: &[&str]) {
    let Err(error) = result else {
        panic!("{holds:?} is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, kind, "{error}");
    for part in holds {
        assert!(error.message.contains(part), "{part}: {error}");
    }
}

/// Water's chain plans the whole gradient and budgets dry: its steps by
/// name, no DF-RHF gradient step among them; `ccsd_df_gradient`'s
/// scratch on gpu0 and the store and its partner on the heap.
#[test]
fn waters_gradient_plans_the_whole_chain() {
    let run = dry(&text("", "")).expect("water's gradient budgets");
    let names: Vec<&str> = run.plan.edges().into_iter().map(|(name, _)| name).collect();
    for step in [
        "scf",
        "mo_store",
        "ccsd",
        "ccsd_lambda",
        "ccsd_density",
        "ccsd_response",
        "densities",
        "one_electron_gradient",
        "ccsd_df_gradient",
        "ccsd_gradient",
    ] {
        assert!(names.contains(&step), "{step}: {names:?}");
    }
    for step in ["df_gradient", "gradient"] {
        assert!(!names.contains(&step), "{step}: {names:?}");
    }
    let ledger = run.plan.bus().ledger();
    let regions: Vec<_> = (ledger.regions().into_iter())
        .filter(|r| r.step == "ccsd_df_gradient")
        .map(|r| (r.gpu, r.kind == Kind::Pinned))
        .collect();
    assert_eq!(regions, [(0, false), (0, true)], "gpu0's device and pinned");
    // S⁰ and its partner, 116 × 24² each, beside Γ3 and Γ3_rel.
    assert!(ledger.heap_total() >= 4 * 8 * 116 * 576);
}

/// `[gradient] load` or `write` beside `[ccsd]`: the gradient's files are
/// `[ccsd_gradient]`'s.
#[test]
fn the_gradients_files_are_ccsd_gradients() {
    for key in ["load = true", "write = false"] {
        let text = text("", "").replace("[gradient]\n", &format!("[gradient]\n{key}\n"));
        refused(
            dry(&text),
            ErrorKind::InvalidConfig,
            &["[gradient] load or write beside [ccsd]", "[ccsd_gradient]"],
        );
    }
}

/// A write of the two-electron terms beside `[gradient] terms`, whose
/// split no file holds.
#[test]
fn a_write_beside_the_terms_is_refused() {
    let text = text("", "[ccsd_df_gradient]\nwrite = true\n")
        .replace("[gradient]\n", "[gradient]\nterms = true\n");
    refused(
        dry(&text),
        ErrorKind::InvalidConfig,
        &["[ccsd_df_gradient] load or write beside [gradient] terms"],
    );
}
