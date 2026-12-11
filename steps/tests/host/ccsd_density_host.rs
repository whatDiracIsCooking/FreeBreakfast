//! `[ccsd]` with `[gradient]` to `ccsd_density` with no device (tier 3,
//! `docs/ccsd_gradient.md`, "Steps", "What it holds"): the plan to
//! `ccsd_density` and its dry budget, its files' refusals at setup, and
//! Γ3 past the host cap.
//!
//! - The plan holds `ccsd_density` (the whole chain's plan is
//!   `ccsd_gradient_host.rs`'s); its
//!   phases and heap charged from `fb-cc`'s lengths, Γ3 `n_aux n_mo²` and
//!   the ladder's part `n_aux n_vir²` among them. The example's budget and
//!   report lines are `steps/tests/data/dry/ccsd_gradient.budget.txt`'s
//!   and `ccsd_gradient.report.txt`'s (`examples/ccsd_gradient.toml`).
//! - `[ccsd_density] load = true` over an input without its files,
//!   `InvalidConfig` at setup naming the table and the record; the
//!   round trip through them is `ccsd_density_device.rs`'.
//! - A host cap Λ's heap fits under but Γ3 and the step's buffers do not,
//!   `Unsupported` from `ccsd_density`'s `mem_budget` naming Γ3's bytes
//!   and the cap's.

use crate::common;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{CcsdDensityStep, Config, Run, run};

/// `xyz`'s `[ccsd]` with `[gradient]` in `basis` over `aux`, `tables`
/// appended.
fn text(xyz: &str, basis: &str, aux: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"{basis}\"\n[eri]\naux_basis = \
         \"{aux}\"\n[ccsd]\n[gradient]\n{tables}"
    )
}

/// `text` parsed and run on a dry budget, `input` its input.
fn dry(text: &str, input: Option<std::path::PathBuf>) -> Result<Run> {
    let mut config = Config::parse(text, &common::geometry(""))?;
    config.output = None;
    config.input = input;
    run(config, Backing::Dry)
}

/// Water's chain plans to `ccsd_density` and budgets dry: oxygen's 1s
/// frozen, the dress phase and the densities in one aux batch, the
/// ladder's rows four virtuals wide with `B̃_vv` resident; gpu0's device
/// and pinned scratch declared, and on the heap Γ3 and the ladder's part.
#[test]
fn waters_gradient_plans_to_ccsd_density() {
    let run = dry(&text("h2o.xyz", "cc-pvdz", "cc-pvdz-jkfit", ""), None)
        .expect("water's densities budget");
    assert!(run.table.contains("ccsd_density"), "{}", run.table);
    let out = run.plan.output(CcsdDensityStep);
    assert_eq!(out.widths(), ([116, 4, 116], true), "one batch each");
    let ledger = run.plan.bus().ledger();
    let regions: Vec<_> = (ledger.regions().into_iter())
        .filter(|r| r.step == "ccsd_density")
        .map(|r| (r.gpu, r.kind == Kind::Pinned))
        .collect();
    assert_eq!(regions, [(0, false), (0, true)], "gpu0's device and pinned");
    // Γ3, 116 × 24², and the ladder's part, 116 × 19², among the heap's.
    assert!(ledger.heap_total() >= 8 * 116 * (576 + 361));
}

/// A load over an empty input is refused at setup, naming the table and
/// the record.
#[test]
fn a_load_without_its_files_is_refused() {
    let input = common::fresh_output("ccsd_density_host_empty");
    std::fs::create_dir_all(&input).unwrap();
    let text = text(
        "h2o.xyz",
        "cc-pvdz",
        "cc-pvdz-jkfit",
        "[ccsd_density]\nload = true\n",
    );
    let Err(error) = dry(&text, Some(input)) else {
        panic!("a load with no files is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.starts_with("[ccsd_density] load = true")
            && error.message.contains("ccsd_density.json"),
        "{error}"
    );
}

/// Benzene's Γ3 in STO-3G over def2-universal-JKFIT past a host cap of
/// 8 MiB, which the chain's other steps' heaps each fit under, Λ's 7.33
/// MiB the largest: `Unsupported` from `ccsd_density`'s `mem_budget`, its
/// 10.36 MiB, naming Γ3's bytes, 558 aux functions × 36² orbitals, and
/// the cap's.
#[test]
fn a_gamma3_past_the_host_cap_is_refused() {
    let text = text("benzene.xyz", "sto-3g", "def2-universal-jkfit", "");
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.resources.host_cap_mib = Some(8);
    let Err(error) = run(config, Backing::Dry) else {
        panic!("8 MiB is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let gamma3 = 8 * 558 * 36 * 36;
    assert!(
        error
            .message
            .starts_with(&format!("the ccsd_density step's Γ3, {gamma3} bytes, "))
            && error
                .message
                .ends_with(&format!("past the host cap's {}", 8u64 << 20)),
        "{error}"
    );
}
