//! Where the MP2 pair and density phases' time goes, by stage (tier 4,
//! `docs/mp2_gradient.md`, "What a run measured"; `docs/diagnostics.md`,
//! "Scopes"): water in cc-pVDZ / cc-pVDZ-JKFIT under `sync_stages`, its
//! SCF loaded from the `h2o_skew_ccpvdz` run directory, `mp2` under
//! `[mp2]` and `mp2_density` under `"mp2_gradient"`, whose
//! `mp2` takes `mp2_density`'s pair energies. The `mp2` and
//! `mp2_density` steps open no scope of their own: their rows in
//! `timing.json` are `fb-mp2`'s stages, on each GPU's thread of the
//! fan-out, at the top of the step's tree. No time is held to a bar: the
//! page's table is the measurement, and this case is what keeps its rows
//! there.

#![forbid(unsafe_code)]

use crate::common;

use std::collections::BTreeSet;
use std::time::Duration;

use fb_core_gpu::budget::Backing;
use fb_steps::GradientTable;

/// Each step, whether it runs under the gradient rather than the energy,
/// and its stages, in the order they first close on a GPU's thread:
/// `PairPhase::run_share`'s and `DensityPhase::run_share`'s.
const STEPS: [(bool, &str, &[&str]); 2] = [
    (false, "mp2", &["rows", "pairs", "energies"]),
    (
        true,
        "mp2_density",
        &[
            "rows",
            "pairs",
            "energies",
            "amplitudes",
            "gamma",
            "densities",
            "download",
        ],
    ),
];

/// The pair and density steps say where their `run` went: on every GPU
/// that ran a share, the step's top-level rows are the phase's stages in
/// order, each tagged with that GPU and closed at least once, and on any
/// one GPU no more than the step's `run`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_mp2_phases_report_their_stages() {
    let _card = common::hold_the_card();
    for (gradient, step, stages) in STEPS {
        let mut config = common::loaded("h2o_skew_ccpvdz", "[mp2]\n");
        if gradient {
            if !config.written::<fb_steps::Mp2Step>() {
                config.set_table("mp2", "").unwrap();
            }
            config.set_table("gradient", "").unwrap();
            *config.options_mut::<fb_steps::Gradient<fb_steps::Scf>>() = GradientTable::default();
        }
        config.sync_stages = true;
        let run = fb_steps::run(config, Backing::Real).expect("the calculation runs");
        let time = (run.steps.iter())
            .find(|t| t.name == step)
            .unwrap_or_else(|| panic!("{step} ran"));
        let rows = &time.scopes;
        assert!(
            rows.iter().all(|r| r.parent.is_none() && r.gpu.is_some()),
            "{step}: every row a stage on a GPU's thread, at the top"
        );
        let gpus: BTreeSet<usize> = rows.iter().filter_map(|r| r.gpu).collect();
        assert!(!gpus.is_empty(), "{step} holds its stages");
        for gpu in gpus {
            let on: Vec<_> = rows.iter().filter(|r| r.gpu == Some(gpu)).collect();
            let names: Vec<&str> = on.iter().map(|r| r.name).collect();
            assert_eq!(&names, stages, "{step}'s stages on GPU {gpu}");
            assert!(
                on.iter().all(|r| r.count >= 1),
                "{step}: each stage closed on GPU {gpu}"
            );
            let sum: Duration = on.iter().map(|r| r.total).sum();
            assert!(sum <= time.run, "{step}: GPU {gpu}'s stages within its run");
            println!("{step}: run {:.3?}, GPU {gpu}'s stages {sum:.3?}", time.run);
        }
    }
}
