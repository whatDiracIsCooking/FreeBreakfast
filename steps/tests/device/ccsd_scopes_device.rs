//! Where `[ccsd]`'s time goes, by stage (tier 4, `docs/ccsd.md`,
//! "Steps"; `docs/diagnostics.md`, "Scopes"): water in cc-pVDZ /
//! cc-pVDZ-JKFIT on two logical GPUs of the card under `sync_stages`, its
//! SCF loaded from the `h2o_ccpvdz` run directory. The `ccsd` step's
//! top-level rows are its start, its turns and their updates; a turn holds
//! the dress phase and the host's sum on the step's thread and each GPU's
//! copies and phases on that GPU's, an update its stages on gpu0's. No
//! time is held to a bar: `docs/measured/ccsd.md`'s table is the
//! measurement, and this case is what keeps its rows there.

#![forbid(unsafe_code)]

use crate::common;

use std::collections::BTreeSet;
use std::time::Duration;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::ScopeTime;
use fb_steps::CcsdStep;

/// The step's top-level scopes, in order.
const TOP: [&str; 3] = ["start", "turn", "update"];

/// A turn's stages on each GPU's thread, in order.
const ON_A_GPU: [&str; 4] = ["upload", "ladder", "residual", "download"];

/// An update's stages, on the step's thread, in order.
const UPDATE: [&str; 4] = ["jacobi", "diis", "energy", "download"];

/// The `ccsd` step says where its `run` went: its start once, holding the
/// dress phase at `t1 = 0`; a turn and an update each iteration; a turn's
/// dress phase from the second on and its sum on the step's thread, the
/// copies and phases on each GPU's, an update's stages on the step's; each
/// parent holding its children's time, and the three no more than the
/// step's `run`; and the binary's line of them by stage.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ccsd_turn_reports_its_stages() {
    let _card = common::hold_the_card();
    let mut config = common::loaded("h2o_ccpvdz", "[ccsd]\n");
    config.resources.devices = Vec::from([0, 0]);
    config.sync_stages = true;
    let run = fb_steps::run(config, Backing::Real).expect("the CCSD calculation runs");
    let iterations = run.plan.output(CcsdStep).iterations() as u64;
    assert!(iterations > 1, "the iteration takes more than one turn");
    let time = (run.steps.iter())
        .find(|t| t.name == "ccsd")
        .expect("ccsd ran");
    let rows = &time.scopes;
    let under = |parent: Option<usize>, gpu: Option<usize>| -> Vec<(usize, &ScopeTime)> {
        (rows.iter().enumerate())
            .filter(|(_, r)| r.parent == parent && r.gpu == gpu)
            .collect()
    };
    let names = |found: &[(usize, &ScopeTime)]| -> Vec<&str> {
        found.iter().map(|(_, r)| r.name).collect()
    };
    let total =
        |found: &[(usize, &ScopeTime)]| -> Duration { found.iter().map(|(_, r)| r.total).sum() };
    let top = under(None, None);
    assert_eq!(names(&top), TOP, "the step's top-level rows");
    assert_eq!(
        rows.iter().filter(|r| r.parent.is_none()).count(),
        TOP.len(),
        "no top-level row on a GPU's thread"
    );
    let counts: Vec<u64> = top.iter().map(|(_, r)| r.count).collect();
    assert_eq!(counts, [1, iterations, iterations], "start, turns, updates");
    let (start, turn, update) = (top[0], top[1], top[2]);

    let found = under(Some(start.0), None);
    assert_eq!(names(&found), ["dress"], "the start's stages");
    assert_eq!(found[0].1.count, 1, "the start's dress phase");
    assert!(total(&found) <= start.1.total, "the start holds its dress");

    // The first turn's dress phase is the start's, so a turn's own closes
    // from the second: after the sum in the rows' order.
    let host = under(Some(turn.0), None);
    assert_eq!(
        names(&host),
        ["sum", "dress"],
        "a turn's host-thread stages"
    );
    let counts: Vec<u64> = host.iter().map(|(_, r)| r.count).collect();
    assert_eq!(counts, [iterations, iterations - 1], "sum, dress");
    let gpus: BTreeSet<usize> = (rows.iter())
        .filter(|r| r.parent == Some(turn.0))
        .filter_map(|r| r.gpu)
        .collect();
    assert_eq!(gpus, BTreeSet::from([0, 1]), "a turn's stages on each GPU");
    for gpu in gpus {
        let on = under(Some(turn.0), Some(gpu));
        assert_eq!(names(&on), ON_A_GPU, "a turn's stages on GPU {gpu}");
        assert!(
            on.iter().all(|(_, r)| r.count == iterations),
            "each closed once a turn on GPU {gpu}"
        );
        assert!(
            total(&host) + total(&on) <= turn.1.total,
            "a turn holds its stages on GPU {gpu}"
        );
    }

    let found = under(Some(update.0), None);
    assert_eq!(names(&found), UPDATE, "an update's stages");
    assert!(
        found.iter().all(|(_, r)| r.count == iterations),
        "each closed once an update"
    );
    assert!(
        total(&found) <= update.1.total,
        "an update holds its stages"
    );
    assert!(
        rows.iter()
            .all(|r| r.parent != Some(update.0) || r.gpu.is_none()),
        "an update runs on the step's thread"
    );

    assert!(total(&top) <= time.run, "the step's rows within its run");
    let report = run.report();
    for what in ["ccsd: a turn by stage", "ccsd: an update by stage"] {
        let line = (report.iter())
            .find(|l| l.starts_with(what))
            .unwrap_or_else(|| panic!("the binary prints '{what}'"));
        println!("{line}");
    }
    println!(
        "ccsd: run {:.3?} over {iterations} iterations, its rows {:.3?}",
        time.run,
        total(&top)
    );
}
