//! Where `[mp2]` with `[gradient]`'s time goes, by scope (tier 4,
//! `docs/mp2_gradient.md`, "What a run measured"; `docs/diagnostics.md`,
//! "Scopes"): water in cc-pVDZ / cc-pVDZ-JKFIT under `sync_stages`, its
//! SCF loaded from the `h2o_skew_ccpvdz` run directory. Each gradient step
//! that runs on the device or on the host's pools leaves its phases in
//! order in `timing.json`'s rows, each closed once on the step's thread,
//! and a phase that makes the manager's J/K call or its gradient pass
//! holds that call's stages. No time is held to a bar: the page's table is
//! the measurement, and this case is what keeps its rows there.

#![forbid(unsafe_code)]

use crate::common;

use std::time::Duration;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::ScopeTime;
use fb_steps::GradientTable;

/// A phase: its scope's name, and the names of the stages it holds.
type Phase = (&'static str, &'static [&'static str]);

/// `EriManager::lambda`'s stages on water, whose rows of B are all
/// resident and whose host slab goes up whole: the tables' wait first, the
/// slab's staging, then each batch's wait.
const LAMBDA: &[&str] = &["waits", "Λ's slab staged, a host loop"];

/// Each step's top-level scopes, in order, and the children each holds by
/// name: a J/K call's three stages, `EriManager::lambda`'s, the fit's and
/// pass two's of `EriManager`'s gradient calls.
const STEPS: [(&str, &[Phase]); 4] = [
    (
        "mp2_lagrangian",
        &[
            ("transpose", &[]),
            ("lambda occupied", LAMBDA),
            ("lambda virtual", LAMBDA),
            ("projections", &[]),
            ("separable", &["broadcast", "contract", "reduce"]),
        ],
    ),
    (
        "mp2_response",
        &[
            ("solve", &["broadcast", "contract", "reduce"]),
            ("assembly", &["broadcast", "contract", "reduce"]),
        ],
    ),
    (
        "df_gradient",
        &[
            ("densities", &[]),
            ("transforms", &["transform"]),
            ("gamma", &[]),
            ("fit", &["upload", "trsm", "product", "download", "weight"]),
            ("coulomb", &[]),
            ("pass two", &["rows", "gamma", "launches"]),
        ],
    ),
    ("gradient", &[("metric terms", &[])]),
];

/// The MP2 gradient's steps say where their `run` went: each step's
/// top-level rows are its phases in order, each closed once on the step's
/// thread, each holding the stages of the manager's call it makes and
/// their time, and the phases together no more than the step's `run`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gradient_steps_report_their_phases() {
    let _card = common::hold_the_card();
    let mut config = common::loaded("h2o_skew_ccpvdz", "[mp2]\n");
    if !config.written::<fb_steps::Mp2Step>() {
        config.set_table("mp2", "").unwrap();
    }
    config.set_table("gradient", "").unwrap();
    *config.options_mut::<fb_steps::Gradient<fb_steps::Scf>>() = GradientTable::default();
    config.sync_stages = true;
    let run = fb_steps::run(config, Backing::Real).expect("the MP2 gradient runs");
    for (step, phases) in STEPS {
        let time = (run.steps.iter())
            .find(|t| t.name == step)
            .unwrap_or_else(|| panic!("{step} ran"));
        let rows = &time.scopes;
        let under = |parent: Option<usize>| -> Vec<(usize, &ScopeTime)> {
            (rows.iter().enumerate())
                .filter(|(_, r)| r.parent == parent)
                .collect()
        };
        let top = under(None);
        let names: Vec<&str> = top.iter().map(|(_, r)| r.name).collect();
        let want: Vec<&str> = phases.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, want, "{step}'s phases");
        for (&(at, phase), (_, stages)) in top.iter().zip(phases) {
            assert_eq!(
                (phase.count, phase.gpu),
                (1, None),
                "{step}: '{}'",
                phase.name
            );
            let found = under(Some(at));
            let held: Vec<&str> = found.iter().map(|(_, r)| r.name).collect();
            assert_eq!(&held, stages, "{step}: the stages of '{}'", phase.name);
            let sum: Duration = found.iter().map(|(_, r)| r.total).sum();
            assert!(
                sum <= phase.total,
                "{step}: '{}' holds its stages",
                phase.name
            );
        }
        let sum: Duration = top.iter().map(|(_, r)| r.total).sum();
        assert!(sum <= time.run, "{step}: its phases within its run");
        println!("{step}: run {:.3?}, its phases {sum:.3?}", time.run);
    }
}
