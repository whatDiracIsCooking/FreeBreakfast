//! Where `[mp2]` with `[hessian]`'s time goes, by scope (tier 4,
//! `docs/mp2_hessian.md`, "What a run measured"; `docs/diagnostics.md`,
//! "Scopes"): water in cc-pVDZ / cc-pVDZ-JKFIT under `sync_stages`, one
//! orbital frozen, its SCF loaded from the `h2o_skew_ccpvdz` run
//! directory. Each step of the MP2 Hessian's own leaves its phases in
//! order in `timing.json`'s rows, on the step's thread, a phase that fits
//! or calls the manager's gradient pass two holding that call's stages:
//! the rows the page's table is read from. No time is held to a bar: the
//! page's table is the measurement, and this case is what keeps its rows
//! there.

#![forbid(unsafe_code)]

use crate::common;

use std::time::Duration;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::ScopeTime;

/// How many times a phase closes in one run.
#[derive(Clone, Copy, Debug)]
enum Count {
    /// Once a run, or `n` times.
    Times(u64),
    /// Once a batch of atoms.
    Batch,
    /// Once a nuclear coordinate.
    Coordinate,
}

/// A phase: its scope's name, how often it closes, and the names of the
/// stages it holds.
type Phase = (&'static str, Count, &'static [&'static str]);

/// The amplitudes' fit's stages, its weight's product before its solves.
const FIT: &[&str] = &["upload", "product", "trsm", "download", "weight"];

/// `EriManager::lambda`'s stages on water, whose host slab goes up whole:
/// the tables' wait, then the slab's staging.
const LAMBDA: &[&str] = &["waits", "Λ's slab staged, a host loop"];

/// `first-order B_ia`'s stages: `EriManager::transform_derivative`'s,
/// `EriManager::transform`'s, then [`LAMBDA`], as the field's first-order
/// amplitudes' are `transform`'s then it.
const FIRST_ORDER_B: &[&str] = &[
    "fit",
    "metric",
    "X",
    "W",
    "solve",
    "carry",
    "transform",
    "waits",
    "Λ's slab staged, a host loop",
];

/// Each step's top-level scopes, in order.
const STEPS: [(&str, &[Phase]); 4] = [
    (
        "df_hessian",
        &[
            ("metric derivative", Count::Times(1), &[]),
            (
                "three-center and cross terms",
                Count::Times(1),
                &["records", "explicit pass", "cross terms"],
            ),
        ],
    ),
    (
        "mp2_hessian_amplitudes",
        &[
            ("constants", Count::Times(1), &[]),
            ("first-order B_ia", Count::Batch, FIRST_ORDER_B),
            ("response phase", Count::Batch, &[]),
            ("metric response", Count::Coordinate, &[]),
            ("first-order Y", Count::Coordinate, LAMBDA),
            ("fit", Count::Coordinate, FIT),
            ("metric", Count::Coordinate, &[]),
            ("pass two", Count::Batch, &["rows", "gamma", "launches"]),
            (
                "the field's first-order amplitudes",
                Count::Times(1),
                &["transform", "waits", "Λ's slab staged, a host loop"],
            ),
        ],
    ),
    (
        "mp2_hessian_response",
        &[
            ("constants", Count::Times(1), &[]),
            (
                "store of Γ against the derivative integrals",
                Count::Times(1),
                &["fit"],
            ),
            (
                "derivative J/K at P",
                Count::Times(1),
                &["fit", "walk", "sums"],
            ),
            ("products", Count::Times(1), &[]),
            ("terms", Count::Times(1), &[]),
        ],
    ),
    (
        "hessian",
        &[
            ("metric terms", Count::Times(1), &[]),
            ("sum and symmetrize", Count::Times(1), &[]),
            ("dipole derivative", Count::Times(1), &[]),
            ("harmonic analysis", Count::Times(1), &[]),
        ],
    ),
];

/// The MP2 Hessian's steps say where their `run` went: each step's
/// top-level rows are its phases in order, on the step's thread, each
/// closed once a run, once a batch of atoms or once a coordinate, each
/// holding the stages of the manager's call it makes and their time, and
/// the phases together no more than the step's `run`.
///
/// Slow: `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_hessian_steps_report_their_phases() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let mut config = common::mp2_hessian(common::loaded("h2o_skew_ccpvdz", "[hessian]\n"), 1);
    config.sync_stages = true;
    let coordinates = 9;
    let run = fb_steps::run(config, Backing::Real).expect("the MP2 Hessian runs");
    let mut batches = None;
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
        let want: Vec<&str> = phases.iter().map(|(name, ..)| *name).collect();
        assert_eq!(names, want, "{step}'s phases");
        for (&(at, phase), (_, count, stages)) in top.iter().zip(phases) {
            assert_eq!(phase.gpu, None, "{step}: '{}' on its thread", phase.name);
            match count {
                Count::Times(n) => assert_eq!(phase.count, *n, "{step}: '{}'", phase.name),
                Count::Coordinate => {
                    assert_eq!(phase.count, coordinates, "{step}: '{}'", phase.name);
                }
                Count::Batch => {
                    let first = *batches.get_or_insert(phase.count);
                    assert!(
                        (1..=coordinates / 3).contains(&first),
                        "{step}: '{}' closed {first} times",
                        phase.name
                    );
                    assert_eq!(phase.count, first, "{step}: '{}' once a batch", phase.name);
                }
            }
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
