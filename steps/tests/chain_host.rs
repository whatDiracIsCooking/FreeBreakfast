//! The chain with no device: the whole plan budgeted dry through
//! [`fb_steps::run`], with the SCF's row, locks and edges; the SCF refused
//! without the ERI it reads, and its options out of range; EDIIS's state
//! budgeted only with its option; and the run as the layer's one maker of
//! an executor.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's file lists, outside any step's run"
)]

mod common;

use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_scf::Accelerator;
use fb_steps::{MainBus, ScfTable, plan, run};

/// The dry budget on two GPUs is accepted, its table has every step's row and
/// the SCF's locks, and the SCF reads exactly the five steps it declares.
#[test]
fn a_dry_budget_covers_the_whole_chain() {
    let mut config = common::chain("h2o.xyz");
    config.resources.devices = [0, 1].into();
    let run = run(config, Backing::Dry).expect("the plan is accepted");
    for row in [
        "overlap",
        "core_hamiltonian",
        "metric",
        "guess",
        "orthogonalizer",
        "eri",
        "scf",
        "scf: Manager(Eri)",
        "scf: Gpu(1)",
    ] {
        assert!(run.table.contains(row), "no '{row}':\n{}", run.table);
    }
    let edges = run.plan.edges();
    let mut scf = edges.iter().find(|(s, _)| *s == "scf").unwrap().1.clone();
    scf.sort_unstable();
    assert_eq!(
        scf,
        [
            "core_hamiltonian",
            "eri",
            "guess",
            "orthogonalizer",
            "overlap"
        ]
    );
    assert!(run.steps.is_empty(), "a dry budget executes nothing");
}

/// `[scf]` without `[eri]` is refused at the plan, naming both steps.
#[test]
fn the_scf_without_the_eri_is_refused() {
    let mut config = common::config("h2o.xyz", "cc-pvdz", None);
    config.scf = Some(ScfTable::default());
    let refused = plan(MainBus::setup(config, Backing::Dry).unwrap())
        .err()
        .expect("scf reads eri")
        .to_string();
    assert!(
        refused.contains("'scf'") && refused.contains("'eri'"),
        "{refused}"
    );
}

/// Each `[scf]` key out of range is refused at setup, naming it, and
/// `accelerator = "ediis+cdiis"` past a history of 16.
#[test]
fn scf_options_out_of_range_are_refused() {
    type Set = fn(&mut ScfTable);
    let cases: [(Set, &str); 10] = [
        (|t| t.max_iterations = 0, "max_iterations"),
        (|t| t.energy_tolerance = 0.0, "energy_tolerance"),
        (|t| t.diis_history = 0, "diis_history"),
        (|t| t.diis_history = 65, "diis_history is 65"),
        (|t| t.fp32_until = 0.0, "fp32_until = 0"),
        (|t| t.fp32_until = f64::NAN, "fp32_until = NaN"),
        (|t| t.max_fp32_iterations = 0, "max_fp32_iterations"),
        (
            |t| {
                t.accelerator = Accelerator::EdiisCdiis;
                t.diis_history = 17;
            },
            "diis_history is 17, past 16",
        ),
        (|t| t.cdiis_below = 0.0, "cdiis_below = 0"),
        (
            |t| t.cdiis_below = 0.5,
            "cdiis_below = 0.5 and ediis_above = 0.1",
        ),
    ];
    for (set, key) in cases {
        let mut config = common::chain("h2o.xyz");
        set(config.scf.as_mut().unwrap());
        let error = run(config, Backing::Dry).err().expect("refused");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.to_string().contains(key), "{key}: {error}");
    }
}

/// EDIIS's energy half is in the SCF's scratch only with `accelerator =
/// "ediis+cdiis"`: water's dry budget at histories of 2, 8 (the default)
/// and 16 (the ceiling), and the water cation's (ROHF), declares gpu0's
/// device scratch larger than the default loop's by the half's tenants,
/// the `cap` densities of `n²` per spin, an open shell's `cap` spin Fock
/// matrices of `2n²`, the `cap` energies, the `cap × cap` traces, the
/// `cap` coefficients and the model energy, each at its layout's 64-byte
/// boundary: the region rounds the whole layout up to 256 bytes, so the
/// two regions differ by that half to within 256 bytes either way, and the
/// pinned scratch is the same.
#[test]
fn the_ediis_state_is_budgeted_only_with_the_option() {
    let scratch = |accelerator, cap, open: bool| {
        let mut config = common::chain("h2o.xyz");
        if open {
            (config.molecule.charge, config.molecule.multiplicity) = (1, 2);
        }
        let scf = config.scf.as_mut().unwrap();
        (scf.accelerator, scf.diis_history) = (accelerator, cap);
        let run = run(config, Backing::Dry).expect("the plan is accepted");
        let n = run.plan.bus().shared().dims.n_ao;
        let regions = run.plan.bus().ledger().regions();
        let bytes = |kind| -> u64 {
            (regions.iter())
                .filter(|r| r.step == "scf" && r.gpu == 0 && r.kind == kind)
                .map(|r| r.bytes)
                .sum()
        };
        (n, bytes(Kind::Device), bytes(Kind::Pinned))
    };
    let at_64 = |doubles: usize| (doubles * 8).next_multiple_of(64) as u64;
    for (cap, open) in [(2, false), (8, false), (16, false), (2, true), (16, true)] {
        let (n, device, pinned) = scratch(Accelerator::Cdiis, cap, open);
        let (_, ediis_device, ediis_pinned) = scratch(Accelerator::EdiisCdiis, cap, open);
        let spins = if open { 2 } else { 1 };
        let focks = if open { at_64(2 * cap * n * n) } else { 0 };
        let half = at_64(spins * cap * n * n)
            + focks
            + at_64(cap)
            + at_64(cap * cap)
            + at_64(cap)
            + at_64(1);
        let more = ediis_device - device;
        assert!(
            (half - 255..half + 256).contains(&more),
            "a history of {cap}, open {open}: {more} bytes more, the half's {half}"
        );
        assert_eq!(
            ediis_pinned, pinned,
            "a history of {cap}, open {open}: the pinned scratch"
        );
    }
}

/// The layer's executor is the run's: in `fb-steps`' sources and its
/// example, `Executor::new` is called once, in `run`, from `[resources]
/// host_task_threads` (`docs/programming_model.md`, "CPU workers"), outside a
/// `#[cfg(test)]` module. A second maker, or one sized otherwise, fails
/// here.
#[test]
fn the_run_makes_the_layers_one_executor() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    let mut dirs = vec![root.join("src"), root.join("examples")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    let makers: Vec<(String, String)> = files
        .iter()
        .flat_map(|file| {
            let text = std::fs::read_to_string(file).unwrap();
            // A unit test's executor is the harness's, not the layer's.
            let text = text
                .split("#[cfg(test)]")
                .next()
                .unwrap_or_default()
                .to_owned();
            let name = file.strip_prefix(root).unwrap().display().to_string();
            text.lines()
                .filter(|line| line.contains("Executor::new(") && !line.trim().starts_with("//"))
                .map(|line| (name.clone(), line.trim().to_owned()))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        makers,
        [(
            "src/lib.rs".to_owned(),
            "let executor = Executor::new(config.resources.host_task_threads);".to_owned()
        )],
        "the executor is made once, in run"
    );
}
