//! The `multipoles` step with no device: `[multipoles]` read beside every
//! calculation that runs the SCF and refused at its line beside one that
//! does not, its keys refused out of range at setup, the step planned
//! after the SCF only when the table is set, its scratch budgeted
//! exactly, and its load's refusals of a record taken about another origin
//! or to another order; and the MP2 record planned beside
//! `"mp2_gradient"` alone, its load refusing a file without it
//! (`docs/step_files.md`, "Files").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's configs, outside any step's run"
)]

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Kind, Layout};
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{Config, MainBus, MultipolesStep, plan};

/// The ledger's alignment of a region.
const ALIGN: u64 = 256;

/// The calculations that run the SCF, each of which reads `[multipoles]`.
const SCF_CALCULATIONS: [&str; 6] = [
    "rhf",
    "localization",
    "gradient",
    "hessian",
    "mp2",
    "mp2_gradient",
];

/// Water in cc-pVDZ over cc-pVDZ-JKFIT under `calculation`, and the TOML
/// `tail` after.
fn water(calculation: &str, tail: &str) -> String {
    format!(
        "calculation = \"{calculation}\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
         name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tail}"
    )
}

fn parse(text: &str) -> Config {
    let mut config = Config::parse(text, &common::geometry(""))
        .unwrap_or_else(|e| panic!("{text}: {}", e.message));
    config.output = None;
    config
}

/// The steps `text`'s plan holds, in its order, from a dry setup.
fn planned(text: &str) -> Vec<&'static str> {
    let bus = MainBus::setup(parse(text), Backing::Dry).unwrap();
    plan(bus)
        .unwrap()
        .edges()
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// Beside every calculation that runs the SCF the table is read and plans
/// `multipoles` after `scf`; without it no calculation plans the step.
#[test]
fn the_step_is_planned_after_the_scf_beside_every_scf_calculation() {
    for calculation in SCF_CALCULATIONS {
        let without = planned(&water(calculation, ""));
        assert!(
            !without.contains(&"multipoles"),
            "{calculation}: {without:?}"
        );
        let with = planned(&water(calculation, "[multipoles]\n"));
        let at = |step: &str| with.iter().position(|s| *s == step);
        let (Some(scf), Some(multipoles)) = (at("scf"), at("multipoles")) else {
            panic!("{calculation}: {with:?}");
        };
        assert!(scf < multipoles, "{calculation}: {with:?}");
        assert_eq!(
            with.len(),
            without.len() + 1,
            "{calculation}: one step more"
        );
    }
}

/// Beside a calculation with no SCF, `"overlap"` or `"guess"`, the table
/// is refused at its line, `InvalidConfig`.
#[test]
fn the_table_beside_a_calculation_without_an_scf_is_refused() {
    for calculation in ["overlap", "guess"] {
        let text = format!(
            "calculation = \"{calculation}\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
             name = \"cc-pvdz\"\n[multipoles]\nmax_order = 1\n"
        );
        let error = Config::parse(&text, &common::geometry("")).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{calculation}");
        assert!(
            error.message.starts_with("config:6: [multipoles] is set"),
            "{calculation}: {}",
            error.message
        );
    }
}

/// `max_order` outside 1 to 3, an origin that is not finite and
/// `moment_matrices` beside `write = false` are refused at setup,
/// `InvalidConfig` naming the key at the table's line; 1 and 3 pass.
#[test]
fn an_order_outside_one_to_three_and_a_non_finite_origin_are_refused() {
    let line = water("rhf", "").matches('\n').count() + 1;
    for (tail, named) in [
        ("max_order = 0\n", "[multipoles] max_order = 0"),
        ("max_order = 4\n", "[multipoles] max_order = 4"),
        ("origin = [0.0, nan, 0.0]\n", "[multipoles] origin"),
        ("origin = [inf, 0.0, 0.0]\n", "[multipoles] origin"),
        (
            "moment_matrices = true\nwrite = false\n",
            "[multipoles] moment_matrices = true",
        ),
    ] {
        let config = parse(&water("rhf", &format!("[multipoles]\n{tail}")));
        let Err(error) = MainBus::setup(config, Backing::Dry) else {
            panic!("{tail} is refused");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{tail}");
        assert!(
            error
                .message
                .starts_with(&format!("config:{line}: {named}")),
            "{tail}: {}",
            error.message
        );
    }
    for order in [1, 3] {
        let config = parse(&water(
            "rhf",
            &format!("[multipoles]\nmax_order = {order}\n"),
        ));
        assert!(MainBus::setup(config, Backing::Dry).is_ok(), "{order}");
    }
}

/// The step's scratch, dry: the largest order's moment matrices, `n_ao²`
/// a component (3, 6 and 10 at orders 1, 2 and 3), one pinned region on
/// gpu0, and no device region; the device total is the plan's without
/// the step. Under `moment_matrices` every order's matrices are the
/// `Output`'s, on the heap, and the step has no scratch.
#[test]
fn the_steps_scratch_is_the_largest_orders_matrices() {
    let budgeted = |text: &str| {
        let plan = plan(MainBus::setup(parse(text), Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        plan
    };
    let without = budgeted(&water("rhf", ""));
    let n = without.bus().shared().dims.n_ao;
    for (order, components) in [(1, 3), (2, 6), (3, 10)] {
        let with = budgeted(&water(
            "rhf",
            &format!("[multipoles]\nmax_order = {order}\n"),
        ));
        let ledger = with.bus().ledger();
        let region = |kind: Kind| {
            ledger
                .regions()
                .iter()
                .find(|r| r.gpu == 0 && r.kind == kind && r.step == "multipoles")
                .map(|r| r.bytes)
        };
        let mut layout = Layout::new();
        let _ = layout.span::<f64>(n * n * components);
        let aligned = (layout.bytes() as u64).div_ceil(ALIGN) * ALIGN;
        assert_eq!(region(Kind::Pinned), Some(aligned), "order {order}");
        assert_eq!(region(Kind::Device), None, "order {order}");
        assert_eq!(
            ledger.device_total(0),
            without.bus().ledger().device_total(0),
            "order {order}: no device memory"
        );
    }
    let kept = budgeted(&water("rhf", "[multipoles]\nmoment_matrices = true\n"));
    assert!(
        !(kept.bus().ledger().regions().iter()).any(|r| r.step == "multipoles"),
        "no scratch beside the kept matrices"
    );
}

/// A load's refusals at the dry budget, `InvalidConfig` naming
/// `[multipoles]` and the file: a record about another origin, one to
/// another order, and one an order short of components; the record at the
/// config's origin and order passes.
#[test]
fn a_load_refuses_a_record_of_another_origin_or_order() {
    let dir = common::fresh_output("multipoles_host_load");
    std::fs::create_dir_all(&dir).unwrap();
    let order = |n: usize| {
        let v = vec![0.5; n];
        serde_json::json!({ "electronic": v, "nuclear": v, "total": v })
    };
    let record = |origin: [f64; 3], max_order: usize, octupole: usize| {
        serde_json::json!({
            "origin": origin,
            "max_order": max_order,
            "scf": { "dipole": order(3), "quadrupole": order(6), "octupole": order(octupole) },
        })
    };
    let origin = [0.25, -0.5, 1.0];
    let tail = "[multipoles]\norigin = [0.25, -0.5, 1.0]\nload = true\n";
    let budget = |json: serde_json::Value| {
        std::fs::write(dir.join("multipoles.json"), json.to_string()).unwrap();
        let mut config = parse(&water("rhf", tail));
        config.input = Some(dir.clone());
        let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
        plan.budget(&Executor::new(2))
    };
    budget(record(origin, 3, 10)).expect("the record at the config's origin and order");
    for (json, why) in [
        (record([0.25, -0.5, 0.0], 3, 10), "is the record about"),
        (record(origin, 2, 10), "is the record about"),
        (record(origin, 3, 9), "scf.octupole holds"),
    ] {
        let error = budget(json).expect_err(why);
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{why}");
        assert!(
            error.message.starts_with("[multipoles] load = true:") && error.message.contains(why),
            "{why}: {}",
            error.message
        );
    }
}

/// The MP2 record is planned with the relaxed density alone: beside
/// `calculation = "mp2_gradient"` the step reads `scf` and
/// `mp2_response` and its budgeted `Output` holds the `mp2` record;
/// beside `"mp2"`, which has no relaxed density, and every other SCF
/// calculation it reads `scf` alone and holds none, the config not refused.
#[test]
fn the_mp2_record_is_planned_beside_mp2_gradient_alone() {
    for calculation in SCF_CALCULATIONS {
        let plan = plan(
            MainBus::setup(parse(&water(calculation, "[multipoles]\n")), Backing::Dry).unwrap(),
        )
        .unwrap();
        let reads = plan
            .edges()
            .into_iter()
            .find(|(name, _)| *name == "multipoles")
            .map(|(_, reads)| reads)
            .unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let mp2 = plan.output(MultipolesStep).mp2().is_some();
        if calculation == "mp2_gradient" {
            assert_eq!(reads, ["scf", "mp2_response"], "{calculation}");
            assert!(mp2, "{calculation}: the mp2 record");
        } else {
            assert_eq!(reads, ["scf"], "{calculation}");
            assert!(!mp2, "{calculation}: no mp2 record");
        }
    }
}

/// Beside `"mp2_gradient"` a load refuses a `multipoles.json` with no
/// `mp2` record, `InvalidConfig` naming `[multipoles]` and the record,
/// and passes one that holds it; beside `"rhf"` the SCF's record alone
/// passes.
#[test]
fn an_mp2_gradient_load_refuses_a_file_without_the_mp2_record() {
    let dir = common::fresh_output("multipoles_host_mp2_load");
    std::fs::create_dir_all(&dir).unwrap();
    let order = |n: usize| {
        let v = vec![0.5; n];
        serde_json::json!({ "electronic": v, "nuclear": v, "total": v })
    };
    let orders =
        serde_json::json!({ "dipole": order(3), "quadrupole": order(6), "octupole": order(10) });
    let budget = |calculation: &str, json: &serde_json::Value| {
        std::fs::write(dir.join("multipoles.json"), json.to_string()).unwrap();
        let mut config = parse(&water(calculation, "[multipoles]\nload = true\n"));
        config.input = Some(dir.clone());
        let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
        plan.budget(&Executor::new(2))
    };
    let scf = serde_json::json!({ "origin": [0.0, 0.0, 0.0], "max_order": 3, "scf": orders });
    budget("rhf", &scf).expect("the SCF's record beside rhf");
    let error = budget("mp2_gradient", &scf).expect_err("no mp2 record");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(
        error.message.starts_with("[multipoles] load = true:")
            && error.message.contains("mp2.dipole"),
        "{}",
        error.message
    );
    let mut both = scf.clone();
    both["mp2"] = orders;
    budget("mp2_gradient", &both).expect("both records beside mp2_gradient");
}
