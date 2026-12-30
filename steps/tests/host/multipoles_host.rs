//! The `multipoles` step with no device: `[multipoles]` read under every
//! run's method and refused at its line with no method table, its keys
//! refused out of range at setup, the step planned after the SCF only
//! when the table is set, its scratch budgeted exactly, and its load's
//! refusals of a record taken about another origin or to another order;
//! and under `[mp2]` the MP2 record alone, its load refusing a file
//! without it (`docs/step_files.md`, "Files").

#![expect(
    clippy::disallowed_macros,
    reason = "a test's configs, outside any step's body"
)]

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Kind, Layout};
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{Config, MainBus, plan};

use crate::common;

/// The ledger's alignment of a region.
const ALIGN: u64 = 256;

/// The requests of the runs with a method, each of which reads
/// `[multipoles]`.
const METHOD_RUNS: [&str; 6] = [
    "[scf]\n",
    "[scf.localization]\n",
    "[scf]\n[gradient]\n",
    "[scf]\n[hessian]\n",
    "[mp2]\n",
    "[mp2]\n[gradient]\n",
];

/// Water in cc-pVDZ over cc-pVDZ-JKFIT with the tables `request`, and the
/// TOML `tail` after.
fn water(request: &str, tail: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
         name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{request}{tail}"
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

/// Under every run's method the table is read and plans `multipoles`
/// after `scf`; without it no run plans the step. Under the MP2 energy
/// alone it plans the relaxed density's chain too, `mp2_density`,
/// `mp2_lagrangian` and `mp2_response`, which MP2's moments read.
#[test]
fn the_step_is_planned_after_the_scf_under_every_method() {
    for request in METHOD_RUNS {
        let without = planned(&water(request, ""));
        assert!(!without.contains(&"multipoles"), "{request}: {without:?}");
        let with = planned(&water(request, "[multipoles]\n"));
        let at = |step: &str| with.iter().position(|s| *s == step);
        let (Some(scf), Some(multipoles)) = (at("scf"), at("multipoles")) else {
            panic!("{request}: {with:?}");
        };
        assert!(scf < multipoles, "{request}: {with:?}");
        let more = if request == "[mp2]\n" { 4 } else { 1 };
        assert_eq!(with.len(), without.len() + more, "{request}: {with:?}");
    }
}

/// Beside `[overlap]` or `[guess]`, with no method table, the table is
/// refused at its line, `InvalidConfig`, naming the fix.
#[test]
fn the_table_with_no_method_table_is_refused() {
    for request in ["overlap", "guess"] {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
             name = \"cc-pvdz\"\n[{request}]\n[multipoles]\nmax_order = 1\n"
        );
        let bus = MainBus::setup(parse(&text), Backing::Dry).unwrap();
        let error = plan(bus).err().expect("refused");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{request}");
        assert!(
            error.message.starts_with("config:6: [multipoles] asks for")
                && error.message.ends_with("add [scf]"),
            "{request}: {}",
            error.message
        );
    }
}

/// `max_order` outside 1 to 3, an origin that is not finite and
/// `moment_matrices` beside `write = false` are refused at setup,
/// `InvalidConfig` naming the key at the table's line; 1 and 3 pass.
#[test]
fn an_order_outside_one_to_three_and_a_non_finite_origin_are_refused() {
    let line = water("[scf]\n", "").matches('\n').count() + 1;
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
        let config = parse(&water("[scf]\n", &format!("[multipoles]\n{tail}")));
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
            "[scf]\n",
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
    let without = budgeted(&water("[scf]\n", ""));
    let n = without.bus().shared().dims.n_ao;
    for (order, components) in [(1, 3), (2, 6), (3, 10)] {
        let with = budgeted(&water(
            "[scf]\n",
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
    let kept = budgeted(&water("[scf]\n", "[multipoles]\nmoment_matrices = true\n"));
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
        let mut config = parse(&water("[scf]\n", tail));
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

/// The run's method picks the row (`docs/derivatives.md`, "One registry
/// row an instantiation"), and its record alone is held: under `[mp2]`,
/// with or without `[gradient]`, `Multipoles<Mp2>` reads `scf` and
/// `mp2_response`, and under the SCF `Multipoles<Scf>` reads `scf` alone;
/// each budgets its `Output`. Which record each writes is
/// [`an_mp2_gradient_load_refuses_a_file_without_the_mp2_record`]'s.
#[test]
fn the_mp2_record_is_planned_under_mp2() {
    for request in METHOD_RUNS {
        let plan =
            plan(MainBus::setup(parse(&water(request, "[multipoles]\n")), Backing::Dry).unwrap())
                .unwrap();
        let reads = plan
            .edges()
            .into_iter()
            .find(|(name, _)| *name == "multipoles")
            .map(|(_, reads)| reads)
            .unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        if request.starts_with("[mp2]") {
            assert_eq!(reads, ["scf", "mp2_response"], "{request}");
        } else {
            assert_eq!(reads, ["scf"], "{request}");
        }
    }
}

/// Under `[mp2]` with `[gradient]` a load refuses a `multipoles.json` with no
/// `mp2` record, `InvalidConfig` naming `[multipoles]` and the record,
/// and passes one that holds it alone; under `[scf]` the SCF's record alone
/// passes, and the MP2 one alone is refused.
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
    let budget = |request: &str, json: &serde_json::Value| {
        std::fs::write(dir.join("multipoles.json"), json.to_string()).unwrap();
        let mut config = parse(&water(request, "[multipoles]\nload = true\n"));
        config.input = Some(dir.clone());
        let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
        plan.budget(&Executor::new(2))
    };
    let scf = serde_json::json!({ "origin": [0.0, 0.0, 0.0], "max_order": 3, "scf": orders });
    budget("[scf]\n", &scf).expect("the SCF's record beside rhf");
    let error = budget("[mp2]\n[gradient]\n", &scf).expect_err("no mp2 record");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(
        error.message.starts_with("[multipoles] load = true:")
            && error.message.contains("mp2.dipole"),
        "{}",
        error.message
    );
    let mp2 = serde_json::json!({ "origin": [0.0, 0.0, 0.0], "max_order": 3, "mp2": orders });
    budget("[mp2]\n[gradient]\n", &mp2).expect("the mp2 record beside mp2_gradient");
    let error = budget("[scf]\n", &mp2).expect_err("no scf record");
    assert!(error.message.contains("scf.dipole"), "{}", error.message);
}
