//! Each step's config table with no device (tier 3): every planned step
//! has a table named as the step is, holding `load` and `write` alone
//! beside a table's own keys; each step's defaults under each calculation
//! and with none; a spelled `write` turning its own step on or off and no
//! other; a table read under the calculations that plan its step and
//! refused, at its line, under the others; and a table planning nothing,
//! the DAG the same with or without it (`docs/step_files.md`, "Config",
//! "What is written").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's configs, outside any step's run"
)]

mod common;

use std::path::PathBuf;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Step;
use fb_steps::{
    Config, CoreHamiltonianStep, DfGradientStep, DfHessianStep, EriStep, GradientStep, GuessStep,
    HessianResponseStep, HessianShellStep, HessianStep, LocalizationStep, MainBus, MetricStep,
    MoStoreStep, Mp2DensityStep, Mp2DfGradientStep, Mp2DfHessianStep, Mp2GradientStep,
    Mp2HessianAmplitudesStep, Mp2HessianResponseStep, Mp2HessianStep, Mp2LagrangianStep,
    Mp2PairsStep, Mp2ResponseStep, Mp2Step, MultipolesStep, OneElectronGradientStep,
    OneElectronHessianStep, OrthogonalizerStep, OverlapStep, ScfStep, plan,
};

/// Every step's name, the name of its table.
const STEPS: [&str; 29] = [
    <OverlapStep as Step<MainBus>>::NAME,
    <CoreHamiltonianStep as Step<MainBus>>::NAME,
    <GuessStep as Step<MainBus>>::NAME,
    <OrthogonalizerStep as Step<MainBus>>::NAME,
    <MetricStep as Step<MainBus>>::NAME,
    <EriStep as Step<MainBus>>::NAME,
    <ScfStep as Step<MainBus>>::NAME,
    <LocalizationStep as Step<MainBus>>::NAME,
    <OneElectronGradientStep as Step<MainBus>>::NAME,
    <DfGradientStep as Step<MainBus>>::NAME,
    <GradientStep as Step<MainBus>>::NAME,
    <OneElectronHessianStep as Step<MainBus>>::NAME,
    <DfHessianStep as Step<MainBus>>::NAME,
    <HessianResponseStep as Step<MainBus>>::NAME,
    <HessianStep as Step<MainBus>>::NAME,
    <Mp2PairsStep as Step<MainBus>>::NAME,
    <Mp2Step as Step<MainBus>>::NAME,
    <Mp2DensityStep as Step<MainBus>>::NAME,
    <Mp2LagrangianStep as Step<MainBus>>::NAME,
    <Mp2ResponseStep as Step<MainBus>>::NAME,
    <Mp2DfGradientStep as Step<MainBus>>::NAME,
    <Mp2GradientStep as Step<MainBus>>::NAME,
    <HessianShellStep as Step<MainBus>>::NAME,
    <MoStoreStep as Step<MainBus>>::NAME,
    <MultipolesStep as Step<MainBus>>::NAME,
    <Mp2DfHessianStep as Step<MainBus>>::NAME,
    <Mp2HessianAmplitudesStep as Step<MainBus>>::NAME,
    <Mp2HessianResponseStep as Step<MainBus>>::NAME,
    <Mp2HessianStep as Step<MainBus>>::NAME,
];

/// The steps whose table holds `load` and `write` alone, new with them.
const STEP_TABLES: [&str; 21] = [
    "overlap",
    "core_hamiltonian",
    "orthogonalizer",
    "metric",
    "one_electron_gradient",
    "df_gradient",
    "one_electron_hessian",
    "df_hessian",
    "hessian_response",
    "mp2_pairs",
    "mp2_density",
    "mp2_lagrangian",
    "mp2_response",
    "mp2_df_gradient",
    "mp2_gradient",
    "hessian_shell",
    "mo_store",
    "mp2_df_hessian",
    "mp2_hessian_amplitudes",
    "mp2_hessian_response",
    "mp2_hessian",
];

/// The steps with results, which write by default under any calculation.
const RESULTS: [&str; 6] = [
    "scf",
    "localization",
    "gradient",
    "hessian",
    "mp2",
    "multipoles",
];

const MOLECULE: &str = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
const ERI: &str = "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";

/// The configs the cases run over: each calculation's least config, and
/// two with no calculation, the bare one and one whose tables plan every
/// step. Each is `(calculation, text)`.
fn bases() -> Vec<(Option<&'static str>, String)> {
    let mut bases = vec![
        (
            Some("overlap"),
            format!("calculation = \"overlap\"\n{MOLECULE}"),
        ),
        (
            Some("guess"),
            format!("calculation = \"guess\"\n{MOLECULE}"),
        ),
    ];
    for name in [
        "rhf",
        "localization",
        "gradient",
        "hessian",
        "mp2",
        "mp2_gradient",
        "mp2_hessian",
    ] {
        bases.push((
            Some(name),
            format!("calculation = \"{name}\"\n{MOLECULE}{ERI}"),
        ));
    }
    bases.push((None, MOLECULE.to_owned()));
    bases.push((
        None,
        format!("{MOLECULE}{ERI}[scf]\n[scf.localization]\n[gradient]\n[hessian]\n"),
    ));
    bases
}

/// The workspace's `tests/data`, which `h2o.xyz` is read against.
fn dir() -> PathBuf {
    common::geometry("h2o.xyz").parent().unwrap().to_owned()
}

fn parse(text: &str) -> Config {
    Config::parse(text, &dir()).unwrap_or_else(|e| panic!("{text}: {}", e.message))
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

/// Every step a calculation plans has a table, named as the step is, the
/// bound steps' dotted under `[scf]`, that the calculation reads: spelled
/// with `load = true`, the config says the step loads.
#[test]
fn every_planned_step_has_a_table() {
    for (calculation, base) in bases().into_iter().filter(|(c, _)| c.is_some()) {
        for step in planned(&base) {
            assert!(STEPS.contains(&step), "{step} is no step of the list");
            let table = match step {
                "stability" | "localization" => format!("scf.{step}"),
                _ => step.to_owned(),
            };
            // `[eri]`, which the base spells, takes the key in place.
            let header = format!("[{table}]\n");
            let text = if base.contains(&header) {
                base.replace(&header, &format!("{header}load = true\n"))
            } else {
                format!("{base}{header}load = true\n")
            };
            let config = parse(&text);
            assert!(config.loads(step), "{calculation:?}: [{step}] load = true");
        }
    }
}

/// A step's table holds `load` and `write` alone: another key, even one
/// of another table's, is refused at its line.
#[test]
fn a_step_table_holds_load_and_write_alone() {
    let base = format!("calculation = \"hessian\"\n{MOLECULE}{ERI}");
    let line = base.matches('\n').count() + 2;
    for step in STEP_TABLES {
        let text = format!("{base}[{step}]\nfp32_copy = true\n");
        let error = Config::parse(&text, &dir()).unwrap_err();
        assert!(
            error
                .message
                .starts_with(&format!("config:{line}: unknown field `fp32_copy`")),
            "[{step}]: {}",
            error.message
        );
    }
}

/// With no step table spelled, no step loads, and a step writes when it
/// has results or is the step `calculation` names.
#[test]
fn every_step_writes_by_its_default() {
    for (calculation, base) in bases() {
        let config = parse(&base);
        for step in STEPS {
            assert!(!config.loads(step), "{calculation:?}: {step} loads");
            // `"mp2_hessian"` writes its chain's gradient, as `"hessian"`
            // does.
            let expected = RESULTS.contains(&step)
                || calculation == Some(step)
                || (calculation == Some("mp2_hessian") && step == "mp2_gradient");
            assert_eq!(
                config.writes(step),
                expected,
                "{calculation:?}: {step}'s write"
            );
        }
    }
}

/// A spelled `write` turns its own step's on or off and no other's:
/// `[scf] write = false` and `[eri] write = true`.
#[test]
fn a_spelled_write_turns_on_or_off_its_step_alone() {
    let base = format!("calculation = \"rhf\"\n{MOLECULE}{ERI}");
    let default = parse(&base);
    let spelled = [
        (format!("{base}[scf]\nwrite = false\n"), "scf", false),
        (format!("{base}write = true\n"), "eri", true),
    ];
    for (text, step, write) in spelled {
        let config = parse(&text);
        assert_eq!(config.writes(step), write, "{text}");
        for other in STEPS.iter().filter(|s| **s != step) {
            assert_eq!(
                config.writes(other),
                default.writes(other),
                "{text}: {other}'s write moved"
            );
        }
    }
}

/// Each new step table is read under the configs that plan its step, and
/// refused at its line under the others.
#[test]
fn each_step_table_is_read_where_its_step_is_planned() {
    for (calculation, base) in bases() {
        let steps = planned(&base);
        let line = base.matches('\n').count() + 1;
        for step in STEP_TABLES {
            let text = format!("{base}[{step}]\nload = true\nwrite = true\n");
            if steps.contains(&step) {
                let config = parse(&text);
                assert!(config.loads(step) && config.writes(step), "{text}");
            } else {
                let error = Config::parse(&text, &dir()).unwrap_err();
                assert!(
                    error
                        .message
                        .starts_with(&format!("config:{line}: [{step}] is set")),
                    "{calculation:?}: {}",
                    error.message
                );
            }
        }
    }
}

/// A step table plans nothing: every new table a config's plan reads,
/// spelled with `write = true`, plans the same DAG as without them. (With
/// `load = true` and no `input` the plan is refused, a refusal of its own:
/// `step_files_host.rs`.)
#[test]
fn a_step_table_plans_nothing() {
    for (calculation, base) in bases() {
        let steps = planned(&base);
        let mut text = base.clone();
        for step in STEP_TABLES.iter().filter(|s| steps.contains(s)) {
            text.push_str(&format!("[{step}]\nwrite = true\n"));
        }
        // `calculation = "guess"` plans the guess alone, which has none.
        if text == base {
            continue;
        }
        assert_eq!(planned(&text), steps, "{calculation:?}");
    }
}
