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
    HessianResponseStep, HessianResponseTable, HessianShellStep, HessianShellTable, HessianStep,
    HessianTable, LocalizationStep, MainBus, MetricStep, MoStoreStep, Mp2DensityStep,
    Mp2DfGradientStep, Mp2DfHessianStep, Mp2GradientStep, Mp2HessianAmplitudesStep,
    Mp2HessianResponseStep, Mp2HessianStep, Mp2LagrangianStep, Mp2PairsStep, Mp2ResponseStep,
    Mp2ResponseTable, Mp2Step, Mp2Table, MultipolesStep, OneElectronGradientStep,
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

/// The steps whose table was new with `load` and `write`, each read where
/// its step is planned and planning nothing; `hessian_response`'s,
/// `[scf.response]`, `hessian_shell`'s and `mp2_response`'s tune their
/// steps too, the rest hold `load` and `write` alone.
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

/// The table of the step named `step`: its name, but the steps bound to
/// the SCF's solution, whose tables are dotted under `[scf]`.
fn table(step: &str) -> String {
    match step {
        "stability" | "localization" => format!("scf.{step}"),
        "hessian_response" => "scf.response".to_owned(),
        _ => step.to_owned(),
    }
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
            let table = table(step);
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

/// A step's table refuses a key it does not hold, even one of another
/// table's, at its line.
#[test]
fn a_step_table_holds_load_and_write_alone() {
    let base = format!("calculation = \"hessian\"\n{MOLECULE}{ERI}");
    let line = base.matches('\n').count() + 2;
    for step in STEP_TABLES {
        let text = format!("{base}[{}]\nfp32_copy = true\n", table(step));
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
            let table = table(step);
            let text = format!("{base}[{table}]\nload = true\nwrite = true\n");
            if steps.contains(&step) {
                let config = parse(&text);
                assert!(config.loads(step) && config.writes(step), "{text}");
            } else {
                let error = Config::parse(&text, &dir()).unwrap_err();
                assert!(
                    error
                        .message
                        .starts_with(&format!("config:{line}: [{table}] is set")),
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
            text.push_str(&format!("[{}]\nwrite = true\n", table(step)));
        }
        // `calculation = "guess"` plans the guess alone, which has none.
        if text == base {
            continue;
        }
        assert_eq!(planned(&text), steps, "{calculation:?}");
    }
}

/// A key lives in the table of the step that reads it (`docs/rules.md`,
/// "The step contract", the keys' row): `[scf.response]` parses beside a
/// key of `[scf]`, each its own; a top-level `[hessian_response]` is
/// refused at its line, giving the dotted spelling; and each key moved
/// out of `[hessian]` and `[mp2]` parses in its new table and is refused
/// under its old one at its line, the message naming the new table and
/// key, not an unknown field.
#[test]
fn each_moved_key_parses_in_its_new_table_and_is_refused_in_its_old() {
    let hessian = format!("calculation = \"hessian\"\n{MOLECULE}{ERI}");
    let text = format!("{hessian}[scf]\nmax_iterations = 7\n[scf.response]\nmax_iterations = 9\n");
    let config = parse(&text);
    assert_eq!(config.options::<ScfStep>().max_iterations, 7);
    assert_eq!(config.options::<HessianResponseStep>().max_iterations, 9);
    let line = hessian.matches('\n').count() + 1;
    let error = Config::parse(&format!("{hessian}[hessian_response]\n"), &dir()).unwrap_err();
    assert_eq!(
        error.message,
        format!("config:{line}: [hessian_response] is spelled [scf.response]")
    );

    let mp2 = format!("calculation = \"mp2_hessian\"\n{MOLECULE}{ERI}");
    // Each moved key: the base it is read under, its old table and key,
    // its new table and key, a value off the default, and the new table's
    // options and defaults, as `Debug` prints them.
    type Options = fn(&Config) -> [String; 2];
    let response: Options = |c| {
        let table = c.options::<HessianResponseStep>();
        [table, &HessianResponseTable::default()].map(|t| format!("{t:?}"))
    };
    let shell: Options = |c| {
        let table = c.options::<HessianShellStep>();
        [table, &HessianShellTable::default()].map(|t| format!("{t:?}"))
    };
    let mp2_response: Options = |c| {
        let table = c.options::<Mp2ResponseStep>();
        [table, &Mp2ResponseTable::default()].map(|t| format!("{t:?}"))
    };
    for (base, old, old_key, new, new_key, value, options) in [
        (
            &hessian,
            "hessian",
            "tolerance",
            "scf.response",
            "tolerance",
            "1e-8",
            response,
        ),
        (
            &hessian,
            "hessian",
            "max_iterations",
            "scf.response",
            "max_iterations",
            "9",
            response,
        ),
        (
            &hessian,
            "hessian",
            "mo_store_product",
            "scf.response",
            "mo_store_product",
            "false",
            response,
        ),
        (
            &hessian,
            "hessian",
            "explicit_orbital_hessian",
            "scf.response",
            "explicit_orbital_hessian",
            "true",
            response,
        ),
        (
            &hessian,
            "hessian",
            "moment_derivatives",
            "scf.response",
            "moment_derivatives",
            "2",
            response,
        ),
        (
            &hessian,
            "hessian",
            "one_electron_bytes",
            "hessian_shell",
            "one_electron_bytes",
            "0",
            shell,
        ),
        (
            &mp2,
            "mp2",
            "response_tolerance",
            "mp2_response",
            "tolerance",
            "1e-8",
            mp2_response,
        ),
    ] {
        let config = parse(&format!("{base}[{new}]\n{new_key} = {value}\n"));
        let [set, default] = options(&config);
        assert_ne!(set, default, "[{new}] {new_key} = {value}");
        assert_eq!(
            format!("{:?}", config.options::<HessianStep>()),
            format!("{:?}", HessianTable::default())
        );
        assert_eq!(
            format!("{:?}", config.options::<Mp2Step>()),
            format!("{:?}", Mp2Table::default())
        );
        let text = format!("{base}[{old}]\n{old_key} = {value}\n");
        let error = Config::parse(&text, &dir()).unwrap_err();
        let line = base.matches('\n').count() + 2;
        assert_eq!(
            error.message,
            format!("config:{line}: [{old}] {old_key} is now [{new}] {new_key}")
        );
    }
}

/// Every example's budget table over a dry plan, line for line as before
/// the keys moved (`steps/tests/data/dry_budgets.txt`, written from main
/// at c5f04cd1 with each example in its spelling then): the same steps
/// at the same lengths, the `host:` line, which reads the machine's free
/// memory, left out. `FB_WRITE_DRY_BUDGETS=1` writes the file instead.
#[test]
fn every_examples_dry_budget_is_as_before() {
    let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let mut names: Vec<PathBuf> = std::fs::read_dir(&examples)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .collect();
    names.sort();
    let mut text = String::new();
    for path in names {
        let mut config = Config::read(&path).unwrap();
        config.output = None;
        let run = fb_steps::run(config, Backing::Dry).unwrap();
        let name = path.file_name().unwrap().to_string_lossy();
        text.push_str(&format!("== {name}\n"));
        // The host line weighs the plan against the machine's free memory.
        for line in run.table.lines().filter(|l| !l.starts_with("host:")) {
            text.push_str(line);
            text.push('\n');
        }
    }
    let golden =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/dry_budgets.txt");
    if std::env::var_os("FB_WRITE_DRY_BUDGETS").is_some_and(|v| v == "1") {
        std::fs::write(&golden, &text).unwrap();
        return;
    }
    let before = std::fs::read_to_string(&golden).unwrap();
    assert!(text == before, "the dry budgets moved:\n{text}");
}
