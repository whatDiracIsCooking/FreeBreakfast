//! Each step's config table with no device (tier 3): every planned step
//! has a table named as the step is, holding `load` and `write` alone
//! beside a table's own keys; each step's defaults under each request,
//! by its kind; a spelled `write` turning its own step on or off and no
//! other; in a run with a method a table read where the plan holds its
//! step and refused, at its line, where it does not, and a table planning
//! nothing, the DAG the same with or without it; the four refusals of the
//! tables; and every example's plan as its `calculation` planned it
//! (`docs/step_files.md`, "Config", "What is written"; `docs/step.md`,
//! "The four rules").

use std::path::PathBuf;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Step;
use fb_steps::{
    Config, CoreHamiltonianStep, Densities, DfGradient, DfHessian, DfHessianTable, EriStep,
    Gradient, GuessStep, Hessian, HessianResponseStep, HessianResponseTable, HessianShellStep,
    HessianShellTable, HessianTable, LocalizationStep, MainBus, MetricStep, MoStoreStep, Mp2,
    Mp2DensityStep, Mp2HessianAmplitudesStep, Mp2HessianResponseStep, Mp2LagrangianStep,
    Mp2PairsStep, Mp2ResponseStep, Mp2ResponseTable, Mp2Step, Mp2Table, Multipoles,
    OneElectronGradient, OneElectronHessian, OrthogonalizerStep, OverlapStep, ResponseHessianStep,
    Scf, ScfStep, plan,
};

use crate::common;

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
    <Densities<Scf> as Step<MainBus>>::NAME,
    <OneElectronGradient<Scf> as Step<MainBus>>::NAME,
    <DfGradient<Scf> as Step<MainBus>>::NAME,
    <Gradient<Scf> as Step<MainBus>>::NAME,
    <OneElectronHessian<Scf> as Step<MainBus>>::NAME,
    <DfHessian<Scf> as Step<MainBus>>::NAME,
    <HessianResponseStep as Step<MainBus>>::NAME,
    <ResponseHessianStep as Step<MainBus>>::NAME,
    <Hessian<Scf> as Step<MainBus>>::NAME,
    <Mp2PairsStep as Step<MainBus>>::NAME,
    <Mp2Step as Step<MainBus>>::NAME,
    <Mp2DensityStep as Step<MainBus>>::NAME,
    <Mp2LagrangianStep as Step<MainBus>>::NAME,
    <Mp2ResponseStep as Step<MainBus>>::NAME,
    <Gradient<Mp2> as Step<MainBus>>::NAME,
    <HessianShellStep as Step<MainBus>>::NAME,
    <MoStoreStep as Step<MainBus>>::NAME,
    <Multipoles<Scf> as Step<MainBus>>::NAME,
    <Mp2HessianAmplitudesStep as Step<MainBus>>::NAME,
    <Mp2HessianResponseStep as Step<MainBus>>::NAME,
    <Hessian<Mp2> as Step<MainBus>>::NAME,
];

/// The steps whose table was new with `load` and `write`, each read where
/// its step is planned and planning nothing; `hessian_response`'s,
/// `[scf.response]`, `hessian_shell`'s and `mp2_response`'s tune their
/// steps too, the rest hold `load` and `write` alone.
const STEP_TABLES: [&str; 18] = [
    "overlap",
    "core_hamiltonian",
    "orthogonalizer",
    "metric",
    "densities",
    "one_electron_gradient",
    "df_gradient",
    "one_electron_hessian",
    "df_hessian",
    "hessian_response",
    "mp2_pairs",
    "mp2_density",
    "mp2_lagrangian",
    "mp2_response",
    "hessian_shell",
    "mo_store",
    "mp2_hessian_amplitudes",
    "mp2_hessian_response",
];

/// The steps whose kind is not an intermediate's, which write by default
/// wherever they are planned: the methods' energies, the properties'
/// targets and the bound steps.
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

/// The requests the cases run over, each the tables that replaced one of
/// the retired `calculation`'s values, and one whose tables plan the SCF's
/// every step.
const REQUESTS: [&str; 10] = [
    "[overlap]\n",
    "[guess]\n",
    "[scf]\n",
    "[scf.localization]\n",
    "[scf]\n[gradient]\n",
    "[scf]\n[hessian]\n",
    "[mp2]\n",
    "[mp2]\n[gradient]\n",
    "[mp2]\n[hessian]\n",
    "[scf]\n[scf.localization]\n[gradient]\n[hessian]\n",
];

/// The configs the cases run over, each `(request, text)`: the two with no
/// method table over the molecule alone, the rest with `[eri]`.
fn bases() -> Vec<(&'static str, String)> {
    (REQUESTS.iter())
        .map(|&r| match r {
            "[overlap]\n" | "[guess]\n" => (r, format!("{MOLECULE}{r}")),
            _ => (r, format!("{MOLECULE}{ERI}{r}")),
        })
        .collect()
}

/// [`bases`] with a method table, where a table only tunes.
fn method_bases() -> impl Iterator<Item = (&'static str, String)> {
    bases()
        .into_iter()
        .filter(|(r, _)| r.contains("[scf") || r.contains("[mp2]"))
}

/// The table of the step named `step`: its name, but the steps bound to
/// the SCF's solution, whose tables are dotted under `[scf]`.
fn table(step: &str) -> String {
    match step {
        "stability" | "localization" => format!("scf.{step}"),
        "hessian_response" => "scf.response".to_owned(),
        "response_hessian" => "scf.response_hessian".to_owned(),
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

/// Every step a request plans has a table, named as the step is, the
/// bound steps' dotted under `[scf]`, that the request reads: spelled
/// with `load = true`, the config says the step loads.
#[test]
fn every_planned_step_has_a_table() {
    for (request, base) in bases() {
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
            assert!(config.loads(step), "{request:?}: [{step}] load = true");
        }
    }
}

/// A step's table refuses a key it does not hold, even one of another
/// table's, at its line.
#[test]
fn a_step_table_holds_load_and_write_alone() {
    let base = format!("{MOLECULE}{ERI}");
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

/// With no step table spelled, no step loads, and a step writes by its
/// kind (`docs/rules/steps.md`, "The step contract", the kind's row): wherever
/// it is planned when it is no intermediate, the SCF's under `[mp2]` too;
/// an intermediate only where it is the request, with no method table.
#[test]
fn every_step_writes_by_its_default() {
    for (request, base) in bases() {
        let config = parse(&base);
        for step in STEPS {
            assert!(!config.loads(step), "{request:?}: {step} loads");
            let expected = RESULTS.contains(&step) || request == format!("[{step}]\n").as_str();
            assert_eq!(config.writes(step), expected, "{request:?}: {step}'s write");
        }
    }
}

/// A spelled `write` turns its own step's on or off and no other's:
/// `[scf] write = false` and `[eri] write = true`.
#[test]
fn a_spelled_write_turns_on_or_off_its_step_alone() {
    let base = format!("{MOLECULE}{ERI}");
    let default = parse(&format!("{base}[scf]\n"));
    let spelled = [
        (format!("{base}[scf]\nwrite = false\n"), "scf", false),
        (format!("{base}write = true\n[scf]\n"), "eri", true),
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

/// In a run with a method each new step table is read where the plan
/// holds its step, and refused at its line where it does not, naming the
/// step, `InvalidConfig` (`docs/rules/steps.md`, "The step contract", the
/// refusals' row: a table for a step the plan does not hold).
#[test]
fn each_step_table_is_read_where_its_step_is_planned() {
    for (request, base) in method_bases() {
        let steps = planned(&base);
        let line = base.matches('\n').count() + 1;
        for step in STEP_TABLES {
            let table = table(step);
            let text = format!("{base}[{table}]\nload = true\nwrite = true\n");
            if steps.contains(&step) {
                let config = parse(&text);
                assert!(config.loads(step) && config.writes(step), "{text}");
            } else {
                // A load the SCF's own setup refuses first (`[mo_store]`'s);
                // the leftover is the plan's.
                let text = format!("{base}[{table}]\nwrite = true\n");
                let bus = MainBus::setup(parse(&text), Backing::Dry).unwrap();
                let error = plan(bus).err().expect("a leftover table");
                assert_eq!(error.kind, ErrorKind::InvalidConfig);
                assert!(
                    error.message.starts_with(&format!(
                        "config:{line}: [{table}] is set, but the plan does not hold step \
                         '{step}'"
                    )),
                    "{request:?}: {}",
                    error.message
                );
            }
        }
    }
}

/// In a run with a method a step table only tunes and plans nothing
/// (`docs/rules/steps.md`, "The step contract", the tuning row): every new table
/// a config's plan reads, spelled with `write = true`, plans the same DAG
/// as without them, `[scf.response]` among them, and so does `[scf]`
/// beside `[mp2]`. (With `load = true` and no `input` the plan is refused,
/// a refusal of its own: `step_files_host.rs`.)
#[test]
fn a_step_table_plans_nothing() {
    for (request, base) in method_bases() {
        let steps = planned(&base);
        let mut text = base.clone();
        for step in STEP_TABLES.iter().filter(|s| steps.contains(s)) {
            text.push_str(&format!("[{}]\nwrite = true\n", table(step)));
        }
        if request.starts_with("[mp2]") {
            text.push_str("[scf]\nmax_iterations = 60\n");
        }
        assert_eq!(planned(&text), steps, "{request:?}");
    }
    // The dotted table of an intermediate requests nothing (the dotted
    // request's row): beside `[scf]` alone the run is the SCF's, so the
    // response's table is left over, refused naming its step; beside
    // `[hessian]` it tunes the response the Hessian plans.
    let scf = format!("{MOLECULE}{ERI}[scf]\n");
    let response = "[scf.response]\ntolerance = 1e-8\n";
    let bus = MainBus::setup(parse(&format!("{scf}{response}")), Backing::Dry).unwrap();
    let error = plan(bus).err().expect("a leftover table");
    assert!(
        error.message.contains(
            "[scf.response] is set, but the plan does not hold step \
                                'hessian_response'"
        ),
        "{}",
        error.message
    );
    let hessian = format!("{scf}[hessian]\n");
    assert_eq!(planned(&format!("{hessian}{response}")), planned(&hessian));
}

/// A key lives in the table of the step that reads it (`docs/rules/steps.md`,
/// "The step contract", the keys' row): `[scf.response]` parses beside a
/// key of `[scf]`, each its own; a top-level `[hessian_response]` is
/// refused at its line, giving the dotted spelling; and each key moved
/// out of `[hessian]` and `[mp2]` parses in its new table and is refused
/// under its old one at its line, the message naming the new table and
/// key, not an unknown field.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "a table of keys, one entry a key, then the one loop that parses each"
)]
fn each_moved_key_parses_in_its_new_table_and_is_refused_in_its_old() {
    let hessian = format!("{MOLECULE}{ERI}");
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

    let mp2 = format!("{MOLECULE}{ERI}");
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
    let df_hessian: Options = |c| {
        let table = c.options::<DfHessian<Scf>>();
        [table, &DfHessianTable::default()].map(|t| format!("{t:?}"))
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
            &hessian,
            "hessian",
            "cross_pair_threshold",
            "df_hessian",
            "cross_pair_threshold",
            "1e-6",
            df_hessian,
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
            format!("{:?}", config.options::<Hessian<Scf>>()),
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

/// A method's table of a property step folded into the property's one
/// table is refused by name at its line, giving the new table
/// (`docs/derivatives.md`, "One registry row an instantiation"):
/// `[mp2_df_gradient]`, `[ccsd_df_gradient]` and `[casscf_df_gradient]`
/// are `[df_gradient]`, and `[mp2_gradient]`, `[ccsd_gradient]` and
/// `[casscf_gradient]` are `[gradient]`, whose `load` and `write` parse
/// under each method, `[mp2_df_hessian]` and, under `[casscf]`,
/// `[casscf_df_hessian]` are `[df_hessian]`, and `[mp2_hessian]`,
/// `[ccsd_hessian]`, `[casscf_hessian]` and `[nevpt2_hessian]` are
/// `[hessian]`.
#[test]
fn each_folded_table_is_refused_naming_the_propertys_table() {
    for method in ["[mp2]\n", "[ccsd]\n", "[casscf]\nncas = 4\nnelecas = 4\n"] {
        let base = format!("{MOLECULE}{ERI}{method}[gradient]\n");
        let config = parse(&format!(
            "{base}write = false\n[df_gradient]\nwrite = true\n"
        ));
        assert!(config.writes("df_gradient"), "{method}");
        assert!(!config.writes("gradient"), "{method}");
        for (old, now) in [
            ("mp2_df_gradient", "df_gradient"),
            ("ccsd_df_gradient", "df_gradient"),
            ("mp2_gradient", "gradient"),
            ("ccsd_gradient", "gradient"),
            ("casscf_df_gradient", "df_gradient"),
            ("casscf_gradient", "gradient"),
            ("nevpt2_nac", "nac"),
            ("mp2_df_hessian", "df_hessian"),
            ("mp2_hessian", "hessian"),
            ("ccsd_hessian", "hessian"),
            ("casscf_df_hessian", "df_hessian"),
            ("casscf_hessian", "hessian"),
            ("nevpt2_hessian", "hessian"),
        ] {
            let error = Config::parse(&format!("{base}[{old}]\n"), &dir()).unwrap_err();
            let line = base.matches('\n').count() + 1;
            assert_eq!(error.kind, ErrorKind::InvalidConfig);
            assert_eq!(
                error.message,
                format!("config:{line}: [{old}] is now [{now}]")
            );
        }
    }
}

/// Every example's budget table over a dry plan, line for line the recorded one
/// (`steps/tests/data/dry/<example>.budget.txt`, one file an example,
/// written from main at c5f04cd1 with each example in its spelling
/// then): the same steps at the same lengths, the `host:` line, which
/// reads the machine's free memory, left out. A budget file no example
/// writes is stale. `FB_WRITE_DRY_BUDGETS=1` writes the files instead,
/// and removes the stale ones.
#[test]
fn every_examples_dry_budget_is_as_before() {
    let crate_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let goldens = crate_dir.join("tests/data/dry");
    let write = std::env::var_os("FB_WRITE_DRY_BUDGETS").is_some_and(|v| v == "1");
    let mut names: Vec<PathBuf> = std::fs::read_dir(crate_dir.join("../examples"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .collect();
    names.sort();
    let mut written = Vec::new();
    let mut moved = String::new();
    for path in names {
        let mut config = Config::read(&path).unwrap();
        config.output = None;
        let stem = path.file_stem().unwrap().to_string_lossy();
        if stem == "hexs" {
            config.input = Some(common::hexs_input());
        }
        let run = fb_steps::run(config, Backing::Dry).unwrap();
        let golden = format!("{stem}.budget.txt");
        let mut text = String::new();
        // The host line weighs the plan against the machine's free memory.
        for line in run.table.lines().filter(|l| !l.starts_with("host:")) {
            text.push_str(line);
            text.push('\n');
        }
        if write {
            std::fs::write(goldens.join(&golden), &text).unwrap();
        } else if std::fs::read_to_string(goldens.join(&golden)).ok() != Some(text.clone()) {
            moved.push_str(&format!("== {golden}\n{text}"));
        }
        written.push(golden);
    }
    for entry in std::fs::read_dir(&goldens).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.ends_with(".budget.txt") && !written.contains(&name) {
            if write {
                std::fs::remove_file(&path).unwrap();
            } else {
                moved.push_str(&format!("== {name} is stale: no example writes it\n"));
            }
        }
    }
    assert!(moved.is_empty(), "the dry budgets moved:\n{moved}");
}

/// The refusal of `tables` over water, planned dry: its kind and message.
fn refusal(tables: &str) -> (ErrorKind, String) {
    let text = format!("{MOLECULE}{ERI}{tables}");
    let error = fb_steps::run(parse(&text), Backing::Dry)
        .err()
        .expect("refused");
    (error.kind, error.message)
}

/// The four refusals of the tables (`docs/step.md`, "The four rules";
/// `docs/rules/steps.md`, "The step contract", the refusals' row), each
/// `InvalidConfig` at the table's line, through [`fb_steps::run`], the
/// binary's call: a table that names no step, refused as the config is
/// read; a table for a step the plan does not hold; a property the run's
/// method does not implement, naming the property and the method; and a
/// property with no method table, naming the fix, as is a config with no
/// step's table at all.
#[test]
fn each_refusal_names_its_table_at_its_line() {
    let line = format!("{MOLECULE}{ERI}").matches('\n').count() + 1;
    let at = |n: usize| format!("config:{}:", line + n);

    let error = Config::parse(&format!("{MOLECULE}{ERI}[scf]\n[gradiant]\n"), &dir()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(
        error
            .message
            .starts_with(&format!("{} unknown field `gradiant`", at(1))),
        "{}",
        error.message
    );

    let (kind, message) = refusal("[scf]\n[mp2_density]\n");
    assert_eq!(kind, ErrorKind::InvalidConfig);
    assert!(
        message.starts_with(&format!(
            "{} [mp2_density] is set, but the plan does not hold step 'mp2_density'",
            at(1)
        )),
        "{message}"
    );

    // A property the run's method does not implement, in the one shape of
    // `docs/derivatives.md`, "The refusal": the methods that do read from
    // the registry's rows.
    for (tables, want) in [
        (
            "[mp2]\n[cubic]\n",
            "[cubic]: mp2 has no third derivative (implemented by: scf, casscf, nevpt2)",
        ),
        (
            "[mp2]\n[nac]\n",
            "[nac]: mp2 has no nonadiabatic coupling (implemented by: casscf, nevpt2, caspt2)",
        ),
    ] {
        let (kind, message) = refusal(tables);
        assert_eq!(kind, ErrorKind::InvalidConfig);
        assert_eq!(message, format!("{} {want}", at(1)));
    }

    for property in ["gradient", "hessian", "cubic", "multipoles"] {
        let (kind, message) = refusal(&format!("[{property}]\n"));
        assert_eq!(kind, ErrorKind::InvalidConfig, "[{property}]");
        assert!(
            message.starts_with(&format!("{} [{property}] asks for the {property}", at(0)))
                && message.ends_with("no method table is set: add [scf]"),
            "{message}"
        );
    }

    let error = fb_steps::run(parse(MOLECULE), Backing::Dry)
        .err()
        .expect("refused");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert!(
        error.message.ends_with("add [scf] for the SCF's run"),
        "{}",
        error.message
    );
}

/// A run is its tables (`docs/rules/steps.md`, "The step contract", the
/// request's row): `[scf]` is the SCF's run and `[mp2]` MP2's, whose top
/// is the run's method; with no method table each table present is a
/// request with its closure, `[overlap]` alone, `[guess]` alone with the
/// overlap it reads, `[eri]` alone with the metric it reads; and every example plans the steps its
/// `calculation` planned at the parent commit, recorded here.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "a list of configs and the steps each one plans, one entry a table's rule"
)]
fn a_run_is_its_tables() {
    let water = format!("{MOLECULE}{ERI}");
    assert_eq!(planned(&format!("{MOLECULE}[overlap]\n")), ["overlap"]);
    assert_eq!(
        planned(&format!("{MOLECULE}[guess]\n")),
        ["overlap", "guess"]
    );
    assert_eq!(
        planned(&format!("{water}write = true\n")),
        ["metric", "eri"]
    );
    let chain = [
        "overlap",
        "core_hamiltonian",
        "guess",
        "orthogonalizer",
        "metric",
        "eri",
    ];
    assert_eq!(
        planned(&format!("{water}[scf]\n")),
        [&chain[..], &["scf"]].concat()
    );
    let mp2 = planned(&format!("{water}[mp2]\n"));
    assert_eq!(mp2, [&chain[..], &["scf", "mp2_pairs", "mp2"]].concat());
    assert_eq!(planned(&format!("{water}[scf]\n[mp2]\n")), mp2);

    let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let scf = "overlap core_hamiltonian guess orthogonalizer metric eri scf";
    let hessian = "mo_store densities one_electron_gradient df_gradient gradient hessian_shell \
                   hessian_response response_hessian one_electron_hessian df_hessian \
                   hessian";
    let mp2_gradient = "mp2_pairs mp2 mp2_density mp2_lagrangian mp2_response densities \
                        one_electron_gradient df_gradient gradient";
    let recorded = [
        ("casci", format!("{scf} casci")),
        ("caspt2", format!("{scf} casscf caspt2")),
        ("caspt2_casci", format!("{scf} casci caspt2")),
        ("caspt2_doublet", format!("{scf} casscf caspt2")),
        (
            "caspt2_doublet_gradient",
            format!(
                "{scf} casscf caspt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "caspt2_gradient",
            format!(
                "{scf} casscf caspt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "caspt2_sa_gradient",
            format!(
                "{scf} casscf caspt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        ("casscf", format!("{scf} casscf")),
        (
            "casscf_cubic",
            format!(
                "{scf} hessian_shell casscf df_hessian casscf_hessian_response hessian \
                 df_cubic casscf_cubic_response cubic"
            ),
        ),
        ("casscf_dw", format!("{scf} casscf")),
        (
            "casscf_dw_cubic",
            format!(
                "{scf} hessian_shell casscf casscf_response df_hessian casscf_hessian_response \
                 hessian df_cubic casscf_cubic_response casscf_cubic_roots cubic"
            ),
        ),
        (
            "casscf_dw_gradient",
            format!(
                "{scf} casscf casscf_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "casscf_dw_hessian",
            format!(
                "{scf} hessian_shell casscf casscf_response df_hessian \
                 casscf_hessian_response hessian"
            ),
        ),
        (
            "casscf_dw_nac",
            format!("{scf} casscf casscf_response df_gradient nac"),
        ),
        (
            "casscf_gradient",
            format!("{scf} casscf df_gradient densities one_electron_gradient gradient"),
        ),
        (
            "casscf_hessian",
            format!(
                "{scf} hessian_shell casscf df_hessian casscf_hessian_response \
                 hessian"
            ),
        ),
        (
            "casscf_nac",
            format!("{scf} casscf casscf_response df_gradient nac"),
        ),
        ("casscf_sa", format!("{scf} casscf")),
        (
            "casscf_sa_cubic",
            format!(
                "{scf} hessian_shell casscf casscf_response df_hessian casscf_hessian_response \
                 hessian df_cubic casscf_cubic_response cubic"
            ),
        ),
        (
            "casscf_sa_equal_cubic",
            format!(
                "{scf} hessian_shell casscf casscf_response df_hessian casscf_hessian_response \
                 hessian df_cubic casscf_cubic_response cubic"
            ),
        ),
        (
            "casscf_sa_gradient",
            format!(
                "{scf} casscf casscf_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "casscf_sa_hessian",
            format!(
                "{scf} hessian_shell casscf casscf_response df_hessian \
                 casscf_hessian_response hessian"
            ),
        ),
        ("ccsd", format!("{scf} mo_store ccsd")),
        (
            "ccsd_gradient",
            format!(
                "{scf} mo_store ccsd ccsd_lambda ccsd_density ccsd_response densities \
                 one_electron_gradient df_gradient gradient"
            ),
        ),
        (
            "ccsd_hessian",
            format!(
                "{scf} mo_store hessian_shell hessian_response ccsd ccsd_lambda ccsd_density \
                 ccsd_response densities one_electron_gradient df_gradient gradient \
                 one_electron_hessian df_hessian ccsd_hessian_amplitudes ccsd_hessian_response \
                 hessian"
            ),
        ),
        ("conventional_rhf", scf.to_owned()),
        ("conventional_rohf", scf.to_owned()),
        (
            "cubic",
            format!("{scf} {hessian} one_electron_cubic df_cubic cubic_response cubic"),
        ),
        ("eom_ccsd", format!("{scf} mo_store ccsd eom")),
        (
            "eom_ccsd_properties",
            format!("{scf} mo_store ccsd ccsd_lambda eom eom_left eom_transition"),
        ),
        (
            "gradient",
            format!("{scf} densities one_electron_gradient df_gradient gradient"),
        ),
        ("guess", "overlap guess".to_owned()),
        ("hessian", format!("{scf} {hessian}")),
        ("hexs", format!("{scf} rasci")),
        ("hexs_ground", format!("{scf} rasscf")),
        ("localization", format!("{scf} localization")),
        ("mixed", scf.to_owned()),
        ("mp2", format!("{scf} mp2_pairs mp2")),
        ("mp2_gradient", format!("{scf} {mp2_gradient}")),
        (
            "mp2_hessian",
            format!(
                "{scf} mo_store hessian_shell hessian_response {mp2_gradient} \
                 one_electron_hessian df_hessian mp2_hessian_amplitudes mp2_hessian_response hessian"
            ),
        ),
        ("multipoles", format!("{scf} multipoles")),
        ("nevpt2", format!("{scf} casscf nevpt2")),
        ("nevpt2_casci", format!("{scf} casci nevpt2")),
        (
            "nevpt2_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 hessian df_cubic nevpt2_cubic_skeleton nevpt2_cubic_response cubic"
            ),
        ),
        (
            "nevpt2_gradient",
            format!(
                "{scf} casscf nevpt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "nevpt2_hessian",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 hessian"
            ),
        ),
        ("nevpt2_open_shell", format!("{scf} casscf nevpt2")),
        (
            "nevpt2_pc_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 hessian df_cubic nevpt2_cubic_skeleton nevpt2_cubic_response cubic"
            ),
        ),
        ("overlap", "overlap".to_owned()),
        ("population", format!("{scf} population")),
        ("qd_nevpt2", format!("{scf} casscf nevpt2")),
        (
            "qd_nevpt2_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian df_cubic nevpt2_cubic_skeleton \
                 nevpt2_cubic_response cubic"
            ),
        ),
        ("qd_nevpt2_dw", format!("{scf} casscf nevpt2")),
        (
            "qd_nevpt2_dw_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian df_cubic casscf_cubic_roots \
                 nevpt2_cubic_skeleton nevpt2_cubic_response cubic"
            ),
        ),
        (
            "qd_nevpt2_dw_gradient",
            format!(
                "{scf} casscf nevpt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "qd_nevpt2_dw_hessian",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian"
            ),
        ),
        (
            "qd_nevpt2_dw_nac",
            format!("{scf} casscf nevpt2_response df_gradient nac"),
        ),
        ("qd_nevpt2_dw_uniform", format!("{scf} casscf nevpt2")),
        (
            "qd_nevpt2_equal_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian df_cubic nevpt2_cubic_skeleton \
                 nevpt2_cubic_response cubic"
            ),
        ),
        (
            "qd_nevpt2_gradient",
            format!(
                "{scf} casscf nevpt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "qd_nevpt2_gradient_nac",
            format!(
                "{scf} casscf nevpt2_response df_gradient densities one_electron_gradient gradient \
                 nac"
            ),
        ),
        (
            "qd_nevpt2_hessian",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian"
            ),
        ),
        (
            "qd_nevpt2_nac",
            format!("{scf} casscf nevpt2_response df_gradient nac"),
        ),
        ("qd_nevpt2_naf", format!("{scf} casscf nevpt2")),
        (
            "qd_nevpt2_pc_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian df_cubic nevpt2_cubic_skeleton \
                 nevpt2_cubic_response cubic"
            ),
        ),
        (
            "qd_nevpt2_pc_dw_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian df_cubic casscf_cubic_roots \
                 nevpt2_cubic_skeleton nevpt2_cubic_response cubic"
            ),
        ),
        (
            "qd_nevpt2_pc_equal_cubic",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian df_cubic nevpt2_cubic_skeleton \
                 nevpt2_cubic_response cubic"
            ),
        ),
        (
            "qd_nevpt2_roots_nac",
            format!(
                "{scf} casscf nevpt2_response df_gradient densities one_electron_gradient gradient \
                 nac"
            ),
        ),
        ("qd_nevpt2_uniform", format!("{scf} casscf nevpt2")),
        (
            "qd_nevpt2_uniform_gradient",
            format!(
                "{scf} casscf nevpt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "qd_nevpt2_uniform_hessian",
            format!(
                "{scf} hessian_shell casscf nevpt2_response df_hessian \
                 casscf_hessian_response nevpt2_hessian_response nevpt2_hessian_skeleton \
                 nevpt2_eigenvector_response hessian"
            ),
        ),
        (
            "qd_nevpt2_uniform_nac",
            format!("{scf} casscf nevpt2_response df_gradient nac"),
        ),
        ("rasci", format!("{scf} rasci")),
        ("raspt2", format!("{scf} rasscf caspt2")),
        ("rasscf", format!("{scf} rasscf")),
        ("rasscf_dw", format!("{scf} rasscf")),
        ("rasscf_sa", format!("{scf} rasscf")),
        ("resources", scf.to_owned()),
        ("rhf", scf.to_owned()),
        ("rohf", scf.to_owned()),
        ("stability", format!("{scf} stability")),
        ("two_gpus", scf.to_owned()),
        ("xdw_caspt2_dw", format!("{scf} casscf caspt2")),
        (
            "xdw_caspt2_gradient",
            format!(
                "{scf} casscf caspt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        ("xms_caspt2", format!("{scf} casscf caspt2")),
        (
            "xms_caspt2_dw_gradient",
            format!(
                "{scf} casscf caspt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "xms_caspt2_dw_nac",
            format!("{scf} casscf caspt2_response df_gradient nac"),
        ),
        (
            "xms_caspt2_gradient",
            format!(
                "{scf} casscf caspt2_response df_gradient densities one_electron_gradient gradient"
            ),
        ),
        (
            "xms_caspt2_nac",
            format!("{scf} casscf caspt2_response df_gradient nac"),
        ),
        ("xms_raspt2", format!("{scf} rasscf caspt2")),
    ];
    let mut names: Vec<String> = std::fs::read_dir(&examples)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    let listed: Vec<String> = recorded.iter().map(|(n, _)| (*n).to_owned()).collect();
    assert_eq!(names, listed, "the examples");
    for (name, steps) in recorded {
        let mut config = Config::read(&examples.join(format!("{name}.toml"))).unwrap();
        if name == "hexs" {
            config.input = Some(common::hexs_input());
        }
        let bus = MainBus::setup(config, Backing::Dry).unwrap();
        let plan = plan(bus).unwrap_or_else(|e| panic!("{name}: {}", e.message));
        let names: Vec<&str> = plan.edges().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names.join(" "), steps, "{name}");
    }
}
