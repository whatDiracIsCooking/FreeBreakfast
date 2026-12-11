//! `[casscf]` with `[gradient]` with no device (tier 3,
//! `docs/casscf_gradient.md`, "Config"): the plan and its refusals, each an
//! `Error` value from setup or a dry budget.
//!
//! - Water's CAS(4,4) with `[gradient]` plans `casscf_df_gradient` and
//!   `casscf_gradient` after `casscf`, and not the DF-RHF gradient's
//!   steps, and budgets dry; of two roots `casscf_response` before them,
//!   which one root does not plan.
//! - With `dynamic_weights_beta` two roots plan `casscf_response` before
//!   the two steps, and budget dry; one root plans the state-specific
//!   chain, the key changing nothing.
//! - `[gradient] root` past the last root, a non-positive `[casscf]
//!   response_tolerance`, and `[gradient] root` under the SCF's gradient,
//!   each `InvalidConfig` naming the key.
//! - `[gradient] load` or `write` beside `[casscf]`, whose gradient's files
//!   are `[casscf_gradient]`'s, `InvalidConfig`.
//! - `[casscf_response] load` beside a `[casscf]` that does not load, in
//!   the gradient's plan, at dynamic weights and in the coupling's,
//!   `InvalidConfig` naming both keys; taken with `[casscf] load` too.
//! - An `[eri] mem_per_gpu` a byte under the plan's least, `Unsupported`
//!   naming the key, on a dry budget, before the SCF runs.

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, Run, run};

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `eri` the `[eri]` table's further
/// keys, its CAS(4,4) with `casscf` further keys, then `tables`.
fn text(eri: &str, casscf: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}\
         [casscf]\nncas = 4\nnelecas = 4\n{casscf}{tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(eri: &str, casscf: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(eri, casscf, tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `result`, which is refused.
fn refused(what: &str, result: Result<Run>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// The gradient's two steps after the CASSCF, and no DF-RHF gradient step.
#[test]
fn the_casscf_gradient_plans_its_two_steps() {
    let run = dry("", "", "[gradient]\nterms = true\n").unwrap();
    println!("{}", run.table);
    for step in [
        "scf",
        "eri",
        "casscf",
        "casscf_df_gradient",
        "casscf_gradient",
    ] {
        assert!(run.table.contains(step), "{step}: {}", run.table);
    }
    let steps: Vec<_> = (run.plan.edges().into_iter())
        .map(|(name, _)| name)
        .collect();
    for step in ["df_gradient", "gradient", "one_electron_gradient"] {
        assert!(!steps.contains(&step), "{step}: {steps:?}");
    }
}

/// The step names of `run`'s plan.
fn planned(run: &Run) -> Vec<&'static str> {
    (run.plan.edges().into_iter())
        .map(|(name, _)| name)
        .collect()
}

/// A state average's root plans `casscf_response` before the gradient's
/// two steps, at unequal weights and root 1; one root does not plan it.
#[test]
fn a_state_average_plans_its_response() {
    let casscf = "nroots = 2\nweights = [0.7, 0.3]\n";
    let run = dry("", casscf, "[gradient]\nroot = 1\n").unwrap();
    println!("{}", run.table);
    let steps = planned(&run);
    for step in ["casscf_response", "casscf_df_gradient", "casscf_gradient"] {
        assert!(steps.contains(&step), "{step}: {steps:?}");
    }
    let one = dry("", "", "[gradient]\n").unwrap();
    assert!(!planned(&one).contains(&"casscf_response"));
}

/// `[gradient] root` past the last root, `InvalidConfig` naming the key.
#[test]
fn a_root_past_the_last_is_refused_naming_the_key() {
    let error = refused(
        "root = 2",
        dry("", "nroots = 2\n", "[gradient]\nroot = 2\n"),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[gradient] root = 2"), "{error}");
}

/// A non-positive `[casscf] response_tolerance`, `InvalidConfig` naming the
/// key.
#[test]
fn a_non_positive_response_tolerance_is_refused_naming_the_key() {
    for tolerance in ["0.0", "-1e-10"] {
        let casscf = format!("nroots = 2\nresponse_tolerance = {tolerance}\n");
        let error = refused(tolerance, dry("", &casscf, "[gradient]\n"));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[casscf] response_tolerance"),
            "{error}"
        );
    }
}

/// `[gradient] root` beside the SCF's gradient, with no `[casscf]`, is
/// refused at its table's line, naming the key.
#[test]
fn a_root_under_the_scfs_gradient_is_refused_at_its_line() {
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[gradient]\nroot = 0\n";
    let result = Config::parse(text, &common::geometry("")).and_then(|mut config| {
        config.output = None;
        run(config, Backing::Dry)
    });
    let error = refused("root beside [scf]", result);
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("config:8") && error.message.contains("[gradient] root = 0"),
        "{error}"
    );
}

/// Dynamic weights plan the response at two roots, and at one root the
/// state-specific chain, the key changing nothing.
#[test]
fn dynamic_weights_plan_the_response_and_one_root_does_not() {
    let casscf = "nroots = 2\ndynamic_weights_beta = 3.0\n";
    let run = dry("", casscf, "[gradient]\nroot = 1\n").unwrap();
    println!("{}", run.table);
    let steps = planned(&run);
    for step in ["casscf_response", "casscf_df_gradient", "casscf_gradient"] {
        assert!(steps.contains(&step), "{step}: {steps:?}");
    }
    let one = dry("", "dynamic_weights_beta = 3.0\n", "[gradient]\n").unwrap();
    let steps = planned(&one);
    assert!(!steps.contains(&"casscf_response"), "{steps:?}");
    assert!(steps.contains(&"casscf_gradient"), "{steps:?}");
}

/// `[gradient] write` under `[casscf]`: the files are `[casscf_gradient]`'s.
#[test]
fn a_gradient_write_beside_the_casscf_is_refused() {
    let error = refused("write", dry("", "", "[gradient]\nwrite = true\n"));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[casscf_gradient]"), "{error}");
}

/// `[casscf_response] load` beside a `[casscf]` that does not load,
/// `InvalidConfig` naming both keys, in each plan that holds the response:
/// root 1's gradient, at dynamic weights too, and the (0, 1) coupling;
/// with `[casscf] load` too the dry budget takes it. Rule: a response loads
/// only beside the CASSCF it was solved at. Water's SA-2 CAS(4,4) in
/// cc-pVDZ, the arrays zeros of the right shapes and the records empty:
/// a dry budget reads the arrays' headers alone and the records not at
/// all.
#[test]
fn a_response_load_without_the_casscfs_is_refused_naming_both_keys() {
    // 24 orbitals, a core of 3 and 4 active: 3 · 21 + 4 · 17 pairs, and
    // C(4, 2)² determinants a root.
    let (n, a, roots, pairs, dim) = (24, 4, 2, 131, 36);
    let input = common::fresh_output("casscf_gradient_host_response_load");
    std::fs::create_dir(&input).unwrap();
    // With dynamic weights every root's z_r and g_r besides.
    let files: [(&str, &[usize]); 10] = [
        ("casscf_z_orbital.npy", &[pairs]),
        ("casscf_z_ci.npy", &[dim, roots]),
        ("casscf_roots_z_orbital.npy", &[pairs, roots]),
        ("casscf_roots_z_ci.npy", &[dim, roots, roots]),
        ("casscf_roots_z_theta.npy", &[1, roots]),
        ("casscf_roots_gradient.npy", &[pairs, roots]),
        ("casscf_orbitals.npy", &[n, n]),
        ("casscf_orbital_energies.npy", &[n]),
        ("casscf_ci.npy", &[dim, roots]),
        ("casscf_rdm1.npy", &[roots, a, a]),
    ];
    for (file, shape) in files {
        let zeros: Vec<f64> = std::iter::repeat_n(0.0, shape.iter().product()).collect();
        fb_io::npy::write_npy(&input.join(file), shape, &zeros).unwrap();
    }
    for record in ["casscf_response.json", "casscf.json"] {
        std::fs::write(input.join(record), "{}").unwrap();
    }
    let dry = |casscf: &str, tables: &str| {
        let text = text("", &format!("nroots = 2\n{casscf}"), tables);
        let mut config = Config::parse(&text, &common::geometry("")).unwrap();
        (config.output, config.input) = (None, Some(input.clone()));
        run(config, Backing::Dry)
    };
    let response = "[casscf_response]\nload = true\n";
    for (casscf, plan) in [
        ("", "[gradient]\nroot = 1\n"),
        ("dynamic_weights_beta = 3.0\n", "[gradient]\nroot = 1\n"),
        ("", "[nac]\nstates = [0, 1]\n"),
    ] {
        let tables = format!("{plan}{response}");
        let error = refused(plan, dry(casscf, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for key in ["[casscf_response] load", "[casscf] load"] {
            assert!(error.message.contains(key), "{key}: {error}");
        }
        let both = dry(&format!("{casscf}load = true\n"), &tables);
        assert!(
            both.is_ok(),
            "{plan} beside [casscf] load: {:?}",
            both.err()
        );
    }
    std::fs::remove_dir_all(&input).unwrap();
}

/// The least `[eri] mem_per_gpu` a dry budget of `tables` holds, read off
/// its refusals: each names the bytes it takes, the largest raised to
/// until the plan budgets.
fn least(tables: &str) -> u64 {
    let mut limit = 1;
    for _ in 0..4 {
        let Err(error) = dry(&format!("mem_per_gpu = {limit}\n"), "", tables) else {
            return limit;
        };
        let text = error.to_string();
        let words: Vec<&str> = text.split_whitespace().collect();
        limit = (words.windows(2))
            .filter(|w| w[1].starts_with("bytes"))
            .filter_map(|w| w[0].parse::<u64>().ok())
            .max()
            .unwrap_or_else(|| panic!("a size in {error}"));
    }
    panic!("no least within four refusals: {limit}")
}

/// The gradient's plan at its least `[eri] mem_per_gpu` budgets, and a
/// byte under it is refused naming the key, before the SCF runs; that
/// least holds the CASSCF's alone too, its calls among the plan's.
#[test]
fn an_eri_buffer_under_the_gradients_least_is_refused() {
    let (alone, with) = (least(""), least("[gradient]\n"));
    println!("the ERI buffer's least: {alone} bytes for the CASSCF, {with} with its gradient");
    assert!(
        alone <= with,
        "the gradient's plan holds the CASSCF's calls"
    );
    let under = format!("mem_per_gpu = {}\n", with - 1);
    let error = refused("a byte under", dry(&under, "", "[gradient]\n"));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("[eri] mem_per_gpu"), "{error}");
}
