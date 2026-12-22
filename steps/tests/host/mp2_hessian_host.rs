//! `[mp2]` with `[hessian]` with no device (tier 3,
//! `docs/mp2_hessian.md`, "Steps", "Config"): the chain planned and
//! budgeted dry, and its refusals, each an `Error` value.
//!
//! - Water with its core frozen: the plan is the gradient's chain,
//!   `hessian_shell`, `mo_store`, `hessian_response`, `one_electron_hessian`
//!   and `df_hessian` over MP2 and the three DF-MP2 Hessian steps, and none
//!   of the DF-RHF gradient's or Hessian's other steps, `response_hessian`
//!   among them; `gradient` and `hessian` write by default and the other
//!   steps do not; `[scf.response] tolerance` is 1e-10 unless the table sets it;
//!   `mp2` reads `mp2_density`, whose walk gives the energy, and
//!   `mp2_density` reads `scf` and `mp2_pairs` alone.
//! - Setup refuses an open shell, `[eri] mode = "conventional"`, a
//!   `[hessian] load` with no input, the folded `[mp2_hessian]` naming
//!   `[hessian]`, and a `moment_derivatives` past the dipole, in
//!   `[scf.response]` and in `[hessian]`, where it no longer is.
//! - gly5 under a device cap 256 MiB under what its plan takes at the
//!   defaults (the overage measured on the RTX 3080): with `[mp2] mem_per_gpu`
//!   unset the plan is refused, `Allocation`, naming the key and the value
//!   to set it to, and planned once (`fb_steps::run`); set to that value,
//!   accepted within the cap or refused naming the key again; set to the
//!   default's value, kept and refused as any plan, `Allocation`.
//! - `df_gradient`'s cross sides are a kept part the Hessian's sum
//!   requests (`docs/derivatives.md`, "Two slots"): under the SCF and MP2
//!   a plan with `[hessian]` folds a `cross_sides` request onto it, and one
//!   with `[gradient]` alone does not.
//! - `"mp2_gradient"` no longer reads the DF-MP2 Hessian's tables, which
//!   stood in for this calculation: `[mp2_hessian_amplitudes]` beside it is
//!   refused at parsing, and so is `[df_hessian]`.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor, Plan};
use fb_steps::{
    Config, DEFAULT_MEM_PER_GPU, DfGradient, HessianResponseStep, MainBus, Mp2, Scf, Terms, plan,
    run,
};

/// `xyz`'s `[mp2]` with `[hessian]` in cc-pVDZ / cc-pVDZ-JKFIT,
/// `molecule` appended to `[molecule]`, `eri` to `[eri]` and `tables`
/// after them.
fn text(xyz: &str, molecule: &str, eri: &str, tables: &str) -> String {
    // The request, but a table `tables` spells.
    let request: String = ["[mp2]\n", "[hessian]\n"]
        .into_iter()
        .filter(|h| !tables.contains(h))
        .collect();
    format!(
        "{request}[molecule]\nxyz = \"{xyz}\"\n{molecule}[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}{tables}"
    )
}

/// The config of `text`, writing nothing.
fn config(text: &str) -> Result<Config> {
    let mut config = Config::parse(text, &common::geometry(""))?;
    config.output = None;
    Ok(config)
}

/// The calculation's plan of `config`, budgeted dry.
fn dry(config: Config) -> Result<Plan<MainBus>> {
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&executor)?;
    Ok(plan)
}

/// The error of `result`, which is refused.
fn refused<T>(what: &str, result: Result<T>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// Water's chain planned and budgeted dry: the gradient's chain, the
/// DF-RHF Hessian's response, `one_electron_hessian` and `df_hessian` over
/// MP2 and the three DF-MP2 Hessian steps, and none of the DF-RHF
/// gradient's or Hessian's others; the defaults' writes and the CPHF's
/// tolerance.
#[test]
fn waters_chain_is_planned_and_budgeted() {
    let config = config(&text("h2o.xyz", "", "", "")).unwrap();
    assert!(config.writes("hessian") && config.writes("gradient"));
    for step in [
        "df_gradient",
        "hessian_response",
        "one_electron_hessian",
        "df_hessian",
        "mp2_hessian_amplitudes",
        "mp2_hessian_response",
    ] {
        assert!(!config.writes(step), "{step} writes by default");
    }
    let set = config.options::<fb_steps::HessianResponseStep>().tolerance;
    let plan = dry(config).expect("water's plan budgets");
    let request = plan.request(HessianResponseStep);
    assert!(request.stacks && !request.first_order, "{request:?}");
    assert_eq!(request.tolerance(set), 1e-10, "the readers' ceiling");
    let steps: Vec<&str> = plan.edges().into_iter().map(|(name, _)| name).collect();
    for step in [
        "mp2_pairs",
        "mp2_density",
        "mp2_lagrangian",
        "mp2_response",
        "densities",
        "one_electron_gradient",
        "df_gradient",
        "gradient",
        "hessian_shell",
        "mo_store",
        "hessian_response",
        "one_electron_hessian",
        "df_hessian",
        "mp2_hessian_amplitudes",
        "mp2_hessian_response",
        "hessian",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    assert!(!steps.contains(&"response_hessian"), "{steps:?}");
    the_density_phase_gives_the_energy(&plan);
}

/// `df_gradient`'s cross sides requested by the Hessian's sum alone: water
/// under the SCF and MP2, with `[hessian]` and with `[gradient]` alone,
/// planned dry, and `df_gradient`'s fold, the terms apart nowhere.
#[test]
fn a_hessian_requests_df_gradients_cross_sides() {
    for (method, property, kept) in [
        ("[scf]\n", "[hessian]\n", true),
        ("[scf]\n", "[gradient]\n", false),
        ("[mp2]\n", "[hessian]\n", true),
        ("[mp2]\n", "[gradient]\n", false),
    ] {
        let tables = format!("{method}{property}");
        let text = format!(
            "{tables}[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n"
        );
        let plan = dry(config(&text).unwrap()).unwrap_or_else(|e| panic!("{tables}: {e}"));
        let folded = if method == "[scf]\n" {
            plan.request(DfGradient::<Scf>(std::marker::PhantomData))
        } else {
            plan.request(DfGradient::<Mp2>(std::marker::PhantomData))
        };
        let want = Terms {
            terms: false,
            cross_sides: kept,
        };
        assert_eq!(folded, want, "{tables}");
    }
}

/// `mp2` in `plan` reading `mp2_density`, whose walk gives the energy
/// (`docs/mp2_gradient.md`, "Steps"), and `mp2_density` reading `scf` and
/// `mp2_pairs` alone.
fn the_density_phase_gives_the_energy(plan: &Plan<MainBus>) {
    let edges = plan.edges();
    let reads = |step: &str| {
        let mut reads = (edges.iter().find(|(name, _)| *name == step))
            .map(|(_, reads)| reads.clone())
            .unwrap_or_else(|| panic!("{step} is planned: {edges:?}"));
        reads.sort_unstable();
        reads
    };
    assert_eq!(
        reads("mp2"),
        ["mp2_density", "mp2_pairs", "scf"],
        "mp2's reads"
    );
    assert_eq!(
        reads("mp2_density"),
        ["mp2_pairs", "scf"],
        "mp2_density's reads"
    );
}

/// A `[scf.response] tolerance` the table sets is kept, looser or tighter.
#[test]
fn a_set_tolerance_is_kept() {
    for tolerance in ["1e-6", "1e-12"] {
        let spelled = text(
            "h2o.xyz",
            "",
            "",
            &format!("[scf.response]\ntolerance = {tolerance}\n"),
        );
        let config = config(&spelled).unwrap();
        let want: f64 = tolerance.parse().unwrap();
        let set = config.options::<fb_steps::HessianResponseStep>().tolerance;
        let request = dry(config).unwrap().request(HessianResponseStep);
        assert_eq!(request.tolerance(set), want);
    }
    let spelled = config(&text("h2o.xyz", "", "", "[hessian]\nterms = true\n")).unwrap();
    let set = spelled.options::<fb_steps::HessianResponseStep>().tolerance;
    let request = dry(spelled).unwrap().request(HessianResponseStep);
    assert_eq!(request.tolerance(set), 1e-10);
}

/// Setup refuses what MP2's gradient and the SCF's Hessian refuse, the
/// folded `[mp2_hessian]` naming `[hessian]`, whose `load` and `write`
/// are MP2's Hessian's now, and a moment's derivative past the dipole,
/// `[scf.response]`'s key and `[hessian]`'s old spelling of it; a
/// `[gradient]` beside it requests MP2's gradient, which the plan holds.
#[test]
fn setup_refuses_an_open_shell_the_conventional_mode_and_hessians_files() {
    let open = text("h2o.xyz", "charge = 1\nmultiplicity = 2\n", "", "");
    let error = refused("an open shell", config(&open).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("multiplicity = 2"), "{error}");

    let conventional = "[mp2]\n[hessian]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                        [basis]\nname = \"cc-pvdz\"\n[eri]\nmode = \"conventional\"\n";
    let error = refused("the conventional mode", config(conventional).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("conventional"), "{error}");

    let spelled = text("h2o.xyz", "", "", "[mp2_hessian]\nwrite = true\n");
    let error = refused("[mp2_hessian]", config(&spelled).and_then(dry));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.ends_with("[mp2_hessian] is now [hessian]"),
        "{error}"
    );
    let spelled = text("h2o.xyz", "", "", "[hessian]\nwrite = false\n");
    assert!(!config(&spelled).unwrap().writes("hessian"));

    let spelled = text("h2o.xyz", "", "", "[hessian]\nmoment_derivatives = 2\n");
    let error = refused(
        "[hessian] moment_derivatives",
        config(&spelled).and_then(dry),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[scf.response] moment_derivatives"),
        "{error}"
    );

    let spelled = text(
        "h2o.xyz",
        "",
        "",
        "[scf.response]\nmoment_derivatives = 2\n",
    );
    let error = refused("moment_derivatives = 2", config(&spelled).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("moment_derivatives = 2"), "{error}");

    // `[gradient]` under MP2 requests MP2's gradient, which the Hessian's
    // plan holds already: the same steps, the gradient's terms apart.
    let edges = |tables: &str| {
        let plan = dry(config(&text("h2o.xyz", "", "", tables)).unwrap()).unwrap();
        plan.edges().into_iter().map(|(n, _)| n).collect::<Vec<_>>()
    };
    assert_eq!(edges("[gradient]\nterms = true\n"), edges(""));
}

/// gly5's plan under a device cap 256 MiB under what it takes at the
/// defaults: with `[mp2] mem_per_gpu` unset the plan is refused,
/// `Allocation`, naming the key and the value to set it to; set to that
/// value it is accepted within the cap or refused naming the key again,
/// and no plan is made twice: the run's log holds no "made again" line.
#[test]
fn a_device_caps_refusal_names_the_mp2_grant_that_fits() {
    let log = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("mp2_hessian_host.log");
    let _ = std::fs::remove_file(&log);
    fb_core::log::add_file_sink(&log).expect("the test's log opens");
    let at = |resources: &str, mp2: &str| {
        let tables = format!("[mp2]\n{mp2}[resources]\n{resources}");
        config(&text("gly5.xyz", "", "", &tables)).unwrap()
    };
    let wide = dry(at("", "")).expect("gly5's plan budgets with no device cap");
    let ledger = wide.bus().ledger();
    println!("{}", ledger.table());
    // What the plan takes, less the remainder `eri` claims of what the cap
    // leaves for B's resident rows.
    let takes = ledger.device_total(0) - ledger.remainder(0);
    let cap = (takes >> 20) - 256;
    let capped = format!("device_cap_mib = {cap}\n");

    let error = refused("the unset key", run(at(&capped, ""), Backing::Dry));
    assert_eq!(error.kind, ErrorKind::Allocation, "{error}");
    let named = error.to_string();
    let (_, value) = named
        .split_once("set `[mp2] mem_per_gpu = ")
        .expect("the refusal names [mp2] mem_per_gpu");
    let fits: u64 = value
        .split_once('`')
        .and_then(|(n, _)| n.parse().ok())
        .expect("the refusal names a value in bytes");
    assert!(fits < DEFAULT_MEM_PER_GPU, "{error}");

    let set = format!("mem_per_gpu = {fits}\n");
    match run(at(&capped, &set), Backing::Dry) {
        Ok(fitted) => {
            println!("{}", fitted.table);
            let ledger = fitted.plan.bus().ledger();
            assert!(!ledger.over(), "{}", fitted.table);
            assert!(ledger.device_total(0) <= cap << 20, "{}", fitted.table);
        }
        Err(error) => assert!(error.to_string().contains("[mp2] mem_per_gpu"), "{error}"),
    }

    let set = format!("mem_per_gpu = {DEFAULT_MEM_PER_GPU}\n");
    let error = refused(
        "the default's grant set",
        run(at(&capped, &set), Backing::Dry),
    );
    assert_eq!(error.kind, ErrorKind::Allocation, "{error}");
    assert!(!error.to_string().contains("set `[mp2]"), "{error}");

    fb_core::log::flush();
    let lines = std::fs::read_to_string(&log).expect("the test's log reads");
    assert!(!lines.contains("made again"), "{lines}");
}

/// The stand-ins are gone: `[mp2]` with `[gradient]` plans none of the
/// DF-MP2 Hessian's steps, so each of their tables is left over, refused
/// at its line naming its step.
#[test]
fn mp2_gradient_reads_no_hessian_table() {
    for table in [
        "df_hessian",
        "mp2_hessian_amplitudes",
        "mp2_hessian_response",
    ] {
        let spelled = format!(
            "[mp2]\n[gradient]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \
             \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[{table}]\n"
        );
        let error = refused(table, config(&spelled).and_then(dry));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.starts_with(&format!(
                "config:9: [{table}] is set, but the plan does not hold step '{table}'"
            )),
            "{error}"
        );
    }
}
