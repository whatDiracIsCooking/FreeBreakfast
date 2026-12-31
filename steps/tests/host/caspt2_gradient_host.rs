//! `[gradient]` beside `[caspt2]` with no device (tier 3,
//! `docs/caspt2_gradient.md`, "Steps", "Config"): the plan, and the
//! config's refusals, each an `Error` value from setup.
//!
//! - Water's one-root CAS(4,4) plans `casscf`, `caspt2_response` and the
//!   CASSCF's derivative steps, and neither the `caspt2` energy step nor
//!   `casscf_response`, and budgets dry: every electron, with the core
//!   frozen, at either shift, with the symmetry gate off, and the water
//!   cation's CAS(3,4); and a root of two at equal, fixed and dynamic
//!   weights.
//! - The step declares less scratch with the gate off, and with the core
//!   frozen.
//! - Refused at setup, each `InvalidConfig` naming its key: what
//!   `[gradient]` beside `[caspt2]` does not take, and the properties
//!   CASPT2 has not.

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, Run, run};

use crate::common;

const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";

/// Water in cc-pVDZ, `molecule` among `[molecule]`'s keys and `tables`
/// after `[eri]`, planned and budgeted dry.
fn dry(molecule: &str, tables: &str) -> Result<Run> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The plan holds `caspt2_response` in the energy step's place, before the
/// CASSCF's derivative steps, at every key the gradient takes.
#[test]
fn the_gradient_beside_caspt2_plans_caspt2_response_and_the_derivative_pass() {
    let doublet = "charge = 1\nmultiplicity = 2\n";
    for (molecule, tables) in [
        ("", format!("{CASSCF}[caspt2]\n[gradient]\n")),
        (
            "",
            format!("{CASSCF}[caspt2]\nfrozen_core = true\nshift = 0.2\n[gradient]\n"),
        ),
        (
            "",
            format!(
                "{CASSCF}[caspt2]\nimaginary_shift = 0.1\n[gradient]\nterms = true\n\
                 [caspt2_response]\nsymmetry_gate = false\n"
            ),
        ),
        (
            doublet,
            "[casscf]\nncas = 4\nnelecas = 3\n[caspt2]\n[gradient]\n".to_owned(),
        ),
        (
            "",
            format!("{CASSCF}nroots = 2\n[caspt2]\n[gradient]\nroot = 1\n"),
        ),
        (
            "",
            format!("{CASSCF}nroots = 2\nweights = [0.7, 0.3]\n[caspt2]\n[gradient]\n"),
        ),
        (
            "",
            format!(
                "{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[caspt2]\n\
                 frozen_core = true\n[gradient]\nroot = 1\n"
            ),
        ),
    ] {
        let run = dry(molecule, &tables).unwrap();
        let steps: Vec<&str> = (run.plan.edges().into_iter())
            .map(|(name, _)| name)
            .collect();
        let response = [
            "casscf",
            "caspt2_response",
            "df_gradient",
            "densities",
            "one_electron_gradient",
            "gradient",
        ];
        for step in response {
            assert!(steps.contains(&step), "{tables}{step}: {steps:?}");
        }
        for step in ["caspt2", "casscf_response", "nevpt2_response"] {
            assert!(!steps.contains(&step), "{tables}{step}: {steps:?}");
        }
    }
}

/// The bytes `caspt2_response` declares, device and pinned, with `keys`
/// after `[caspt2]` and `response` after its own table.
fn declared(keys: &str, response: &str) -> [u64; 2] {
    let tables = format!("{CASSCF}[caspt2]\n{keys}[gradient]\n[caspt2_response]\n{response}");
    let run = dry("", &tables).unwrap();
    let regions = run.plan.bus().ledger().regions();
    [Kind::Device, Kind::Pinned].map(|kind| {
        (regions.iter())
            .filter(|r| r.step == "caspt2_response" && r.kind == kind)
            .map(|r| r.bytes)
            .sum()
    })
}

/// `symmetry_gate = false` declares less device scratch for the step than
/// the gate on, and no more pinned.
#[test]
fn with_the_gate_off_the_step_declares_less_scratch() {
    let (on, off) = (declared("", ""), declared("", "symmetry_gate = false\n"));
    println!("device and pinned bytes: on {on:?}, off {off:?}");
    assert!(off[0] < on[0] && off[1] <= on[1], "on {on:?}, off {off:?}");
}

/// The walk's scratch is the correlated frame's: with O's 1s frozen the
/// step declares less device scratch than all-electron, and no more pinned.
#[test]
fn a_frozen_core_declares_the_correlated_frames_scratch() {
    let (all, frozen) = (declared("", ""), declared("frozen_core = true\n", ""));
    println!("device and pinned bytes: all-electron {all:?}, frozen {frozen:?}");
    assert!(
        frozen[0] < all[0] && frozen[1] <= all[1],
        "all-electron {all:?}, frozen {frozen:?}"
    );
}

/// Each combination CASPT2 has no gradient or property for, refused when
/// the config is read, naming its keys.
#[test]
fn each_refusal_names_its_key() {
    let gradient = |reference: &str, keys: &str| format!("{reference}[caspt2]\n{keys}[gradient]\n");
    let sa2 = format!("{CASSCF}nroots = 2\n");
    let ras = "ras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n";
    for (tables, names) in [
        (gradient(CASSCF, "ipea = 0.25\n"), ["[caspt2]", "ipea"]),
        (
            gradient("[casci]\nncas = 4\nnelecas = 4\n", ""),
            ["[caspt2]", "[casci]"],
        ),
        (
            gradient(&format!("[rasscf]\n{ras}"), ""),
            ["[gradient]", "[rasscf]"],
        ),
        (
            gradient(&format!("[rasci]\n{ras}"), ""),
            ["[gradient]", "[rasci]"],
        ),
        (
            format!("{}root = 2\n", gradient(&sa2, "")),
            ["[gradient] root", "roots"],
        ),
        (
            gradient(&sa2, "multistate = \"xms\"\n"),
            ["[caspt2]", "multistate"],
        ),
        (
            format!("{}root = 1\n", gradient(CASSCF, "")),
            ["[gradient] root", "roots"],
        ),
        (
            format!("{}roots = [0, 1]\n", gradient(&sa2, "")),
            ["[gradient] roots", "[nevpt2] quasi_degenerate"],
        ),
        (
            format!("{}[caspt2_response]\nload = true\n", gradient(CASSCF, "")),
            ["[caspt2_response] load", "[casscf] load"],
        ),
        (
            format!("{CASSCF}[caspt2]\n[hessian]\n"),
            ["[hessian]", "caspt2"],
        ),
        (
            format!("{CASSCF}[caspt2]\n[cubic]\n"),
            ["[cubic]", "caspt2"],
        ),
        (
            format!("{sa2}[caspt2]\n[nac]\nstates = [0, 1]\n"),
            ["[nac]", "caspt2"],
        ),
    ] {
        let Err(error) = dry("", &tables) else {
            panic!("{tables} is refused");
        };
        println!("{tables}{error}\n");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}
