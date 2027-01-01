//! `[gradient]` beside `[caspt2]` with no device (tier 3,
//! `docs/caspt2_gradient.md`, "Steps", "Config"): the plan, and the
//! config's refusals, each an `Error` value from setup.
//!
//! - Water's one-root CAS(4,4) plans `casscf`, `caspt2_response` and the
//!   CASSCF's derivative steps, and neither the `caspt2` energy step nor
//!   `casscf_response`, and budgets dry: every electron, with the core
//!   frozen, at either shift, with the symmetry gate off, and the water
//!   cation's CAS(3,4); a root of two at equal, fixed and dynamic
//!   weights; one XMS state, at equal and dynamic ones, and two at
//!   fixed; and the XDW's and RMS's the same.
//! - A coupling's plan beside two XMS states, alone and with `[gradient]`.
//! - The step declares less scratch with the gate off, and with the core
//!   frozen.
//! - Refused at setup, each `InvalidConfig` naming its key: what
//!   `[gradient]` and `[nac]` beside `[caspt2]` do not take, and the properties
//!   CASPT2 has not; and `[gradient] load` of the other kind of state's
//!   record.

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, Run, run};

use crate::common;

const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";
const XMS: &str = "multistate = \"xms\"\n";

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
            doublet,
            "[casscf]\nncas = 4\nnelecas = 5\nnroots = 3\n[caspt2]\nmultistate = \"xms\"\n\
             [gradient]\nroots = [0, 1, 2]\n"
                .to_owned(),
        ),
        (
            "",
            format!("{CASSCF}nroots = 2\n[caspt2]\n[gradient]\nroot = 1\n"),
        ),
        (
            doublet,
            "[casscf]\nncas = 4\nnelecas = 5\nnroots = 3\n[caspt2]\nmultistate = \"rms\"\n\
             [gradient]\nroots = [0, 1, 2]\n"
                .to_owned(),
        ),
        (
            "",
            format!(
                "{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[caspt2]\n\
                 multistate = \"xdw\"\nzeta = 5.0\n[gradient]\nroot = 1\n"
            ),
        ),
        (
            "",
            format!(
                "{CASSCF}nroots = 2\nweights = [0.7, 0.3]\n[caspt2]\nmultistate = \"xdw\"\n\
                 frozen_core = true\nshift = 0.2\n[gradient]\nroots = [1, 0]\n"
            ),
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
        (
            "",
            format!("{CASSCF}nroots = 2\n[caspt2]\nmultistate = \"xms\"\n[gradient]\nroot = 1\n"),
        ),
        (
            "",
            format!(
                "{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[caspt2]\n\
                 multistate = \"xms\"\n[gradient]\nroot = 1\n"
            ),
        ),
        (
            "",
            format!(
                "{CASSCF}nroots = 2\nweights = [0.7, 0.3]\n[caspt2]\nmultistate = \"xms\"\n\
                 frozen_core = true\nshift = 0.2\n[gradient]\nroots = [1, 0]\n"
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

/// `[nac]` beside XMS plans `caspt2_response`, the passes and `nac`, and
/// budgets dry: folded and with its pieces, at unequal and dynamic
/// weights, and beside
/// `[gradient]`, whose steps one plan then holds too; the `caspt2` energy
/// step in none.
#[test]
fn the_coupling_plans_caspt2_response_the_passes_and_nac() {
    let sa2 = format!("{CASSCF}nroots = 2\n");
    let nac = "[nac]\nstates = [1, 0]\n";
    for (tables, gradient) in [
        (format!("{sa2}[caspt2]\n{XMS}{nac}"), false),
        (
            format!("{sa2}weights = [0.7, 0.3]\n[caspt2]\n{XMS}{nac}pieces = true\n"),
            false,
        ),
        (
            format!("{sa2}[caspt2]\n{XMS}{nac}[gradient]\nroot = 1\n"),
            true,
        ),
        (
            format!("{sa2}dynamic_weights_beta = 3.0\n[caspt2]\n{XMS}{nac}"),
            false,
        ),
        (
            format!(
                "{sa2}dynamic_weights_beta = 3.0\n[caspt2]\n{XMS}{nac}pieces = true\n\
                 [gradient]\nroot = 1\n"
            ),
            true,
        ),
        (
            format!("{sa2}[caspt2]\n{XMS}{nac}pieces = true\n[gradient]\nroots = [1, 0]\n"),
            true,
        ),
    ] {
        let run = dry("", &tables).unwrap();
        let steps: Vec<&str> = (run.plan.edges().into_iter())
            .map(|(name, _)| name)
            .collect();
        for step in ["casscf", "caspt2_response", "df_gradient", "nac"] {
            assert!(steps.contains(&step), "{tables}{step}: {steps:?}");
        }
        for step in ["densities", "one_electron_gradient", "gradient"] {
            assert_eq!(steps.contains(&step), gradient, "{tables}{step}: {steps:?}");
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

/// Each of `cases`' tables refused when the config is read, naming its
/// names.
fn refused<const N: usize>(cases: [(String, [&str; 2]); N]) {
    for (tables, names) in cases {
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

/// Each combination CASPT2 has no gradient or property for, refused when
/// the config is read, naming its keys.
#[test]
fn each_refusal_names_its_key() {
    let gradient = |reference: &str, keys: &str| format!("{reference}[caspt2]\n{keys}[gradient]\n");
    let sa2 = format!("{CASSCF}nroots = 2\n");
    let ras = "ras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n";
    refused([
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
            format!("{}root = 1\n", gradient(CASSCF, "")),
            ["[gradient] root", "roots"],
        ),
        (
            format!("{}roots = [0, 1]\n", gradient(&sa2, "")),
            ["[gradient] roots", "[caspt2] multistate"],
        ),
        (
            format!(
                "{}roots = [0, 1]\n",
                gradient(
                    &format!("{sa2}dynamic_weights_beta = 3.0\n"),
                    "multistate = \"xms\"\n"
                )
            ),
            ["[gradient] roots", "dynamic_weights_beta"],
        ),
        (
            format!(
                "{}[nac]\nstates = [0, 1]\n",
                gradient(&sa2, "multistate = \"xdw\"\n")
            ),
            ["[nac]", "[caspt2] multistate = \"xdw\""],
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
    ]);
}

/// As [`each_refusal_names_its_key`], of `[nac]`.
#[test]
fn each_refusal_of_a_coupling_names_its_key() {
    let nac = |reference: &str, keys: &str, states: &str| {
        format!("{reference}[caspt2]\n{keys}[nac]\nstates = {states}\n")
    };
    let sa2 = format!("{CASSCF}nroots = 2\n");
    let ras = "ras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n";
    refused([
        (nac(&sa2, "", "[0, 1]"), ["[nac]", "multistate = \"none\""]),
        (
            nac(&sa2, "multistate = \"xdw\"\n", "[0, 1]"),
            [
                "[nac]",
                "[caspt2] multistate = \"xdw\": its states' coupling is not built (#7817)",
            ],
        ),
        (
            nac(
                &format!("{sa2}dynamic_weights_beta = 3.0\n"),
                "multistate = \"xdw\"\n",
                "[0, 1]",
            ),
            ["[caspt2] multistate = \"xdw\"", "#7817"],
        ),
        (
            nac(&sa2, "multistate = \"rms\"\n", "[0, 1]"),
            [
                "[nac]",
                "[caspt2] multistate = \"rms\": its states' coupling is not built (#7817)",
            ],
        ),
        (
            nac(&sa2, &format!("{XMS}ipea = 0.25\n"), "[0, 1]"),
            ["[nac]", "ipea"],
        ),
        (
            nac(&sa2, &format!("{XMS}frozen_core = true\n"), "[0, 1]"),
            ["[nac]", "frozen_core"],
        ),
        (
            nac(
                "[casci]\nncas = 4\nnelecas = 4\nnroots = 2\n",
                XMS,
                "[0, 1]",
            ),
            ["[nac]", "[casci]"],
        ),
        (
            nac(&format!("[rasscf]\n{ras}nroots = 2\n"), XMS, "[0, 1]"),
            ["[nac]", "[rasscf]"],
        ),
        (
            nac(&format!("[rasci]\n{ras}nroots = 2\n"), XMS, "[0, 1]"),
            ["[nac]", "[rasci]"],
        ),
        (format!("{sa2}[caspt2]\n{XMS}[nac]\n"), ["[nac]", "states"]),
        (nac(&sa2, XMS, "[1, 1]"), ["[nac] states", "[1, 1]"]),
        (nac(&sa2, XMS, "[0, 2]"), ["[nac] states", "[caspt2]"]),
    ]);
}

/// `[gradient] load` of a root's record under `multistate = "xms"`, of a
/// state's without it, or of an XDW state's under another form or ζ is
/// refused at setup, naming the file and the key: each holds the same
/// `root` and the same count of roots.
#[test]
fn a_gradient_of_the_other_kind_of_state_is_not_loaded() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("caspt2_gradient_kinds");
    std::fs::create_dir_all(&dir).unwrap();
    fb_io::npy::write_npy(&dir.join("gradient.npy"), &[3, 3], &[0.0; 9]).unwrap();
    let one = r#""energy": -76.1, "gradient_norm": 1e-10, "root": 0, "weights": [0.5, 0.5],
        "e_casscf": -76.0, "e2": -0.1, "frozen_core": 0, "shift": 0.0, "imaginary_shift": 0.0,
        "max_zc": 0.0, "min_inactive_gap": 1.0, "asymmetry": [0, 0, 0, 0, 0, 0],
        "dropped": [0, 0, 0, 0, 0, 0, 0, 0]"#;
    let state = format!(r#"{one}, "multistate": "xms", "state": 0, "eigenvalues": [-76.1, -75.9]"#);
    let xdw = format!("{}, \"zeta\": 5.0", state.replace("xms", "xdw"));
    for (record, form, loads) in [
        (one, "\"none\"", true),
        (one, "\"xms\"", false),
        (&state, "\"xms\"", true),
        (&state, "\"none\"", false),
        (&xdw, "\"xdw\"\nzeta = 5.0", true),
        (&xdw, "\"xdw\"", false),
        (&xdw, "\"rms\"", false),
    ] {
        std::fs::write(dir.join("gradient.json"), format!("{{{record}}}")).unwrap();
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{CASSCF}nroots = 2\n\
             [caspt2]\nmultistate = {form}\n[gradient]\nload = true\n"
        );
        let mut config = Config::parse(&text, &common::geometry("")).unwrap();
        (config.input, config.output) = (Some(dir.clone()), None);
        let Err(error) = run(config, Backing::Dry) else {
            assert!(loads, "{form}: {record}");
            continue;
        };
        println!("{form}: {error}");
        assert!(!loads, "{form}: {error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in ["[gradient] load", "gradient.json", "[caspt2] multistate"] {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}
