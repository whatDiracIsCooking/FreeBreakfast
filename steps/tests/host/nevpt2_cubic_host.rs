//! `[cubic]` beside `[nevpt2]` with no device (tier 3,
//! `docs/nevpt2_cubic.md`, "Config"): the config's refusals, each an
//! `Error` value from setup at `[cubic]`'s line, naming its keys.
//!
//! - Refused, `InvalidConfig`: a `[casci]` reference; `frozen_core` other
//!   than `false` or 0; a state average's root without
//!   `quasi_degenerate`; `[cubic] root` other than 0 without it; with it a
//!   `root` past the QD states or other than a `[hessian] root` or
//!   `[gradient] root` beside it; the uniform perturbers.
//! - Past every refusal, a QD state's table is `Unsupported` at
//!   `[cubic]`'s line where not built: under PC, and at dynamic weights,
//!   naming eq. dw3's per-root products. Under SC at fixed ones, a pair of
//!   roots equal or not, it plans one root's steps and the pairs'.
//! - One root's SC and PC tables, a doublet's among them
//!   (`docs/nevpt2_cubic.md`, "Open shells"), plan the Hessian's steps, `df_cubic`,
//!   `nevpt2_cubic_skeleton`, `nevpt2_cubic_response` and the sum
//!   `cubic`, no `nevpt2` energy step, and `[casscf] response_tolerance` stays at the cubic's
//!   ceiling of 1e-10 unset, a set value kept (`docs/nevpt2_cubic.md`,
//!   "Steps", "The residuals"); PC's at the one floor, `[hessian]
//!   pc_floor`'s 1e-10 unset, a set value kept ("Config").

use fb_core::error_handling::{Error, ErrorKind};
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, HessianTable, run};

use crate::common;

/// One root's CAS(4,4) of water.
const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";
/// Its two roots' state average.
const SA2: &str = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
/// SC-NEVPT2 of one root.
const SC: &str = "[nevpt2]\ncontraction = \"sc\"\n";
/// PC-NEVPT2 of one root.
const PC: &str = "[nevpt2]\ncontraction = \"pc\"\n";
/// PC-QD-NEVPT2.
const QD: &str = "[nevpt2]\nquasi_degenerate = true\n";

/// The error of water's dry run in cc-pVDZ, `molecule` its `[molecule]`
/// table's further lines, with `tables` after `[eri]`, refused as `kind`
/// at the line `table`, naming each of `names`.
fn refused(molecule: &str, tables: &str, kind: ErrorKind, table: &str, names: &[&str]) -> Error {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let line = text.lines().position(|l| l == table).expect("the table") + 1;
    let mut config = Config::parse(&text, &common::geometry("")).expect("the config parses");
    config.output = None;
    let Err(error) = run(config, Backing::Dry) else {
        panic!("{tables} is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, kind, "{error}");
    let at = format!("config:{line}: ");
    assert!(error.message.starts_with(&at), "{at}: {error}");
    for name in names {
        assert!(error.message.contains(name), "{name}: {error}");
    }
    error
}

/// Each refusal of `[cubic]` beside `[nevpt2]` as the config is read,
/// `InvalidConfig` at `[cubic]`'s line naming its keys.
#[test]
fn each_refusal_names_its_keys_at_the_cubics_line() {
    let casci = "[casci]\nncas = 4\nnelecas = 4\n";
    let uniform = "[nevpt2]\nquasi_degenerate = true\nperturbers = \"uniform\"\n";
    let cases: [(String, &[&str]); 9] = [
        (format!("{casci}{SC}[cubic]\n"), &["[casci]", "[casscf]"]),
        (
            format!("{CASSCF}{SC}frozen_core = true\n[cubic]\n"),
            &["[nevpt2] frozen_core = true", "frozen_core = false"],
        ),
        (
            format!("{CASSCF}[nevpt2]\nfrozen_core = 1\n[cubic]\n"),
            &["[nevpt2] frozen_core = 1"],
        ),
        (
            format!("{SA2}{SC}[cubic]\n"),
            &["[casscf] nroots = 2", "quasi_degenerate"],
        ),
        (
            format!("{CASSCF}{SC}[cubic]\nroot = 1\n"),
            &["[cubic] root = 1", "quasi_degenerate"],
        ),
        (
            format!("{SA2}{QD}[cubic]\nroot = 2\n"),
            &["[cubic] root = 2", "past the last"],
        ),
        (
            format!("{SA2}{QD}[gradient]\nroot = 0\n[cubic]\nroot = 1\n"),
            &["[cubic] root = 1", "[gradient] root = 0"],
        ),
        (
            format!("{SA2}{QD}[hessian]\nroot = 1\n[cubic]\n"),
            &["[cubic] root = 0", "[hessian] root = 1"],
        ),
        (
            format!("{SA2}{uniform}[cubic]\n"),
            &["[nevpt2] perturbers = \"uniform\""],
        ),
    ];
    for (tables, names) in cases {
        refused("", &tables, ErrorKind::InvalidConfig, "[cubic]", names);
    }
}

/// Past every refusal a table not built reaches its `Unsupported` line:
/// a QD state's under PC, at equal weights as at unequal ones, and at
/// dynamic weights, naming eq. dw3's per-root products.
#[test]
fn a_valid_table_is_unsupported_until_its_steps_are_built() {
    let sc = "[nevpt2]\nquasi_degenerate = true\ncontraction = \"sc\"\n";
    let unequal = "weights = [0.6, 0.4]\n";
    let root = "[hessian]\nroot = 1\n[cubic]\nroot = 1\n";
    let cases: [(String, &[&str]); 3] = [
        (
            format!("{SA2}{unequal}{QD}{root}"),
            &["quasi_degenerate = true", "contraction = \"pc\"", "PC-QD"],
        ),
        (
            format!("{SA2}{QD}[cubic]\n"),
            &["contraction = \"pc\"", "PC-QD"],
        ),
        (
            format!("{SA2}dynamic_weights_beta = 3.0\n{sc}[cubic]\n"),
            &[
                "dynamic_weights_beta = 3",
                "a dynamically weighted QD state's cubic, eq. dw3's per-root products",
            ],
        ),
    ];
    for (tables, names) in cases {
        refused("", &tables, ErrorKind::Unsupported, "[cubic]", names);
    }
}

/// A QD state's SC cubic at unequal, equal and mixed weights plans one
/// root's steps with
/// `nevpt2_eigenvector_response` before them, the sum reading its pairs
/// and `nevpt2_hessian_response`'s; `[cubic] root` alone is the state of
/// every step, the plan's one `root`.
#[test]
fn a_qd_states_sc_cubic_plans_the_pairs_steps_too() {
    let sa3 = SA2.replace("nroots = 2", "nroots = 3");
    for average in [
        format!("{SA2}weights = [0.6, 0.4]\n"),
        SA2.to_owned(),
        format!("{sa3}weights = [0.4, 0.4, 0.2]\n"),
    ] {
        plans_the_pairs_steps(&average);
    }
}

/// [`a_qd_states_sc_cubic_plans_the_pairs_steps_too`] at the `[casscf]`
/// table `average`.
fn plans_the_pairs_steps(average: &str) {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{average}\
         [nevpt2]\nquasi_degenerate = true\ncontraction = \"sc\"\n[cubic]\nroot = 1\n"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    let run = run(config, Backing::Dry).expect("the plan");
    let edges = run.plan.edges();
    let reads = |step: &str| {
        let (_, reads) = (edges.iter().find(|(n, _)| *n == step)).expect("the step");
        reads.clone()
    };
    for read in [
        "df_cubic",
        "nevpt2_cubic_skeleton",
        "nevpt2_cubic_response",
        "nevpt2_hessian_response",
        "nevpt2_eigenvector_response",
    ] {
        assert!(reads("cubic").contains(&read), "{read}");
    }
    assert!(reads("nevpt2_cubic_response").contains(&"nevpt2_eigenvector_response"));
    let response = run.plan.output(fb_steps::Nevpt2CubicResponseStep);
    assert_eq!(response.parts().count(), 12, "a QD state's parts");
}

/// One root's SC and PC cubics plan their steps after the Hessian's, the
/// sum reading them, the response tolerance's ceiling and PC's floor (the
/// module's last item).
#[test]
fn one_roots_sc_and_pc_cubics_plan_their_steps_after_the_hessians() {
    let text = |casscf: &str, nevpt2: &str| {
        format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{casscf}{nevpt2}[cubic]\n"
        )
    };
    let doublet = |nevpt2: &str| {
        text("[casscf]\nncas = 4\nnelecas = 5\n", nevpt2).replace(
            "xyz = \"h2o.xyz\"\n",
            "xyz = \"h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n",
        )
    };
    for nevpt2 in [SC, PC] {
        plans_after_the_hessians(&text(CASSCF, nevpt2));
        plans_after_the_hessians(&doublet(nevpt2));
    }
    let set = format!("{CASSCF}response_tolerance = 1e-8\n");
    let config = Config::parse(&text(&set, SC), &common::geometry("")).unwrap();
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    assert_eq!(tolerance, 1e-8, "set: as given");
    let floor = |extra: &str| {
        let text = format!("{}{extra}", text(CASSCF, PC));
        HessianTable::floor(&Config::parse(&text, &common::geometry("")).unwrap())
    };
    assert_eq!(floor(""), 1e-10, "unset: [hessian] pc_floor's default");
    assert_eq!(floor("[hessian]\npc_floor = 1e-8\n"), 1e-8, "set: as given");
}

/// The dry plan of `text`: the steps of
/// [`one_roots_sc_and_pc_cubics_plan_their_steps_after_the_hessians`], the
/// cubic's reads, and the response tolerance at its ceiling.
fn plans_after_the_hessians(text: &str) {
    let mut config = Config::parse(text, &common::geometry("")).unwrap();
    config.output = None;
    let run = run(config, Backing::Dry).expect("the plan");
    let edges = run.plan.edges();
    let steps: Vec<&str> = edges.iter().map(|(n, _)| *n).collect();
    for step in [
        "nevpt2_response",
        "casscf_hessian_response",
        "nevpt2_hessian_response",
        "nevpt2_hessian_skeleton",
        "hessian",
        "df_cubic",
        "nevpt2_cubic_skeleton",
        "nevpt2_cubic_response",
        "cubic",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    for step in ["casscf_cubic_response", "nevpt2"] {
        assert!(!steps.contains(&step), "{step} not in {steps:?}");
    }
    let (_, reads) = (edges.iter().find(|(n, _)| *n == "cubic")).expect("the cubic");
    assert_eq!(
        reads,
        &[
            "casscf",
            "casscf_hessian_response",
            "nevpt2_hessian_response",
            "hessian",
            "df_cubic",
            "nevpt2_cubic_skeleton",
            "nevpt2_cubic_response"
        ]
    );
    let shared = fb_core_gpu::flow::Bus::shared(&**run.plan.bus());
    let tolerance = shared.config.options::<CasscfStep>().response_tolerance;
    assert_eq!(tolerance, 1e-10, "unset: the cubic's ceiling");
}
