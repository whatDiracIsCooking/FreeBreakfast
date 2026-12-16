//! `[casscf]` with `[gradient]` on a card (tier 4): cases of `fb-mcscf`'s
//! `casscf_gradient.json` through [`fb_steps::run`], the chain from the
//! DF-RHF or DF-ROHF over the fixture's geometry, cc-pVDZ and
//! cc-pVDZ-JKFIT to the CASSCF and its gradient's two steps, against
//! PySCF's `df.grad.casscf` over the same aux set and the tree's basis
//! JSON. The SCF is loaded from the geometry's committed run directory,
//! and the CASSCF too where it holds one at the case's active space and
//! roots (`common::loaded`; `docs/testing.md`, "The steps' tests"), which
//! is H₂CO's, converged tighter than the cases ask. H₂O's CAS(4,4) is
//! not held: its case is the one reader, and a directory's guard costs
//! more card time than the CASSCF it would save.
//!
//! **The bars, by analysis, one run** (`docs/casscf_gradient.md`, "The
//! bars").
//! - **Every term and the total to 1e-8 hartree/bohr**, the densities'
//!   bar: the gradient is first order in the CASSCF's ‖g‖, held under
//!   [`CONV_TOL_GRAD`] by `[casscf] conv_tol_grad`, and in the CI's
//!   residual; PySCF's reference is polished to ‖g‖ < 1e-10. The start is
//!   the SCF, at tight `[scf]` tolerances; the converged CASSCF does not
//!   depend on it, only on the stationary point it reaches, which the
//!   energy against the reference's (second order in ‖g‖, to 1e-9)
//!   checks first, a loaded CASSCF's as a computed one's.
//! - **The total's sum over atoms under 1e-9 per component**: translation
//!   invariance, up to the same residuals.
//!
//! H₂O CAS(4,4) from the RHF over `active` [2, 3, 5, 6] is the fast case;
//! CH₂'s triplet CAS(6,6) from the ROHF, frontier, is a slow one, which
//! returns at once under `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`,
//! "Slow cases").
//!
//! **A state average's root** (`casscf_response` before the two steps):
//! - **H₂CO SA-2 CAS(4,3) [0.5, 0.5]** from the RHF, frontier, root 0 and
//!   root 1, every term and the total against `df.grad.sacasscf` to 1e-8
//!   hartree/bohr, the state-specific bar: the Z-vector's 1e-10 is under
//!   it.
//! - **The stretched water** (`casscf_stretched.json`, 6-31G CAS(4,4) at
//!   (0.5, 0.3, 0.2)), started from the fixture's orbitals and CI through
//!   `[casscf] start = "input"`, root 1, the total against the fixture's
//!   exact gradient to 1e-8: the run re-converges the CASSCF to its own
//!   `conv_tol_grad`, so the fixture's 1e-9 of the densities loosens to
//!   the loop's first-order bar. Θ is in it at unequal weights. Slow.
//! - Each run's Z-vector true residual under `[casscf]
//!   response_tolerance`, the default 1e-10.
//!
//! **A saddle of the averaged energy is refused**: water's SA-2 at (0.7,
//! 0.3) over `active` [2, 3, 5, 6] converges to a stationary point whose
//! H̃ has a negative direction, and `casscf_response`'s probe column
//! refuses it, naming its `p·Ap` (`docs/casscf_gradient.md`, "The
//! state-averaged Lagrangian"); the default active orbitals reach a
//! minimum, which `examples.rs`' `casscf_sa_gradient_example` runs.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::fast_tests;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, run};

/// Every term and the total, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The total's sum over atoms, each component.
const TRANSLATION_BAR: f64 = 1e-9;
/// The root's energy against the reference's, hartree: second order in ‖g‖.
const ENERGY_BAR: f64 = 1e-9;
/// `[casscf] conv_tol_grad`: the gradient is first order in it.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The terms in the reference's names and the step's order.
const TERMS: [&str; 5] = [
    "kinetic",
    "potential",
    "overlap",
    "two_electron",
    "nuclear_repulsion",
];

/// The Z-vector's default bound on its true residual, `[casscf]
/// response_tolerance`.
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// The stretched water's total against the fixture's, hartree/bohr.
const STRETCHED_BAR: f64 = 1e-8;

/// `fb-mcscf`'s test data file `file`, parsed.
fn fixture(file: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(file);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `fb-mcscf`'s `casscf_gradient.json` case `name`, at `weights`.
fn case_at(name: &str, weights: &serde_json::Value) -> serde_json::Value {
    let json = fixture("casscf_gradient.json");
    let case = json["cases"].as_array().unwrap().iter();
    let case = case.clone().find(|c| c["name"] == name).expect("the case");
    assert_eq!(case["aux_basis"]["name"], "cc-pVDZ-JKFIT", "{name}");
    assert_eq!(&case["weights"], weights, "{name}");
    case.clone()
}

/// `fb-mcscf`'s `casscf_gradient.json` case `name`, of one root.
fn case(name: &str) -> serde_json::Value {
    case_at(name, &serde_json::json!([1.0]))
}

/// An `n_atom × 3` array of rows, flattened at `3 A + k`.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().unwrap().iter())
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// `name`'s run over the fixture `fixture` and every check of the
/// module's list: the SCF loaded from its run directory, and the CASSCF
/// too where the directory holds it.
fn matches_pyscf(name: &str, fixture: &str) {
    let case = case(name);
    let active: Vec<String> = (case["active"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let tables = format!(
        "[casscf]\nncas = {}\nnelecas = {}\nactive = [{}]\nconv_tol = 1e-12\nconv_tol_grad = \
         {CONV_TOL_GRAD:e}\n[gradient]\nterms = true\n",
        case["ncas"],
        case["nelecas"],
        active.join(", "),
    );
    let config = common::loaded(fixture, &tables);
    let held = common::runs().join(fixture).join("casscf.json").is_file();
    assert_eq!(
        config.options::<CasscfStep>().load,
        held,
        "{name}: the CASSCF loaded"
    );
    let ran = run(config, Backing::Real).expect("the chain runs");
    assert!(ran.loaded("scf"), "{name}: the SCF loaded");
    assert_eq!(ran.loaded("casscf"), held, "{name}: the CASSCF loaded");
    let out = ran.plan.output(Gradient::<Casscf>(PhantomData));
    let casscf = out.casscf().expect("the CASSCF's record");
    let root = &case["roots"][0];
    let energy = root["energy"].as_f64().unwrap();
    let miss = (casscf.energy() - energy).abs();
    println!(
        "{name}: E = {:.12}, |dE| = {miss:.1e}, |g| = {:.1e}",
        casscf.energy(),
        casscf.gradient_norm()
    );
    assert!(miss <= ENERGY_BAR, "{name}: |dE| = {miss:e}");
    assert!(casscf.gradient_norm() < CONV_TOL_GRAD, "{name}: |g|");
    let terms: Vec<(&str, &[f64])> = out.terms().collect();
    assert_eq!(terms.len(), TERMS.len(), "{name}: the terms apart");
    let named = (terms.iter().map(|(n, t)| (*n, *t))).chain([("total", out.total())]);
    for (term, got) in named {
        let want = match term {
            "total" => rows(&root["total"]),
            _ => rows(&root["parts"][term]),
        };
        let worst = (got.iter().zip(&want))
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f64, f64::max);
        let size = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!("{name}: {term:17} off {worst:.2e} (max |g| {size:.2e})");
        assert!(worst <= TERM_BAR, "{name}: {term} is off by {worst:e}");
    }
    let total = out.total();
    for k in 0..3 {
        let sum: f64 = total.iter().skip(k).step_by(3).sum();
        println!("{name}: the total's sum over atoms, component {k}: {sum:.2e}");
        assert!(sum.abs() <= TRANSLATION_BAR, "{name}: translation {k}");
    }
    assert_eq!(
        terms.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        TERMS,
        "{name}: the terms' names"
    );
}

/// H₂O CAS(4,4) cc-pVDZ from the RHF: every term, the total and its sum
/// over atoms at the bars.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2o_gradient_matches_pyscfs_df_casscf() {
    matches_pyscf("h2o_ccpvdz", "h2o_ccpvdz");
}

/// CH₂'s triplet CAS(6,6) cc-pVDZ from the ROHF, the multiplicity refusal
/// of the SCF's gradient not applying: the total and the sum over atoms at
/// the bars. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplet_from_the_rohf_matches_pyscfs_df_casscf() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    matches_pyscf("ch2_ccpvdz_rohf", "ch2_ccpvdz");
}

/// The largest |a_i − b_i|.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// `config`'s run at `[gradient] root = root`, its root's energy against
/// `energy`, its Z-vector's residual against [`RESPONSE_TOLERANCE`] and
/// each of `want` (a term's name or `total`, and its rows) at `bar`.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals, the start the reference took; the formaldehyde's
// caller builds its config through `common::loaded`.
fn state_average(
    name: &str,
    mut config: Config,
    root: usize,
    energy: f64,
    want: &[(&str, Vec<f64>)],
    bar: f64,
) {
    config
        .set_table("gradient", &format!("terms = true\nroot = {root}\n"))
        .unwrap();
    config.output = None;
    let load = config.options::<CasscfStep>().load;
    let ran = run(config, Backing::Real).expect("the chain runs");
    assert_eq!(
        ran.loaded("casscf"),
        load,
        "{name} root {root}: the CASSCF loaded"
    );
    let out = ran.plan.output(Gradient::<Casscf>(PhantomData));
    let casscf = out.casscf().expect("the CASSCF's record");
    let miss = (casscf.energy() - energy).abs();
    let (residual, products) = casscf.response().expect("a state average's Z-vector");
    println!(
        "{name} root {root}: E = {:.12}, |dE| = {miss:.1e}, |g| = {:.1e}, Z-vector residual \
         {residual:.1e} in {products} products",
        casscf.energy(),
        casscf.gradient_norm()
    );
    assert!(miss <= ENERGY_BAR, "{name} root {root}: |dE| = {miss:e}");
    assert!(
        residual <= RESPONSE_TOLERANCE,
        "{name} root {root}: the residual"
    );
    let terms: Vec<(&str, &[f64])> = out.terms().chain([("total", out.total())]).collect();
    for (term, rows) in want {
        let got = terms.iter().find(|(n, _)| n == term).expect("the term").1;
        let worst = off(got, rows);
        let size = rows.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!("{name} root {root}: {term:17} off {worst:.2e} (max |g| {size:.2e})");
        assert!(
            worst <= bar,
            "{name} root {root}: {term} is off by {worst:e}"
        );
    }
}

/// H₂CO SA-2 CAS(4,3) [0.5, 0.5] cc-pVDZ from the RHF, frontier: root 0's
/// and root 1's every term and total against PySCF's `df.grad.sacasscf`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_roots_match_pyscfs_sacasscf() {
    let name = "h2co_ccpvdz_sa2";
    let case = case_at(name, &serde_json::json!([0.5, 0.5]));
    for root in 0..2 {
        let tables = format!(
            "[casscf]\nncas = {}\nnelecas = {}\nnroots = 2\nconv_tol = 1e-12\nconv_tol_grad = \
             {CONV_TOL_GRAD:e}\n[gradient]\n",
            case["ncas"], case["nelecas"],
        );
        let config = common::loaded(name, &tables);
        assert!(
            config.options::<CasscfStep>().load,
            "{name}: the CASSCF loaded"
        );
        let r = &case["roots"][root];
        let want: Vec<(&str, Vec<f64>)> = (TERMS.iter())
            .map(|t| (*t, rows(&r["parts"][t])))
            .chain([("total", rows(&r["total"]))])
            .collect();
        let energy = case["energies"][root].as_f64().unwrap();
        state_average(name, config, root, energy, &want, TERM_BAR);
    }
}

/// The stretched water at (0.5, 0.3, 0.2), from the fixture's orbitals,
/// in the tree's AO order, and CI through `[casscf] start = "input"`: root
/// 1's total against the fixture's exact gradient. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stretched_water_root_matches_the_fixture() {
    // FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
    // fixture's orbitals and CI, the start the reference took.
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let name = "h2o_631g_sa3_unequal";
    let json = fixture("casscf_stretched.json");
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    assert_eq!(case["weights"], serde_json::json!([0.5, 0.3, 0.2]));
    let reference = serde_json::json!({
        "name": name,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_sa_gradient_");
    // The start: C's rows in the tree's AO order, which keeps the BSE
    // document's shells, PySCF's sorted by l on each atom (6-31G O: 1s 2s
    // 2p 3s 3p here, 1s 2s 3s 2p 3p there); the CI as it is.
    let read = |key: &str| {
        let file = case["arrays"][key].as_str().unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../mcscf/gpu/tests/data")
            .join(file);
        fb_io::npy::read_npy(&path).unwrap()
    };
    let (c, ci) = (read("c"), read("ci"));
    let n = c.shape[0];
    let tree = [0, 1, 3, 4, 5, 2, 6, 7, 8, 9, 10, 11, 12];
    assert_eq!(n, tree.len(), "6-31G water's AOs");
    let mut start = vec![0.0; n * n];
    for (to, &from) in tree.iter().enumerate() {
        for k in 0..n {
            start[to + n * k] = c.data[from + n * k];
        }
    }
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("casscf_sa_gradient_stretched");
    std::fs::create_dir_all(&input).unwrap();
    fb_io::npy::write_npy(&input.join("casscf_orbitals.npy"), &[n, n], &start).unwrap();
    fb_io::npy::write_npy(&input.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    config.input = Some(input);
    let casscf = format!(
        "ncas = 4\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\nstart = \"input\"\n\
         conv_tol = 1e-12\nconv_tol_grad = {CONV_TOL_GRAD:e}\n"
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    let root = 1;
    let want = [("total", rows(&case["roots"][root]["gradient"]))];
    let energy = case["energies"][root].as_f64().unwrap();
    state_average(name, config, root, energy, &want, STRETCHED_BAR);
}

/// Water's SA-2 CAS(4,4) at (0.7, 0.3) over `active` [2, 3, 5, 6], from
/// the RHF: the CASSCF converges to a saddle point of the averaged energy
/// (#3404), and `[gradient]` is refused by `casscf_response`'s probe
/// column, a `Divergence` naming its `p·Ap`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_saddle_of_the_state_average_is_refused_naming_p_ap() {
    // FULL CHAIN: the refusal is the response's, after the run's own
    // CASSCF reaches the saddle: where the CASSCF converges is the subject.
    let mut config = common::chain_with(
        "h2o.xyz",
        "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\nnroots = 2\n\
         weights = [0.7, 0.3]\nconv_tol_grad = 1e-8\n[gradient]\nroot = 1\n",
    );
    config.output = None;
    let Err(e) = run(config, Backing::Real) else {
        panic!("the saddle's gradient ran");
    };
    println!("refused: {}", e.message);
    assert_eq!(e.kind, ErrorKind::Divergence, "{}", e.message);
    assert!(
        e.message.contains("probe column") && e.message.contains("p·Ap"),
        "{}",
        e.message
    );
}
