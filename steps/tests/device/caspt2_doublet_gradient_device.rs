//! `[gradient]` beside `[caspt2]` over an open shell on a card (tier 4,
//! `docs/caspt2_gradient.md`, "Open shells"), from the config on the skew
//! water cation, a doublet: CAS(5,4) at N_α = 3, N_β = 2, STO-3G /
//! cc-pVDZ-JKFIT, from its DF-ROHF. State-specific over one root,
//! unshifted, and XMS over the three lowest doublets at equal weights and
//! the real shift of 0.2. The Lagrangian's own numbers are `fb-mrpt`'s
//! (`mrpt/gpu/tests/device/caspt2_xms_lagrangian_device.rs`).
//!
//! **The bars** are [`super::caspt2_gradient_device`]'s, against the
//! committed differences of the energy, and **each CASSCF root the
//! reference's within 1e-8 hartree**, held first: a second CASSCF solution
//! lies within 1e-4 hartree of the reference's, and its gradient is
//! another.

use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2ResponseStep, Caspt2Step, Casscf, CasscfStep, Config, Gradient, Run, run};
use serde_json::Value;

use super::caspt2_gradient_device::{an_example_holds, document, hold, reference};
use super::caspt2_xms_gradient_device::hold_states;
use crate::common;

/// The one-root references, and the three lowest doublets'.
const ONE: &str = "caspt2_gradient_dw/h2o_skew_cation_sto3g";
const THREE: &str = "caspt2_gradient_dw/h2o_skew_cation_sto3g_sa3";

/// `file`'s molecule over `nroots` roots at its reference's tolerances,
/// `tables` from `[caspt2]` on.
pub(super) fn config(file: &str, nroots: usize, tables: &[(&str, &str)]) -> Config {
    let mut case = document(file);
    case["name"] = case["molecule"].take();
    let mut config = common::reference_config(&case, "caspt2_doublet_gradient_");
    let casscf = format!(
        "ncas = 4\nnelecas = 5\nnroots = {nroots}\nconv_tol = 1e-13\nconv_tol_grad = 1e-11\n\
         max_cycle = 200\n"
    );
    let eri = "aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n";
    let scf = "energy_tolerance = 1e-13\ncommutator_tolerance = 1e-11\nmax_iterations = 200\n";
    for (table, keys) in [("eri", eri), ("scf", scf), ("casscf", &casscf)]
        .iter()
        .chain(tables)
    {
        config.set_table(table, keys).expect("the table");
    }
    config
}

/// The energies' run of `config`, its CASSCF's roots `file`'s within 1e-8
/// hartree: the solution the reference differences.
fn at_the_references_solution(file: &str, config: Config) -> Run {
    let ran = run(config, Backing::Real).expect("the energy's run");
    let want: Vec<f64> = (document(file)["casscf"]["energies"].as_array())
        .expect("the CASSCF's roots")
        .iter()
        .map(|e| e.as_f64().expect("a root's energy"))
        .collect();
    let miss = max_abs_diff(ran.plan.output(CasscfStep).energies(), &want);
    println!("the CASSCF's roots: |d| {miss:.1e} of the reference's");
    assert!(miss <= 1e-8, "another CASSCF solution: |d| = {miss:e}");
    ran
}

/// The one-root doublet, state-specific and unshifted.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: its subject is the open shell from the ROHF to the gradient.
fn the_doublets_gradient_is_the_reference_and_its_energy_is_caspt2s() {
    let started = std::time::Instant::now();
    let alone = at_the_references_solution(ONE, config(ONE, 1, &[("caspt2", "")]));
    let want = alone.plan.output(Caspt2Step).results()[0].total;
    let gradient = config(ONE, 1, &[("caspt2", ""), ("gradient", "")]);
    let tolerance = gradient.options::<CasscfStep>().response_tolerance;
    let ran = run(gradient, Backing::Real).expect("the gradient's run");

    let step = Gradient::<Casscf>(std::marker::PhantomData);
    let gradient = ran.plan.output(step);
    let energy = gradient.casscf().expect("the CASSCF's record").energy(0);
    let reference = reference(ONE, "ss");
    let golden = reference["energies"][0].as_f64().expect("its energy");
    let (miss, apart) = ((energy - golden).abs(), (energy - want).abs());
    println!("E {energy:.12}: |d| {miss:.1e} of the reference's, {apart:.1e} of [caspt2]'s");
    assert!(miss <= 1e-8, "|d| = {miss:e}");
    assert!(apart <= 1e-10, "|d| = {apart:e}");
    hold(gradient.total(), &reference, 0);

    let response = ran.plan.output(Caspt2ResponseStep);
    let report = response.report(0);
    println!("{report:?}");
    assert!(report.residual <= tolerance && report.products > 0);
    assert!(report.solves.iter().all(|r| *r <= 1e-10), "{report:?}");
    assert!(report.asymmetry.iter().all(|b| *b < 1e-8), "{report:?}");
    println!("one root: {:.2} s", started.elapsed().as_secs_f64());
}

/// Every XMS state of the three doublets, from one plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: its subject is the open shell from the ROHF to the gradient.
fn each_of_three_doublets_xms_states_is_the_reference_and_its_energy_caspt2s() {
    let caspt2 = ("caspt2", "multistate = \"xms\"\nshift = 0.2\n");
    let alone = at_the_references_solution(THREE, config(THREE, 3, &[caspt2]));
    let gradients = config(THREE, 3, &[caspt2, ("gradient", "roots = [0, 1, 2]\n")]);
    hold_states(THREE, "xms", &alone, gradients, &[0, 1, 2]);
}

/// `examples/caspt2_doublet_gradient.toml`, as [`an_example_holds`] says,
/// against state 1's differences.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `each_of_three_doublets_xms_states_is_the_reference_and_its_energy_caspt2s`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn caspt2_doublet_gradient_example() {
    if fast_tests() {
        return;
    }
    let [response, record]: [Value; 2] =
        an_example_holds("caspt2_doublet_gradient", THREE, "xms", 1);
    for key in ["multistate", "state", "eigenvalues", "tau", "heff_gap"] {
        assert!(!record[key].is_null(), "{key}");
        assert_eq!(record[key], response[key], "{key}");
    }
    assert_eq!(record["state"], 1);
}
