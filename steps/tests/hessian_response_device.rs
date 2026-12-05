//! `hessian_response` on a card (tier 4): the CPHF's solutions U^x and the
//! response part of the DF-RHF Hessian against PySCF's
//! (`data/hessian_response_reference.py`: `df.hessian.rhf`'s total less
//! `partial_hess_elec` and `hess_nuc`, its CPHF column by column to 1e-12),
//! on a skew water and a skew formaldehyde (no symmetry to hide a sign) in
//! cc-pVDZ / cc-pVDZ-JKFIT. Each runs the chain to the SCF and the step,
//! the SCF loaded from the case's run directory under `tests/data/runs`,
//! converged to 1e-12 Eh and a commutator of 1e-10 (`common::loaded`), no
//! Schwarz screen, NaN-filled, under the allocation record
//! (`tests/common`).
//!
//! **The bars, one run, by analysis.**
//!
//! - **U within 1e-8** of PySCF's, element by element, each orbital's sign
//!   aligned to the reference's: both solves stop at a residual of 1e-10
//!   (`[hessian] tolerance`, PySCF's 1e-12), and an error in U is at most
//!   its residual over M's smallest eigenvalue, about the smallest
//!   `ε_a − ε_i` (0.5 to 0.6 hartree here), so 2e-10; the SCF's commutator
//!   of 1e-10 moves B, and so U, at first order by about as much.
//! - **H_resp within 1e-7** hartree/bohr² of PySCF's: the two CPHF
//!   tolerances through B, whose elements are a few hartree/bohr, over the
//!   orbital gap; and the SCF's commutator through the derivative
//!   integrals, as the gradient's 1e-8.
//! - **H_resp's asymmetry within 1e-13 of its largest element**: it is
//!   `R + Rᵀ`, symmetric by construction.
//! - **Each sweep's product is one J/K pass**: on a run of one batch, the
//!   passes the step made are one for G(D_S^x), one a sweep and one for
//!   the true residuals.
//! - **One atom a batch, three densities a pass**, `[eri] mem_per_gpu` at
//!   the least that holds a derivative J/K run of one atom, against the
//!   plain run within 1e-10 of max |H|: the batches change only the
//!   solver's path, which stops within the tolerance, so the two differ by
//!   the tolerance through B.
//!
//! Not gated (implied by U and H_resp): each column's residual under the
//! tolerance.
//!
//! The CPHF's system is `fb-steps`' private `Cphf`
//! (`steps/src/steps/cphf.rs`), which these cases drive through
//! `hessian_response`; its case with no `hessian_response` in the graph,
//! one right-hand side on water, is that module's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor};
use fb_steps::{
    Calculation, CoreHamiltonianStep, EriManager, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, ScfStep,
};
use serde_json::Value;

/// U against PySCF's.
const U_BAR: f64 = 1e-8;
/// H_resp against PySCF's, hartree/bohr².
const H_BAR: f64 = 1e-7;
/// H_resp's asymmetry, of its largest element.
const SYMMETRY_BAR: f64 = 1e-13;
/// One atom a batch against the plain run, of max |H|.
const BATCH_BAR: f64 = 1e-10;

/// The case `name` of `data/hessian_response.json`.
fn case(name: &str) -> Value {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("hessian_response.json")).unwrap(),
    )
    .unwrap();
    json["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// The `.npy` the case's `key` names.
fn array(case: &Value, key: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&common::data(case[key].as_str().unwrap()))
        .unwrap()
        .data
}

/// What a run left: H_resp, U, the orbitals, the atoms a batch, the sweeps
/// and the J/K passes.
struct Found {
    h: Vec<f64>,
    u: Vec<f64>,
    c: Vec<f64>,
    atoms: usize,
    sweeps: usize,
    passes: usize,
}

/// The chain and `hessian_response` on `case`, at `[eri] mem_per_gpu`
/// `mem` (unset for `None`): a plan of its own, the chain to the SCF,
/// `hessian_shell` and the step, since `calculation = "hessian"` runs the
/// gradient and the rest of the Hessian beside it.
fn response(case: &Value, mem: Option<u64>) -> Found {
    let name = case["name"].as_str().unwrap();
    let mut config = common::loaded(&format!("{name}_skew_ccpvdz"), Calculation::Hessian);
    config.eri.as_mut().unwrap().mem_per_gpu = mem;
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(HessianShellStep)
        .add(HessianResponseStep);
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    plan.execute(&executor)
        .expect("the Hessian's response part runs");
    let scf = plan.output(ScfStep);
    assert!(scf.converged());
    let out = plan.output(HessianResponseStep);
    Found {
        h: out.response().to_vec(),
        u: out.u().to_vec(),
        c: scf.c().to_vec(),
        atoms: out.atoms(),
        sweeps: out.sweeps(),
        passes: out.passes(),
    }
}

/// `case`'s U and H_resp against PySCF's, H_resp's symmetry, and the
/// passes a one-batch run made; the run.
fn check(name: &str) -> Found {
    let case = case(name);
    let found = response(&case, None);
    let (n, o) = (
        case["nao"].as_u64().unwrap() as usize,
        case["nocc"].as_u64().unwrap() as usize,
    );
    let v = n - o;
    let n_atom = case["atoms"].as_array().unwrap().len();
    let x = 3 * n_atom;
    // Each orbital's sign, against the reference's.
    let c_ref = array(&case, "c");
    let sign: Vec<f64> = (0..n)
        .map(|p| {
            let dot: f64 = (0..n).map(|m| found.c[m + n * p] * c_ref[m + n * p]).sum();
            dot.signum()
        })
        .collect();
    let u_ref = array(&case, "u");
    let mut u_err = 0.0_f64;
    for col in 0..x {
        for i in 0..o {
            for a in 0..v {
                let at = a + v * i + v * o * col;
                let aligned = sign[o + a] * sign[i] * found.u[at];
                u_err = u_err.max((aligned - u_ref[at]).abs());
            }
        }
    }
    let h_ref = array(&case, "response");
    let h_err = common::max_abs_difference(&found.h, &h_ref);
    let largest = found.h.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
    let asymmetry = (0..x)
        .flat_map(|r| (0..x).map(move |c| (r, c)))
        .map(|(r, c)| (found.h[r * x + c] - found.h[c * x + r]).abs())
        .fold(0.0, f64::max);
    println!(
        "{name}: {} atoms a batch, {} sweeps, {} J/K passes; |U - U_pyscf| {u_err:.1e}, \
         |H - H_pyscf| {h_err:.1e} of max {largest:.3}, asymmetry {asymmetry:.1e}",
        found.atoms, found.sweeps, found.passes
    );
    assert!(u_err <= U_BAR, "{name}: U off by {u_err:e}");
    assert!(h_err <= H_BAR, "{name}: H_resp off by {h_err:e}");
    assert!(
        asymmetry <= SYMMETRY_BAR * largest,
        "{name}: asymmetry {asymmetry:e}"
    );
    assert_eq!(
        found.atoms, n_atom,
        "{name}: one batch at the default limit"
    );
    assert_eq!(
        found.passes,
        found.sweeps + 2,
        "{name}: one pass for G, one a sweep, one for the residuals"
    );
    found
}

/// The skew water: against PySCF, then one atom a batch, three densities a
/// pass, against the plain run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_matches_pyscf_and_one_atom_a_batch() {
    let plain = check("h2o");
    let case = case("h2o");
    // The least limit that holds a derivative J/K run of one atom.
    let config = common::reference_config(&case, "hessian_response_dims_");
    let bus = MainBus::setup(config, Backing::Dry).unwrap();
    let shared = bus.shared();
    let run = EriManager::jk_derivative_least(
        &shared.dims.eri,
        shared.aux.as_ref().unwrap(),
        shared.dims.n_beta,
        1,
    );
    let least = (run.0 as u64).max(EriStep::least_mem_per_gpu(&shared.dims, 2));
    let forced = response(&case, Some(least));
    let largest = plain.h.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
    let off = common::max_abs_difference(&forced.h, &plain.h);
    println!(
        "h2o at mem_per_gpu = {least}: {} atom a batch, {} sweeps, {} passes; |H - H_plain| \
         {off:.1e}",
        forced.atoms, forced.sweeps, forced.passes
    );
    assert_eq!(forced.atoms, 1, "one atom a batch at the least limit");
    assert!(
        off <= BATCH_BAR * largest,
        "one atom a batch off by {off:e}"
    );
}

/// The skew formaldehyde: two heavy atoms, twelve coordinates.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehydes_response_matches_pyscf() {
    check("h2co");
}
