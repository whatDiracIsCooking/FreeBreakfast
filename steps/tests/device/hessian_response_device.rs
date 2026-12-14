//! `hessian_response` on a card (tier 4), its chain and `response_hessian`,
//! the SCF's own step of its closing products: the response part of
//! the DF-RHF Hessian against PySCF's (`fb-scf`'s
//! `tests/data/hessian_response_reference.py`: `df.hessian.rhf`'s total
//! less `partial_hess_elec` and `hess_nuc`, its CPHF column by column to
//! 1e-12) on a skew water in cc-pVDZ / cc-pVDZ-JKFIT, the chain to the SCF
//! and the step, the SCF loaded from the case's run directory under
//! `tests/data/runs`, converged to 1e-12 Eh and a commutator of 1e-10
//! (`common::loaded`), no Schwarz screen, NaN-filled, under the allocation
//! record (`tests/common`). The response part's numbers on the committed
//! orbitals, another batch width, the fitted passes, fp32 early sweeps,
//! the formaldehyde and the whole stacks, are `fb-scf`'s, over the
//! functions the step calls (`scf/gpu/tests/cphf_device.rs`).
//!
//! **The bars, one run, by analysis.**
//!
//! - **H_resp within 1e-7** hartree/bohr² of PySCF's: the two CPHF
//!   tolerances through B, whose elements are a few hartree/bohr, over the
//!   orbital gap; and the SCF's commutator through the derivative
//!   integrals, as the gradient's 1e-8.
//! - **H_resp's asymmetry within 1e-13 of its largest element**: it is
//!   `R + Rᵀ`, symmetric by construction.
//! - **The products are the MO store's** (`[scf.response] mo_store_product`,
//!   on by default, and `explicit_orbital_hessian = false`, whose unset
//!   default takes the triangle): the step makes no J/K pass, and at the
//!   default limit it takes one batch.
//! - **S^x, T^x and V^x built a batch at a time past the host cap**
//!   (`docs/hessian.md`, "The one-electron store"), forced on the skew
//!   water by `[hessian_shell] one_electron_bytes = 0`, where `hessian_shell`
//!   holds M¹ alone, against the gathered run within 1e-10 of max |H|,
//!   the forced-batches bar: S's and T's built matrices are the gathered
//!   ones' bits, V's differ by the rounding of its three parts' sum and
//!   at most V's `dropped_bound`, both far under the bar. Its subject is
//!   the step's host cap, `hessian_shell`'s store against its limit.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Config, CoreHamiltonianStep, EriStep, GuessStep, HessianResponseStep, HessianShellStep,
    MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, ResponseHessianStep,
    ScfStep,
};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// H_resp against PySCF's, hartree/bohr².
const H_BAR: f64 = 1e-7;
/// H_resp's asymmetry, of its largest element.
const SYMMETRY_BAR: f64 = 1e-13;
/// The built first derivatives against the gathered run, of max |H|.
const BATCH_BAR: f64 = 1e-10;

/// `<file>` of `fb-scf`'s `tests/data`, where the reference lives.
fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../scf/gpu/tests/data")
        .join(file)
}

/// The case `name` of `fb-scf`'s `hessian_response.json`.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(data("hessian_response.json")).unwrap())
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
    fb_io::npy::read_npy(&data(case[key].as_str().unwrap()))
        .unwrap()
        .data
}

/// What a run left: H_resp, the atoms a batch, the sweeps and the J/K
/// passes.
struct Found {
    h: Vec<f64>,
    atoms: usize,
    sweeps: usize,
    passes: usize,
}

/// The SCF loaded from the run directory `run`, then `hessian_shell`, the
/// step and `response_hessian`, its closing products, under `[scf]` with `[hessian]`'s config with `edit` applied,
/// run once: a plan of its own, since the calculation runs the gradient
/// and the rest of the Hessian beside it. Its `[scf.response] tolerance` is
/// `common::TIGHT_CPHF`.
fn executed(run: &str, edit: impl FnOnce(&mut Config)) -> Plan<MainBus> {
    let mut config = common::loaded(run, "[hessian]\n");
    edit(&mut config);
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
        .add(HessianResponseStep)
        .add(ResponseHessianStep);
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    // Setup refuses an `output` that exists, and `run` makes it after
    // setup; this plan is no `run`'s.
    if let Some(dir) = &plan.bus().shared().config.output {
        std::fs::create_dir(dir).unwrap();
    }
    plan.execute(&executor)
        .expect("the Hessian's response part runs");
    assert!(plan.output(ScfStep).converged());
    plan
}

/// `found`'s H_resp against `case`'s, PySCF's, and its symmetry.
fn h_against_pyscf(name: &str, case: &Value, found: &Found) {
    let x = 3 * case["atoms"].as_array().unwrap().len();
    let h_ref = array(case, "response");
    let h_err = common::max_abs_difference(&found.h, &h_ref);
    let largest = found.h.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
    let asymmetry = (0..x)
        .flat_map(|r| (0..x).map(move |c| (r, c)))
        .map(|(r, c)| (found.h[r * x + c] - found.h[c * x + r]).abs())
        .fold(0.0, f64::max);
    println!(
        "{name}: {} atoms a batch, {} sweeps, {} J/K passes; |H - H_pyscf| {h_err:.1e} of \
         max {largest:.3}, asymmetry {asymmetry:.1e}",
        found.atoms, found.sweeps, found.passes
    );
    assert!(h_err <= H_BAR, "{name}: H_resp off by {h_err:e}");
    assert!(
        asymmetry <= SYMMETRY_BAR * largest,
        "{name}: asymmetry {asymmetry:e}"
    );
}

/// The skew water against PySCF: the chain to the SCF and the step, at
/// the defaults but `explicit_orbital_hessian = false`, the products the
/// MO store's, one batch, no J/K pass.
// FULL CHAIN: `executed` builds the config with common::loaded from h2o_skew_ccpvdz; this is the step's one chain run against its reference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_matches_pyscf() {
    let case = case("h2o");
    let plan = executed("h2o_skew_ccpvdz", |config| {
        let keys = config.options_mut::<HessianResponseStep>();
        keys.explicit_orbital_hessian = Some(false);
    });
    let out = plan.output(HessianResponseStep);
    let found = Found {
        h: plan.output(ResponseHessianStep).response().to_vec(),
        atoms: out.atoms(),
        sweeps: out.sweeps(),
        passes: out.passes(),
    };
    h_against_pyscf("h2o", &case, &found);
    let n_atom = case["atoms"].as_array().unwrap().len();
    assert_eq!(found.atoms, n_atom, "h2o: one batch at the default limit");
    assert_eq!(found.passes, 0, "h2o: the products are the MO store's");
}

/// The skew water with `[hessian_shell] one_electron_bytes = 0`: `hessian_shell`
/// holds M¹ alone of the first derivatives, the step builds each batch's
/// S^x, T^x and V^x and says so in its batch line, and H_resp is the
/// gathered run's within [`BATCH_BAR`] of max |H|.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_past_the_cap_builds_the_first_derivatives() {
    let run = "h2o_skew_ccpvdz";
    let gathered = executed(run, |_| {});
    let built = executed(run, |config| {
        config
            .options_mut::<fb_steps::HessianShellStep>()
            .one_electron_bytes = Some(0);
    });
    let shell = built.output(HessianShellStep);
    assert!(shell.overlap_first().is_empty() && shell.potential_first().is_empty());
    assert!(!shell.metric_first().is_empty());
    assert!(!gathered.output(HessianShellStep).overlap_first().is_empty());
    let got = built.output(HessianResponseStep);
    assert!(
        got.batch()
            .contains("S^x, T^x and V^x built a batch at a time"),
        "{}",
        got.batch()
    );
    let (want, got) = (
        gathered.output(ResponseHessianStep),
        built.output(ResponseHessianStep),
    );
    let largest = common::max_abs(want.response());
    let off = common::max_abs_difference(got.response(), want.response());
    println!(
        "h2o, S^x, T^x and V^x built against gathered: |H - H_gathered| {off:.1e} of max \
         {largest:.3}"
    );
    assert!(
        off <= BATCH_BAR * largest,
        "the built first derivatives off by {off:e}"
    );
}
