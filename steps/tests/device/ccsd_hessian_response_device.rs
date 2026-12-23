//! `ccsd_hessian_response` on a card (tier 4, `docs/ccsd_hessian.md`,
//! "The Hessian", "The bars"): the response part, every term with U^x as
//! traces of the stacks, against the dense script's
//! (`data/ccsd_hessian_dense.py`, `data/ccsd_hessian_terms.json`,
//! `response`), and its symmetry; the field's block against the
//! references' dense one (`data/ccsd_hessian_reference.py`,
//! `data/ccsd_hessian.json`, `dipole_response`).
//!
//! The chain is planned by hand to the step, `[ccsd]` with `[hessian]`
//! planning no sum yet. It runs from the geometry, the dense script's
//! skew water (`experimental/ccsd/water_skew.xyz`) in cc-pVDZ /
//! cc-pVDZ-JKFIT with the Schwarz screen off, the SCF to 1e-12 Eh and a
//! commutator of 1e-10, the CCSD, Λ and the Z-vector to an update of
//! 1e-10, the CPHF at the steps' request of 1e-10 and the first-order
//! amplitudes at their default 1e-9.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The part against the dense script's, 1e-9 of its largest element
//!   plus 3.9e-3 × t^x's residual**, every electron and oxygen's 1s
//!   frozen: the page's bar, the fit's solves at the JKFIT set's
//!   conditioning, with the t^x coefficient at the solve's tolerance, as
//!   the amplitudes' part's (`ccsd_hessian_amplitudes_device.rs`): Y^(x)
//!   reads t^x through D^(x) and S^(x). The CPHF's 1e-10 moves an element
//!   by 3.1e-3 of it, under the bar. The orbitals' signs do not enter: each
//!   term is a trace.
//! - **The field's block against the references', 1e-9 of its largest
//!   element plus 3.5e-3 × t^x's residual**: the part's bar, at the
//!   dense dipole derivative's measured coefficient of a t^x and t^F
//!   residual (`docs/ccsd_hessian.md`, "What the equations were checked
//!   against"), Y^(F) reading t^F through D^(F) and S^(F).
//! - **The part's asymmetry, 1e-10 of max |H|**, the dense Hessian's
//!   largest element: each term is symmetric by its form, so the
//!   asymmetry is rounding.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Ccsd, CcsdDensityStep, CcsdHessianAmplitudesStep, CcsdHessianResponseStep, CcsdLambdaStep,
    CcsdResponseStep, CcsdStep, Config, CoreHamiltonianStep, Densities, DfGradient, EriStep,
    GuessStep, HessianResponseStep, HessianShellStep, MainBus, MetricStep, MoStoreStep,
    OrthogonalizerStep, OverlapStep, ScfStep,
};
use serde_json::Value;

/// The part against the dense script's, of its largest element.
const PART_BAR: f64 = 1e-9;
/// The part's asymmetry, of the dense Hessian's largest element.
const ASYMMETRY_BAR: f64 = 1e-10;
/// The Hessian's move an element per unit norm of t^x's residual on every
/// coordinate (`docs/ccsd_hessian.md`, "The bars").
const RESIDUAL_COEFFICIENT: f64 = 3.9e-3;
/// The dense dipole derivative's move an element per unit norm of t^x's
/// and t^F's residual (`docs/ccsd_hessian.md`, "What the equations were
/// checked against").
const FIELD_RESIDUAL_COEFFICIENT: f64 = 3.5e-3;

/// The dense script's skew water from its geometry at `frozen` orbitals
/// frozen, its SCF, CCSD, Λ and Z-vector at the fixtures' tolerances,
/// writing nothing.
// FULL CHAIN: the dense script's skew water takes a second to its CCSD on the card, a cost a run directory's guard would not repay.
fn water(frozen: usize) -> Config {
    let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../experimental/ccsd/water_skew.xyz");
    let text = format!(
        "[molecule]\nxyz = \"{}\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n[scf]\n\
         energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n\
         [ccsd]\nfrozen_core = {frozen}\nenergy_tolerance = 1e-12\n\
         amplitude_tolerance = 1e-10\n[ccsd_lambda]\ntolerance = 1e-10\n\
         [ccsd_response]\ntolerance = 1e-10\n[hessian]\n",
        xyz.display()
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// The chain to `ccsd_hessian_response` over `config`, planned by hand,
/// run on the card and timed.
// FULL CHAIN: [ccsd] with [hessian] plans no sum yet, so the steps to the response part's are added by hand over the caller's config.
fn ran(config: Config) -> Plan<MainBus> {
    let start = std::time::Instant::now();
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(CcsdStep)
        .add(CcsdLambdaStep)
        .add(CcsdDensityStep)
        .add(CcsdResponseStep)
        .add(Densities::<Ccsd>(PhantomData))
        .add(DfGradient::<Ccsd>(PhantomData))
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(CcsdHessianAmplitudesStep)
        .add(CcsdHessianResponseStep);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).expect("the chain sets up"))
        .expect("the chain plans");
    plan.budget(&executor).expect("the chain budgets");
    plan.execute(&executor).expect("the chain runs");
    println!("the chain in {:.1?}", start.elapsed());
    plan
}

/// The dense script's array `key` of the case `name`, row-major.
fn dense(name: &str, key: &str) -> Vec<f64> {
    dense_in("ccsd_hessian_terms.json", name, key)
}

/// The array `key` of the case `name` in the data file `file`, row-major.
fn dense_in(file: &str, name: &str, key: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(common::data(file)).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"));
    (case[key].as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The bound on a coordinate's t^x residual norm in `plan` at the solve's
/// default tolerance, 1e-9: an element's update times the largest
/// denominator, `2 (ε_max − ε_act,min)`, over `sqrt(o² v² + o v)` elements.
fn residual(plan: &Plan<MainBus>, frozen: usize) -> f64 {
    let scf = plan.output(ScfStep);
    let eps = scf.epsilon();
    let occupied = plan.bus().shared().dims.n_beta;
    let (o, v) = (occupied - frozen, eps.len() - occupied);
    let denominator = 2.0 * (eps[eps.len() - 1] - eps[frozen]);
    ((o * o * v * v + o * v) as f64).sqrt() * 1e-9 * denominator
}

/// The response part, every electron and oxygen's 1s frozen, within
/// [`PART_BAR`] of the dense script's largest element plus
/// [`RESIDUAL_COEFFICIENT`] times t^x's residual ([`residual`]), and
/// symmetric within [`ASYMMETRY_BAR`] of the dense Hessian's largest
/// element; its field's block within [`PART_BAR`] of the references'
/// largest plus [`FIELD_RESIDUAL_COEFFICIENT`] times t^x's residual.
///
/// Slow (`docs/testing.md`, "Slow cases"): the CCSD Hessian chain against the
/// dense script; `ccsd_hessian_matches_the_richardson_references` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_response_part_matches_the_dense_script_and_is_symmetric() {
    if common::fast_tests() {
        return;
    }
    let mut misses = Vec::new();
    for (frozen, name) in [(0, "h2o_ccpvdz"), (1, "h2o_ccpvdz_fc")] {
        let plan = ran(water(frozen));
        let out = plan.output(CcsdHessianResponseStep);
        let got = out.total();
        assert!(got.iter().all(|x| x.is_finite()), "{name}: every element");
        let want = dense(name, "response");
        let off = common::max_abs_difference(got, &want);
        let tau = residual(&plan, frozen);
        let bar = PART_BAR * common::max_abs(&want) + RESIDUAL_COEFFICIENT * tau;
        let dense_field = dense_in("ccsd_hessian.json", name, "dipole_response");
        let field = out.field();
        assert!(
            field.iter().all(|x| x.is_finite()),
            "{name}: every field element"
        );
        let field_off = common::max_abs_difference(field, &dense_field);
        let field_bar = PART_BAR * common::max_abs(&dense_field) + FIELD_RESIDUAL_COEFFICIENT * tau;
        println!(
            "{name}: the field's block off the references' by {field_off:.2e} (its largest \
             {:.2e}, the bar {field_bar:.2e})",
            common::max_abs(&dense_field)
        );
        assert!(
            field_off <= field_bar,
            "{name}: the field's block off by {field_off:e}, past {field_bar:e}"
        );
        let x = (got.len() as f64).sqrt() as usize;
        let asymmetry = (0..x * x)
            .map(|at| (got[at] - got[at % x * x + at / x]).abs())
            .fold(0.0_f64, f64::max);
        let symmetry_bar = ASYMMETRY_BAR * common::max_abs(&dense(name, "hessian"));
        let largest_term = out
            .terms()
            .map(|(term, t)| format!("{term} {:.2e}", common::max_abs(t)))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "{name}: the part off the dense script's by {off:.2e} (its largest {:.2e}, the bar \
             {bar:.2e}); asymmetry {asymmetry:.2e} (the bar {symmetry_bar:.2e}); runs of {} \
             atoms; terms' largest: {largest_term}",
            common::max_abs(&want),
            out.atoms()
        );
        misses.push((name, off, bar, asymmetry, symmetry_bar));
    }
    for (name, off, bar, asymmetry, symmetry_bar) in misses {
        assert!(off <= bar, "{name}: the part off by {off:e}, past {bar:e}");
        assert!(
            asymmetry <= symmetry_bar,
            "{name}: the part's asymmetry {asymmetry:e}, past {symmetry_bar:e}"
        );
    }
}
