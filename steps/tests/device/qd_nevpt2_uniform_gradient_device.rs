//! The uniform PC-QD-NEVPT2 state gradients on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "The uniform perturber space", "Steps"):
//! `[gradient] roots = [0, 1, 2]` beside `[nevpt2] perturbers = "uniform"`
//! from the config, the step as a wrapper (`docs/step.md`, "What the
//! steps crate tests"), over the skew H₂CO SA-3 at equal weights, the SCF
//! and the CASSCF loaded from the run directory `h2co_skew_ccpvdz_sa3`,
//! against the `equal` case of `fb-mcscf`'s
//! `qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json`
//! (`tools/emit/dw_qd_nevpt2_derivative_reference.py --case uniform`). The other cases, β = 3,
//! a frozen core, the open-shell cation and PSB3 at its intersection, are
//! `fb-mrpt`'s numbers (`mrpt/gpu/tests/device/nevpt2_qd_uniform_gradient_device.rs`);
//! PSB3 from a config is `examples.rs`' `qd_nevpt2_uniform_gradient_example`.
//!
//! - **Each state's d · ∇E_K** within max([`GRADIENT_BAR`], twice the
//!   reference's error estimate), the CASSCF's roots the reference's
//!   within [`ENERGY_BAR`] first.
//! - **`nevpt2_response.json`** says `"perturbers": "uniform"` and each
//!   state's max |τ|, which the report prints; a second run loading it
//!   gives each gradient again within [`LOADED_BAR`], and a
//!   state-specific config's load of it is refused naming the space. Its
//!   `eigenvectors` R, held once for the three states, are orthonormal
//!   within [`ORTHONORMAL_BAR`], state K's column squared its `mix` within
//!   [`MIX_BAR`], and the loading run writes the record again byte for byte.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars"):
//! - **A directional value within max(1e-6, twice its error estimate)**
//!   hartree/bohr, the QD row's: the oracle is a five-point difference of
//!   energies each converged to about 1e-10.
//! - **The CASSCF roots at 1e-7 hartree**: a state average has more than
//!   one stationary point, and the gradient is the reference's only at
//!   the reference's.
//! - **The loaded gradient at 1e-10 hartree/bohr**: the same multipliers
//!   and adjoint read back at full precision, the derivative pass's
//!   reduction order on the card its only difference.
//! - **R's orthonormality at 1e-12 and R_MK² against the mix at 1e-14**:
//!   Jacobi rotations of a 3 × 3 matrix leave a few ε each, and at fixed
//!   weights the mix is diag u_K u_Kᵀ of the same doubles.

use std::marker::PhantomData;
use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, Nevpt2ResponseStep, run};

use crate::common;

/// The run directory the SCF and the CASSCF are loaded from.
const FIXTURE: &str = "h2co_skew_ccpvdz_sa3";
/// A directional value's least bar, hartree/bohr.
const GRADIENT_BAR: f64 = 1e-6;
/// The CASSCF's roots against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// A loaded run's gradient against the run's, hartree/bohr.
const LOADED_BAR: f64 = 1e-10;
/// RᵀR against the identity.
const ORTHONORMAL_BAR: f64 = 1e-12;
/// R_MK² against state K's mix at root M.
const MIX_BAR: f64 = 1e-14;

/// The JSON array `v` as doubles, flattened.
fn doubles(v: &serde_json::Value) -> Vec<f64> {
    match v {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().expect("a number")]),
    }
}

/// The SA-3 over [`FIXTURE`], the SCF and the CASSCF loaded, PC-QD at
/// `perturbers` with every state's gradient, writing into `output` and
/// reading from `input`.
fn config(perturbers: &str, (input, output): (Option<&Path>, &Path)) -> Config {
    let mut config = common::loaded(
        FIXTURE,
        &format!(
            "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\n\
             [nevpt2]\nquasi_degenerate = true\nperturbers = \"{perturbers}\"\n\
             [gradient]\nroots = [0, 1, 2]\n"
        ),
    );
    if let Some(input) = input {
        config.input = Some(input.to_path_buf());
        config.options_mut::<Nevpt2ResponseStep>().load = true;
    }
    config.output = Some(output.to_path_buf());
    config.options_mut::<Nevpt2ResponseStep>().write = Some(true);
    config
}

/// `qd`'s `eigenvectors`, R_MI at `M + 3 I`, orthonormal and their squares
/// each state's `mix` (the module's bars).
fn eigenvectors_are_the_states(qd: &serde_json::Value) {
    let (r, mix) = (doubles(&qd["eigenvectors"]), doubles(&qd["mix"]));
    assert_eq!((r.len(), mix.len()), (9, 9), "R once, a mix a state: {qd}");
    let (mut identity, mut squares) = (0.0_f64, 0.0_f64);
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|m| r[m + 3 * i] * r[m + 3 * j]).sum();
            identity = identity.max((dot - f64::from(u8::from(i == j))).abs());
        }
    }
    for (x, rho) in r.iter().zip(&mix) {
        squares = squares.max((x * x - rho).abs());
    }
    println!("R: RᵀR − 1 at most {identity:.1e}, R² against the mix {squares:.1e}");
    assert!(identity <= ORTHONORMAL_BAR, "RᵀR − 1 = {identity:e}");
    assert!(squares <= MIX_BAR, "R² misses the mix by {squares:e}");
}

/// Every uniform state's gradient against the reference, its record and
/// report, and the record's load (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_states_gradients_are_the_references_and_load_back() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mrpt/gpu/tests/data/qd_nevpt2_uniform_gradient")
        .join(format!("{FIXTURE}.json"));
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == "equal")
        .expect("the equal-weight case");
    let direction = doubles(&json["direction"]);
    let base = common::fresh_output("qd_nevpt2_uniform_gradient");
    let started = std::time::Instant::now();
    let ran = run(config("uniform", (None, &base.join("ran"))), Backing::Real)
        .expect("the uniform gradient's run");
    println!("the run in {:.1} s", started.elapsed().as_secs_f64());
    let roots = ran.plan.output(CasscfStep).energies().to_vec();
    for (got, want) in roots.iter().zip(doubles(&case["casscf_energies"])) {
        assert!(
            (got - want).abs() <= ENERGY_BAR,
            "a CASSCF root at {got}, not {want}"
        );
    }
    let total = ran
        .plan
        .output(Gradient::<Casscf>(PhantomData))
        .total()
        .to_vec();
    let len = direction.len();
    assert_eq!(total.len(), 3 * len, "a state's gradient after another's");
    let references = case["pc"]["gradient"].as_array().unwrap();
    for (k, reference) in references.iter().enumerate() {
        let got: f64 = (total[k * len..(k + 1) * len].iter().zip(&direction))
            .map(|(g, d)| g * d)
            .sum();
        let want = reference["directional"].as_f64().unwrap();
        let bar = GRADIENT_BAR.max(2.0 * reference["error_estimate"].as_f64().unwrap());
        let miss = (got - want).abs();
        println!("state {k}: d · ∇E {got:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e})");
        assert!(miss <= bar, "state {k}: d · ∇E misses by {miss:e}");
    }
    let report = ran.report();
    let taus = (report.iter())
        .filter(|l| l.contains("max |τ| of |ȳ|"))
        .count();
    assert_eq!(taus, 3, "each state's max |τ| is reported: {report:?}");
    drop(ran);

    let text = std::fs::read_to_string(base.join("ran/nevpt2_response.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(record["perturbers"], "uniform", "{text}");
    let tau = doubles(&record["quasi_degenerate"]["tau"]);
    assert_eq!(tau.len(), 3, "a state's max |τ| each: {text}");
    eigenvectors_are_the_states(&record["quasi_degenerate"]);

    let loaded = run(
        config("uniform", (Some(&base.join("ran")), &base.join("loaded"))),
        Backing::Real,
    )
    .expect("the run loading the response");
    assert!(loaded.loaded("nevpt2_response"));
    let again = loaded
        .plan
        .output(Gradient::<Casscf>(PhantomData))
        .total()
        .to_vec();
    let worst = (again.iter().zip(&total)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("the loaded run's gradients: max |d| {worst:.1e}");
    assert!(
        worst <= LOADED_BAR,
        "the loaded gradients miss by {worst:e}"
    );
    drop(loaded);
    let bytes = |dir: &str| std::fs::read(base.join(dir).join("nevpt2_response.json")).unwrap();
    assert!(
        bytes("ran") == bytes("loaded"),
        "the record loaded and written again"
    );

    let other = config(
        "state_specific",
        (Some(&base.join("ran")), &base.join("other")),
    );
    let refused = run(other, Backing::Real)
        .err()
        .expect("a uniform record under a state-specific config");
    println!("refused: {refused}");
    let said = refused.to_string();
    assert!(
        said.contains("nevpt2_response.json") && said.contains("Uniform"),
        "{said}"
    );
}
