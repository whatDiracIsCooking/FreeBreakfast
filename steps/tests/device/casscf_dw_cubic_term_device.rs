//! Root I's cubic term at dynamic weights through the chain (tier 4,
//! `docs/casscf_cubic.md`, "Dynamic weights", "The bars"): T_I = D_xyz E_I +
//! Σ_r w_r a_{r,xyz}, `df_cubic`'s k = 3 plus `casscf_cubic_response`'s
//! k = 2, 1 and 0 at the converged weights, the mix's z and the Woodbury
//! step's z^x, from the config through [`fb_steps::run`] with `[cubic]
//! root = 0` beside a `[casscf]` with `dynamic_weights_beta`. At `fb-mcscf`'s
//! `dw_casscf_cubic.json` point, skew H₂CO SA-2 CAS(4,3), STO-3G over
//! cc-pVDZ-JKFIT, β = 10, the CASSCF started from the harness's orbitals
//! and CI through `[casscf] start = "input"`.
//!
//! **Check (a)**: the sum, unsymmetrized, against the harness's `dw_d +
//! dw_a` (`tools/emit/casscf_cubic_prototype.py`), each entry within twice
//! the two arrays' error bars plus the harness's `residual_term`, this
//! run's S ("The residuals", at "The residuals"' ‖A⁻¹‖ and the run's τ,
//! ‖g‖, ‖z‖ and max|H|), and the fit's rounding ε κ(M) max|term|, κ(M) =
//! 2e6 for the JKFIT metric: `fb-mcscf`'s `root_i_dynamic_device.rs` bar,
//! plus the re-converged point's.
//!
//! **Check (a)** of each root's D_xyz E_s at z = 0, `casscf_cubic_roots`'
//! in the same run, which `cubic` reads at dynamic weights: each root's
//! against the harness's `de_xyz[s]`, within twice its error bar plus the
//! `residual_term`, S and the fit's rounding, `fb-mcscf`'s
//! `root_third_dynamic_device.rs` bar plus the re-converged point's.
//!
//! **Check (a)** of each root's scalars, `casscf_cubic_roots`' too:
//! D_xy E_s, a_{s,xy} and a_{s,x} against the harness's `de_xy`, `a_xy`
//! and `a_x`, each within twice its error bar, plus the harness's vectors'
//! error (`z_error_bar` and twice `zx_error_bar`) and three times the
//! run's columns' (`j_inv_norm` times their largest unreduced residual)
//! against the largest ‖G_s^y‖₁ of `df_hessian`'s roots' right-hand
//! sides, plus the fit's rounding: `fb-mcscf`'s
//! `root_path_dynamic_device.rs` bar plus the re-converged point's.
//!
//! **Check (a)** of the total, `cubic`'s eq. dw sum of the three, against
//! the harness's `cubic` within twice its error bar plus the
//! `residual_term`, S, the fit's rounding and the run's asymmetry, past
//! which symmetrizing moves no entry.
//!
//! **The record** at dynamic weights: `cubic.json`'s `root`, `beta` and the
//! converged weights, distinct and summing to 1, its `response_residual`
//! within `[casscf] response_tolerance`, and its asymmetry and sum rule
//! under `residual_estimate`.
//!
//! Slow, the nightly's (`docs/testing.md`, "Slow cases"): the chain holds
//! k = 2 at a nonzero z over every coordinate.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{
    Casscf, CasscfCubicResponseStep, CasscfCubicRootsStep, CasscfHessianResponseStep, CasscfStep,
    Config, Cubic, DfCubic, DfHessian, Hessian, Run, run,
};

use crate::common;

/// The harness.
const HARNESS: &str = "dw_casscf_cubic.json";
/// The point's geometry, the harness's.
const POINT: &str = "dw_casscf_derivatives.json";
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;
/// "The residuals"' worked ‖A⁻¹‖.
const A_INVERSE_NORM: f64 = 20.0;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data")
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).unwrap()).unwrap()
}

/// The harness's case at `beta`.
fn case_of(beta: f64) -> serde_json::Value {
    (json(HARNESS)["cases"].as_array().unwrap().iter())
        .find(|c| c["beta"].as_f64() == Some(beta))
        .expect("the case")
        .clone()
}

/// The harness's array `key` and its error bar.
fn array(case: &serde_json::Value, key: &str) -> (Vec<f64>, f64) {
    let entry = &case["arrays"][key];
    let file = data().join(entry["file"].as_str().unwrap());
    let bar = entry["error_bar"].as_f64().unwrap();
    (fb_io::npy::read_npy(&file).unwrap().data, bar)
}

/// The harness's orbitals and CI at `case`'s point as a `[casscf] start =
/// "input"` directory, both Fortran order as the run writes them.
fn start(case: &serde_json::Value) -> PathBuf {
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("casscf_dw_cubic_term_start");
    std::fs::create_dir_all(&input).unwrap();
    for (key, to) in [("c", "casscf_orbitals.npy"), ("ci", "casscf_ci.npy")] {
        let from = data().join(case["point"][key].as_str().unwrap());
        std::fs::copy(from, input.join(to)).unwrap();
    }
    input
}

/// The chain's config at `case`'s point and β.
// FULL CHAIN: a warm start: the CASSCF starts from the harness's orbitals
// and CI, the point its references are at.
fn config_of(case: &serde_json::Value) -> Config {
    let point = json(POINT);
    let reference = serde_json::json!({
        "name": point["name"],
        "atoms": point["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "sto-3g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_dw_cubic_term_");
    let nelecas: u64 = (case["nelecas"].as_array().unwrap().iter())
        .map(|n| n.as_u64().unwrap())
        .sum();
    let casscf = format!(
        "ncas = {}\nnelecas = {nelecas}\nnroots = 2\ndynamic_weights_beta = {:?}\n\
         start = \"input\"\nconv_tol = 1e-12\nconv_tol_grad = 1e-9\n",
        case["ncas"],
        case["beta"].as_f64().unwrap()
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    let root = case["root"].as_u64().unwrap();
    config
        .set_table("cubic", &format!("root = {root}\n"))
        .unwrap();
    config.input = Some(start(case));
    config.output = Some(common::fresh_output("casscf_dw_cubic_term"));
    config
}

/// The run's S ("The residuals") at its τ, the CP columns' and z^x's
/// largest unreduced residual.
fn residual_estimate(run: &Run) -> f64 {
    let cp = max_abs(run.plan.output(CasscfHessianResponseStep).residuals());
    let response = run.plan.output(CasscfCubicResponseStep);
    let tau = cp.max(max_abs(response.zx_residuals()));
    let g = run.plan.output(CasscfStep).gradient_norm();
    let h = max_abs(run.plan.output(Hessian::<Casscf>(PhantomData)).total());
    3.0 * (tau + g) * A_INVERSE_NORM * (2.0 + response.z_norm()) * h
}

/// T_I at `beta` against the harness's `dw_d + dw_a`, then each root's
/// D_xyz E_s against its `de_xyz[s]`.
fn root_is_term_matches_the_harness(beta: f64) {
    let _card = common::hold_the_card();
    let case = case_of(beta);
    let started = std::time::Instant::now();
    let run = run(config_of(&case), Backing::Real).unwrap();
    println!("the chain in {:.1} s", started.elapsed().as_secs_f64());
    let n3 = 3 * run.plan.bus().shared().dims.n_atom;
    let k3 = run.plan.output(DfCubic::<Casscf>(PhantomData));
    let response = run.plan.output(CasscfCubicResponseStep);
    let n = n3 * n3 * n3;
    assert_eq!(
        response.moved().len(),
        2 * n3,
        "D_x a_s a root and coordinate"
    );
    assert_eq!(
        response.g_lambda().len(),
        2 * n3,
        "g_s·λ^x a root and coordinate"
    );
    let got: Vec<f64> = (0..n)
        .map(|at| k3.k3()[at] + response.e2()[at] + response.e1()[at] + response.e0()[at])
        .collect();
    drop((k3, response));
    let ((d, d_bar), (a, a_bar)) = (array(&case, "dw_d"), array(&case, "dw_a"));
    let want: Vec<f64> = d.iter().zip(&a).map(|(d, a)| d + a).collect();
    let s = residual_estimate(&run);
    let bar =
        2.0 * (d_bar + a_bar) + case["residual_term"].as_f64().unwrap() + s + FIT * max_abs(&want);
    // The harness's x + n (y + n z) against the run's (x n + y) n + z.
    let off = (0..n).fold(0.0_f64, |l, at| {
        let (x, y, z) = (at % n3, at / n3 % n3, at / (n3 * n3));
        l.max((got[(x * n3 + y) * n3 + z] - want[at]).abs())
    });
    println!(
        "T_I at β = {beta}: off {off:.3e} of {:.3e}, bar {bar:.3e} (S {s:.2e}), {:.3} of the bar",
        max_abs(&want),
        off / bar
    );
    assert!(off <= bar, "T_I: {:.2} of its bar", off / bar);
    each_roots_third_matches_the_harness(&run, &case, s);
    each_roots_path_matches_the_harness(&run, &case, s);
    the_total_matches_the_harness(&run, &case, s);
    the_record_is_the_dynamic_weights(&run, &case);
}

/// `cubic.json` at `case`'s root and β (the module's record).
fn the_record_is_the_dynamic_weights(run: &Run, case: &serde_json::Value) {
    let config = &run.plan.bus().shared().config;
    let dir = config.output.as_deref().unwrap();
    let text = std::fs::read_to_string(dir.join("cubic.json")).unwrap();
    println!("cubic.json: {text}");
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let number = |key: &str| json[key].as_f64().unwrap_or_else(|| panic!("{key}"));
    assert_eq!(json["root"], case["root"]);
    assert_eq!(number("beta"), case["beta"].as_f64().unwrap());
    let weights: Vec<f64> = serde_json::from_value(json["weights"].clone()).unwrap();
    assert!(
        weights.len() == 2
            && weights[0] != weights[1]
            && (weights[0] + weights[1] - 1.0).abs() < 1e-12,
        "{weights:?}"
    );
    let residual = number("response_residual");
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    assert!(residual > 0.0 && residual <= tolerance, "{residual:e}");
    let s = number("residual_estimate");
    let (asymmetry, sum_rule) = (number("asymmetry"), number("sum_rule"));
    assert!(
        asymmetry <= s && sum_rule <= s,
        "asymmetry {asymmetry:e}, sum rule {sum_rule:e}, S {s:e}"
    );
}

/// `cubic`'s total, eq. dw's sum, against the harness's `cubic` at
/// `s_bar`, the run's S.
fn the_total_matches_the_harness(run: &Run, case: &serde_json::Value, s_bar: f64) {
    let n3 = 3 * run.plan.bus().shared().dims.n_atom;
    let cubic = run.plan.output(Cubic::<Casscf>(PhantomData));
    let (want, error_bar) = array(case, "cubic");
    let bar = 2.0 * error_bar
        + case["residual_term"].as_f64().unwrap()
        + s_bar
        + FIT * max_abs(&want)
        + cubic.asymmetry();
    // The harness's x + n (y + n z) against the run's (x n + y) n + z.
    let off = (want.iter().enumerate()).fold(0.0_f64, |l, (at, w)| {
        let (x, y, z) = (at % n3, at / n3 % n3, at / (n3 * n3));
        l.max((cubic.total()[(x * n3 + y) * n3 + z] - w).abs())
    });
    println!(
        "the total: off {off:.3e} of {:.3e}, bar {bar:.3e}, {:.3} of the bar",
        max_abs(&want),
        off / bar
    );
    assert!(off <= bar, "the total: {:.2} of its bar", off / bar);
}

/// Each root's D_xy E_s, a_{s,xy} and a_{s,x}, `casscf_cubic_roots`',
/// against the harness's in its layouts at `s_bar`, the run's S.
fn each_roots_path_matches_the_harness(run: &Run, case: &serde_json::Value, s_bar: f64) {
    let n3 = 3 * run.plan.bus().shared().dims.n_atom;
    let nx = n3 + 3;
    let roots = run.plan.output(CasscfCubicRootsStep);
    let cp = max_abs(run.plan.output(CasscfHessianResponseStep).residuals());
    let residual = cp.max(max_abs(
        run.plan.output(CasscfCubicResponseStep).zx_residuals(),
    ));
    let number = |key: &str| case[key].as_f64().expect(key);
    let solves = number("j_inv_norm") * residual;
    let vectors = number("z_error_bar") + 2.0 * number("zx_error_bar");
    // The covector the columns' errors meet: the largest ‖G_s^y‖₁ over
    // the roots' right-hand sides, root s's block at s one root's length.
    let df = run.plan.output(DfHessian::<Casscf>(PhantomData));
    let [_, o, c, t] = df.roots();
    assert!(!o.is_empty(), "df_hessian holds every root's stacks");
    let r = roots.a().len();
    let mut covector = 0.0_f64;
    for s in 0..r {
        for y in 0..n3 {
            let part = |v: &[f64]| {
                let column = v.len() / r / nx;
                (v[s * nx * column + y * column..][..column].iter())
                    .map(|e| e.abs())
                    .sum::<f64>()
            };
            covector = covector.max(part(o) + part(c) + part(t));
        }
    }
    println!("max ‖G_s^y‖₁ {covector:.3e}, ‖J⁻¹‖ ρ {solves:.3e}");
    let point = case["residual_term"].as_f64().unwrap() + s_bar;
    for (key, got) in [
        ("de_xy", roots.de_xy()),
        ("a_xy", roots.a_xy()),
        ("a_x", roots.a_x()),
    ] {
        let (want, error_bar) = array(case, key);
        assert_eq!(got.len(), want.len(), "{key}'s length");
        let bar =
            2.0 * error_bar + (vectors + 3.0 * solves) * covector + FIT * max_abs(&want) + point;
        let off = (got.iter().zip(&want)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!(
            "{key}: off {off:.3e} of {:.3e}, bar {bar:.3e}, {:.3} of the bar",
            max_abs(&want),
            off / bar
        );
        assert!(off <= bar, "{key}: {:.2} of its bar", off / bar);
    }
}

/// Each root's D_xyz E_s, `casscf_cubic_roots`', against the harness's
/// `de_xyz[s]` at `s_bar`, the run's S.
fn each_roots_third_matches_the_harness(run: &Run, case: &serde_json::Value, s_bar: f64) {
    let n3 = 3 * run.plan.bus().shared().dims.n_atom;
    let n = n3 * n3 * n3;
    let roots = run.plan.output(CasscfCubicRootsStep);
    let got = roots.de_xyz();
    let r = got.len() / n;
    assert_eq!(r, 2, "two roots' D_xyz E_s");
    let (want, error_bar) = array(case, "de_xyz");
    let bar =
        2.0 * error_bar + case["residual_term"].as_f64().unwrap() + s_bar + FIT * max_abs(&want);
    for s in 0..r {
        // The harness's s + r (x + n (y + n z)) against the run's root s
        // at (x n + y) n + z.
        let (mut off, mut top) = (0.0_f64, 0.0_f64);
        for at in 0..n {
            let (x, y, z) = (at % n3, at / n3 % n3, at / (n3 * n3));
            let w = want[s + r * at];
            off = off.max((got[s * n + (x * n3 + y) * n3 + z] - w).abs());
            top = top.max(w.abs());
        }
        println!(
            "D_xyz E_{s}: off {off:.3e} of {top:.3e}, bar {bar:.3e}, {:.3} of the bar",
            off / bar
        );
        assert!(
            top > 0.0 && off <= bar,
            "root {s}: {:.2} of its bar",
            off / bar
        );
    }
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_is_term_through_the_chain_matches_the_harness_at_beta_10() {
    if fb_core::testing::fast_tests() {
        return;
    }
    root_is_term_matches_the_harness(10.0);
}
