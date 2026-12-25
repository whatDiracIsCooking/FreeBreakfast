//! Each coupling's W^PQ passes at dynamic weights on a card (tier 4,
//! `docs/nevpt2_hessian.md`, "Dynamic weights"; `docs/nevpt2_cubic.md`,
//! "Steps"): `qd_nevpt2_coupling_hessian_device.rs`'s case,
//! **`h2co_skew_ccpvdz_sa3_weighted`**, at `[casscf]
//! dynamic_weights_beta` = 3, `fb-mcscf`'s dynamic QD cubic point
//! (`qd_dynamic_point.json`, its roots' energies the guard), QD state 2,
//! SC and PC (PC at `[hessian] pc_floor` = 1e-10, the harness's).
//!
//! **The bars, by analysis, one run:**
//! - **The state at (P, P)**: `nevpt2_eigenvector_response`'s kept entry
//!   of state P under `coupling_pairs` and `every_pair`, through the same
//!   numerator as the pairs, against `nevpt2_response`'s own (its
//!   `weight_terms` and its mix v = ρ + q + u, ρ = diag W^P at the
//!   eigenvector step's R). p within [`LINEAR`] of its largest element:
//!   no solve lies between the two. a and v carry the two Z-vectors, so
//!   within the solves' stopping bound: the dynamic Z-vector solves
//!   (J + G W′ᵀ Gᵀ) z = −(b + G q), so a = Gᵀ z moves by
//!   −(1 + M W′ᵀ)⁻¹ Yᵀ Δr for a residual moved by Δr, Y_r = J⁻¹ g_r =
//!   −z_r the roots' own Z-vectors and M = Gᵀ Y (Woodbury), and
//!   ‖Δa‖ ≤ ‖(1 + M W′ᵀ)⁻¹‖_F ‖Y‖_F (ρ₁ + ρ₂) at the two recorded
//!   residuals; v's share u = W′ᵀ a moves by ‖W′‖_F that. W′ᵀ is the
//!   step's own: over three roots its q = W′ᵀ p, u = W′ᵀ a and W′ᵀ 1 = 0
//!   fix it.
//! - **Each pair**: its v sums to 0 within [`TRACE`] (`hessian_share`'s
//!   mixture tolerance, which takes it downstream), every entry finite
//!   under the NaN fill and none equal to another's; the files written.
//! - **Without the request**, and at fixed weights under it, no weights
//!   kept and no file written.
//!
//! **`casscf_hessian_response` under `CouplingPairs`**, SC and PC: each
//! pair's z·H_r·λ^x as a further column of each root's one-hot product,
//! and the state's own z past them.
//! - **The state's own**: its z·H_r·λ^x through the further column plus
//!   `DfHessian<Casscf>`'s z·g_r^(x) against D_x a_r within [`LINEAR`]
//!   of D_x a_r's largest element: the same products of the same
//!   columns, one column further on.
//! - **Each pair's**: every entry finite under the NaN fill, none equal
//!   to another pair's; the file written.
//! - **Without the request** (SC): λ^x and D_x a_r within [`SAME`] of
//!   their largest elements of the request's, the same solve over the
//!   same columns; no pair row and no file written.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::Path;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan};
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfStep, Config, CoreHamiltonianStep, CouplingPairs,
    DfHessian, EriStep, GuessStep, HessianShellStep, MainBus, MetricStep,
    Nevpt2EigenvectorResponseStep, Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep,
    PairRequest, ScfStep,
};

/// The case, its SCF loaded.
const CASE: &str = "h2co_skew_ccpvdz_sa3_weighted";
/// The dynamic point's record, beside `fb-mcscf`'s tests.
const POINT: &str = "../mcscf/gpu/tests/data/nevpt2_cubic_point/qd_dynamic_point.json";
/// `[casscf] dynamic_weights_beta`, the point's.
const BETA: f64 = 3.0;
/// The QD state, the harness's P.
const STATE: usize = 2;
/// The roots' energies against the point's, hartree: each converged to
/// about 1e-10 (`conv_tol_grad`'s square, below the energies' rounding).
const GUARD: f64 = 1e-8;
/// p at (P, P) against `nevpt2_response`'s, of its largest element: the
/// same sums at the same multipliers to a sum's round-off.
const LINEAR: f64 = 1e-10;
/// |Σ v| of a pair: `hessian_share::mixture`'s tolerance.
const TRACE: f64 = 1e-12;
/// λ^x and D_x a_r with the request against without it, of their
/// largest elements: the same solve in another run, its sums' round-off.
const SAME: f64 = 1e-10;
/// `casscf_hessian_response`'s pairs' file.
const PAIRS_FILE: &str = "casscf_pairs_h_lambda.npy";
/// The kept weights' files.
const FILES: [&str; 2] = ["nevpt2_pair_weights.npy", "nevpt2_state_weights.npy"];

/// QD state 2's chain under `contraction` at dynamic weights where
/// `dynamic`, the step's files written into `output`.
fn config(contraction: &str, dynamic: bool, output: &Path) -> Config {
    let floor = if contraction == "pc" {
        "pc_floor = 1e-10\n"
    } else {
        ""
    };
    let tables = format!(
        "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n\
         conv_tol_grad = 1e-10\n[nevpt2]\nquasi_degenerate = true\n\
         contraction = \"{contraction}\"\n[hessian]\nroot = {STATE}\n{floor}\
         [nevpt2_eigenvector_response]\nwrite = true\n"
    );
    let mut config = common::loaded(CASE, &tables);
    if dynamic {
        // FULL CHAIN: the run directory holds the CASSCF at fixed weights;
        // at β = 3 it is another shape, run from the loaded SCF, its weights
        // the roots' energies'.
        let casscf = config.options_mut::<CasscfStep>();
        casscf.dynamic_weights_beta = Some(BETA);
        casscf.weights = Vec::new();
        casscf.load = false;
    }
    config.output = Some(output.to_path_buf());
    config
}

/// The chain to `nevpt2_eigenvector_response` of `config`, at `request`.
// FULL CHAIN: the SCF is loaded through common::loaded; at β = 3 the CASSCF
// is another shape than the run directory holds, and this slow case runs it.
fn to_pairs(config: Config, request: Option<PairRequest>) -> Plan<MainBus> {
    let executor =
        Executor::new(config.resources.host_task_threads + config.resources.devices.len());
    let output = config.output.clone().expect("an output directory");
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(Nevpt2ResponseStep)
        .add(Nevpt2EigenvectorResponseStep);
    if let Some(request) = request {
        dag.request(Nevpt2EigenvectorResponseStep, request);
    }
    let bus = MainBus::setup(config, Backing::Real).unwrap();
    std::fs::create_dir_all(&output).unwrap();
    let plan = dag.build(bus).unwrap();
    plan.budget(&executor).unwrap();
    let started = std::time::Instant::now();
    plan.execute(&executor).unwrap();
    println!("ran in {:.1} s", started.elapsed().as_secs_f64());
    plan
}

/// `‖m‖_F`.
fn frobenius(m: &[f64]) -> f64 {
    m.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `a⁻¹` of an `n × n` `a` by Gauss–Jordan with partial pivoting.
fn inverse(a: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut inv: Vec<f64> = (0..n * n)
        .map(|i| f64::from(u8::from(i / n == i % n)))
        .collect();
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| m[i * n + c].abs().total_cmp(&m[j * n + c].abs()))
            .unwrap();
        for k in 0..n {
            m.swap(c * n + k, pivot * n + k);
            inv.swap(c * n + k, pivot * n + k);
        }
        let d = m[c * n + c];
        for k in 0..n {
            m[c * n + k] /= d;
            inv[c * n + k] /= d;
        }
        for i in (0..n).filter(|&i| i != c) {
            let f = m[i * n + c];
            for k in 0..n {
                m[i * n + k] -= f * m[c * n + k];
                inv[i * n + k] -= f * inv[c * n + k];
            }
        }
    }
    inv
}

/// The state at (P, P), the pairs and the files under `contraction` (the
/// module's doc).
fn check(contraction: &str) {
    let output = common::fresh_output(&format!("qd_nevpt2_dw_coupling_{contraction}"));
    let both = PairRequest {
        every_pair: true,
        coupling_pairs: true,
    };
    let plan = to_pairs(config(contraction, true, &output), Some(both));
    let casscf = plan.output(CasscfStep);
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(POINT)).unwrap();
    let point: serde_json::Value = serde_json::from_str(&text).unwrap();
    let energies = casscf.energies();
    for (got, want) in energies
        .iter()
        .zip(point["guard"]["energies"].as_array().unwrap())
    {
        let off = (got - want.as_f64().unwrap()).abs();
        assert!(
            off <= GUARD,
            "{contraction}: a root's energy off the point's by {off:e}"
        );
    }
    let n = energies.len();
    let pairs = n * (n - 1) / 2;
    let eigenvector = plan.output(Nevpt2EigenvectorResponseStep);
    let response = plan.output(Nevpt2ResponseStep);

    // The state at (P, P) against nevpt2_response's own.
    let own = eigenvector.weights(pairs + STATE).expect("state P's entry");
    let [p, a, q, u] = response.weight_terms();
    let (_, r) = eigenvector.spectrum();
    let rho: Vec<f64> = (0..n).map(|s| r[s + n * STATE].powi(2)).collect();
    let v: Vec<f64> = (0..n).map(|s| rho[s] + q[s] + u[s]).collect();
    let off_p = common::max_abs_difference(own.p, p);
    println!(
        "{contraction}: p at (P, P) off {off_p:.2e} of {:.3e}",
        max_abs(p)
    );
    assert!(
        off_p <= LINEAR * max_abs(p),
        "{contraction}: p off {off_p:e}"
    );
    // The solves' stopping bound (the module's doc).
    let [z_o, z_c, theta, g] = response.roots();
    let y: Vec<Vec<f64>> = (0..n)
        .map(|s| {
            let of = |v: &[f64]| v[s * v.len() / n..(s + 1) * v.len() / n].to_vec();
            [of(z_o), of(z_c), of(theta)].concat()
        })
        .collect();
    let count = z_o.len() / n;
    let m: Vec<f64> = (0..n * n)
        .map(|rs| {
            let (r_, s) = (rs / n, rs % n);
            -(0..count)
                .map(|i| g[r_ * count + i] * z_o[s * count + i])
                .sum::<f64>()
        })
        .collect();
    // W′ᵀ from the step's own q = W′ᵀ p, u = W′ᵀ a and W′ᵀ 1 = 0 (each
    // column of W′ sums to 0): over three roots p, a and 1 span them, so
    // W′ᵀ = [q u 0] [p a 1]⁻¹, row-major.
    assert_eq!(n, 3, "three roots span W′ᵀ's columns");
    let basis: Vec<f64> = (0..n * n)
        .map(|ic| [p[ic / n], a[ic / n], 1.0][ic % n])
        .collect();
    let images: Vec<f64> = (0..n * n)
        .map(|ic| [q[ic / n], u[ic / n], 0.0][ic % n])
        .collect();
    let back = inverse(&basis, n);
    let wt: Vec<f64> = (0..n * n)
        .map(|ij| {
            (0..n)
                .map(|c| images[ij / n * n + c] * back[c * n + ij % n])
                .sum()
        })
        .collect();
    // 1 + M W′ᵀ.
    let shifted: Vec<f64> = (0..n * n)
        .map(|rs| {
            let (r_, s) = (rs / n, rs % n);
            f64::from(u8::from(r_ == s))
                + (0..n).map(|t| m[r_ * n + t] * wt[t * n + s]).sum::<f64>()
        })
        .collect();
    let residuals = response.residual(0).0 + eigenvector.residuals()[pairs + STATE];
    let a_bound = frobenius(&inverse(&shifted, n)) * frobenius(&y.concat()) * residuals;
    let v_bound = frobenius(&wt) * a_bound;
    let (off_a, off_v) = (
        common::max_abs_difference(own.a, a),
        common::max_abs_difference(own.mix, &v),
    );
    println!(
        "{contraction}: a at (P, P) off {off_a:.2e} of {a_bound:.2e}, v off {off_v:.2e} of \
         {v_bound:.2e} (residuals {residuals:.2e})"
    );
    assert!(off_a <= a_bound, "{contraction}: a off {off_a:e}");
    assert!(off_v <= v_bound, "{contraction}: v off {off_v:e}");

    // Each pair's.
    let entries: Vec<_> = (0..pairs + n)
        .map(|at| eigenvector.weights(at).expect("every entry kept"))
        .collect();
    assert!(
        eigenvector.weights(pairs + n).is_none(),
        "nothing past them"
    );
    let parts = |e: &fb_steps::PairWeights<'_>| [e.mix.to_vec(), e.a.to_vec(), e.p.to_vec()];
    for (at, e) in entries.iter().enumerate() {
        let mine = parts(e);
        for (name, part) in ["v", "a", "p"].iter().zip(&mine) {
            assert!(part.iter().all(|x| x.is_finite()), "entry {at}: {name}");
        }
        for (other, theirs) in entries.iter().enumerate().skip(at + 1) {
            for ((name, part), theirs) in ["v", "a", "p"].iter().zip(&mine).zip(parts(theirs)) {
                assert!(*part != theirs, "entry {at}: {name} is entry {other}'s");
            }
        }
        if at < pairs {
            let trace: f64 = e.mix.iter().sum();
            println!("{contraction} pair {at}: |Σ v| {:.2e}", trace.abs());
            assert!(
                trace.abs() <= TRACE,
                "{contraction} pair {at}: Σ v {trace:e}"
            );
        }
    }
    for name in FILES {
        assert!(output.join(name).is_file(), "{name} is written");
    }
}

/// None kept and no file written at `plan`'s `output`.
fn none_kept(plan: &Plan<MainBus>, output: &Path, what: &str) {
    let eigenvector = plan.output(Nevpt2EigenvectorResponseStep);
    assert!(eigenvector.weights(0).is_none(), "{what}: none kept");
    for name in FILES {
        assert!(!output.join(name).exists(), "{what}: {name} is not written");
    }
}

/// The module's doc, SC then PC; then, under SC, without the request at
/// dynamic weights and at fixed weights under it.
/// Slow: two cc-pVDZ chains at dynamic weights from the SCF and a third
/// to the step (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pairs_mix_a_and_p_are_kept_and_the_states_are_nevpt2_responses() {
    if fb_core::testing::fast_tests() {
        return;
    }
    check("sc");
    check("pc");
    let plain = common::fresh_output("qd_nevpt2_dw_coupling_plain");
    none_kept(
        &to_pairs(config("sc", true, &plain), None),
        &plain,
        "without the request",
    );
    let fixed = common::fresh_output("qd_nevpt2_dw_coupling_fixed");
    let request = PairRequest {
        every_pair: true,
        coupling_pairs: true,
    };
    none_kept(
        &to_pairs(config("sc", false, &fixed), Some(request)),
        &fixed,
        "at fixed weights",
    );
}

/// The chain to `casscf_hessian_response` of QD state 2 under
/// `contraction` at dynamic weights, its files written into `output`,
/// under [`CouplingPairs`] where `asked`.
// FULL CHAIN: as `to_pairs`'.
fn to_cp(contraction: &str, output: &Path, asked: bool) -> Plan<MainBus> {
    let mut config = config(contraction, true, output);
    config
        .set_table("casscf_hessian_response", "write = true\n")
        .unwrap();
    let executor =
        Executor::new(config.resources.host_task_threads + config.resources.devices.len());
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(Nevpt2ResponseStep)
        .add(Nevpt2EigenvectorResponseStep)
        .add(HessianShellStep)
        .add(DfHessian::<Casscf>(PhantomData))
        .add(CasscfHessianResponseStep);
    if asked {
        dag.request(CasscfHessianResponseStep, CouplingPairs(true));
    }
    let bus = MainBus::setup(config, Backing::Real).unwrap();
    std::fs::create_dir_all(output).unwrap();
    let plan = dag.build(bus).unwrap();
    plan.budget(&executor).unwrap();
    let started = std::time::Instant::now();
    plan.execute(&executor).unwrap();
    println!(
        "{contraction} (request {asked}): ran in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    plan
}

/// The module's doc's `casscf_hessian_response` checks under
/// `contraction`; returns λ^x's three parts and D_x a_r.
fn check_pairs_h_lambda(contraction: &str) -> [Vec<f64>; 4] {
    let output = common::fresh_output(&format!("qd_nevpt2_dw_pairs_h_lambda_{contraction}"));
    let plan = to_cp(contraction, &output, true);
    let (cp, stacks) = (
        plan.output(CasscfHessianResponseStep),
        plan.output(DfHessian::<Casscf>(PhantomData)),
    );
    let d_a = cp.d_a();
    let (pairs, state) = cp
        .pairs_h_lambda()
        .expect("the pairs' rows under the request");
    assert_eq!(state.len(), d_a.len(), "the state's row is D_x a_r's shape");
    let off = d_a
        .iter()
        .zip(stacks.z_g_x())
        .zip(state)
        .map(|((d, g), h)| (d - (g + h)).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "{contraction}: the state's z·H_r·λ^x + z·g_r^(x) off D_x a_r {off:.2e} of {:.3e}",
        max_abs(d_a)
    );
    assert!(
        off <= LINEAR * max_abs(d_a),
        "{contraction}: the state's further column off D_x a_r by {off:e}"
    );
    let rows: Vec<&[f64]> = pairs.chunks(d_a.len()).collect();
    let r = plan.output(CasscfStep).energies().len();
    assert_eq!(rows.len(), r * (r - 1) / 2, "a row a pair");
    for (at, row) in rows.iter().enumerate() {
        assert!(row.iter().all(|x| x.is_finite()), "pair {at}: finite");
        println!(
            "{contraction} pair {at}: max |z·H_r·λ^x| {:.3e}",
            max_abs(row)
        );
        for (other, theirs) in rows.iter().enumerate().skip(at + 1) {
            assert!(row != theirs, "pair {at}'s row is pair {other}'s");
        }
    }
    assert!(output.join(PAIRS_FILE).is_file(), "{PAIRS_FILE} is written");
    let (o, c, t) = cp.lambda();
    [o.to_vec(), c.to_vec(), t.to_vec(), d_a.to_vec()]
}

/// The module's doc's `casscf_hessian_response` part, SC then PC, then
/// SC without the request.
/// Slow: three cc-pVDZ chains at dynamic weights from the SCF to the CP
/// columns (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pairs_z_h_lambda_is_a_further_column_and_the_states_is_d_a() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let asked = check_pairs_h_lambda("sc");
    check_pairs_h_lambda("pc");
    let plain = common::fresh_output("qd_nevpt2_dw_pairs_h_lambda_plain");
    let plan = to_cp("sc", &plain, false);
    let cp = plan.output(CasscfHessianResponseStep);
    assert!(
        cp.pairs_h_lambda().is_none(),
        "no pair row without the request"
    );
    assert!(
        !plain.join(PAIRS_FILE).exists(),
        "{PAIRS_FILE} is not written without the request"
    );
    let (o, c, t) = cp.lambda();
    for ((name, want), got) in
        ["λ_o", "λ_c", "Θ", "D_x a_r"]
            .iter()
            .zip(&asked)
            .zip([o, c, t, cp.d_a()])
    {
        assert_eq!(got.len(), want.len(), "{name}'s length");
        let off = common::max_abs_difference(got, want);
        println!(
            "{name} without the request off {off:.2e} of {:.3e}",
            max_abs(want)
        );
        assert!(
            off <= SAME * max_abs(want),
            "{name} off {off:e} without the request"
        );
    }
}
