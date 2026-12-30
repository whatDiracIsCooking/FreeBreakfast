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
//! - **`df_hessian`'s pairs at dynamic weights** (`casscf::hessian::coupling`
//!   at each pair's v): the state's E_xy pieces, W_PQ, D and W rebuilt the
//!   pairs' way at its v and (Z, z, Θ), its root right-hand side Σ_s v_s
//!   RHS(e_s), and its z·G_s^x through the pairs' path at its z, against
//!   its own pass, within [`LINEAR`] of each one's largest element: each
//!   is affine in v and linear in z at fixed parameters, so the two differ
//!   by a sum's round-off. Each pair's parts, z·G_s^x and skeleton finite
//!   under the NaN fill and none another pair's but ζ's, zero at dynamic
//!   weights within [`LINEAR`] of the pair's E_xy pieces; without the
//!   request none kept or written, the state's own within [`SAME`] of the
//!   request's at the same CASSCF, loaded from the request's run.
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
//! - **Without the request** (SC, at the SC run's CASSCF, the
//!   `nevpt2_hessian_response` leg's run): λ^x and D_x a_r within
//!   [`SAME`] of their largest elements of the request's, the same solve
//!   over the same columns; no pair row and no file written.
//!
//! **`nevpt2_hessian_response` under `coupling_pairs`**, SC and PC: each
//! pair's parts at its kept v, (Z, z, Θ) and a and p, its product with the
//! state's weight slot, and the state's own through the same path at
//! (P, P), each against its own pass.
//! - **E_ρ**: the state's L_Ax and L_xx from the pairs' one-hot pieces at
//!   its v, Σ_s v_s hot_s, at `df_hessian`'s right-hand side rebuilt the
//!   pairs' way, against `Rho::Mix`'s, within [`LINEAR`] of their largest
//!   element: the same pieces summed in another call, at a right-hand
//!   side that is a sum's round-off from the state's.
//! - **The product**: the state's five rows and ṗ through the pairs'
//!   function at W^P and its own z^c and adjoint against its own, within
//!   [`SAME`]: the same function at the same inputs.
//! - **The corrections**: D_x a_r rebuilt from `df_hessian`'s and
//!   `casscf_hessian_response`'s pairs' parts at the state's z against
//!   `d_a()` within [`LINEAR`] (the `casscf_hessian_response` leg's check, repeated as the input);
//!   `dynamic_first` and `dynamic_second` at it and the state's a, p and ṗ
//!   against its own within [`SAME`], D a's round-off under it.
//! - **Each pair's** Z terms, E_ρ and ζ parts, product rows, corrections
//!   and ṗ finite under the NaN fill and none equal to another pair's; the
//!   files written.
//! - **Without the request** (SC, at the SC run's CASSCF): nothing kept
//!   and no file written, and every part within [`SAME`] of the
//!   request's largest element, ζ's of its shares' (`zeta_shares`): zero
//!   at dynamic weights, the part is their sum's residue.
//!
//! **h^AB_PQ at dynamic weights** (`docs/nevpt2_cubic.md`, "A QD state",
//! eq. hab), SC and PC, of the same runs:
//! - **Check (a)**: each Q ≠ P's h^AB_PQ, every pair's part at its v and
//!   its `dynamic_first` and `dynamic_second` summed, along the set's
//!   direction pairs (a, a), (a, b) and (b, c) (seeds [`SEEDS`]) against
//!   element Q of `qd_dynamic_couplings_second_<sc|pc>.npy`, R(h) from
//!   its rungs, in the set's sign of Ψ_P Ψ_Q (sign(ρ_run · ρ_set), R the
//!   point's): within twice the record's `over` bar plus [`CHECK_A`].
//! - **The drop leg** (`DYNAMIC_CORRECTIONS_OFF`, W′ = W″ = 0, at each
//!   run's CASSCF): each pair's kept v its ρ = diag W^PQ exactly, so the
//!   control reaches the pairs' q and u as it does the state's; each
//!   element within twice the fixed-weight control's bar
//!   (`qd_dynamic_couplings_control_<sc|pc>.npy`, R(h) from its rungs)
//!   plus [`CHECK_A`]; and each element the weights' terms resolve,
//!   |R − the control| past [`TEN`] bars, missing R by more than ten bars:
//!   under PC every Q ≠ P element, under SC Q = 0's (SC's Q = 1 are 1 to
//!   4 bars from the control, and unresolved).

#![expect(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use std::marker::PhantomData;
use std::path::Path;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfStep, Config, CoreHamiltonianStep, CouplingPairs,
    DfHessian, EriStep, GuessStep, HessianShellStep, MainBus, MetricStep,
    Nevpt2EigenvectorResponseStep, Nevpt2HessianRequest, Nevpt2HessianResponseStep,
    Nevpt2HessianSkeletonStep, Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep, PairRequest,
    ScfStep,
};

use crate::common;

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
/// A part with the request against without it, of its largest element:
/// the same passes at the same inputs, `df_hessian`'s at the same CASSCF
/// with the NEVPT2 solves' last digits apart, λ^x and D_x a_r the same
/// solve in another run, its sums' round-off.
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

/// The state at (P, P), the pairs and the files of `plan`'s
/// `nevpt2_eigenvector_response` under `contraction`, its files in
/// `output` (the module's doc).
#[expect(
    clippy::too_many_lines,
    reason = "every check of one run's files, the pairs' reading the state's"
)]
fn check(contraction: &str, plan: &Plan<MainBus>, output: &Path) {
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

/// `df_hessian`'s pair files and `nevpt2_hessian_skeleton`'s.
const DF_FILES: [&str; 10] = [
    "casscf_pair_explicit_hessian.npy",
    "casscf_pair_hessian_metric_weight.npy",
    "casscf_pair_hessian_densities.npy",
    "casscf_pair_zeta_skeleton.npy",
    "casscf_pair_zeta_mixed.npy",
    "casscf_pair_root_rhs_orbital.npy",
    "casscf_pair_root_rhs_ci.npy",
    "casscf_pair_root_rhs_theta.npy",
    "casscf_pair_z_g_x.npy",
    "nevpt2_hessian_skeleton_pairs.npy",
];

/// The chain to `df_hessian` and `nevpt2_hessian_skeleton` under
/// `contraction` at dynamic weights, at [`CouplingPairs`] where `asked`,
/// the files written into `output`: the SCF and the CASSCF written there
/// too, or with `from` both loaded from that run's directory, so two runs
/// compared are at the same orbitals and roots, whose phases and last
/// digits two CASSCFs may pick apart.
// FULL CHAIN: the SCF is loaded through common::loaded; at β = 3 the CASSCF
// is another shape than the run directory holds, and this slow case runs it.
fn to_df(contraction: &str, output: &Path, asked: bool, from: Option<&Path>) -> Plan<MainBus> {
    let mut config = config(contraction, true, output);
    if let Some(from) = from {
        config.input = Some(from.to_path_buf());
        config.options_mut::<CasscfStep>().load = true;
    } else {
        config.options_mut::<ScfStep>().write = Some(true);
        config.options_mut::<CasscfStep>().write = Some(true);
    }
    config.options_mut::<DfHessian<Casscf>>().write = Some(true);
    config.options_mut::<Nevpt2HessianSkeletonStep>().write = Some(true);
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
        .add(Nevpt2HessianSkeletonStep);
    if asked {
        let both = PairRequest {
            every_pair: true,
            coupling_pairs: true,
        };
        dag.request(DfHessian::<Casscf>(PhantomData), CouplingPairs(true))
            .request(Nevpt2HessianSkeletonStep, CouplingPairs(true))
            .request(Nevpt2EigenvectorResponseStep, both);
    }
    let bus = MainBus::setup(config, Backing::Real).unwrap();
    std::fs::create_dir_all(output).unwrap();
    let plan = dag.build(bus).unwrap();
    plan.budget(&executor).unwrap();
    let started = std::time::Instant::now();
    plan.execute(&executor).unwrap();
    println!(
        "{contraction} asked {asked}: ran in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    plan
}

/// The state's own E_xy pieces, W_PQ, D then W, root right-hand side and
/// skeleton of `plan`.
fn own_df(plan: &Plan<MainBus>) -> Vec<Vec<f64>> {
    let df = plan.output(DfHessian::<Casscf>(PhantomData));
    let terms = df.terms().flat_map(|(_, t)| t.iter().copied()).collect();
    let [o, c, t] = df.root_rhs();
    let skeleton = plan.output(Nevpt2HessianSkeletonStep).skeleton().to_vec();
    Vec::from([
        terms,
        df.w().to_vec(),
        [df.d(), df.energy_weighted()].concat(),
        [o, c, t].concat(),
        skeleton,
    ])
}

/// `df_hessian`'s pairs at dynamic weights of `asked` under
/// `contraction`, its files in `output`, then without the request at its
/// CASSCF (the module's doc).
fn check_df(contraction: &str, asked: &Plan<MainBus>, output: &Path) {
    let df = asked.output(DfHessian::<Casscf>(PhantomData));
    let rebuilt = df.coupling_state().expect("the state's rebuilt pieces");
    let terms: Vec<f64> = df.terms().flat_map(|(_, t)| t.iter().copied()).collect();
    let densities = [df.d(), df.energy_weighted()].concat();
    let [o, c, t] = df.root_rhs();
    let [z_pairs, z_state] = df.coupling_z_g_x().expect("z·G_s^x at dynamic weights");
    let direct = [&terms[..], df.w(), &densities[..], o, c, t, df.z_g_x()];
    let names = [
        "E_xy's pieces",
        "W_PQ",
        "D and W",
        "the root RHS's orbital",
        "the root RHS's CI",
        "the root RHS's Θ",
        "z·G_s^x",
    ];
    let rebuilt = rebuilt.into_iter().chain([z_state]);
    for (what, (got, want)) in names.into_iter().zip(rebuilt.zip(direct)) {
        let off = common::max_abs_difference(got, want);
        let top = max_abs(want);
        println!(
            "{contraction}: {what} the pairs' way at the state's v off {off:.2e} of {top:.3e}"
        );
        assert!(
            off <= LINEAR * top,
            "{contraction}: {what} rebuilt: {off:e}"
        );
    }
    let parts = df.coupling_pairs().expect("every pair's parts");
    let skeletons = asked
        .output(Nevpt2HessianSkeletonStep)
        .pairs()
        .expect("the skeletons")
        .to_vec();
    let pairs = 3;
    let of = |p: &[f64], at: usize| p[at * p.len() / pairs..(at + 1) * p.len() / pairs].to_vec();
    let each: Vec<Vec<Vec<f64>>> = (0..pairs)
        .map(|at| {
            (parts.iter().copied().chain([z_pairs, &skeletons[..]]))
                .map(|p| of(p, at))
                .collect()
        })
        .collect();
    for (at, mine) in each.iter().enumerate() {
        for (i, (name, part)) in DF_FILES.iter().zip(mine).enumerate() {
            assert!(part.iter().all(|v| v.is_finite()), "pair {at}: {name}");
            let top = max_abs(part);
            println!("{contraction} pair {at}: max |{name}| {top:.3e}");
            if [3, 4].contains(&i) {
                let scale = max_abs(&mine[0]);
                assert!(
                    top <= LINEAR * scale,
                    "pair {at}: ζ's {name}, {top:e} of {scale:e}"
                );
                continue;
            }
            for (other, theirs) in each.iter().enumerate().skip(at + 1) {
                assert!(*part != theirs[i], "pair {at}: {name} is pair {other}'s");
            }
        }
    }
    for name in DF_FILES {
        assert!(output.join(name).is_file(), "{name} is written");
    }
    let plain = common::fresh_output(&format!("qd_nevpt2_dw_coupling_df_plain_{contraction}"));
    let bare = to_df(contraction, &plain, false, Some(output));
    none_kept(&bare, &plain, "without the request");
    let df = bare.output(DfHessian::<Casscf>(PhantomData));
    assert!(
        df.coupling_pairs().is_none() && df.coupling_z_g_x().is_none(),
        "none kept"
    );
    for name in DF_FILES {
        assert!(!plain.join(name).exists(), "{name} is not written");
    }
    for (k, (a, b)) in own_df(asked).iter().zip(&own_df(&bare)).enumerate() {
        let off = common::max_abs_difference(a, b);
        println!(
            "{contraction}: own part {k} without the request off {off:.2e} of {:.3e}",
            max_abs(a)
        );
        assert!(
            off <= SAME * max_abs(a),
            "{contraction}: own part {k}: {off:e}"
        );
    }
}

/// The module's doc, SC then PC, each over one chain to `df_hessian`
/// and `nevpt2_hessian_skeleton` at the requests, then one without them at
/// its CASSCF; then, under SC, at fixed weights under the request.
/// Slow: two cc-pVDZ chains at dynamic weights from the SCF, two from
/// their CASSCFs and a third to `nevpt2_eigenvector_response`
/// (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pairs_passes_at_dynamic_weights_are_the_states_own_through_the_pairs_path() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for contraction in ["sc", "pc"] {
        let output = common::fresh_output(&format!("qd_nevpt2_dw_coupling_{contraction}"));
        let plan = to_df(contraction, &output, true, None);
        check(contraction, &plan, &output);
        check_df(contraction, &plan, &output);
    }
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

/// The module's doc's `casscf_hessian_response` checks of `plan` under
/// `contraction`, its files in `output`; returns λ^x's three parts and
/// D_x a_r.
fn check_pairs_h_lambda(contraction: &str, plan: &Plan<MainBus>, output: &Path) -> [Vec<f64>; 4] {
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

/// `nevpt2_hessian_response`'s pairs' files at dynamic weights.
const DYNAMIC_FILES: [&str; 2] = [
    "nevpt2_hessian_pair_dynamic.npy",
    "nevpt2_hessian_pair_p_dot.npy",
];

/// The chain to `nevpt2_hessian_response` of QD state 2 under
/// `contraction` at dynamic weights, its files written into `output`,
/// under [`Nevpt2HessianRequest::coupling_pairs`] where `asked`: the SCF
/// and the CASSCF written there too, or with `from` both loaded from that
/// run's directory, as `to_df`'s.
// FULL CHAIN: as `to_df`'s.
fn to_response(
    contraction: &str,
    output: &Path,
    asked: bool,
    from: Option<&Path>,
) -> Plan<MainBus> {
    let mut config = config(contraction, true, output);
    if let Some(from) = from {
        config.input = Some(from.to_path_buf());
        config.options_mut::<CasscfStep>().load = true;
    } else {
        config.options_mut::<ScfStep>().write = Some(true);
        config.options_mut::<CasscfStep>().write = Some(true);
    }
    for table in ["casscf_hessian_response", "nevpt2_hessian_response"] {
        config.set_table(table, "write = true\n").unwrap();
    }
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
        .add(CasscfHessianResponseStep)
        .add(Nevpt2HessianSkeletonStep)
        .add(Nevpt2HessianResponseStep);
    if asked {
        let pairs = Nevpt2HessianRequest {
            kept_tangents: false,
            coupling_pairs: true,
        };
        dag.request(Nevpt2HessianResponseStep, pairs);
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

/// `got` against `want` within `bar` of `want`'s largest element, named
/// `name`.
fn within(name: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{name}'s length");
    let off = common::max_abs_difference(got, want);
    println!("{name} off {off:.2e} of {:.3e}", max_abs(want));
    assert!(off <= bar * max_abs(want), "{name} off {off:e}");
}

/// Each of `blocks`' `len`-long rows finite and none another's, named
/// `name`.
fn distinct(name: &str, blocks: &[f64], len: usize) {
    let rows: Vec<&[f64]> = blocks.chunks(len).collect();
    for (at, row) in rows.iter().enumerate() {
        assert!(
            row.iter().all(|x| x.is_finite()),
            "{name} pair {at}: finite"
        );
        for (other, theirs) in rows.iter().enumerate().skip(at + 1) {
            assert!(row != theirs, "{name}: pair {at}'s is pair {other}'s");
        }
    }
}

/// The module's doc's `casscf_hessian_response` and
/// `nevpt2_hessian_response` checks under `contraction`; returns the run,
/// its output directory, whose SCF and CASSCF a run without the request
/// loads, and λ^x's three parts and D_x a_r.
fn check_response(contraction: &str) -> (Plan<MainBus>, std::path::PathBuf, [Vec<f64>; 4]) {
    let output = common::fresh_output(&format!("qd_nevpt2_dw_pairs_response_{contraction}"));
    let plan = to_response(contraction, &output, true, None);
    let lambda = check_pairs_h_lambda(contraction, &plan, &output);
    let response = plan.output(Nevpt2HessianResponseStep);
    let cp = plan.output(CasscfHessianResponseStep);
    let part = |name: &str| {
        let (_, p) = (response.parts()).find(|(n, _)| *n == name).unwrap();
        p.to_vec()
    };
    let [e_rho, rows, p_dot, corrections, d_a, own_p_dot] = response
        .dynamic_state()
        .expect("the state through the pairs' path");
    let xx = part("hvp").len();
    let n = plan.output(CasscfStep).energies().len();
    within(
        &format!("{contraction}: E_ρ through the pairs' path"),
        e_rho,
        &[part("cp"), part("root_hessian")].concat(),
        LINEAR,
    );
    let names = [
        "hvp",
        "rotation_tau",
        "rotation_kappa",
        "koo_rows",
        "degenerate",
    ];
    for (name, got) in names.iter().zip(rows.chunks(xx)) {
        let what = format!("{contraction}: {name} through the pairs' function");
        within(&what, got, &part(name), SAME);
    }
    within(&format!("{contraction}: ṗ"), p_dot, own_p_dot, SAME);
    within(
        &format!("{contraction}: D_x a_r rebuilt"),
        d_a,
        &cp.d_a()[..d_a.len()],
        LINEAR,
    );
    within(
        &format!("{contraction}: the corrections"),
        corrections,
        &[part("dynamic_first"), part("dynamic_second")].concat(),
        SAME,
    );
    let pairs = n * (n - 1) / 2;
    let [dynamic, p_dots] = response.dynamic_pairs().expect("the pairs' corrections");
    let z = response.z_pairs().expect("the pairs' Z terms");
    let rho = response.rho_pairs().expect("the pairs' E_ρ");
    let product = response.product_pairs().expect("the pairs' rows");
    for (name, blocks) in [
        ("Z terms", z),
        ("E_ρ and ζ", rho),
        ("product rows", product),
        ("corrections", dynamic),
        ("ṗ", p_dots),
    ] {
        println!("{contraction} pairs' {name}: max {:.3e}", max_abs(blocks));
        distinct(
            &format!("{contraction}: {name}"),
            blocks,
            blocks.len() / pairs,
        );
    }
    for file in DYNAMIC_FILES {
        assert!(output.join(file).is_file(), "{file} is written");
    }
    drop((response, cp));
    (plan, output, lambda)
}

/// The module's doc's `casscf_hessian_response` and
/// `nevpt2_hessian_response` parts, SC then PC, then SC without the
/// request at the SC run's CASSCF.
/// Slow: three cc-pVDZ chains at dynamic weights from the SCF to the
/// NEVPT2 Hessian's response (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pairs_d_a_and_corrections_at_dynamic_weights_are_the_states_through_the_pairs_path() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let (asked, from, lambda) = check_response("sc");
    check_a("sc", &asked);
    let (pc, from_pc, _) = check_response("pc");
    check_a("pc", &pc);
    drop(pc);
    dropped("sc", &from);
    dropped("pc", &from_pc);
    let plain = common::fresh_output("qd_nevpt2_dw_pairs_response_plain");
    let plan = to_response("sc", &plain, false, Some(&from));
    let (cp, response) = (
        plan.output(CasscfHessianResponseStep),
        plan.output(Nevpt2HessianResponseStep),
    );
    assert!(
        cp.pairs_h_lambda().is_none(),
        "no pair row without the request"
    );
    assert!(
        response.dynamic_pairs().is_none() && response.dynamic_state().is_none(),
        "nothing kept without the request"
    );
    for file in DYNAMIC_FILES.iter().chain([&PAIRS_FILE]) {
        assert!(
            !plain.join(file).exists(),
            "{file} is not written without the request"
        );
    }
    let (o, c, t) = cp.lambda();
    for ((name, want), got) in
        (["λ_o", "λ_c", "Θ", "D_x a_r"].iter())
            .zip(&lambda)
            .zip([o, c, t, cp.d_a()])
    {
        within(&format!("{name} without the request"), got, want, SAME);
    }
    // ζ is zero at dynamic weights, its part the residue of its shares'
    // sum: its scale is theirs (the report's `zeta_shares`).
    let want = asked.output(Nevpt2HessianResponseStep);
    let shares = want.report().zeta_shares.expect("a QD state's ζ shares");
    for ((name, got), (_, want)) in response.parts().zip(want.parts()) {
        let off = common::max_abs_difference(got, want);
        let scale = if name == "zeta" {
            shares
        } else {
            max_abs(want)
        };
        println!("{name} without the request off {off:.2e} of {scale:.3e}");
        assert!(
            off <= SAME * scale,
            "{name} off {off:e} without the request"
        );
    }
}

/// The harness's h^AB_PQ set at the dynamic point, beside `fb-mcscf`'s
/// tests.
const COUPLINGS: &str = "../mcscf/gpu/tests/data/nevpt2_cubic_point/qd_dynamic_couplings";
/// The set's seeds of the directions a, b and c.
const SEEDS: [u64; 3] = [52_270, 52_271, 52_272];
/// The direction pairs, `couplings::PAIRS`'.
const DIRECTION_PAIRS: [(usize, usize); 3] = [(0, 0), (0, 1), (1, 2)];
/// Check (a)'s allowance past twice an element's bar, hartree/bohr².
const CHECK_A: f64 = 1e-7;
/// The bars a dropped term's miss is past, where it resolves.
const TEN: f64 = 10.0;

/// One element of the set: Q, the direction pair, R(h) and its bar
/// (the record's `over`), and the fixed-weight control's R(h) and bar.
struct Element {
    q: usize,
    pair: usize,
    value: (f64, f64),
    control: (f64, f64),
}

/// R(h) = (4 D(h) − D(2h)) / 3 of a ladder `[D(h), D(2h), D(4h)]` and
/// its bar, |R(h) − R(2h)| plus the rounding (4 + 1/4)/3 σ / h²
/// (`couplings::richardson`'s form at p = 2).
fn richardson([d1, d2, d4]: [f64; 3], h: f64, sigma: f64) -> (f64, f64) {
    let (r1, r2) = ((4.0 * d1 - d2) / 3.0, (4.0 * d2 - d4) / 3.0);
    (r1, (r1 - r2).abs() + (4.0 + 0.25) / 3.0 * sigma / (h * h))
}

/// The set's Q ≠ P elements under `contraction`, and the point's R
/// (column Q at `Q n`).
fn the_set(contraction: &str) -> (Vec<Element>, Vec<f64>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let read = |what: &str| {
        let file = dir.join(format!("{COUPLINGS}_{what}_{contraction}.npy"));
        fb_io::npy::read_npy(&file).unwrap().data
    };
    let (second, control) = (read("second"), read("control"));
    let text = std::fs::read_to_string(dir.join(format!("{COUPLINGS}.json"))).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    let (r, c) = (
        &record["record"][contraction],
        &record["record"]["control"][contraction],
    );
    assert_eq!(r["state"].as_u64(), Some(STATE as u64), "the set's P");
    let over = r["over"].as_array().unwrap();
    let mut elements = Vec::new();
    for q in (0..3).filter(|&q| q != STATE) {
        for (pair, (u, v)) in DIRECTION_PAIRS.into_iter().enumerate() {
            // [rung][pair][Q], read first axis fastest.
            let ladder = |d: &[f64]| [0, 1, 2].map(|rung| d[rung + 3 * (pair + 3 * q)]);
            let sigma = |r: &serde_json::Value, key: &str| r[key][q].as_f64().unwrap();
            let (value, _) = richardson(
                ladder(&second),
                r["h_second"].as_f64().unwrap(),
                sigma(r, "sigma_second"),
            );
            let bar = (over.iter())
                .find(|o| {
                    o["q"].as_u64() == Some(q as u64) && o["pair"] == serde_json::json!([u, v])
                })
                .and_then(|o| o["bar"].as_f64())
                .expect("the record's bar of each Q ≠ P element");
            let control = richardson(
                ladder(&control),
                c["h"].as_f64().unwrap(),
                sigma(c, "sigma"),
            );
            elements.push(Element {
                q,
                pair,
                value: (value, bar),
                control,
            });
        }
    }
    let point = std::fs::read_to_string(dir.join(POINT)).unwrap();
    let point: serde_json::Value = serde_json::from_str(&point).unwrap();
    let states = point["record"]["states"].as_array().unwrap();
    let state = (states.iter())
        .find(|s| s["contraction"] == contraction)
        .unwrap();
    let vectors = (state["eigenvectors"].as_array().unwrap().iter())
        .map(|v| v.as_f64().unwrap())
        .collect();
    (elements, vectors)
}

/// `plan`'s h^AB_PQ at each of `elements`, along its direction pair,
/// in the set's sign of Ψ_P Ψ_Q: sign(ρ_run · ρ_set), ρ_s = R_sP R_sQ
/// (each root's CI sign and each column's cancel in h^AB_PQ but for
/// s_P s_Q, ρ's sign against the set's).
fn contracted(plan: &Plan<MainBus>, (elements, r0): (&[Element], &[f64])) -> Vec<f64> {
    let response = plan.output(Nevpt2HessianResponseStep);
    let couplings = response.couplings().expect("h^AB_PQ at the request");
    let ev = plan.output(Nevpt2EigenvectorResponseStep);
    let (_, vectors) = ev.spectrum();
    let roots = vectors.len().isqrt();
    let n = 3 * plan.bus().shared().dims.n_atom;
    let dirs = SEEDS.map(|seed| common::fd::direction(seed, n));
    let contract = |h: &[f64], a: &[f64], b: &[f64]| -> f64 {
        (0..n)
            .map(|i| a[i] * (0..n).map(|j| h[i * n + j] * b[j]).sum::<f64>())
            .sum()
    };
    let rho = |r: &[f64], q: usize| -> Vec<f64> {
        (0..roots)
            .map(|s| r[s + roots * STATE] * r[s + roots * q])
            .collect()
    };
    (elements.iter())
        .map(|e| {
            let (p, q) = (STATE.min(e.q), STATE.max(e.q));
            // Row order over p < q.
            let at = (0..p).map(|s| roots - 1 - s).sum::<usize>() + q - p - 1;
            let h = &couplings[at * n * n..(at + 1) * n * n];
            let gauge = (rho(vectors, e.q).iter().zip(rho(r0, e.q)))
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .signum();
            let (u, v) = DIRECTION_PAIRS[e.pair];
            gauge * 0.5 * (contract(h, &dirs[u], &dirs[v]) + contract(h, &dirs[v], &dirs[u]))
        })
        .collect()
}

/// Check (a) of `plan` under `contraction` (the module's doc): each Q ≠
/// P element within twice its bar plus [`CHECK_A`]; and each one's
/// visibility, |R − the control| in bars.
fn check_a(contraction: &str, plan: &Plan<MainBus>) {
    let (elements, r0) = the_set(contraction);
    for (e, got) in elements.iter().zip(contracted(plan, (&elements, &r0))) {
        let ((want, bar), (held, _)) = (e.value, e.control);
        let (miss, allowed) = ((got - want).abs(), 2.0 * bar + CHECK_A);
        println!(
            "{contraction} Q = {} {:?}: {got:.10e} against {want:.10e}, off {miss:.2e} of \
             {allowed:.2e}; the weights' terms {:.1} bars",
            e.q,
            DIRECTION_PAIRS[e.pair],
            (want - held).abs() / bar
        );
        assert!(
            miss <= allowed,
            "{contraction} Q = {} {:?}: off {miss:e}",
            e.q,
            DIRECTION_PAIRS[e.pair]
        );
    }
}

/// The drop leg under `contraction`, at the CASSCF of the run in `from`
/// (the module's doc): with `DYNAMIC_CORRECTIONS_OFF` set, each pair's
/// kept v its ρ = diag W^PQ exactly (the control reaches the pairs' q and
/// u), each Q ≠ P element within check (a)'s bar of the fixed-weight
/// control's, and each one the weights' terms resolve (|R − the control|
/// past ten bars) missing R by more than ten bars.
fn dropped(contraction: &str, from: &Path) {
    let output = common::fresh_output(&format!("qd_nevpt2_dw_pairs_dropped_{contraction}"));
    // Bound before the run, so the run is dropped first: the guard's count
    // as it drops is the one it found.
    let _card = common::hold_the_card();
    fb_steps::DYNAMIC_CORRECTIONS_OFF.store(true, std::sync::atomic::Ordering::Relaxed);
    let plan = std::panic::catch_unwind(|| to_response(contraction, &output, true, Some(from)));
    fb_steps::DYNAMIC_CORRECTIONS_OFF.store(false, std::sync::atomic::Ordering::Relaxed);
    let plan = plan.unwrap_or_else(|e| std::panic::resume_unwind(e));
    let ev = plan.output(Nevpt2EigenvectorResponseStep);
    let (_, vectors) = ev.spectrum();
    let r = vectors.len().isqrt();
    let at_pairs = (0..r).flat_map(|p| (p + 1..r).map(move |q| (p, q)));
    for (at, (p, q)) in at_pairs.enumerate() {
        let kept = ev.weights(at).expect("each pair's v at dynamic weights");
        let off = (0..r)
            .map(|s| (kept.mix[s] - vectors[s + r * p] * vectors[s + r * q]).abs())
            .fold(0.0_f64, f64::max);
        println!("{contraction} dropped: pair ({p}, {q})'s v off its ρ by {off:.2e}");
        assert_eq!(
            off, 0.0,
            "{contraction}: the control keeps pair ({p}, {q})'s q and u"
        );
    }
    drop(ev);
    let (elements, r0) = the_set(contraction);
    for (e, got) in elements.iter().zip(contracted(&plan, (&elements, &r0))) {
        let ((want, bar), (held, held_bar)) = (e.value, e.control);
        let (miss, against) = ((got - want).abs(), (got - held).abs());
        let resolves = (want - held).abs() > TEN * bar;
        println!(
            "{contraction} dropped Q = {} {:?}: off {miss:.2e}, {:.1} bars (resolves: \
             {resolves}); against the control off {against:.2e}, of its bar {held_bar:.2e}",
            e.q,
            DIRECTION_PAIRS[e.pair],
            miss / bar
        );
        assert!(
            against <= 2.0 * held_bar + CHECK_A,
            "{contraction} Q = {} {:?}: the control's run is not the fixed-weight control",
            e.q,
            DIRECTION_PAIRS[e.pair]
        );
        if resolves {
            assert!(
                miss > TEN * bar,
                "{contraction} Q = {} {:?}: the weights' terms unseen",
                e.q,
                DIRECTION_PAIRS[e.pair]
            );
        }
    }
}
