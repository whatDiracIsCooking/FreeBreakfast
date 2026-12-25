//! Term (i) of a QD state's NEVPT2 Hessian and its passes at each
//! coupling's W^PQ on a card (tier 4, `docs/nevpt2_cubic.md`, "Steps"):
//! on **`h2co_skew_ccpvdz_sa3_weighted`**, `fb-mcscf`'s QD cubic point
//! (the skew H₂CO in cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3) at weights (0.5,
//! 0.3, 0.2)), the SCF and the CASSCF loaded from its run directory, QD
//! state 2, SC and PC (PC at `[hessian] pc_floor` = 1e-10, the harness's).
//!
//! **The bars, by analysis, one run:**
//! - **Check (a)**: term (i) at W^P, the Hessian less its `term_ii`, and
//!   at each Q ≠ P `nevpt2_hessian_response`'s h^AB_PQ under
//!   `coupling_pairs`, along the harness's direction pairs (a, a), (a, b)
//!   and (b, c) (`nevpt2_cubic_qd_unequal_couplings_device`'s, seeds
//!   [`SEEDS`]) against element Q of
//!   `qd_unequal_couplings_second_<sc|pc>.npy`, D_uv of R_Pᵀ H_eff R_Q at
//!   R₀'s R (`qd_unequal_point.json`'s, Ψ_P Ψ_Q's sign matched to the
//!   run's by ρ_s = R_sP R_sQ): within twice that element's Richardson bar from its three
//!   rungs (R(h) = (4 D(h) − D(2h)) / 3, `couplings::richardson`'s form,
//!   at the record's step and rounding) plus [`CHECK_A`]. Under PC each
//!   Q ≠ P element with its pair's E_ρ share (`cp` and `root_hessian`)
//!   dropped misses by more than ten bars: the trace-0 W^PQ's path is
//!   seen.
//! - **The pairs' passes** at [`CouplingPairs`], `df_hessian`'s (its root
//!   right-hand sides among them), `nevpt2_hessian_skeleton`'s and
//!   `nevpt2_hessian_response`'s Z terms, E_ρ and ζ parts, and product
//!   and rotation rows under SC:
//!   every part finite under the
//!   NaN fill and none equal to another pair's but ζ's, zero at every
//!   pair here (no two weights equal) to within [`SAME`] of the pair's
//!   largest E_xy piece, a sum's round-off; without the request none
//!   kept and no pair's file written, the state's own parts within
//!   [`SAME`] of the request's.
//! - **The decomposition at the state's own ρ**: its E_xy pieces, W_PQ, D
//!   and W rebuilt the pairs' way, Σ_s ρ_s X(e_s) + X(w; z, ζ) − Σ_s w_s
//!   X(e_s), and its root right-hand side Σ_s ρ_s RHS(e_s), against its
//!   own pass at ρ, within [`LINEAR`] of each one's largest element: the
//!   pass is affine in the weights at fixed parameters and linear in the
//!   multipliers, and the right-hand side linear in ρ, so the two differ
//!   by a sum's round-off (`casscf_hessian_roots_device`'s `LINEAR_BAR`).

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
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfStep, Config, CoreHamiltonianStep, CouplingPairs,
    DfHessian, EriStep, GuessStep, Hessian, HessianShellStep, MainBus, MetricStep,
    Nevpt2EigenvectorResponseStep, Nevpt2HessianRequest, Nevpt2HessianResponseStep,
    Nevpt2HessianSkeletonStep, Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep, ScfStep,
};

/// The case.
const CASE: &str = "h2co_skew_ccpvdz_sa3_weighted";
/// The harness's set, beside `fb-mcscf`'s tests.
const SET: &str = "../mcscf/gpu/tests/data/nevpt2_cubic_point/qd_unequal_couplings";
/// The point the set is taken at, whose R at R₀ the set's M is over.
const POINT: &str = "../mcscf/gpu/tests/data/nevpt2_cubic_point/qd_unequal_point";
/// The straight set's seeds of the directions a, b and c.
const SEEDS: [u64; 3] = [52_270, 52_271, 52_272];
/// The direction pairs, `couplings::PAIRS`'.
const PAIRS: [(usize, usize); 3] = [(0, 0), (0, 1), (1, 2)];
/// The QD state, the harness's P.
const STATE: usize = 2;
/// Check (a)'s allowance past twice the Richardson bar, hartree/bohr².
const CHECK_A: f64 = 1e-7;
/// The pairs' files: `df_hessian`'s, `nevpt2_hessian_skeleton`'s, then
/// `nevpt2_hessian_response`'s Z terms', E_ρ and ζ parts' and product
/// and rotation rows'.
const PAIR_FILES: [&str; 13] = [
    "casscf_pair_explicit_hessian.npy",
    "casscf_pair_hessian_metric_weight.npy",
    "casscf_pair_hessian_densities.npy",
    "casscf_pair_zeta_skeleton.npy",
    "casscf_pair_zeta_mixed.npy",
    "casscf_pair_root_rhs_orbital.npy",
    "casscf_pair_root_rhs_ci.npy",
    "casscf_pair_root_rhs_theta.npy",
    "nevpt2_hessian_skeleton_pairs.npy",
    "nevpt2_hessian_pair_z_terms.npy",
    "nevpt2_hessian_pair_e_rho.npy",
    "nevpt2_hessian_pair_product.npy",
    "nevpt2_hessian_couplings.npy",
];
/// The state's own parts with the request against without it, of their
/// largest element: the same passes at the same inputs.
const SAME: f64 = 1e-10;
/// The state's rebuilt pieces against its own pass, of their largest
/// element: a sum's round-off.
const LINEAR: f64 = 1e-10;

/// QD state 2's Hessian under `contraction`, its parts apart, the
/// step's files written into `output`.
fn loaded(contraction: &str, output: &Path, extra: &str) -> Config {
    let floor = if contraction == "pc" {
        "pc_floor = 1e-10\n"
    } else {
        ""
    };
    let tables = format!(
        "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n\
         conv_tol_grad = 1e-10\n[nevpt2]\nquasi_degenerate = true\n\
         contraction = \"{contraction}\"\n[hessian]\nroot = {STATE}\nterms = true\n{floor}{extra}"
    );
    let mut config = common::loaded(CASE, &tables);
    config.output = Some(output.to_path_buf());
    config
}

/// `aᵀ H b`, `H` row-major.
fn contract(h: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    (0..n)
        .map(|i| a[i] * (0..n).map(|j| h[i * n + j] * b[j]).sum::<f64>())
        .sum()
}

/// The harness's R(h) and bar of each direction pair's element Q, and
/// its R at R₀, column Q at `Q n`.
fn harness(contraction: &str, q: usize) -> ([(f64, f64); 3], Vec<f64>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let d = fb_io::npy::read_npy(&dir.join(format!("{SET}_second_{contraction}.npy")))
        .unwrap()
        .data;
    let text = std::fs::read_to_string(dir.join(format!("{SET}.json"))).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    let r = &record["record"][contraction];
    assert_eq!(r["state"].as_u64(), Some(STATE as u64), "the harness's P");
    let h = r["h_second"].as_f64().unwrap();
    let sigma = r["sigma_second"][q].as_f64().unwrap();
    // [rung][pair][Q], read first axis fastest.
    let at = |rung: usize, pair: usize| d[rung + 3 * (pair + PAIRS.len() * q)];
    // couplings::richardson at p = 2: the rounding (4 + 1/4)/3 σ / h².
    let rounding = (4.0 + 0.25) / 3.0 * sigma / (h * h);
    let point = std::fs::read_to_string(dir.join(format!("{POINT}.json"))).unwrap();
    let point: serde_json::Value = serde_json::from_str(&point).unwrap();
    let states = point["record"]["states"].as_array().unwrap();
    let state = (states.iter())
        .find(|s| s["contraction"] == contraction)
        .unwrap();
    let r: Vec<f64> = (state["eigenvectors"].as_array().unwrap().iter())
        .map(|v| v.as_f64().unwrap())
        .collect();
    let ladders = [0, 1, 2].map(|pair| {
        let [d1, d2, d4] = [0, 1, 2].map(|rung| at(rung, pair));
        let (r1, r2): (f64, f64) = ((4.0 * d1 - d2) / 3.0, (4.0 * d2 - d4) / 3.0);
        (r1, (r1 - r2).abs() + rounding)
    });
    (ladders, r)
}

/// Term (i) of `plan`'s Hessian: its total less its `term_ii`.
fn term_i(plan: &Plan<MainBus>) -> Vec<f64> {
    let out = plan.output(Hessian::<Casscf>(PhantomData));
    let (_, ii) = out
        .terms()
        .find(|(name, _)| *name == "term_ii")
        .expect("a QD state's term (ii)");
    out.total().iter().zip(ii).map(|(t, i)| t - i).collect()
}

/// `a · b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Check (a) under `contraction` (the module's doc): at Q = P term (i),
/// at Q ≠ P h^AB_PQ, each in the harness's sign of Ψ_P and Ψ_Q; and with
/// E_ρ's share of each pair dropped where `drop`, each Q ≠ P element past
/// ten of its bars.
fn check_a(contraction: &str, drop: bool) {
    let output = common::fresh_output(&format!("qd_nevpt2_coupling_hessian_{contraction}"));
    let plan = to_pairs(contraction, &output, true, true);
    let h = term_i(&plan);
    let n = 3 * plan.bus().shared().dims.n_atom;
    let xx = n * n;
    let response = plan.output(Nevpt2HessianResponseStep);
    let couplings = response.couplings().expect("h^AB_PQ at the request");
    let rho = response.rho_pairs().expect("E_ρ's pairs at the request");
    let eigenvector = plan.output(Nevpt2EigenvectorResponseStep);
    let (_, vectors) = eigenvector.spectrum();
    let roots = vectors.len().isqrt();
    let dirs = SEEDS.map(|seed| common::fd::direction(seed, n));
    for q in 0..roots {
        let (ladders, r0) = harness(contraction, q);
        // ρ_s = R_sP R_sQ in the run's roots and the harness's: each
        // root's CI sign and each column's cancel in h^AB_PQ's sign but
        // for s_P s_Q, ρ's sign against the harness's.
        let rho_of = |r: &[f64]| -> Vec<f64> {
            (0..roots)
                .map(|s| r[s + roots * STATE] * r[s + roots * q])
                .collect()
        };
        let (p_, q_) = (STATE.min(q), STATE.max(q));
        // Row order over p < q.
        let pair = (0..p_).map(|p| roots - 1 - p).sum::<usize>() + q_ - p_ - 1;
        let (block, e_rho) = if q == STATE {
            (h.clone(), None)
        } else {
            let at = |p: &[f64], len: usize| p[pair * len..(pair + 1) * len].to_vec();
            let e_rho = at(rho, rho.len() / 3);
            let share: Vec<f64> = (0..xx).map(|i| e_rho[i] + e_rho[xx + i]).collect();
            (at(couplings, xx), Some(share))
        };
        let gauge = dot(&rho_of(vectors), &rho_of(&r0)).signum();
        for ((u, v), (want, bar)) in PAIRS.into_iter().zip(ladders) {
            let both = |m: &[f64]| {
                gauge * 0.5 * (contract(m, &dirs[u], &dirs[v]) + contract(m, &dirs[v], &dirs[u]))
            };
            let got = both(&block);
            let allowed = 2.0 * bar + CHECK_A;
            let miss = (got - want).abs();
            println!(
                "{contraction} Q = {q} ({u}, {v}): {got:.10e} against {want:.10e}, off \
                 {miss:.2e} of {allowed:.2e}, |value| {:.1} bars",
                want.abs() / bar
            );
            assert!(
                miss <= allowed,
                "{contraction} Q = {q} ({u}, {v}): off {miss:e}"
            );
            if let (true, Some(share)) = (drop, &e_rho) {
                let dropped = (got - both(share) - want).abs();
                println!(
                    "{contraction} Q = {q} ({u}, {v}): without E_ρ's share off {dropped:.2e}, \
                     {:.1} bars",
                    dropped / bar
                );
                assert!(
                    dropped > 10.0 * bar,
                    "{contraction} Q = {q} ({u}, {v}): E_ρ unseen"
                );
            }
        }
    }
}

/// Check (a) under SC, then PC, E_ρ's drop under PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn term_i_and_each_couplings_h_ab_pq_are_the_harness_second_differences_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        return;
    }
    check_a("sc", false);
    check_a("pc", true);
}

/// The plan to `df_hessian`, `nevpt2_hessian_skeleton` and
/// `nevpt2_hessian_response` under `contraction`, then the Hessian where
/// `hessian`, at [`CouplingPairs`] where `asked`, its files written into
/// `output`.
fn to_pairs(contraction: &str, output: &Path, asked: bool, hessian: bool) -> Plan<MainBus> {
    let config = loaded(
        contraction,
        output,
        "[df_hessian]\nwrite = true\n[nevpt2_hessian_skeleton]\nwrite = true\n\
         [nevpt2_hessian_response]\nwrite = true\n",
    );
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
        .add(Nevpt2HessianSkeletonStep)
        .add(CasscfHessianResponseStep)
        .add(Nevpt2HessianResponseStep);
    if hessian {
        dag.add(Hessian::<Casscf>(PhantomData));
    }
    if asked {
        let both = Nevpt2HessianRequest {
            kept_tangents: false,
            coupling_pairs: true,
        };
        dag.request(DfHessian::<Casscf>(PhantomData), CouplingPairs(true))
            .request(Nevpt2HessianSkeletonStep, CouplingPairs(true))
            .request(Nevpt2HessianResponseStep, both);
    }
    let bus = MainBus::setup(config, Backing::Real).unwrap();
    std::fs::create_dir_all(output).unwrap();
    let plan = dag.build(bus).unwrap();
    plan.budget(&executor).unwrap();
    let started = std::time::Instant::now();
    plan.execute(&executor).unwrap();
    let label = format!("{contraction} asked {asked}");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    plan
}

/// Every pair's parts of `plan`, [`PAIR_FILES`]' order, a pair's each.
fn pair_parts(plan: &Plan<MainBus>) -> Option<Vec<[Vec<f64>; 13]>> {
    let df = plan.output(DfHessian::<Casscf>(PhantomData));
    let skeleton = plan.output(Nevpt2HessianSkeletonStep);
    let (parts, skeletons) = (df.coupling_pairs()?, skeleton.pairs()?);
    let response = plan.output(Nevpt2HessianResponseStep);
    let (z_terms, rho) = (response.z_pairs()?.to_vec(), response.rho_pairs()?.to_vec());
    let product = response.product_pairs()?.to_vec();
    let couplings = response.couplings()?.to_vec();
    let pairs = 3;
    Some(
        (0..pairs)
            .map(|at| {
                let of = |p: &[f64]| {
                    let len = p.len() / pairs;
                    p[at * len..(at + 1) * len].to_vec()
                };
                [
                    of(parts[0]),
                    of(parts[1]),
                    of(parts[2]),
                    of(parts[3]),
                    of(parts[4]),
                    of(parts[5]),
                    of(parts[6]),
                    of(parts[7]),
                    of(skeletons),
                    of(&z_terms),
                    of(&rho),
                    of(&product),
                    of(&couplings),
                ]
            })
            .collect(),
    )
}

/// The state's own E_xy pieces, skeleton, Z terms (`z_lx`, `z_third`)
/// E_ρ and ζ parts (`cp`, `root_hessian`, `zeta`) and product and
/// rotation rows (`hvp` to `degenerate`) of `plan`.
fn own(plan: &Plan<MainBus>) -> [Vec<f64>; 5] {
    let df = plan.output(DfHessian::<Casscf>(PhantomData));
    let terms = df.terms().flat_map(|(_, t)| t.iter().copied()).collect();
    let skeleton = plan.output(Nevpt2HessianSkeletonStep).skeleton().to_vec();
    let response = plan.output(Nevpt2HessianResponseStep);
    let of = |names: &[&str]| {
        (response.parts())
            .filter(|(name, _)| names.contains(name))
            .flat_map(|(_, p)| p.iter().copied())
            .collect()
    };
    let (z_terms, rho) = (
        of(&["z_lx", "z_third"]),
        of(&["cp", "root_hessian", "zeta"]),
    );
    let rows = of(&[
        "hvp",
        "rotation_tau",
        "rotation_kappa",
        "koo_rows",
        "degenerate",
    ]);
    [terms, skeleton, z_terms, rho, rows]
}

/// The pairs' passes (the module's doc): at the request every pair's
/// parts finite and its own, ζ's zero to round-off at every pair here
/// (no two weights equal), the files written, and the state's pieces rebuilt the pairs'
/// way its own within [`LINEAR`]; without it none kept or written, and
/// the state's own parts within [`SAME`] of the request's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pairs_passes_are_finite_and_its_own_and_absent_without_the_request() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let ran = common::fresh_output("qd_nevpt2_coupling_hessian_pairs");
    let asked = to_pairs("sc", &ran, true, false);
    let pairs = pair_parts(&asked).expect("every pair's parts at the request");
    for (at, parts) in pairs.iter().enumerate() {
        for (i, (name, part)) in PAIR_FILES.iter().zip(parts).enumerate() {
            assert!(!part.is_empty(), "pair {at}: {name} is kept");
            assert!(part.iter().all(|v| v.is_finite()), "pair {at}: {name}");
            let top = max_abs(part);
            println!("pair {at}: max |{name}| {top:.3e}");
            if [3, 4].contains(&i) {
                let scale = max_abs(&parts[0]);
                assert!(
                    top <= SAME * scale,
                    "pair {at}: ζ's {name} at unequal weights, {top:e} of {scale:e}"
                );
                continue;
            }
            for (other, theirs) in pairs.iter().enumerate().skip(at + 1) {
                assert!(*part != theirs[i], "pair {at}: {name} is pair {other}'s");
            }
        }
    }
    for name in PAIR_FILES {
        assert!(ran.join(name).is_file(), "{name} is written");
    }
    let df = asked.output(DfHessian::<Casscf>(PhantomData));
    let rebuilt = df.coupling_state().expect("the state's rebuilt pieces");
    let terms: Vec<f64> = df.terms().flat_map(|(_, t)| t.iter().copied()).collect();
    let densities = [df.d(), df.energy_weighted()].concat();
    let [o, c, t] = df.root_rhs();
    let direct = [&terms[..], df.w(), &densities[..], o, c, t];
    let names = [
        "E_xy's pieces",
        "W_PQ",
        "D and W",
        "the root RHS's orbital",
        "the root RHS's CI",
        "the root RHS's Θ",
    ];
    for (what, (got, want)) in names.into_iter().zip(rebuilt.into_iter().zip(direct)) {
        let off = common::max_abs_difference(got, want);
        let top = max_abs(want);
        println!("{what} rebuilt at the state's ρ off {off:.2e} of {top:.3e}");
        assert!(off <= LINEAR * top, "{what} rebuilt: {off:e}");
    }

    let plain = common::fresh_output("qd_nevpt2_coupling_hessian_plain");
    let bare = to_pairs("sc", &plain, false, false);
    assert!(
        pair_parts(&bare).is_none(),
        "nothing kept without the request"
    );
    for name in PAIR_FILES {
        assert!(!plain.join(name).exists(), "{name} is not written");
    }
    for (what, (a, b)) in [
        "E_xy's pieces",
        "the skeleton",
        "the Z terms",
        "E_ρ and ζ",
        "the product and rotation rows",
    ]
    .into_iter()
    .zip(own(&asked).iter().zip(&own(&bare)))
    {
        let off = common::max_abs_difference(a, b);
        let top = max_abs(a);
        println!("{what} without the request off {off:.2e} of {top:.3e}");
        assert!(off <= SAME * top, "{what}: {off:e}");
    }
}
