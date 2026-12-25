//! What `nevpt2_eigenvector_response` keeps of each pair at
//! [`PairRequest::coupling_pairs`] on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "Steps"): on **`h2co_skew_ccpvdz_sa3_weighted`**,
//! `fb-mcscf`'s QD cubic point (the skew H₂CO in cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,3) at weights (0.5, 0.3, 0.2)), the SCF and the CASSCF loaded
//! from its run directory, SC, QD state 2, a plan built to the step alone.
//!
//! **The bars, by analysis, one run:**
//! - **Each pair's Z-vector residual at or under `[casscf]
//!   response_tolerance`**: the kept multipliers are the solve's own, the
//!   residual the solve's of them.
//! - **Each pair's own quantities**: no kept array of a pair equal to
//!   another pair's but ζ, ζ's pair matrix zero on and under its diagonal
//!   (wholly here, no two weights being equal), and Θ nonzero at every
//!   pair of roots. h_PQ
//!   recomputed from them is `fb-mcscf`'s numerator, which a step's test
//!   does not call (`docs/testing.md`, "The steps' tests").
//! - **The kept quantities read back bit for bit** from the step's files,
//!   and every one finite under the NaN fill.
//! - **Without the request** the run keeps nothing and writes no pair's
//!   file, its couplings within 1e-9 of the request's (the same solve to
//!   the same tolerance), and a record written at the request is refused
//!   by a load without it.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    CasscfStep, Config, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep,
    Nevpt2EigenvectorResponseStep, Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep,
    PairRequest, ScfStep,
};

/// The case.
const CASE: &str = "h2co_skew_ccpvdz_sa3_weighted";
/// The kept quantities' files.
const KEPT: [&str; 11] = [
    "nevpt2_pair_z.npy",
    "nevpt2_pair_z_ci.npy",
    "nevpt2_pair_z_core.npy",
    "nevpt2_pair_zeta.npy",
    "nevpt2_pair_theta.npy",
    "nevpt2_pair_h_bar.npy",
    "nevpt2_pair_lambda.npy",
    "nevpt2_pair_x.npy",
    "nevpt2_pair_densities.npy",
    "nevpt2_pair_three_center.npy",
    "nevpt2_pair_w_pq.npy",
];
/// The couplings without the request against with it, hartree/bohr.
const SOLVE: f64 = 1e-9;

/// QD state 2's fragment at SC, the step's files written into `output`,
/// with `input` loaded from that run.
fn loaded(input: Option<&Path>, output: &Path) -> Config {
    let tables = "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\nweights = [0.5, 0.3, 0.2]\n\
                  conv_tol_grad = 1e-10\n[nevpt2]\nquasi_degenerate = true\ncontraction = \"sc\"\n\
                  [hessian]\nroot = 2\n[nevpt2_eigenvector_response]\nwrite = true\n";
    let mut config = common::loaded(CASE, tables);
    if let Some(input) = input {
        config.options_mut::<Nevpt2EigenvectorResponseStep>().load = true;
        config.input = Some(input.to_path_buf());
    }
    config.output = Some(output.to_path_buf());
    config
}

/// [`loaded`]'s plan built to the step alone at `request`, run, or its
/// run's failure.
fn to_step(
    label: &str,
    input: Option<&Path>,
    output: &Path,
    request: PairRequest,
) -> fb_core::error_handling::Result<Plan<MainBus>> {
    let config = loaded(input, output);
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
        .request(Nevpt2EigenvectorResponseStep, request);
    let bus = MainBus::setup(config, Backing::Real)?;
    std::fs::create_dir_all(output).unwrap();
    let plan = dag.build(bus)?;
    plan.budget(&executor)?;
    let started = std::time::Instant::now();
    plan.execute(&executor)?;
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    Ok(plan)
}

/// Every pair's kept quantities of `plan`, in the files' order.
fn kept(plan: &Plan<MainBus>) -> Vec<[Vec<f64>; 11]> {
    let out = plan.output(Nevpt2EigenvectorResponseStep);
    (0..)
        .map_while(|at| out.pair(at))
        .map(|p| {
            [
                p.z,
                p.z_ci,
                p.z_core,
                p.zeta,
                p.theta,
                p.h_bar,
                p.lambda,
                p.x,
                p.densities,
                p.three_center,
                p.w_pq,
            ]
            .map(<[f64]>::to_vec)
        })
        .collect()
}

/// Each pair's residual, h_PQ recomputed from its kept quantities, the
/// files read back bit for bit, and the step without the request.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_skew_weighted_keeps_each_pairs_multipliers_and_densities() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let ran = common::fresh_output("qd_nevpt2_coupling_pairs_ran");
    let asked = PairRequest {
        every_pair: false,
        coupling_pairs: true,
    };
    let first = to_step("kept", None, &ran, asked).expect("the kept run");
    let out = first.output(Nevpt2EigenvectorResponseStep);
    let shared = first.bus().shared();
    let k = 3 * shared.dims.n_atom;
    let pairs = kept(&first);
    assert_eq!(pairs.len(), 3, "every pair of three states is kept");
    let tolerance = shared.config.options::<CasscfStep>().response_tolerance;
    for (at, residual) in out.residuals().iter().enumerate() {
        println!("pair {at}: residual {residual:.2e} of {tolerance:.0e}");
        assert!(*residual <= tolerance, "pair {at}: residual {residual:e}");
    }
    let n = out.spectrum().0.len();
    for (at, quantities) in pairs.iter().enumerate() {
        for (i, (name, q)) in KEPT.iter().zip(quantities).enumerate() {
            assert!(!q.is_empty(), "pair {at}: {name} is kept");
            assert!(
                q.iter().all(|v| v.is_finite()),
                "pair {at}: {name} is written"
            );
            // ζ is the equal-weight pairs' (`fb_mcscf::zvector`), zero here.
            for (other, theirs) in pairs.iter().enumerate().skip(at + 1).filter(|_| i != 3) {
                assert!(*q != theirs[i], "pair {at}: {name} is pair {other}'s");
            }
        }
        let zeta = &quantities[3];
        let lower = (0..n).flat_map(|s| (s..n).map(move |r| r + n * s));
        assert!(
            lower.map(|i| zeta[i]).all(|z| z == 0.0),
            "pair {at}: ζ on or under the diagonal"
        );
        let theta = &quantities[4];
        assert!(theta.iter().all(|t| *t != 0.0), "pair {at}: Θ {theta:?}");
    }
    assert_eq!(out.couplings().len(), pairs.len() * k);
    for name in KEPT {
        assert!(ran.join(name).is_file(), "{name} is written");
    }

    let back = common::fresh_output("qd_nevpt2_coupling_pairs_back");
    let second = to_step("loaded", Some(&ran), &back, asked).expect("the loaded run");
    assert!(
        kept(&second) == pairs,
        "the kept quantities read back bit for bit"
    );
    let loaded = second.output(Nevpt2EigenvectorResponseStep);
    assert!(loaded.couplings() == out.couplings() && loaded.residuals() == out.residuals());

    let plain = common::fresh_output("qd_nevpt2_coupling_pairs_plain");
    let third = to_step("plain", None, &plain, PairRequest::default()).expect("the plain run");
    let bare = third.output(Nevpt2EigenvectorResponseStep);
    assert!(
        bare.pair(0).is_none(),
        "nothing is kept without the request"
    );
    for name in KEPT {
        assert!(!plain.join(name).exists(), "{name} is not written");
    }
    let off = common::max_abs_difference(bare.couplings(), out.couplings());
    println!("the couplings without the request off {off:.2e} of {SOLVE:.0e}");
    assert!(
        off <= SOLVE,
        "the couplings without the request off {off:e}"
    );
    let record = std::fs::read_to_string(plain.join("nevpt2_eigenvector_response.json")).unwrap();
    assert!(
        !record.contains("coupling_pairs"),
        "the record is as before"
    );

    let refused = common::fresh_output("qd_nevpt2_coupling_pairs_refused");
    let Err(e) = to_step("refused", Some(&ran), &refused, PairRequest::default()) else {
        panic!("a record kept at the request loaded without it");
    };
    println!("refused: {}", e.message);
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{}", e.message);
}
