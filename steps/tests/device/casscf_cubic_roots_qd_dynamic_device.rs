//! `casscf_cubic_roots` beside a dynamically weighted QD `[nevpt2]` (tier
//! 4, `docs/nevpt2_cubic.md`, "Dynamic weights", "Steps"): each root's
//! scalars at the Lagrangian's z, along κ_nr in the global frame, on
//! `h2co_skew_ccpvdz_sa3` at `[casscf] dynamic_weights_beta = 3`, SC, the
//! Schwarz screen off: `fb-mcscf`'s QD harness's dynamic point
//! (`tests/data/nevpt2_cubic_point/qd_dynamic_point.json`, the skew H₂CO
//! SA-3, CAS(4,3), cc-pVDZ over cc-pVDZ-JKFIT), its CASSCF solved here.
//!
//! **Check (a)**, against `qd_dynamic_scalars`' arrays, each component
//! within twice its recorded error bar plus [`RELATIVE`] of its block's
//! largest:
//! - D_A E_s against the first array's energy rows (ẇ^A = W′ D_A E, the
//!   array's weight rows, is no output of the step's; its W′ is the
//!   method crate's, which a step's test does not call);
//! - D_ab E_s along the straight set's direction pairs ([`PAIRS`] over
//!   [`SEEDS`]) against the second array's energy rows, the step's along
//!   κ_nr plus the harness's κ_oo term, `qd_dynamic_koo.json`'s (eq. bch:
//!   the harness's line is C(R) e^{κ_nr + κ_oo}; `fb-mcscf`'s
//!   `root_path_three_roots_device.rs` writes the record and holds it).
//!
//! **The guard**: the converged weights against the point's within
//! [`WEIGHT_BAR`], one SA solution.
//!
//! **a_r** is `nevpt2_response`'s `weight_terms` a = Gᵀ Z within
//! [`A_BAR`] of its largest. Its path derivatives, in the global frame, are
//! checked where the conversion to the harness's path is built.
//!
//! The plan is the chain to the step by hand ([`plan`]), since `[cubic]`
//! beside a QD `[nevpt2]` is refused. Slow (`docs/testing.md`, "Slow
//! cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs, plans and host checks, outside any step's body"
)]

use crate::common;
use crate::qd_nevpt2_term_p_device as term_p;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan};
use fb_steps::{
    Casscf, CasscfCubicRootsStep, CasscfHessianResponseStep, CasscfStep, Config,
    CoreHamiltonianStep, DfHessian, EriStep, GuessStep, HessianShellStep, MainBus, MetricStep,
    Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep, ScfStep,
};

use common::fd;

/// The case's output directory.
const TEST: &str = "casscf_cubic_roots_qd_dynamic_device";
/// `[casscf] dynamic_weights_beta`, the point's.
const BETA: f64 = 3.0;
/// The straight set's seeds, `fb-mcscf`'s `nevpt2_cubic::straight::SEEDS`.
const SEEDS: [u64; 3] = [52_270, 52_271, 52_272];
/// The second array's direction pairs, as indices into [`SEEDS`].
const PAIRS: [[usize; 2]; 4] = [[0, 0], [0, 1], [0, 2], [1, 2]];
/// The bar's relative part, of a block's largest.
const RELATIVE: f64 = 1e-10;
/// The converged weights against the point's.
const WEIGHT_BAR: f64 = 1e-8;
/// a_r against the Lagrangian's, of their largest: one copy, rounding.
const A_BAR: f64 = 1e-12;

/// `fb-mcscf`'s harness file `file`.
fn point(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_cubic_point")
        .join(file)
}

/// A harness array in C order, and its shape.
fn array(file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = point(file);
    let shape = fb_io::npy::read_npy_shape(&at).expect(file);
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).expect(file);
    (shape, v)
}

/// A harness record's numbers under `key`.
fn numbers(record: &serde_json::Value, key: &str) -> Vec<f64> {
    (record[key].as_array().expect(key).iter())
        .map(|v| v.as_f64().expect(key))
        .collect()
}

/// A harness record.
fn record(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(point(file)).expect(file)).expect(file)
}

/// The case's config: `qd_nevpt2_term_p_device.rs`'s SC-QD at β =
/// [`BETA`], its Hessian's root 0, the Schwarz screen off.
// FULL CHAIN: the CASSCF at β = 3 is dynamically weighted, another shape
// than `h2co_skew_ccpvdz_sa3`'s run directory holds.
fn config(output: &Path) -> Config {
    let mut config = term_p::config("[hessian]\nroot = 0\n", None, None, output);
    config.options_mut::<CasscfStep>().dynamic_weights_beta = Some(BETA);
    config.options_mut::<EriStep>().schwarz_threshold = 0.0;
    config
}

/// The chain to `casscf_cubic_roots`, planned by hand as `run` makes a
/// plan: the SCF's, the CASSCF's, `nevpt2_response`, the Hessian's
/// `hessian_shell`, `df_hessian` and `casscf_hessian_response`, and the
/// step.
// FULL CHAIN: the CASSCF at β = 3 is dynamically weighted, another shape
// than `h2co_skew_ccpvdz_sa3`'s run directory holds.
fn plan(config: Config) -> Plan<MainBus> {
    let threads = config.resources.host_task_threads + config.resources.devices.len();
    let executor = Executor::new(threads);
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
        .add(HessianShellStep)
        .add(DfHessian::<Casscf>(PhantomData))
        .add(CasscfHessianResponseStep)
        .add(CasscfCubicRootsStep);
    let output = config.output.clone();
    let bus = MainBus::setup(config, Backing::Real).expect("the chain's setup");
    if let Some(output) = output {
        std::fs::create_dir_all(output).expect("the chain's output directory");
    }
    let plan = dag.build(bus).expect("the chain's plan");
    plan.budget(&executor).expect("the chain's budget");
    plan.execute(&executor).expect("the chain's run");
    plan
}

/// `got` against `want` within twice `bar` plus [`RELATIVE`] of `want`'s
/// largest, a component each, the largest ratio printed and held to 1.
fn check(name: &str, got: &[f64], (want, bar): (&[f64], &[f64])) {
    let relative = RELATIVE * max_abs(want);
    let mut worst = (0.0_f64, 0);
    for (at, ((g, w), b)) in got.iter().zip(want).zip(bar).enumerate() {
        let allowed = 2.0 * b + relative;
        let ratio = (g - w).abs() / allowed;
        if ratio > worst.0 {
            worst = (ratio, at);
        }
    }
    let at = worst.1;
    println!(
        "{name}: worst at {at}, {:+.12e} against {:+.12e}, {:.2} of its bar",
        got[at], want[at], worst.0
    );
    assert!(worst.0 <= 1.0, "{name} at {at} past its bar");
}

/// Check (a), the guard and a_r (the module's doc). Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_roots_scalars_at_the_lagrangians_z_are_the_harnesss() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let started = Instant::now();
    let plan = plan(config(&common::fresh_output(TEST)));
    println!("the chain: {:.1} s", started.elapsed().as_secs_f64());
    let (casscf, roots, lagrangian) = (
        plan.output(CasscfStep),
        plan.output(CasscfCubicRootsStep),
        plan.output(Nevpt2ResponseStep),
    );
    let r = casscf.energies().len();
    let n3 = roots.de_x().len() / r;

    // The guard: one SA solution.
    let at = record("qd_dynamic_point.json");
    let weights = numbers(&at["record"], "weights");
    let moved =
        (casscf.weights().iter().zip(&weights)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    println!("the weights against the point's: {moved:.3e}");
    assert!(moved <= WEIGHT_BAR, "the run's SA solution is the point's");

    // D_A E_s, the first array's block 0, `(b R + s) n3 + x`.
    let (shape, first) = array("qd_dynamic_scalars_first.npy");
    let (_, first_bar) = array("qd_dynamic_scalars_first_error_bar.npy");
    assert_eq!(shape, [4 * r, n3], "the first array's layout");
    let block = |b: usize| (b * r * n3)..((b + 1) * r * n3);
    let de_x = roots.de_x();
    let by_row = |v: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..r * n3).map(|at| v(at / n3, at % n3)).collect()
    };
    let total = by_row(&|s, x| de_x[s + r * x]);
    check("D_A E_s", &total, (&first[block(0)], &first_bar[block(0)]));

    // D_ab E_s along the pairs plus the harness's κ_oo terms, the second
    // array's energy rows, `s 4 + k`.
    let (shape, second) = array("qd_dynamic_scalars_second.npy");
    let (_, second_bar) = array("qd_dynamic_scalars_second_error_bar.npy");
    assert_eq!(shape, [3 * r, PAIRS.len()], "the second array's layout");
    let terms = numbers(&record("qd_dynamic_koo.json"), "terms");
    let directions = SEEDS.map(|seed| fd::direction(seed, n3));
    let de_xy = roots.de_xy();
    let along = (0..r * PAIRS.len()).map(|at| {
        let (s, [a, b]) = (at / PAIRS.len(), PAIRS[at % PAIRS.len()]);
        let (u, v) = (&directions[a], &directions[b]);
        let path: f64 = (0..n3)
            .flat_map(|x| (0..n3).map(move |y| (x, y)))
            .map(|(x, y)| u[x] * de_xy[s + r * (x + n3 * y)] * v[y])
            .sum();
        path + terms[at]
    });
    let along: Vec<f64> = along.collect();
    let rows = 0..r * PAIRS.len();
    check(
        "D_ab E_s",
        &along,
        (&second[rows.clone()], &second_bar[rows]),
    );

    // a_r, the Lagrangian's.
    let want = lagrangian.weight_terms()[1];
    let off = (roots.a().iter().zip(want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    println!("a_r against weight_terms: {off:.3e}");
    assert!(off <= A_BAR * max_abs(want), "a_r is the Lagrangian's");
}
