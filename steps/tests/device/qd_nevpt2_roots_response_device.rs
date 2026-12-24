//! Several QD states' `nevpt2_response` in one plan on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "Steps", "Config"): `[gradient] roots = [0,
//! 2]` beside `[nac] states = [0, 1]` over `[nevpt2] quasi_degenerate`, a
//! plan built to `nevpt2_response` ([`to_response`]), on `fb-mcscf`'s
//! carried **`h8_ring_sto3g_sa3`** (SC, the SCF and the CASSCF loaded from
//! its run directory), against the plans at `[gradient] root = 0` and
//! `root = 2` in the same process. The step's QD point is built once and
//! each state's Lagrangian solved on the same tenants, so a dry budget of
//! the two states' plan declares the scratch of the one state's. Its files
//! (`docs/step_files.md`, "Files") hold each state's slab on a trailing
//! axis, checked against the `Output` and loaded back byte for byte, a
//! file being bytes, with no bar; and so do H̃'s ρ, once in the record,
//! and each column's carried start read back from the load
//! (`Nevpt2ResponseOutput::carried`).
//!
//! **The bars, by analysis, one run.** One functional a state over one
//! loaded CASSCF, each Z-vector solved apart to `[casscf]
//! response_tolerance` t in each plan, so the plans differ by the GPU's
//! reduction order and the solves' stops, ‖∂E‖ t / ρ, not bit for bit
//! (`qd_nevpt2_gradient_and_nac_device.rs`, "The bars", the same):
//! - **Each state's E_corr, H_eff's eigenvalues and the gate's blocks
//!   within [`APART`], 1e-8**, and each state's solve under t.
//! - **The coupling's report (E_Q − E_P, h_PQ's Φ, z^c's largest and
//!   gate) within 1e-8 / |E_1 − E_0|**, the numerator's error over the gap,
//!   and each of its solves under t.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::PathBuf;

use fb_core::error_handling::{ErrorKind, Status};
use fb_core_gpu::budget::{Backing, Caps, Kind, Ledger};
use fb_core_gpu::device::{DeviceSlice, Part, Stream};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    CasscfStep, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep, Nevpt2ResponseStep,
    OrthogonalizerStep, OverlapStep, ScfStep,
};

/// The bar of each state's top level and the coupling's numerator (the
/// module's "The bars").
const APART: f64 = 1e-8;
/// The case.
const RING: &str = "h8_ring_sto3g_sa3";
/// The coupling beside every plan.
const NAC: &str = "contraction = \"sc\"\n[nac]\nstates = [0, 1]\n";

/// The plan to `nevpt2_response` of the ring's config, the SCF and the
/// CASSCF loaded, with `keys` in `[gradient]` after [`NAC`], writing into
/// `output` and with `input`, where set, the run's input, budgeted on
/// `backing`, and run where it is real, made as `run` makes it, its output
/// made as `run` makes it, beside the run's outcome.
fn to_response(
    keys: &str,
    (output, input): (Option<PathBuf>, Option<PathBuf>),
    backing: Backing,
) -> (Plan<MainBus>, Status) {
    let path = common::data(&format!("nevpt2_gradient/{RING}.toml"));
    let text = std::fs::read_to_string(path).unwrap();
    let tables = format!("{}{NAC}[gradient]\n{keys}", common::from_casscf(&text));
    let mut config = common::loaded(RING, &tables);
    config.output = output;
    if input.is_some() {
        config.input = input;
    }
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
        .add(Nevpt2ResponseStep);
    let bus = MainBus::setup(config, backing).expect("the plan's setup");
    let plan = dag.build(bus).expect("the plan");
    plan.budget(&executor).expect("the plan's budget");
    let mut ran = Ok(());
    if backing == Backing::Real {
        // `run` makes the output once setup has refused one that exists.
        if let Some(dir) = &plan.bus().shared().config.output {
            std::fs::create_dir_all(dir).unwrap();
        }
        let started = std::time::Instant::now();
        ran = plan.execute(&executor).map(drop);
        println!("ran in {:.1} s", started.elapsed().as_secs_f64());
    }
    (plan, ran)
}

/// [`to_response`] at `keys`, writing nothing, its run's success expected.
fn ran(keys: &str, backing: Backing) -> Plan<MainBus> {
    let (plan, ran) = to_response(keys, (None, None), backing);
    ran.expect("the plan's run");
    plan
}

/// `nevpt2_response`'s scratch regions in `plan`'s ledger: each its GPU,
/// kind and bytes.
fn scratch(plan: &Plan<MainBus>) -> Vec<(usize, Kind, u64)> {
    let regions = plan.bus().ledger().regions();
    (regions.into_iter())
        .filter(|r| r.step == "nevpt2_response")
        .map(|r| (r.gpu, r.kind, r.bytes))
        .collect()
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `part`, on gpu0, brought back on a stream of the test's own
/// (`common::download`'s, of a part).
#[allow(
    clippy::disallowed_methods,
    reason = "a test's read of an Output, outside any step's body"
)]
fn fetch(part: &Part<'_, f64>) -> Vec<f64> {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let host = ledger.budget("test").pinned::<f64>(0, part.len());
    let host = Stream::new(0).download(host, part).unwrap().sync().unwrap();
    host.to_vec()
}

/// `out`'s carried start at the CASSCF's `weights`, on the host: ρ and
/// each column's (Z, z, Θ).
fn carried(out: &fb_steps::Nevpt2ResponseOutput, weights: &[f64]) -> (f64, Vec<[Vec<f64>; 3]>) {
    let (rho, columns) = out.carried(weights).expect("a carried start");
    let columns = (columns.iter())
        .map(|(z_o, z_c, theta)| [fetch(z_o), fetch(z_c), theta.clone()])
        .collect();
    (rho, columns)
}

/// `nevpt2_response`'s arrays of two states, a state each on their
/// trailing axis.
const ARRAYS: [&str; 6] = [
    "nevpt2_z_orbital.npy",
    "nevpt2_z_ci.npy",
    "nevpt2_inactive.npy",
    "nevpt2_adjoint_h.npy",
    "nevpt2_adjoint_lambda.npy",
    "nevpt2_adjoint_x.npy",
];

/// `roots = [0, 2]` beside the coupling: on a dry budget the scratch of
/// `root = 0`'s plan, then each state's top level and spectrum, and the
/// coupling's report, the one-state plans' within the module's bars, every
/// solve under `[casscf] response_tolerance`. Its files, written under
/// `[nevpt2_response] write`: each state's slab of each array the
/// `Output`'s for that state exactly (z^c's by its largest |z^c|, the one
/// the `Output` says of it); the record's `rho` H̃'s, once, and each
/// column's carried start the λ its entry returned, exactly; a second run
/// loading them writes the record and every array again byte for byte, its
/// carried start the first's; and they are refused loaded at
/// `roots = [0, 1]`, naming the key and the file. A file is bytes: no bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_states_and_the_coupling_are_each_one_states() {
    let dry = ["roots = [0, 2]\n", "root = 0\n"].map(|k| scratch(&ran(k, Backing::Dry)));
    println!(
        "nevpt2_response's scratch: two states {:?}, one {:?}",
        dry[0], dry[1]
    );
    assert!(!dry[0].is_empty(), "the step declares its scratch");
    assert_eq!(dry[0], dry[1], "two states' scratch is one state's");

    let base = common::fresh_output("qd_nevpt2_roots_response");
    let dirs = |roots: &str, dir: &str, load: bool| {
        let keys = format!("{roots}[nevpt2_response]\nwrite = true\nload = {load}\n");
        let input = load.then(|| base.join("written"));
        (keys, (Some(base.join(dir)), input))
    };
    let (written, status) = {
        let (keys, dirs) = dirs("roots = [0, 2]\n", "written", false);
        to_response(&keys, dirs, Backing::Real)
    };
    status.expect("the writing run");
    let tolerance = (written.bus().shared().config)
        .options::<CasscfStep>()
        .response_tolerance;
    let both = written.output(Nevpt2ResponseStep);
    for (at, root) in [0, 2].into_iter().enumerate() {
        let alone = ran(&format!("root = {root}\n"), Backing::Real);
        let alone = alone.output(Nevpt2ResponseStep);
        let (state, eigenvalues, _) = both.state(at).expect("a QD state");
        let (_, want, _) = alone.state(0).expect("a QD state");
        assert_eq!(state, root, "the list's order");
        let (residual, products) = both.residual(at);
        let e_corr = (both.correlation_energy(at) - alone.correlation_energy(0)).abs();
        let (spectrum, gate) = (
            worst(eigenvalues, want),
            worst(&both.asymmetry(at), &alone.asymmetry(0)),
        );
        println!(
            "state {root}: the Z-vector at {residual:.3e} in {products} products (alone {:?}); \
             E_corr |d| {e_corr:.1e}, H_eff's spectrum {spectrum:.1e}, the gate {gate:.1e}",
            alone.residual(0)
        );
        assert!(
            residual <= tolerance,
            "state {root}'s residual {residual:e}"
        );
        assert!(e_corr <= APART, "state {root}'s E_corr: |d| = {e_corr:e}");
        assert!(spectrum <= APART, "H_eff's spectrum: |d| = {spectrum:e}");
        assert!(gate <= APART, "state {root}'s gate: |d| = {gate:e}");

        let (ediff, phi, max_zc, asymmetry, [residuals, _]) =
            both.coupling_report().expect("the coupling");
        let (want_ediff, want_phi, want_zc, want_asymmetry, _) =
            alone.coupling_report().expect("the coupling");
        let bar = APART / ediff.abs();
        let miss = worst(
            &[[ediff, phi, max_zc].as_slice(), &asymmetry].concat(),
            &[[want_ediff, want_phi, want_zc].as_slice(), &want_asymmetry].concat(),
        );
        println!(
            "the coupling beside root {root}'s plan: residuals {residuals:?}, max |d| {miss:.1e} \
             (bar {bar:.1e})"
        );
        for (k, r) in residuals.iter().enumerate() {
            assert!(*r <= tolerance, "the coupling's solve {k}: residual {r:e}");
        }
        assert!(miss <= bar, "the coupling's report: |d| = {miss:e}");
    }

    let read = |file: &str| fb_io::npy::read_npy(&base.join("written").join(file)).unwrap();
    let (z_o, z_c) = both.multipliers();
    let (z_o, z_c) = (common::download(0, z_o), common::download(0, z_c));
    for (k, root) in [0, 2].into_iter().enumerate() {
        let adjoint = both.adjoint(k);
        // Λ's device rows downloaded, then its host rows.
        let lambda = {
            let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
            let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
            let mut whole = Vec::new();
            for piece in adjoint.lambda.0.iter().flatten() {
                let pinned = ledger.budget("test").pinned::<f64>(0, piece.len());
                let stream = Stream::new(0);
                let pinned = stream.download(pinned, piece).unwrap();
                whole.extend_from_slice(&pinned.sync().unwrap());
            }
            whole.extend_from_slice(adjoint.lambda.1);
            whole
        };
        let zc = read("nevpt2_inactive.npy");
        let n = zc.data.len() / 2;
        let largest = (zc.data[k * n..(k + 1) * n].iter()).fold(0.0_f64, |m, z| m.max(z.abs()));
        assert_eq!(largest, both.inactive(k).0, "state {root}'s z^c");
        for (file, want) in [
            ("nevpt2_z_orbital.npy", &z_o[..]),
            ("nevpt2_z_ci.npy", &z_c[..]),
            ("nevpt2_adjoint_h.npy", adjoint.h_bar),
            ("nevpt2_adjoint_lambda.npy", &lambda[..]),
            ("nevpt2_adjoint_x.npy", adjoint.x),
        ] {
            let got = read(file);
            assert_eq!(got.shape.last(), Some(&2), "{file}: a trailing state axis");
            let n = got.data.len() / 2;
            let want = if want.len() == got.data.len() {
                &want[k * n..(k + 1) * n]
            } else {
                want
            };
            assert!(
                got.data[k * n..(k + 1) * n] == *want,
                "{file}: state {root}'s slab"
            );
        }
    }
    // H̃'s ρ once in the record, and each column's start as its entry
    // returned it: a state's Z and z its slab of the multipliers, uploaded
    // from the entry's host ends as they are, its Θ the record's at the
    // rotating pairs; h_PQ's its files'.
    let weights = written.output(CasscfStep).weights().to_vec();
    let rho = both.rho().expect("H̃'s probe ran");
    let text = std::fs::read_to_string(base.join("written").join("nevpt2_response.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(record["rho"].as_f64(), Some(rho), "the record's rho");
    assert_eq!(text.matches("\"rho\"").count(), 1, "rho, once");
    // A pair rotates where its weights differ (the ring's are equal, or
    // apart by far more than the rotation's tolerance), Θ's (r, s) order.
    let n = weights.len();
    let pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    let rotates: Vec<bool> = pairs.map(|(r, s)| weights[r] != weights[s]).collect();
    let rotating = |theta: &serde_json::Value| -> Vec<f64> {
        let theta = theta.as_array().expect("Θ, every pair r < s");
        (rotates.iter().zip(theta))
            .filter(|&(rotates, _)| *rotates)
            .map(|(_, t)| t.as_f64().unwrap())
            .collect()
    };
    let start = carried(&both, &weights);
    println!("ρ = {rho:e}; {} columns carried", start.1.len());
    assert_eq!(start.0, rho, "the carried ρ");
    assert_eq!(start.1.len(), 3, "two states' columns, then h_PQ's");
    let (o, c) = (z_o.len() / 2, z_c.len() / 2);
    for (k, root) in [0, 2].into_iter().enumerate() {
        let [got_o, got_c, got_theta] = &start.1[k];
        assert!(
            *got_o == z_o[k * o..(k + 1) * o],
            "state {root}'s carried Z"
        );
        assert!(
            *got_c == z_c[k * c..(k + 1) * c],
            "state {root}'s carried z"
        );
        let theta = rotating(&record["quasi_degenerate"]["theta"][k]);
        assert!(*got_theta == theta, "state {root}'s carried Θ");
    }
    let [got_o, got_c, got_theta] = &start.1[2];
    assert!(
        got_o == &read("nevpt2_hpq_z_orbital.npy").data,
        "h_PQ's carried Z"
    );
    assert!(
        got_c == &read("nevpt2_hpq_z_ci.npy").data,
        "h_PQ's carried z"
    );
    let theta = rotating(&record["coupling"]["numerator"][2]);
    assert!(*got_theta == theta, "h_PQ's carried Θ");
    drop(both);
    drop(written);

    let (loaded, status) = {
        let (keys, dirs) = dirs("roots = [0, 2]\n", "loaded", true);
        to_response(&keys, dirs, Backing::Real)
    };
    status.expect("the loading run");
    let again = carried(&loaded.output(Nevpt2ResponseStep), &weights);
    assert!(again == start, "the carried start read back from the load");
    drop(loaded);
    let coupling = [
        "nevpt2_hpq_z_orbital.npy",
        "nevpt2_hpq_z_ci.npy",
        "nevpt2_hpq_inactive.npy",
        "nevpt2_hpq_adjoint_h.npy",
        "nevpt2_hpq_adjoint_lambda.npy",
        "nevpt2_hpq_adjoint_x.npy",
        "nevpt2_nac_z_orbital.npy",
        "nevpt2_nac_z_ci.npy",
        "nevpt2_nac_motion.npy",
    ];
    for file in (ARRAYS.into_iter().chain(coupling)).chain(["nevpt2_response.json"]) {
        let bytes = |dir: &str| std::fs::read(base.join(dir).join(file)).unwrap();
        assert!(
            bytes("written") == bytes("loaded"),
            "{file}: loaded and written again"
        );
    }

    let (_, status) = {
        let (keys, dirs) = dirs("roots = [0, 1]\n", "refused", true);
        to_response(&keys, dirs, Backing::Real)
    };
    let e = status.expect_err("a load at other roots");
    println!("refused: {}", e.message);
    assert_eq!(e.kind, ErrorKind::InvalidConfig);
    for name in ["[gradient] roots", "nevpt2_response.json"] {
        assert!(e.message.contains(name), "the refusal names {name}");
    }
}
