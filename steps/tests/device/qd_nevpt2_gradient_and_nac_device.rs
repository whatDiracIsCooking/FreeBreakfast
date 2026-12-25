//! A QD-NEVPT2 state's gradient and a coupling in one run on a card (tier
//! 4, `docs/nevpt2_gradient.md`, "Steps"): `[gradient] root = 1`
//! beside `[nac] states = [0, 1]` over `[nevpt2] quasi_degenerate`, one
//! plan over one `nevpt2_response`, on `fb-mcscf`'s carried
//! **`h8_ring_sto3g_sa3`** (SC, `pieces`, the SCF and the CASSCF loaded
//! from its run directory), against the two runs apart in the same
//! process. Each run apart is held to its references by its own file
//! (`qd_nevpt2_gradient_device.rs`, `qd_nevpt2_nac_device.rs`).
//!
//! **The bars, by analysis, one run.** One functional each over one
//! loaded CASSCF, so the runs differ only by the GPU's reduction order and
//! the Z-vectors' stops:
//! - **The gradient, the state's energy, H_eff's spectrum and
//!   `nevpt2_response`'s top level (E_corr and the gate, the state's)
//!   within 1e-8**, the rigid bar of `qd_nevpt2_gradient_device.rs`: the
//!   derivative pass's rounding and the 1e-10 Z-vector through ‖∂g‖.
//! - **The coupling and each piece within 1e-8 / |E_Q − E_P|**: the same
//!   numerator error over the gap the total divides it by.
//! - **Each of the joint run's coupling solves under `[casscf]
//!   response_tolerance`**, as alone.
//!
//! **The joint run's `nevpt2_response` loads**: written by the
//! joint run and loaded by a third over its output, its d^CAS and d^PT2
//! multipliers, two device columns of one file each, come back as they
//! went: the loading run writes `nevpt2_nac_z_orbital.npy` and
//! `nevpt2_nac_z_ci.npy` again byte for byte, and its gradient and
//! coupling are the joint run's within the bars above (the derivative
//! passes' reduction order alone).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Gradient, Nac, Nevpt2, Nevpt2ResponseStep, Run, run};

/// The gradient's bar and the coupling's numerator's (the module's "The
/// bars").
const APART: f64 = 1e-8;
/// The case.
const RING: &str = "h8_ring_sto3g_sa3";

/// `config` run, `label` naming it in its lines.
fn ran(label: &str, config: Config) -> Run {
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    ran
}

/// The gradient's energy and total, and `nevpt2_response`'s E_corr and
/// gate.
type State = (f64, Vec<f64>, (f64, [f64; 6]));

/// `ran`'s [`State`].
fn state(ran: &Run) -> State {
    let out = ran.plan.output(Gradient::<Casscf>(PhantomData));
    let energy = out.casscf().expect("the CASSCF's record").energy(0);
    let response = ran.plan.output(Nevpt2ResponseStep);
    let top = (response.correlation_energy(0), response.asymmetry(0));
    (energy, out.total().to_vec(), top)
}

/// `ran`'s coupling: H_eff's eigenvalues, the total and the pieces, each
/// solve's residual held to `tolerance`.
fn coupling(label: &str, ran: &Run, tolerance: f64) -> (Vec<f64>, Vec<f64>, [Vec<f64>; 3]) {
    let out = ran.plan.output(Nac::<Nevpt2>(PhantomData));
    let record = out.nevpt2().expect("NEVPT2's record");
    println!("{label}: the coupling's residuals {:?}", record.residuals());
    for (k, r) in record.residuals().iter().enumerate() {
        assert!(*r <= tolerance, "{label}: solve {k}'s residual {r:e}");
    }
    (
        record.spectrum().0.to_vec(),
        out.total().to_vec(),
        record.pieces().expect("pieces = true").map(<[f64]>::to_vec),
    )
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `[gradient] root = 1` and `[nac] states = [0, 1]` in one run: the plan
/// holds both, and the module's quantities are the runs' apart within its
/// bars.
///
/// Slow (`docs/testing.md`, "Slow cases"): three runs and a load;
/// `qd_nevpt2_dw_nac_example` and
/// `a_roots_plans_gradient_json_loads_back_byte_for_byte` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gradient_and_the_coupling_in_one_run_are_each_alone() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let base = common::fresh_output("qd_nevpt2_gradient_and_nac");
    // The ring's fragment with `extra` after its `[nevpt2]` table, the SCF
    // and the CASSCF loaded from its run directory, writing into `dir`.
    let path = common::data(&format!("nevpt2_gradient/{RING}.toml"));
    let text = std::fs::read_to_string(path).unwrap();
    let fragment = common::from_casscf(&text);
    let config = |extra: &str, dir: &str| {
        let mut config = common::loaded(RING, &format!("{fragment}{extra}"));
        config.output = Some(base.join(dir));
        config
    };
    let nac = "contraction = \"sc\"\n[nac]\nstates = [0, 1]\npieces = true\n";
    let gradient = "[gradient]\nroot = 1\n";
    let written = "[nevpt2_response]\nwrite = true\n";
    let both = config(&format!("{nac}{gradient}{written}"), "both");
    let tolerance = both.options::<CasscfStep>().response_tolerance;
    let joint = ran("both", both);
    let (energy, total, top) = state(&joint);
    let (eigenvalues, coupled, pieces) = coupling("both", &joint, tolerance);
    drop(joint);

    // The joint run's nevpt2_response loaded over its output.
    let mut again = config(
        &format!("{nac}{gradient}[nevpt2_response]\nload = true\nwrite = true\n"),
        "loaded",
    );
    again.input = Some(base.join("both"));
    let reloaded = ran("both, nevpt2_response loaded", again);
    let (_, total_loaded, _) = state(&reloaded);
    let (_, coupled_loaded, _) = coupling("both, loaded", &reloaded, tolerance);
    drop(reloaded);
    for file in ["nevpt2_nac_z_orbital.npy", "nevpt2_nac_z_ci.npy"] {
        let bytes = |dir: &str| std::fs::read(base.join(dir).join(file)).unwrap();
        assert!(
            bytes("both") == bytes("loaded"),
            "{file}: loaded and written again"
        );
    }
    let (g_miss, c_miss) = (
        worst(&total, &total_loaded),
        worst(&coupled, &coupled_loaded),
    );
    println!("loaded: the gradient max |d| {g_miss:.1e}, the coupling {c_miss:.1e}");
    assert!(g_miss <= APART, "loaded: the gradient |d| = {g_miss:e}");
    let alone = ran("the coupling alone", config(nac, "nac"));
    let (eigenvalues_alone, coupled_alone, pieces_alone) =
        coupling("the coupling alone", &alone, tolerance);
    drop(alone);
    let text = format!("contraction = \"sc\"\n{gradient}");
    let (energy_alone, total_alone, top_alone) =
        state(&ran("the gradient alone", config(&text, "gradient")));

    let miss = worst(&total, &total_alone);
    println!(
        "the gradient: energy {energy:.12} against {energy_alone:.12}, max |d| {miss:.1e} (bar \
         {APART:.0e}); nevpt2_response's top level {top:?} against {top_alone:?}"
    );
    assert!((energy - energy_alone).abs() <= APART, "the state's energy");
    assert!(miss <= APART, "the gradient: |d| = {miss:e}");
    assert!((top.0 - top_alone.0).abs() <= APART, "E_corr, the state's");
    let gate = worst(&top.1, &top_alone.1);
    assert!(
        gate <= APART,
        "the gate's blocks, the state's: |d| = {gate:e}"
    );
    let spectrum = worst(&eigenvalues, &eigenvalues_alone);
    println!("H_eff's spectrum: max |d| {spectrum:.1e}");
    assert!(spectrum <= APART, "H_eff's spectrum: |d| = {spectrum:e}");
    let gap = (eigenvalues_alone[1] - eigenvalues_alone[0]).abs();
    let bar = APART / gap;
    assert!(c_miss <= bar, "loaded: the coupling |d| = {c_miss:e}");
    let named = [("total", &coupled, &coupled_alone)].into_iter().chain(
        (["h_PQ", "d^CAS", "d^PT2"].into_iter())
            .zip(pieces.iter().zip(&pieces_alone))
            .map(|(n, (a, b))| (n, a, b)),
    );
    for (name, got, want) in named {
        let miss = worst(got, want);
        println!("the coupling's {name}: max |d| {miss:.1e} (bar {bar:.1e}, gap {gap:.3e})");
        assert!(miss <= bar, "the coupling's {name}: |d| = {miss:e}");
    }
}
