//! The orthogonalizer's and the metric's files on a card (tier 4): each
//! step's round trip through `common::round_trip` in water's DF-RHF,
//! cc-pVDZ over cc-pVDZ-JKFIT, with the SCF downstream of the loaded X and
//! of the loaded (P|Q) (`docs/step_files.md`, "Files", "The round-trip
//! tests").
//!
//! The bars are fixed by analysis, one run each. X on gpu0 and (P|Q) on
//! every GPU are bitwise: the loaded array is the bytes the first run
//! wrote, uploaded as they are (X) or packed into the build's own triangle
//! and unpacked by the same path ((P|Q), exactly symmetric), and each file
//! is the array the run held, X downloaded from gpu0 and (P|Q) its host
//! copy. The SCF energy, which the loop recomputes on the card, is held at
//! the chain's own bar, 1e-9 (`common::ENERGY_BAR`, `chain_device.rs`'s
//! analysis), not bitwise. Each run under the NaN fill, so an element of a
//! loaded array the load did not fill would show.
//!
//! These are their family's representatives, the cases of a loaded X and
//! (P|Q), so they are no slow cases (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host data, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Step};
use fb_steps::{MainBus, MetricStep, OrthogonalizerStep, Run, ScfStep};

use common::ENERGY_BAR;

/// Water's chain to the SCF under the NaN fill, `[<step>]` last.
fn text(step: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[scf]\n\
         [resources]\nnan_fill = true\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[{step}]\n"
    )
}

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// `file` of the run's output, `[n, n]`, read back.
fn read_square(run: &Run, file: &str, n: usize) -> Vec<f64> {
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let path = dir.join(file);
    assert_eq!(fb_io::npy::read_npy_shape(&path).unwrap(), [n, n], "{file}");
    let mut read = vec![f64::NAN; n * n];
    fb_io::npy::read_npy_into(&path, &[n, n], &mut read).unwrap();
    read
}

/// The two runs' budgets alike, and the SCF energy from the loaded step
/// the run's at the chain's bar.
fn downstream(what: &str, ran: &Run, loaded: &Run) {
    let (a, c) = (ran.plan.bus().ledger(), loaded.plan.bus().ledger());
    assert_eq!(
        a.device_total(0),
        c.device_total(0),
        "{what}: gpu0's budget"
    );
    assert_eq!(a.heap_total(), c.heap_total(), "{what}: the heap's budget");

    let (want, got) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
    assert!(want.converged() && got.converged(), "{what}: converged");
    let error = (got.energy() - want.energy()).abs();
    println!(
        "water, loaded {what}: E = {:.12}, from the loaded step {:.12} ({error:.1e}, bar {ENERGY_BAR:e})",
        want.energy(),
        got.energy()
    );
    assert!(error <= ENERGY_BAR, "{what}: {error:e} > {ENERGY_BAR:e}");
}

/// Water's chain with X written, then loaded: `orthogonalizer.npy` is
/// `[n_ao, n_ao]` and X as the run held it on gpu0, the loaded X is the
/// run's bitwise, and the SCF energy from it is the run's at the chain's
/// bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_orthogonalizer_gives_the_same_energy() {
    let step = <OrthogonalizerStep as Step<MainBus>>::NAME;
    let (ran, loaded) = common::round_trip::<OrthogonalizerStep>(
        &text(step),
        Backing::Real,
        "orthogonalizer_files_device",
        &["orthogonalizer.npy"],
    );
    let n = ran.plan.bus().shared().dims.n_ao;
    let x = |run: &Run| common::download(0, run.plan.output(OrthogonalizerStep).x());
    let want = x(&ran);
    assert!(want.iter().all(|v| v.is_finite()), "X is whole");
    assert!(
        bitwise(&read_square(&ran, "orthogonalizer.npy", n), &want),
        "orthogonalizer.npy is X"
    );
    assert!(bitwise(&x(&loaded), &want), "the loaded X is the run's");
    downstream("orthogonalizer", &ran, &loaded);
}

/// Water's chain with (P|Q) written, then loaded: `metric.npy` is
/// `[n_aux, n_aux]` and (P|Q) as the run held it, one file for every GPU,
/// each GPU's loaded (P|Q) the run's bitwise, and the SCF energy from it
/// the run's at the chain's bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_metric_gives_the_same_energy() {
    let step = <MetricStep as Step<MainBus>>::NAME;
    let (ran, loaded) = common::round_trip::<MetricStep>(
        &text(step),
        Backing::Real,
        "metric_files_device",
        &["metric.npy"],
    );
    let q = ran.plan.bus().shared().dims.eri.n_aux;
    let file = read_square(&ran, "metric.npy", q);
    let (want, got) = (ran.plan.output(MetricStep), loaded.plan.output(MetricStep));
    assert_eq!(want.gpus().len(), got.gpus().len(), "the GPUs");
    for (gpu, (a, b)) in (0..).zip(want.gpus().iter().zip(got.gpus())) {
        let a = common::download(gpu, a);
        assert!(a.iter().all(|v| v.is_finite()), "gpu{gpu}: (P|Q) is whole");
        assert!(bitwise(&file, &a), "gpu{gpu}: metric.npy is (P|Q)");
        assert!(
            bitwise(&common::download(gpu, b), &a),
            "gpu{gpu}: the loaded (P|Q) is the run's"
        );
    }
    downstream("metric", &ran, &loaded);
}
