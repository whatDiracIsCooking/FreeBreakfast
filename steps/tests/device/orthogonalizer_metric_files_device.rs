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
    reason = "a test's host data, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Step};
use fb_steps::{
    Config, CoreHamiltonianStep, MainBus, MetricStep, OrthogonalizerStep, OverlapStep, Run,
    ScfStep, run,
};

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
///
/// Slow (#4103): `waters_loads_without_a_write_read_into_the_staging` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_orthogonalizer_gives_the_same_energy() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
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
///
/// Slow (#4103): `waters_loads_without_a_write_read_into_the_staging` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_metric_gives_the_same_energy() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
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

/// Water's chain with S, H and (P|Q) written, then all three loaded with
/// `write = false`: each read straight into the staging the build fills,
/// with no host copy (`host_copy`), S and H on gpu0 and (P|Q) on every GPU
/// the run's bitwise, and the SCF energy the run's at the chain's bar.
/// Under the NaN fill, so a triangle element the load did not place would
/// show.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loads_without_a_write_read_into_the_staging() {
    let steps = ["overlap", "core_hamiltonian", "metric"];
    let parse = |keys: &str| {
        let tables: String = steps.iter().map(|s| format!("[{s}]\n{keys}")).collect();
        let text = text("overlap").replace("[overlap]\n", &tables);
        Config::parse(&text, &common::geometry("")).unwrap()
    };
    let dir = common::fresh_output("load_no_write_device");
    let mut config = parse("write = true\n");
    config.output = Some(dir.clone());
    let ran = run(config, Backing::Real).expect("the run writing S, H and (P|Q)");
    let mut config = parse("load = true\nwrite = false\n");
    config.input = Some(dir.clone());
    config.output = None;
    let loaded = run(config, Backing::Real).expect("the run loading them");
    for step in steps {
        assert!(loaded.loaded(step), "{step} loaded");
    }
    assert!(
        loaded.plan.output(OverlapStep).s_host().is_none(),
        "no S copy"
    );
    let h_host = loaded.plan.output(CoreHamiltonianStep).h_host().is_none();
    assert!(h_host, "no H copy");

    let s = |run: &Run| common::download(0, run.plan.output(OverlapStep).s());
    let h = |run: &Run| common::download(0, run.plan.output(CoreHamiltonianStep).h());
    for (what, want, got) in [("S", s(&ran), s(&loaded)), ("H", h(&ran), h(&loaded))] {
        assert!(want.iter().all(|v| v.is_finite()), "{what} is whole");
        assert!(bitwise(&got, &want), "the loaded {what} on gpu0");
    }
    let (want, got) = (ran.plan.output(MetricStep), loaded.plan.output(MetricStep));
    for (gpu, (a, b)) in (0..).zip(want.gpus().iter().zip(got.gpus())) {
        let a = common::download(gpu, a);
        assert!(a.iter().all(|v| v.is_finite()), "gpu{gpu}: (P|Q) is whole");
        let b = common::download(gpu, b);
        assert!(bitwise(&b, &a), "gpu{gpu}: the loaded (P|Q)");
    }

    let (want, got) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
    assert!(want.converged() && got.converged(), "converged");
    let error = (got.energy() - want.energy()).abs();
    println!(
        "water, S, H and (P|Q) loaded without a write: E = {:.12}, loaded {:.12} ({error:.1e}, bar {ENERGY_BAR:e})",
        want.energy(),
        got.energy()
    );
    assert!(error <= ENERGY_BAR, "{error:e} > {ENERGY_BAR:e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
