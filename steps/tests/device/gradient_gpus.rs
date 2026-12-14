//! `[scf]` with `[gradient]` through the steps on more than one GPU:
//! `df_gradient`'s `mem_budget` declares the pass's scratch on every GPU
//! (`EriManager::gradient_scratch`), and the whole calculation on two
//! logical GPUs of one card (tier 4) and on two devices (tier 5) gives the
//! one-GPU run's gradient, as does the run on every visible device up to
//! four (tier 5), whose shares of pass one's rows, the fit's column chunks
//! and pass two's aux batches part with uneven remainders. Water in cc-pVDZ / cc-pVDZ-JKFIT, the `df_rhf`
//! case `h2o_ccpvdz` of fb-integrals-host's `tests/data/gradient.json`, the SCF converged to
//! 1e-12 Eh and a commutator of 1e-10, `[eri]` otherwise at its defaults.
//!
//! **The bar, one run each: 1e-11 hartree/bohr on every component of the
//! total**, the pass's across GPUs (`docs/gradient.md`, "The manager's
//! call"): √N ε of the kernels' atomic adds and of the sums over the GPUs
//! in the pass, and the SCF's own J/K reduction order, which moves the
//! converged D at rounding, not at the commutator, when both runs take the
//! same iterations; the iteration counts are held equal so a run that
//! stops one iteration apart is a finding, not noise.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;
use fb_steps::Scf;
use std::marker::PhantomData;

use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{EriManager, Gradient, GradientTable, ScfStep, run};
use serde_json::Value;

use common::max_abs_difference;

/// The bar on each component of the total against the one-GPU run,
/// hartree/bohr.
const SAME_BAR: f64 = 1e-11;

/// Water in cc-pVDZ / cc-pVDZ-JKFIT, `df_rhf`'s `h2o_ccpvdz`, a singlet.
fn water() -> Value {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(common::data(
            "../../../integrals/host/tests/data/gradient.json",
        ))
        .unwrap(),
    )
    .unwrap();
    let mut case = json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "h2o_ccpvdz")
        .expect("h2o_ccpvdz is in the reference")
        .clone();
    case["multiplicity"] = 1.into();
    case
}

/// The gradient calculation of water on `devices`: its total and the
/// SCF's iterations; `df_gradient`'s scratch held to
/// [`EriManager::gradient_scratch`]'s bytes on every GPU of the run.
fn gradient_on(devices: &[i32]) -> (Vec<f64>, usize) {
    // FULL CHAIN: the SCF on several GPUs, its J/K reduction and its
    // iterations, is part of what is compared.
    let mut config = common::reference_config(&water(), "gradient_gpus_");
    config.set_table("gradient", "").unwrap();
    *config.options_mut::<fb_steps::Gradient<fb_steps::Scf>>() = GradientTable::default();
    config.resources.devices = devices.to_vec();
    let scf = config.options_mut::<ScfStep>();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;
    let run = run(config, Backing::Real).expect("the gradient calculation runs");
    let dims = &run.plan.bus().shared().dims;
    let (device, pinned) = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
    let mut regions: Vec<_> = (run.plan.bus().ledger().regions().into_iter())
        .filter(|r| r.step == "df_gradient")
        .map(|r| (r.gpu, r.kind, r.bytes))
        .collect();
    regions.sort_by_key(|r| (r.0, r.1 == Kind::Pinned));
    let want: Vec<_> = (0..devices.len())
        .flat_map(|g| {
            [
                (g, Kind::Device, (device as u64).div_ceil(256) * 256),
                (g, Kind::Pinned, (pinned as u64).div_ceil(256) * 256),
            ]
        })
        .collect();
    assert_eq!(regions, want, "the pass's scratch on every GPU");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let iterations = scf.iterations();
    (
        run.plan
            .output(Gradient::<Scf>(PhantomData))
            .total()
            .to_vec(),
        iterations,
    )
}

/// The calculation on each of `runs` against the one-GPU run, within
/// [`SAME_BAR`], at the same SCF iterations.
fn against_one_gpu(runs: &[&[i32]]) {
    let (one, n_one) = gradient_on(&[0]);
    for &devices in runs {
        let (many, n_many) = gradient_on(devices);
        let off = max_abs_difference(&many, &one);
        println!(
            "water's gradient on {devices:?}: max |against one GPU| = {off:.2e}, SCF iterations \
             {n_many} against {n_one}"
        );
        assert_eq!(n_many, n_one, "the SCF's iterations on {devices:?}");
        assert!(off <= SAME_BAR, "{devices:?}: {many:?} against {one:?}");
    }
}

/// The calculation on two logical GPUs of one card against one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_give_one_gpus_gradient() {
    against_one_gpu(&[&[0, 0]]);
}

/// Needs two GPUs. The calculation on devices 0 and 1, and on every
/// visible device up to four when there are more than two, against one.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_every_device_gives_one_gpus_gradient() {
    let n = fb_core_gpu::device::device_count().unwrap();
    assert!(n >= 2, "{n} devices");
    let every: Vec<i32> = (0..n.min(4)).collect();
    if every.len() > 2 {
        against_one_gpu(&[&[0, 1], &every]);
    } else {
        against_one_gpu(&[&[0, 1]]);
    }
}
