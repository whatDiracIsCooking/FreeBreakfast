//! A loaded guess on a card (tier 4): water's DF-RHF in cc-pVDZ over
//! cc-pVDZ-JKFIT, its guess's round trip through `common::round_trip`
//! with the SCF downstream of the loaded D; and a restart, a converged D
//! saved as `guess.npy` and loaded in place of the SAD guess
//! (`docs/step_files.md`, "The guess's paths").
//!
//! The bars are fixed by analysis, one run each. The round trip's D on
//! gpu0 and its host copy are bitwise: the loaded D is the bytes the first
//! run wrote, uploaded by the same path. The SCF energy from it, which a
//! GPU step recomputes, is held at the chain's own bar, 1e-9
//! (`common::ENERGY_BAR`, `chain_device.rs`'s analysis), not bitwise.
//!
//! The restart's D is a converged D, so its first build is the converged
//! energy to the solver's own tolerance: the reference's energy is that of
//! the density its last F was built from, at a commutator under 1e-7,
//! whose square bounds its distance from the stationary point (a few
//! 1e-11, `chain_device.rs`), and the SCF's D is the next Roothaan step's
//! density, nearer still. So the first build's energy is within the
//! config's `energy_tolerance`, 1e-10, of the reference's; the guess's
//! factor keeps exactly the five occupied directions of a rank-five D; and
//! the restart, run to convergence, lands within the chain's 1e-9 of it.
//! Each run under the NaN fill and the allocation record (`common`).
//!
//! These are their family's representatives, the cases of a loaded guess,
//! so they are no slow cases (`docs/testing.md`, "Slow cases").

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{Config, GuessStep, MainBus, ScfStep, plan, run};

use common::ENERGY_BAR;

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Water's chain to the SCF with the guess written, then loaded: D on
/// gpu0 and its host copy bitwise, the SCF energy at the chain's bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_guess_gives_the_same_energy() {
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n\
                [resources]\nnan_fill = true\n[guess]\n";
    let (ran, loaded) = common::round_trip::<GuessStep>(
        text,
        Backing::Real,
        "guess_device_round_trip",
        &["guess.npy"],
    );
    let d = |run: &fb_steps::Run| common::download(0, run.plan.output(GuessStep).d());
    assert!(bitwise(&d(&loaded), &d(&ran)), "D on gpu0");
    let host = |run: &fb_steps::Run| run.plan.output(GuessStep).d_host().unwrap().to_vec();
    assert!(bitwise(&host(&loaded), &host(&ran)), "D's host copy");

    let (want, got) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
    assert!(want.converged() && got.converged());
    let error = (got.energy() - want.energy()).abs();
    println!(
        "water: E = {:.12}, from the loaded guess {:.12} ({error:.1e}, bar {ENERGY_BAR:e})",
        want.energy(),
        got.energy()
    );
    assert!(error <= ENERGY_BAR, "{error:e} > {ENERGY_BAR:e}");
}

/// Water's chain under the NaN fill, with `extra` appended to the config
/// and `input` set where given.
fn config(extra: &str, input: Option<&std::path::Path>) -> Config {
    let mut config = common::chain_with("h2o.xyz", extra);
    config.resources.nan_fill = true;
    config.input = input.map(std::path::Path::to_owned);
    config
}

/// A converged D saved as `guess.npy`, an external density by the guess's
/// file name, and loaded: the first build at the converged energy, the
/// restart converged at the chain's bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_restart_from_a_converged_density_starts_converged() {
    let reference = run(config("[scf]\n", None), Backing::Real).expect("the chain runs");
    let input = common::fresh_output("guess_device_restart");
    std::fs::create_dir(&input).unwrap();
    let (e_ref, tolerance) = {
        let scf = reference.plan.output(ScfStep);
        assert!(scf.converged());
        let n = reference.plan.bus().shared().dims.n_ao;
        fb_io::npy::write_npy(&input.join("guess.npy"), &[n, n], scf.d()).unwrap();
        let tolerance = reference.plan.bus().shared().config.options::<ScfStep>();
        (scf.energy(), tolerance.energy_tolerance)
    };
    let load = "[guess]\nload = true\n";

    // One build from the loaded D: its energy, then the loop's refusal.
    let first = config(&format!("{load}[scf]\nmax_iterations = 1\n"), Some(&input));
    let threads = first.resources.host_task_threads;
    let one = plan(MainBus::setup(first, Backing::Real).unwrap()).unwrap();
    let executor = Executor::new(threads);
    one.budget(&executor).unwrap();
    let error = one.execute(&executor).unwrap_err();
    assert_eq!(
        error.kind,
        ErrorKind::MaxIterationsExceeded,
        "{}",
        error.message
    );
    let scf = one.output(ScfStep);
    let n_occ = one.bus().shared().dims.n_beta;
    assert_eq!(scf.iterations(), 1);
    assert_eq!(scf.guess_rank(), n_occ, "the loaded D's factor");
    let e_first = scf.energy();
    println!(
        "water: E = {e_ref:.12}, the restart's first build {e_first:.12} \
         ({:+.1e} against {tolerance:.0e})",
        e_first - e_ref
    );
    assert!((e_first - e_ref).abs() < tolerance);

    // And to convergence.
    let restart = run(
        config(&format!("{load}[scf]\n"), Some(&input)),
        Backing::Real,
    )
    .expect("the restart");
    let scf = restart.plan.output(ScfStep);
    assert!(scf.converged());
    println!(
        "water: the restart converged in {} builds to {:.12}",
        scf.iterations(),
        scf.energy()
    );
    assert!((scf.energy() - e_ref).abs() < ENERGY_BAR);
    std::fs::remove_dir_all(&input).unwrap();
}
