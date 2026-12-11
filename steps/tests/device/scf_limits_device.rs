//! The SCF's limits on the card, water in cc-pVDZ over cc-pVDZ-JKFIT: each
//! minimiser's `[scf] max_iterations` ends the run in
//! `MaxIterationsExceeded`, `"diis+gdm"` and `"diis+trah"` hand over at
//! `[scf] max_diis_iterations` when the bar is out of reach, each named in
//! the run's report, and a loaded guess
//! with no positive eigenvalue is refused before the first turn
//! (`fb_scf::Loop::run`'s `# Errors`).

use crate::common;

use fb_core::error_handling::{Error, ErrorKind};
use fb_core_gpu::budget::Backing;
use fb_steps::{ScfStep, run};

use common::{ENERGY_BAR, WATER_ENERGY, converged, energy};

const WATER: &str = "h2o.xyz";

/// The run's error with `[scf]` set to `scf`.
fn refused(scf: &str) -> Error {
    match run(common::chain_with(WATER, scf), Backing::Real) {
        Ok(_) => panic!("{scf}: the run converged"),
        Err(e) => e,
    }
}

/// `"gdm"` and `"trah"` at `max_iterations = 3`, the guess's Roothaan
/// turn and two of their own (water takes about ten): each stops at the
/// cap with `MaxIterationsExceeded`, the count in its message, in its own
/// phase of the loop.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_minimiser_stops_at_max_iterations() {
    for algorithm in ["gdm", "trah"] {
        let e = refused(&format!(
            "[scf]\nalgorithm = \"{algorithm}\"\nmax_iterations = 3\n"
        ));
        println!("{algorithm}: {e}");
        assert_eq!(e.kind, ErrorKind::MaxIterationsExceeded, "{algorithm}: {e}");
        assert!(
            e.message.contains("not converged in 3 iterations"),
            "{algorithm}: {e}"
        );
    }
}

/// `"diis+gdm"` with `switch_below` out of reach hands over at
/// `max_diis_iterations = 2`: two DIIS turns, then GDM to convergence at
/// the recorded water energy within [`ENERGY_BAR`], the loop's own
/// convergence.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn diis_then_gdm_hands_over_at_the_cap() {
    let run = converged(common::chain_with(
        WATER,
        "[scf]\nalgorithm = \"diis+gdm\"\nswitch_below = 1e-12\nmax_diis_iterations = 2\n",
    ));
    let (e, n) = energy(&run);
    let gdm = run.plan.output(ScfStep).gdm_iterations();
    println!("{WATER}, diis+gdm at the cap: E = {e:.12} in {n} iterations, {gdm} GDM");
    assert_eq!(n - gdm, 2, "two DIIS turns");
    assert!(
        (e - WATER_ENERGY).abs() < ENERGY_BAR,
        "{e} against {WATER_ENERGY}"
    );
    let line = format!("scf: the last {gdm} iterations by GDM, its largest rise");
    assert!(
        run.report().iter().any(|l| l.starts_with(&line)),
        "no {line:?} in {:?}",
        run.report()
    );
}

/// `"diis+trah"` the same way: two DIIS turns, then TRAH's
/// macro-iterations to the recorded water energy within [`ENERGY_BAR`],
/// and the report's line naming their count.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn diis_then_trah_hands_over_at_the_cap() {
    let run = converged(common::chain_with(
        WATER,
        "[scf]\nalgorithm = \"diis+trah\"\nswitch_below = 1e-12\nmax_diis_iterations = 2\n",
    ));
    let (e, n) = energy(&run);
    let macros = run.plan.output(ScfStep).macro_iterations();
    println!("{WATER}, diis+trah at the cap: E = {e:.12} in {n} iterations, {macros} TRAH");
    assert!(macros > 0, "TRAH's macro-iterations");
    assert!(
        (e - WATER_ENERGY).abs() < ENERGY_BAR,
        "{e} against {WATER_ENERGY}"
    );
    let line = format!("scf: TRAH in {macros} macro-iterations, its largest rise");
    assert!(
        run.report().iter().any(|l| l.starts_with(&line)),
        "no {line:?} in {:?}",
        run.report()
    );
}

/// A loaded `guess.npy` of `−I`, no positive eigenvalue, is `Numerical`
/// at the guess's factor: the loop has no density to start from.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_guess_with_no_positive_eigenvalue_is_refused() {
    let n = 24; // water's cc-pVDZ AOs
    let input = common::fresh_output("scf_limits_negative_guess");
    std::fs::create_dir(&input).unwrap();
    let minus_identity: Vec<f64> = (0..n * n)
        .map(|at| if at % (n + 1) == 0 { -1.0 } else { 0.0 })
        .collect();
    fb_io::npy::write_npy(&input.join("guess.npy"), &[n, n], &minus_identity).unwrap();
    let mut config = common::chain_with(WATER, "[guess]\nload = true\n");
    config.input = Some(input.clone());
    let e = match run(config, Backing::Real) {
        Ok(_) => panic!("a guess of -I converged"),
        Err(e) => e,
    };
    std::fs::remove_dir_all(&input).unwrap();
    println!("{e}");
    assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
    assert!(e.message.contains("no positive eigenvalue"), "{e}");
}
