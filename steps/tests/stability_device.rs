//! The `stability` step on the card (tier 4): water's lowest orbital
//! Hessian eigenvalues against PySCF's, stretched F2's two RHF solutions
//! told apart, and the step's file round trip.
//!
//! **The bar, by analysis, one run.** An eigenvalue the Davidson returns
//! with residual `‖r‖` is within `‖r‖² / gap` of the operator's, `gap` its
//! distance to the rest of the spectrum (the reference's). The operator
//! is taken at each code's converged orbitals, which differ from the
//! exact ones by a rotation `κ ≤ g / λ_min`, `g` the SCF's stopping
//! gradient (1e-10 in both, the commutator here, `conv_tol_grad` in
//! PySCF) and `λ_min` M's lowest eigenvalue; M moves under it by at most
//! `4 ‖M‖ κ` (the rotation of its two index pairs, and of the integrals',
//! each `2 ‖κ‖ ‖M‖`), `‖M‖` its largest eigenvalue. Each eigenvalue is
//! held to `‖r‖² / gap + 4 ‖M‖ (κ + κ_PySCF)`.

mod common;

use fb_core_gpu::budget::Backing;
use fb_scf::Accelerator;
use fb_steps::{Config, ScfStep, StabilityStep};

use common::converged;

/// The chain's config of `xyz` with `[stability]` at its defaults but
/// `extra`, and the SCF's tolerances `scf`.
fn with_stability(xyz: &str, extra: &str, scf: &str) -> Config {
    common::chain_with(xyz, &format!("[scf]\n{scf}[stability]\n{extra}"))
}

/// Water's lowest three eigenvalues of the orbital Hessian, cc-pVDZ over
/// cc-pVDZ-JKFIT, against PySCF's dense DF ones
/// (`tests/data/orbital_hessian_reference.py`, `orbital_hessian.json`) at
/// the module's bar, every residual at or under the tolerance, and the
/// solution stable. Catches a product off M (a wrong factor on J or K, a
/// transposed left factor), a Ritz value or a residual formed wrong, and a
/// preconditioner or start that converges to a higher root. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_lowest_eigenvalues_match_pyscf() {
    let _card = common::hold_the_card();
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("orbital_hessian.json")).unwrap(),
    )
    .unwrap();
    let case = &reference["case"];
    let floats = |key: &str| -> Vec<f64> {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    let (want, gaps) = (floats("eigenvalues"), floats("gaps"));
    let largest = case["largest"].as_f64().unwrap();
    let config = with_stability(
        case["xyz"].as_str().unwrap(),
        "roots = 3\n",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    let tolerance = config.stability.as_ref().unwrap().tolerance;
    let run = converged(config);
    let out = run.plan.output(StabilityStep);
    let orbitals = 4.0 * largest * (1e-10 + 1e-10) / want[0];
    println!(
        "water: {} Davidson iterations, {} J/K passes, SCF E {:.12} (PySCF {:.12})",
        out.iterations(),
        out.passes(),
        run.plan.output(ScfStep).energy(),
        case["energy"].as_f64().unwrap()
    );
    for (j, (&got, &r)) in out.eigenvalues().iter().zip(out.residuals()).enumerate() {
        let bar = r * r / gaps[j] + orbitals;
        println!(
            "root {j}: {got:.12} against PySCF {:.12}, |r| {r:.2e}, |off| {:.2e} against {bar:.2e}",
            want[j],
            (got - want[j]).abs()
        );
        assert!(r <= tolerance, "root {j}: |r| {r:e}");
        assert!(
            (got - want[j]).abs() <= bar,
            "root {j}: {got} against {} at {bar:e}",
            want[j]
        );
    }
    assert!(out.stable());
}

/// F2 at 3.0 Å (`tests/data/f2_stretched.xyz`): from SAD the default
/// loop converges to an RHF solution 24 mEh above the one `"ediis+cdiis"`
/// reaches (`chain_device.rs`), and that higher one is a saddle point: the
/// orbital Hessian's lowest eigenvalue is negative, below `−tolerance`,
/// and the step calls it unstable. The lower one has no negative
/// eigenvalue. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_f2s_higher_solution_is_unstable() {
    let _card = common::hold_the_card();
    let xyz = "f2_stretched.xyz";
    let mut lowest = Vec::new();
    for accelerator in [Accelerator::Cdiis, Accelerator::EdiisCdiis] {
        let mut config = with_stability(xyz, "", "");
        config.scf.as_mut().unwrap().accelerator = accelerator;
        let tolerance = config.stability.as_ref().unwrap().tolerance;
        let run = converged(config);
        let out = run.plan.output(StabilityStep);
        println!(
            "{xyz}, {accelerator:?}: E {:.10}, eigenvalues {:?}, residuals {:?}, {} iterations, \
             stable {}",
            run.plan.output(ScfStep).energy(),
            out.eigenvalues(),
            out.residuals(),
            out.iterations(),
            out.stable()
        );
        assert!(out.residuals().iter().all(|&r| r <= tolerance));
        lowest.push((out.eigenvalues()[0], out.stable(), tolerance));
    }
    let [(cdiis, cdiis_stable, tolerance), (ediis, ediis_stable, _)] = lowest[..] else {
        unreachable!("two runs");
    };
    assert!(
        cdiis < -tolerance && !cdiis_stable,
        "the default's: {cdiis}"
    );
    assert!(ediis > -tolerance && ediis_stable, "EDIIS's: {ediis}");
}

/// The step's file round trip (`docs/step_files.md`, "The round-trip
/// tests"): water's `stability.json` written, loaded in a fresh plan and
/// written again byte for byte, the loaded `Output` the run's bitwise, and
/// the load's refusals. Nothing reads the step, so no downstream product.
/// Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stability_files_round_trip() {
    let _card = common::hold_the_card();
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[stability]\n";
    let (ran, loaded) =
        common::round_trip::<StabilityStep>(text, Backing::Real, "stability", &["stability.json"]);
    let (a, b) = (
        ran.plan.output(StabilityStep),
        loaded.plan.output(StabilityStep),
    );
    let bits = |v: &[f64]| v.iter().map(|e| e.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.eigenvalues()), bits(b.eigenvalues()));
    assert_eq!(bits(a.residuals()), bits(b.residuals()));
    assert_eq!(
        (a.iterations(), a.passes(), a.stable()),
        (b.iterations(), b.passes(), b.stable())
    );
}
