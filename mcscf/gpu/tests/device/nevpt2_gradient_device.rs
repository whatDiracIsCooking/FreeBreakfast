//! The NEVPT2 nuclear gradient (tier 4, #3663, #3792): `nevpt2_reference`'s
//! [`gradient`] harness, from a DF-CASSCF converged in the test from the
//! tree's own DF-SCF (`scf.json`'s rows, no SCF in the plan), through the
//! single-state Lagrangian, the derivative pass and the host sum, against
//! `nevpt2_gradient/`'s Richardson values
//! (`tools/emit/nevpt2_gradient_reference.py`), SC and PC:
//! `nevpt2_gradient.json`'s `h2o_skew_ccpvdz`, the skewed water in
//! cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over `[2, 3, 5, 6]`, and its
//! `h2co_ccpvdz`, formaldehyde at its C₂ᵥ geometry, CAS(6,6) over
//! `[5, 6, 7, 8, 9, 10]`; and `nevpt2_gradient_frozen_core.json`'s water
//! with its O 1s frozen. `fb-steps`' `nevpt2_gradient_device` keeps the
//! chain run through the config and the round trip.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars"):
//! - **Every component within 1e-6 hartree/bohr** of the Richardson
//!   values, whose error bar is under 2e-7: the gradient is first order
//!   in the CASSCF's ‖g‖ (1e-9) and the Z-vector's residual.
//! - **The sum over atoms under 1e-8** a component: translation
//!   invariance, up to the same residuals.
//! - **The Z-vector's true residual at or under `[casscf]
//!   response_tolerance`**, its default 1e-10: the solve's own stopping
//!   rule, re-measured unreduced.
//! - **The gate's six blocks under 1e-8**: the Z-vector's 1e-10 through
//!   ‖∂g‖.
//! - **Formaldehyde's SC walk drops exactly its C₂ᵥ-empty perturbers**
//!   (`docs/nevpt2_gradient.md`, "Perturbers empty by symmetry"): a count
//!   by irreps, so exact.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common::water::TOLERANCE;
use crate::nevpt2_reference;

use nevpt2_reference::gradient::Gradient;
use nevpt2_reference::{Ask, Reference, System, Variant, gradient, json};

/// A gradient component's bar against the Richardson references,
/// hartree/bohr (the module's "The bars").
const GRADIENT_BAR: f64 = 1e-6;
/// A gradient's sum over the atoms, translation invariance.
const TRANSLATION_BAR: f64 = 1e-8;
/// The gate's bar.
const GATE: f64 = 1e-8;
/// The CASSCF's energy from its start against from its committed point.
/// Both solves stop under the harness's |g| < 1e-9, and the one-root E is
/// stationary in the orbitals and the CI, so the two differ at second
/// order, under |g|² over twice the Hessian's lowest eigenvalue: 1e-18
/// over any eigenvalue above 1e-8 is under 1e-10, and the energy's ulps
/// at E −114 are 1.4e-14.
const POINT_BAR: f64 = 1e-10;
/// `h2co_ccpvdz`'s SC perturbers empty by C₂ᵥ symmetry, `Class::ALL`'s
/// order: its active orbitals span a₁, b₁ and b₂ but not a₂, so a Sijr
/// tuple (r, j ≤ i) or a Srsi tuple (r ≤ s, i) whose three inactive
/// orbitals' irreps multiply to a₂ has no active orbital to pair with.
/// Over its correlated core (four a₁, one b₂) and virtuals (twelve a₁,
/// three a₂, five b₁, seven b₂), 33 + 20 Sijr tuples and 284 + 81 Srsi
/// ones; every other class reaches every irrep. PySCF's `_norm_to_energy`
/// drops the same at this point.
const C2V_GUARDED: [usize; 8] = [0, 0, 0, 53, 365, 0, 0, 0];

/// The CASSCF of a `nevpt2_gradient/` case, its one root from `scf.json`'s
/// row of the case's name over the case's active orbitals, with no
/// variant.
fn ask(case: &serde_json::Value) -> Ask {
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let active: Vec<usize> = (case["active"].as_array().expect("active").iter())
        .map(|i| i.as_u64().expect("an index") as usize)
        .collect();
    let name = case["name"].as_str().expect("a name");
    Ask {
        system: System::scf(name, (size("ncas"), size("nelecas"))).active(&active),
        reference: Reference::Casscf {
            roots: 1,
            weights: vec![1.0],
            beta: None,
        },
        variants: Vec::new(),
        qd: false,
    }
}

/// Case `name` of `nevpt2_gradient/<file>` from `scf.json`'s row of the
/// same name, at `contraction` and with the case's `frozen_core` (0
/// where it has none) frozen: the gradient against the case's
/// Richardson value of the contraction's energy, every component at
/// [`GRADIENT_BAR`], its sum over atoms at [`TRANSLATION_BAR`], the
/// Z-vector's residual at [`TOLERANCE`] and the gate at [`GATE`]. With a
/// frozen core, z^c's frozen–correlated block is not zero: the pairs past
/// the frozen orbitals are divided too. It returns the gradient.
fn reaches_the_richardson_values(file: &str, name: &str, contraction: &str) -> Gradient {
    let doc = json(&format!("nevpt2_gradient/{file}"));
    let case = (doc["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let frozen = case["frozen_core"].as_u64().unwrap_or(0) as usize;
    let want: Vec<f64> = (case["gradients"][contraction]["richardson"]
        .as_array()
        .unwrap()
        .iter())
    .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
    .collect();
    let got = gradient::run(Ask {
        variants: vec![Variant {
            pc: contraction == "pc",
            frozen,
        }],
        ..ask(case)
    });
    println!(
        "{name} {contraction}: E_corr {:.12}, residual {:.3e} in {} products, gate {:?}",
        got.e_corr, got.residual, got.products, got.asymmetry
    );
    assert!(
        got.residual <= TOLERANCE,
        "{name} {contraction}: residual {:e}",
        got.residual
    );
    assert!(got.products > 0, "{name} {contraction}: no product of H̃");
    for (k, block) in got.asymmetry.iter().enumerate() {
        assert!(
            *block < GATE,
            "{name} {contraction}: gate block {k} at {block:e}"
        );
    }
    assert_eq!(
        got.total.len(),
        want.len(),
        "{name}: an atom's three components"
    );
    let mut worst = (0.0_f64, 0);
    for (k, (g, w)) in got.total.iter().zip(&want).enumerate() {
        let miss = (g - w).abs();
        println!(
            "{name} {contraction} [{}][{}]: {g:.10} against {w:.10}, |d| {miss:.1e}",
            k / 3,
            k % 3
        );
        if miss > worst.0 {
            worst = (miss, k);
        }
    }
    let bar = &case["gradients"][contraction]["error_bar"];
    println!(
        "{name} {contraction}: worst |d| {:.2e} at {}, the reference's error bar {bar}",
        worst.0, worst.1
    );
    assert!(
        worst.0 <= GRADIENT_BAR,
        "{name} {contraction}: |d| = {:e} at component {}",
        worst.0,
        worst.1
    );
    for axis in 0..3 {
        let sum: f64 = got.total.iter().skip(axis).step_by(3).sum();
        assert!(
            sum.abs() <= TRANSLATION_BAR,
            "{name} {contraction}: axis {axis} sums to {sum:e}"
        );
    }
    if frozen > 0 {
        let (n, nc) = (got.zc.len().isqrt(), size("ncore"));
        let block = (0..frozen)
            .flat_map(|i| (frozen..nc).map(move |j| (i, j)))
            .map(|(i, j)| got.zc[i + j * n].abs())
            .fold(0.0, f64::max);
        println!("{name} {contraction}: z^c's frozen–correlated block reaches {block:.3e}");
        assert!(
            block > 0.0,
            "{name} {contraction}: z^c skips the frozen pairs"
        );
    }
    got
}

/// Skewed water's SC and PC gradients.
///
/// Slow (#4103): `formaldehyde_sc_and_pc_gradients_are_the_richardson_values` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_sc_and_pc_gradients_are_the_richardson_values() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in ["sc", "pc"] {
        reaches_the_richardson_values("nevpt2_gradient.json", "h2o_skew_ccpvdz", contraction);
    }
}

/// Formaldehyde's SC and PC gradients, CAS(6,6) at its C₂ᵥ geometry,
/// and SC's perturbers that are empty by symmetry, which the energy's
/// guard drops (`docs/nevpt2_gradient.md`, "Perturbers empty by
/// symmetry"): exactly [`C2V_GUARDED`], a class at a time, in the same
/// walk whose gradient holds to the Richardson values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sc_and_pc_gradients_are_the_richardson_values() {
    for contraction in ["sc", "pc"] {
        let got = reaches_the_richardson_values("nevpt2_gradient.json", "h2co_ccpvdz", contraction);
        if contraction == "sc" {
            println!("h2co_ccpvdz sc: the guard dropped {:?}", got.guarded);
            assert_eq!(
                got.guarded, C2V_GUARDED,
                "h2co_ccpvdz sc: the perturbers the guard dropped, by class"
            );
        }
    }
}

/// Skewed water's SC and PC gradients with its O 1s frozen (`frozen_core
/// = 1`, what `true` resolves to), against
/// `nevpt2_gradient_frozen_core.json`.
///
/// Slow (#4103): `formaldehyde_sc_and_pc_gradients_are_the_richardson_values` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_sc_and_pc_gradients_with_a_frozen_core_are_the_richardson_values() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in ["sc", "pc"] {
        reaches_the_richardson_values(
            "nevpt2_gradient_frozen_core.json",
            "h2o_skew_ccpvdz",
            contraction,
        );
    }
}

/// The slow case (#3904): formaldehyde's CAS(6,6), the harness's slowest
/// solve, from `scf.json`'s orbitals in full ([`System::full_solve`]) and
/// from its committed point, each to the harness's tolerance under the
/// solve's own convergence; the two energies agree to [`POINT_BAR`]. Every
/// case over a committed point solves from it under that convergence, so
/// `formaldehyde_sc_and_pc_gradients_are_the_richardson_values` is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_s_casscf_reaches_its_committed_point() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let doc = json("nevpt2_gradient/nevpt2_gradient.json");
    let case = (doc["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2co_ccpvdz")
        .expect("the case");
    let full = ask(case);
    let full = nevpt2_reference::run(Ask {
        system: full.system.full_solve(),
        ..full
    });
    let committed = nevpt2_reference::run(ask(case));
    let off = (full.energies[0] - committed.energies[0]).abs();
    println!(
        "h2co_ccpvdz: E {:.12} from the start, {:.12} from the committed point, off by {off:.1e}",
        full.energies[0], committed.energies[0]
    );
    assert!(
        off <= POINT_BAR,
        "the full solve's E is {off:e} off the committed point's (bar {POINT_BAR:e})"
    );
}
