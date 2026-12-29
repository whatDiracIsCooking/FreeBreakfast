//! The uniform PC-QD-NEVPT2 state gradient (tier 4,
//! `docs/nevpt2_gradient.md`, "The uniform perturber space"):
//! `nevpt2_reference`'s [`gradient::uniform_gradient`] arm at every case of
//! `qd_nevpt2_uniform_gradient/` (the data README's row), the
//! reference's SA-CASSCF from `scf.json`'s rows as
//! `nevpt2_qd_uniform_point_device` solves it, then each QD state's
//! Lagrangian, `Tenants::qd_lagrangian_uniform_rows`, its pass and its sum.
//!
//! - **Each state's d · ∇E_K** against the case's five-point difference
//!   along its one rigid-free direction d, within max([`GRADIENT_BAR`],
//!   twice its error estimate) (`docs/nevpt2_gradient.md`, "The bars": the
//!   oracle is a difference of energies each converged to about 1e-10,
//!   2e-7 over the step of 2.5e-4 bohr), and each gradient's sums over
//!   the atoms within [`TRANSLATION_BAR`]. PSB3 at its CASSCF S1/S0
//!   intersection, two CASSCF roots 4.7e-7 hartree apart, is not refused.
//! - **max |τ| at equal weights**, of the largest |ȳ|, under the
//!   reference CASSCF's `conv_tol_grad`, [`TAU_BAR`]: τ is zero at the
//!   roots, which the CASSCF holds to that gradient.
//! - **The eigenvalues at roots 0 and 1 turned by 30°** at fixed
//!   orbitals, at equal weights: each one within [`TURN_BAR`] of its value
//!   at the point, the uniform E\[W\]'s own bar, rounding ~ ε |E|, 6e-14 at
//!   PSB3's 250 hartree, far under it.
//! - **Each pair's d · h_PQ** by [`gradient::uniform_couplings`],
//!   `Tenants::qd_lagrangian_uniform_rows` at W^PQ (`docs/nevpt2_gradient.md`,
//!   "The coupling"), against the case's `heff_coupling` within the same
//!   bar, at the sign s_P s_Q of R's phases against the reference's
//!   `vectors` (Σ_r R_Pr R_Qr R′_Pr R′_Qr, which a root's phase leaves
//!   alone), its Z-vector's residual within its gap-scaled tolerance.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its asks on the plain heap"
)]

use crate::nevpt2_reference::{self, Ask, Reference, System, Variant, gradient};

/// A directional value's least bar, hartree/bohr.
const GRADIENT_BAR: f64 = 1e-6;
/// Each gradient's sum over the atoms, an axis.
const TRANSLATION_BAR: f64 = 1e-8;
/// max |τ| over the equal-weight pairs, of the largest |ȳ|: the
/// reference CASSCF's `conv_tol_grad`.
const TAU_BAR: f64 = 1e-9;
/// An eigenvalue at the turned roots against the point's, hartree.
const TURN_BAR: f64 = 1e-8;

/// The JSON array `v` as doubles, flattened.
fn doubles(v: &serde_json::Value) -> Vec<f64> {
    match v {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().expect("a number")]),
    }
}

/// The case `variant` of `qd_nevpt2_uniform_gradient/<file>.json`: the
/// file, the case and the ask from `scf.json`'s row `row`.
fn case_of(file: &str, variant: &str, row: &str) -> (serde_json::Value, serde_json::Value, Ask) {
    let json = nevpt2_reference::json(&format!("qd_nevpt2_uniform_gradient/{file}.json"));
    let case = (json["cases"].as_array().expect("cases").iter())
        .find(|c| c["variant"] == variant)
        .cloned()
        .expect("the case");
    let size = |key: &str| json[key].as_u64().expect("a size") as usize;
    // An open shell's (N_α, N_β), a closed shell's count.
    let nelecas = match json["nelecas"].as_array() {
        Some(spins) => spins.iter().map(|x| x.as_u64().expect("a count")).sum(),
        None => json["nelecas"].as_u64().expect("a count"),
    } as usize;
    let mut system = System::scf(row, (size("ncas"), nelecas));
    if file.starts_with("psb3") {
        system = system.full_solve();
    }
    let beta = case["beta"].as_f64();
    let ask = Ask {
        system,
        reference: Reference::Casscf {
            roots: size("nroots"),
            weights: match beta {
                Some(_) => Vec::new(),
                None => doubles(&case["weights"]),
            },
            beta,
        },
        variants: vec![Variant {
            pc: true,
            frozen: case["n_frozen"].as_u64().map_or(0, |n| n as usize),
        }],
        qd: true,
    };
    (json, case, ask)
}

/// The case `variant` of `qd_nevpt2_uniform_gradient/<file>.json` from
/// `scf.json`'s row `row`: each state's gradient along the direction, its
/// τ and, at equal weights, the eigenvalues' rotation, against their bars.
fn every_state_is_the_reference(file: &str, variant: &str, row: &str) {
    let (json, case, ask) = case_of(file, variant, row);
    let beta = case["beta"].as_f64();
    let started = std::time::Instant::now();
    let got = gradient::uniform_gradient(ask);
    let label = format!("{file} {variant}");
    println!(
        "{label}: the run in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let direction = doubles(&json["direction"]);
    let references = case["pc"]["gradient"].as_array().expect("a state each");
    assert_eq!(got.states.len(), references.len(), "{label}: a state each");
    for (k, (state, reference)) in got.states.iter().zip(references).enumerate() {
        let label = format!("{label} state {k}");
        assert_eq!(reference["state"].as_u64(), Some(k as u64), "{label}");
        let value: f64 = (state.total.iter().zip(&direction))
            .map(|(g, d)| g * d)
            .sum();
        let want = reference["directional"].as_f64().expect("a value");
        let error = reference["error_estimate"].as_f64().expect("an estimate");
        let bar = GRADIENT_BAR.max(2.0 * error);
        let miss = (value - want).abs();
        println!(
            "{label}: d · ∇E {value:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e}); \
             residual {:.1e} in {} products, max |τ| of |ȳ| {:.1e}",
            state.residual, state.products, state.tau
        );
        assert!(miss <= bar, "{label}: d · ∇E misses by {miss:e}");
        for axis in 0..3 {
            let sum: f64 = state.total.iter().skip(axis).step_by(3).sum();
            assert!(
                sum.abs() <= TRANSLATION_BAR,
                "{label}: axis {axis} sums to {sum:e}"
            );
        }
        assert!(
            state.tau <= TAU_BAR,
            "{label}: max |τ| of |ȳ| at {:e}",
            state.tau
        );
    }
    match beta {
        Some(_) => assert!(
            got.turned.is_empty(),
            "{label}: no rotation at unequal weights"
        ),
        None => {
            assert_eq!(got.turned.len(), got.eigenvalues.len(), "{label}");
            for (k, moved) in got.turned.iter().enumerate() {
                println!("{label}: eigenvalue {k} at the turned roots moves {moved:.1e}");
                assert!(
                    moved.abs() <= TURN_BAR,
                    "{label}: eigenvalue {k} turns at {moved:e}"
                );
            }
        }
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): a solve and a pass a state;
/// `the_uniform_states_gradients_are_the_references_and_load_back` and
/// `the_water_cation_couples_as_the_reference` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_at_equal_weights_has_the_references_gradient() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_state_is_the_reference("h2co_skew_ccpvdz_sa3", "equal", "h2co_skew_ccpvdz");
}

/// Slow (`docs/testing.md`, "Slow cases"): a gradient's whole chain;
/// `the_uniform_states_gradients_are_the_references_and_load_back` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_at_beta_3_is_the_reference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_state_is_the_reference("h2co_skew_ccpvdz_sa3", "beta3", "h2co_skew_ccpvdz");
}

/// Slow (`docs/testing.md`, "Slow cases"): a gradient's whole chain;
/// `the_uniform_states_gradients_are_the_references_and_load_back` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_with_a_frozen_core_is_the_reference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_state_is_the_reference("h2co_skew_ccpvdz_sa3", "frozen", "h2co_skew_ccpvdz");
}

/// Slow (`docs/testing.md`, "Slow cases"): a gradient's whole chain;
/// `the_uniform_states_gradients_are_the_references_and_load_back` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_is_the_reference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_state_is_the_reference("h2o_skew_cation_sto3g_sa3", "qd", "water_cation_skew_sto3g");
}

/// Slow: `the_uniform_states_gradients_are_the_references_and_load_back` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn psb3_at_its_intersection_is_the_reference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    every_state_is_the_reference("psb3_meci_ccpvdz_sa3", "equal", "psb3_meci_ccpvdz");
}

/// The case `variant` of `qd_nevpt2_uniform_gradient/<file>.json` from
/// `scf.json`'s row `row`: each pair P < Q's d · h_PQ at the sign s_P s_Q
/// against the case's `heff_coupling`, within max([`GRADIENT_BAR`], twice
/// its error estimate).
fn every_pair_is_the_reference(file: &str, variant: &str, row: &str) {
    let (json, case, ask) = case_of(file, variant, row);
    let started = std::time::Instant::now();
    let got = gradient::uniform_couplings(ask);
    let label = format!("{file} {variant}");
    println!(
        "{label}: the run in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let direction = doubles(&json["direction"]);
    let theirs: Vec<Vec<f64>> = (case["pc"]["vectors"].as_array().expect("a state each"))
        .iter()
        .map(doubles)
        .collect();
    let n = theirs.len();
    let references = case["pc"]["heff_coupling"].as_array().expect("a pair each");
    assert_eq!(
        got.couplings.len(),
        references.len(),
        "{label}: a pair each"
    );
    for (k, reference) in got.couplings.iter().zip(references) {
        let (p, q) = k.states;
        let label = format!("{label} <{p}|d{q}>");
        assert_eq!(
            (reference["bra"].as_u64(), reference["ket"].as_u64()),
            (Some(p as u64), Some(q as u64)),
            "{label}"
        );
        let ours = |state: usize, r: usize| got.vectors[r + n * state];
        let phase: f64 = (0..n)
            .map(|r| ours(p, r) * ours(q, r) * theirs[p][r] * theirs[q][r])
            .sum();
        let value: f64 = (k.h_pq.iter().zip(&direction))
            .map(|(g, d)| g * d)
            .sum::<f64>()
            * if phase < 0.0 { -1.0 } else { 1.0 };
        let want = reference["directional"].as_f64().expect("a value");
        let error = reference["error_estimate"].as_f64().expect("an estimate");
        let bar = GRADIENT_BAR.max(2.0 * error);
        let miss = (value - want).abs();
        println!(
            "{label}: d · h_PQ {value:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e}); \
             phase product {phase:.1e}, residual {:.1e} at {:.1e}",
            k.residual, k.tolerance
        );
        assert!(miss <= bar, "{label}: d · h_PQ misses by {miss:e}");
        assert!(
            k.residual <= k.tolerance,
            "{label}: residual {:e} past {:e}",
            k.residual,
            k.tolerance
        );
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): three solves and three passes a
/// pair; `the_water_cation_couples_as_the_reference` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_at_equal_weights_couples_as_the_reference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_pair_is_the_reference("h2co_skew_ccpvdz_sa3", "equal", "h2co_skew_ccpvdz");
}

/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): about 1.6 s alone on
/// the GH200, against the bar's 1.5 s;
/// [`the_water_cation_couples_as_the_reference`] is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_at_beta_3_couples_as_the_reference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_pair_is_the_reference("h2co_skew_ccpvdz_sa3", "beta3", "h2co_skew_ccpvdz");
}

/// Slow (`docs/testing.md`, "Slow cases"): three solves and three passes a
/// pair; `the_water_cation_couples_as_the_reference` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_with_a_frozen_core_couples_as_the_reference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    every_pair_is_the_reference("h2co_skew_ccpvdz_sa3", "frozen", "h2co_skew_ccpvdz");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_couples_as_the_reference() {
    every_pair_is_the_reference("h2o_skew_cation_sto3g_sa3", "qd", "water_cation_skew_sto3g");
}
