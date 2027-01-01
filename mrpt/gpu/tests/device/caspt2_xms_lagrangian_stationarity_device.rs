//! The stationarity of XMS-CASPT2's Lagrangian of E\[W\] at fixed weights
//! (tier 4; `docs/caspt2_gradient.md`, "XMS", "The bars"), at
//! `common::caspt2_point`'s skew water cation's doublets, CAS(5,4), STO-3G,
//! equal weights, the real shift of 0.2. The H₂CO's is
//! `caspt2_xms_lagrangian_h2co_stationarity_device`'s, at a step of its own.
//!
//! ```text
//! L = E[W] + Z · g_SA + Σ_s 2 w_s z_s · (H − E_s) c_s
//!     + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr − 2 V_rs) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩
//! ```
//!
//! - **L is stationary**, the multipliers held, at a state's W and at a
//!   coupling's, of trace 0: at most 1e-7 of the source's norm ‖(b_o, b_c,
//!   b_Θ)‖ along each of `common::caspt2_stationarity`'s directions: a
//!   random rotation of every orbital pair, each root's spin-pure CI
//!   direction and each pair of roots' rotation, the cation's within its
//!   plane's reflections.
//! - **The reference holds no multiplier** (`common::caspt2_stationarity`):
//!   the generator below (`writes_the_difference_references`) differences
//!   what L is made of by the forwards alone, one case a point, and the
//!   test contracts it with the run's own multipliers at each W. It fails on
//!   a stencil that gains or loses a metric mode. The guard is the roots'
//!   energies and H_eff's eigenvalues at the point.
//!
//! **What a reference may depend on.** The point is converged to
//! `water::SA_POINT_TOL_GRAD`, 1e-11, and a reference generated with the CI
//! solve stopped elsewhere under it moves L's derivative by under a tenth of
//! the bar (`docs/measured/caspt2_gradient.md`).
//!
//! **The step** is h = 2⁻¹² at eleven points. Root 1 keeps modes so thin
//! that five points' truncation alone is past the bar along its own CI
//! direction there, at state 1's W and its coupling's with state 2. Eleven
//! points' falls as h¹⁰, from under a fifth of the bar at 2⁻¹¹, and every
//! direction is flat to rounding at 2⁻¹² and 2⁻¹³
//! (`docs/measured/caspt2_gradient.md`, "XMS's stencils").

use std::collections::BTreeMap;

use common::caspt2_point::{DOUBLET, Reference, SHIFT, run};
use common::caspt2_stationarity::{Mirror, Multipliers, XmsForward, contracted, generated_by};
use common::fd;
use fb_ci::strings::StringSet;
use fb_core::stencil::FIRST_11;
use fb_core::testing::fast_tests;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::caspt2::Shift;

use crate::caspt2_xms_lagrangian_device::{Of, Xms, gated, holds};
use crate::common;

const TEST: &str = "caspt2_xms_lagrangian_stationarity_device";
/// The step, and the seeds of κ and of root 0's CI direction, root s's `s`
/// past it.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [72_670, 72_671],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// The roots' energies and H_eff's eigenvalues against the stored ones,
/// hartree.
const GUARD: f64 = 1e-9;
/// The terms of L, in the parts' order.
const TERMS: [&str; 6] = [
    "E[W]",
    "Z · g_SA",
    "the CI's",
    "the pairs'",
    "⟨z^c, f^SA⟩",
    "XMS's own",
];

/// The W's of `at` at `reference` against `stored`, `test`'s case of it.
pub(crate) fn is_stationary(
    test: &str,
    stored: &fd::Case,
    reference: &'static Reference,
    at: &'static [Of],
) {
    let started = std::time::Instant::now();
    let method = Xms {
        source: true,
        ..gated(at)
    };
    let (_, report) = run(reference, method);
    let name = reference.name;
    println!(
        "{name}: {} W's in {:.2} s",
        at.len(),
        started.elapsed().as_secs_f64()
    );
    let guard = [&report.raw.energies[..], &report.energies].concat();
    let moved = fd::guard(test, stored, &guard, GUARD);
    println!("{name}: the guard moved by {moved:.1e}");
    let raw = &report.raw;
    let strings = |electrons| StringSet::new(raw.space.counts.act, electrons).expect("strings");
    let (alpha, beta) = (strings(raw.electrons.0), strings(raw.electrons.1));
    let names = Mirror::of(&raw.h, &raw.space, [&alpha, &beta]).names(&raw.ci);
    assert_eq!(stored.difference.len(), names.len(), "a difference each");
    let equal = rotating_pairs(&report.weights).all(|rotates| !rotates);
    let mut missed = Vec::new();
    for (of, got) in at.iter().zip(&report.got) {
        let what = format!("{name} {of:?}");
        holds(&what, got, equal);
        let norm = got.norm.expect("the source's norm");
        let bar = STATIONARY * norm;
        let [inactive, z_o, z_c, theta, zeta] = &got.multipliers;
        let multipliers = Multipliers {
            roots: &report.raw.ci,
            weights: &report.weights,
            v: &got.lagrangian.v,
            inactive,
            z_o,
            z_c,
            theta,
            zeta,
            own: &[],
        };
        for (along, parts) in names.iter().zip(&stored.difference) {
            let terms = contracted(parts, &multipliers);
            let off = terms.iter().sum::<f64>().abs();
            let line =
                format!("{what}: dL along {along} {off:.2e} (bar {bar:.2e}); {TERMS:?} {terms:?}");
            println!("{line}");
            if off.is_nan() || off > bar {
                missed.push(line);
            }
        }
    }
    assert!(missed.is_empty(), "L moves:\n{}", missed.join("\n"));
}

/// The doublets' W's of `at`.
fn doublets(at: &'static [Of]) {
    let stored = fd::read(TEST, &TAKEN, DOUBLET.name);
    is_stationary(TEST, &stored, &DOUBLET, at);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_doublets_state_is_stationary() {
    doublets(&[Of::State(0)]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_other_doublets_and_their_coupling_are_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    doublets(&[Of::State(1), Of::State(2), Of::Coupling(1, 2)]);
}

/// The generator: at each point of the stencil L's parts along each
/// direction, their differences, and the guard's values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let forward = XmsForward(Shift::Real(SHIFT));
    let case = generated_by(&DOUBLET, forward, TAKEN, FIRST_11);
    fd::write(
        TEST,
        &TAKEN,
        &BTreeMap::from([(DOUBLET.name.to_owned(), case)]),
    );
}
