//! The stationarity of XMS-CASPT2's Lagrangian of E\[W\] at fixed weights
//! (tier 4; `docs/caspt2_gradient.md`, "XMS", "The bars"), at
//! `common::caspt2_point`'s state averages, the real shift of 0.2: the skew
//! water cation's doublets, CAS(5,4), STO-3G, at equal weights, and the skew
//! H₂CO's SA-3, CAS(4,3), cc-pVDZ, at equal and at (0.5, 0.3, 0.2).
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
//! **The step** is `caspt2_lagrangian_stationarity_device`'s, for its
//! reasons.
//!
//! **The thin root.** State 1 at the unequal weights and the coupling of
//! states 1 and 2 at the equal ones have a class with a thin kept mode, whose
//! multipliers' own error is near the bar (`docs/measured/caspt2_gradient.md`,
//! "L's stationarity along a thin root's own vector"): there is no case of
//! either. The unequal weights' coupling is of states 0 and 2.
//!
//! **Not held: the cation's state 1 and its coupling with state 2.** L moves
//! past the bar there along root 1's own CI direction alone, by the same
//! amount at every reference (`docs/measured/caspt2_gradient.md`, "Where the
//! CI solve stops, in XMS's references").

use std::collections::BTreeMap;

use common::caspt2_point::{DOUBLET, EQUAL, Reference, SHIFT, UNEQUAL, run};
use common::caspt2_stationarity::{Mirror, Multipliers, XmsForward, contracted, generated};
use common::fd;
use fb_ci::strings::StringSet;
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

/// The W's of `at` at `reference` against the module's bar.
fn is_stationary(reference: &'static Reference, at: &'static [Of]) {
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
    let stored = fd::read(TEST, &TAKEN, name);
    let guard = [&report.raw.energies[..], &report.energies].concat();
    let moved = fd::guard(TEST, &stored, &guard, GUARD);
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

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_doublets_state_is_stationary() {
    is_stationary(&DOUBLET, &[Of::State(0)]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_state_and_two_couplings_of_equal_weights_are_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let at = &[
        Of::State(0),
        Of::State(1),
        Of::State(2),
        Of::Coupling(0, 1),
        Of::Coupling(0, 2),
    ];
    is_stationary(&EQUAL, at);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn states_0_and_2_and_their_coupling_of_unequal_weights_are_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let at = &[Of::State(0), Of::State(2), Of::Coupling(0, 2)];
    is_stationary(&UNEQUAL, at);
}

/// The generator: at each point L's parts at −2h, −h, h and 2h along each
/// direction, their five-point differences, and the guard's values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let cases: BTreeMap<_, _> = [&DOUBLET, &EQUAL, &UNEQUAL]
        .map(|reference| {
            let forward = XmsForward(Shift::Real(SHIFT));
            let case = generated(reference, forward, TAKEN);
            (reference.name.to_owned(), case)
        })
        .into();
    fd::write(TEST, &TAKEN, &cases);
}
