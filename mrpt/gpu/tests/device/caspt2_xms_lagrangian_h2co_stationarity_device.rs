//! The stationarity of XMS-CASPT2's Lagrangian of E\[W\] at fixed weights
//! (tier 4; `docs/caspt2_gradient.md`, "XMS", "The bars"), at
//! `common::caspt2_point`'s skew H₂CO SA-3, CAS(4,3), cc-pVDZ, at equal and
//! at (0.5, 0.3, 0.2), the real shift of 0.2: L, its directions, its bar and
//! its guard are `caspt2_xms_lagrangian_stationarity_device`'s.
//!
//! **The step** is h = 2⁻⁸ at eleven points, as
//! `caspt2_root_lagrangian_device`'s there. At equal weights root 0's own CI
//! direction bends most: 35 bars of truncation at 2⁻⁷, and so 0.03 at 2⁻⁸.
//! From 2⁻¹⁰ down root 1's scatters past the bar. At 2⁻⁸ and 2⁻⁹ every
//! direction is flat (`docs/measured/caspt2_gradient.md`, "XMS's stencils").
//!
//! **The thin root.** Root 1 keeps a mode near 1e-8 of its class's largest.
//! Of the W's that read it, the coupling of states 1 and 2 at equal weights
//! is far under the bar, and state 1's at the unequal ones varies from solve
//! to solve along root 1's own CI direction, by under half of 1e-7
//! (`docs/measured/caspt2_gradient.md`, "XMS's stencils"). Both are held to
//! 1e-7 as every W is, and not to d ε / σ_k, 2.4e-7 at the second.

use std::collections::BTreeMap;

use common::caspt2_point::{EQUAL, Reference, SHIFT, UNEQUAL};
use common::caspt2_stationarity::{XmsForward, generated_by};
use common::fd;
use fb_core::stencil::FIRST_11;
use fb_core::testing::fast_tests;
use fb_mrpt::caspt2::Shift;

use crate::caspt2_xms_lagrangian_device::Of;
use crate::caspt2_xms_lagrangian_stationarity_device::is_stationary;
use crate::common;

const TEST: &str = "caspt2_xms_lagrangian_h2co_stationarity_device";
/// The step, and the seeds of κ and of root 0's CI direction, root s's `s`
/// past it.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.003_906_25,
    seed: 0,
    directions: [72_670, 72_671],
};

/// The W's of `at` at `reference`.
fn h2co(reference: &'static Reference, at: &'static [Of]) {
    let stored = fd::read(TEST, &TAKEN, reference.name);
    is_stationary(TEST, &stored, reference, at);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_state_and_coupling_of_equal_weights_is_stationary() {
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
        Of::Coupling(1, 2),
    ];
    h2co(&EQUAL, at);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn states_0_and_2_and_their_coupling_of_unequal_weights_are_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let at = &[Of::State(0), Of::State(2), Of::Coupling(0, 2)];
    h2co(&UNEQUAL, at);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_thin_state_of_unequal_weights_is_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    h2co(&UNEQUAL, &[Of::State(1)]);
}

/// The generator: at each point of the stencil L's parts along each
/// direction, their differences, and the guard's values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let cases: BTreeMap<_, _> = [&EQUAL, &UNEQUAL]
        .map(|reference| {
            let forward = XmsForward(Shift::Real(SHIFT));
            let case = generated_by(reference, forward, TAKEN, FIRST_11);
            (reference.name.to_owned(), case)
        })
        .into();
    fd::write(TEST, &TAKEN, &cases);
}
