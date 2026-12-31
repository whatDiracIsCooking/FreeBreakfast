//! `fb_mrpt::caspt2::lagrangian`'s Lagrangian of XMS-CASPT2's E\[W\] at
//! dynamic weights on GPU 0 (tier 4; `docs/caspt2_gradient.md`, "Dynamic
//! weights", "The bars"), at `common::caspt2_point`'s SA-3 of β = 3, the
//! skew H₂CO, CAS(4,3), cc-pVDZ, the real shift of 0.2, at the W of states 0
//! and 2 and of their coupling.
//!
//! ```text
//! L = E[W] + Z · g_SA(w) + Σ_s 2 w_s z_s · (H − E_s) c_s
//!     + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr − 2 V_rs) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA(w)⟩
//!                                                       w = w(E)
//! ```
//!
//! - **L is stationary**, the multipliers held and the weights moving with
//!   the roots' energies: at most 1e-7 of the source's norm ‖(b_o, b_c,
//!   b_Θ)‖ along a random rotation of every orbital pair, each root's
//!   singlet CI direction and each pair of roots' rotation. **The control**,
//!   the orbitals' at the fixed-weight multipliers, is over 100 bars.
//! - **q and u each sum to zero**, 1e-12, as W′'s columns do; the gate and
//!   the solves are `caspt2_xms_lagrangian_device`'s.
//! - **At W′ = 0 it is the fixed-weight Lagrangian**, every multiplier and
//!   the mix within 1e-10 of their norm: the doublets'
//!   SA-3 of equal weights and the Jacobian at a β of 1e-9, some 1e-19.
//!
//! **The reference holds no multiplier**: `common::caspt2_stationarity`'s
//! differences of what L is made of, contracted here with the run's. The
//! guard is the roots' energies and H_eff's eigenvalues at the point. The
//! step is `caspt2_lagrangian_stationarity_device`'s, for its reasons.

use std::collections::BTreeMap;

use common::caspt2_point::{DOUBLET, DYNAMIC, SHIFT, run};
use common::caspt2_stationarity::{Multipliers, XmsForward, contracted, generated, pairs};
use common::fd;
use common::nevpt2_cubic::qd::point::DYNAMIC as BETA;
use fb_core::testing::fast_tests;
use fb_mrpt::caspt2::Shift;

use crate::caspt2_sigma_ta_device::norm;
use crate::caspt2_xms_lagrangian_device::{Got, Of, Report, Xms, gated, holds};
use crate::common;

const TEST: &str = "caspt2_xms_lagrangian_dynamic_device";
/// The step, and the seeds of κ and of root 0's CI direction, root s's `s`
/// past it.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [72_690, 72_691],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// The control's derivative is at least this many bars.
const CONTROL: f64 = 100.0;
/// The roots' energies and H_eff's eigenvalues against the stored ones,
/// hartree.
const GUARD: f64 = 1e-9;
/// Σ q and Σ u.
const SUM: f64 = 1e-12;
/// At W′ = 0 every multiplier against the fixed weights', of their norm.
const SAME: f64 = 1e-10;
/// L's terms from its `parts` at `got`'s multipliers and `report`'s point.
fn terms(parts: &[f64], got: &Got, report: &Report) -> [f64; 6] {
    let [inactive, z_o, z_c, theta, zeta] = &got.multipliers;
    let of = Multipliers {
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
    contracted(parts, &of)
}

/// Q and u of `got` each sum to zero, q of some size.
fn sums_to_zero(what: &str, got: &Got) {
    let answer = &got.lagrangian.responded;
    println!(
        "{what}: p {:.6?}, q {:.6?}, u {:.6?}",
        got.lagrangian.inactive.p, answer.q, answer.u
    );
    for (name, x) in [("q", &answer.q), ("u", &answer.u)] {
        let sum: f64 = x.iter().sum();
        assert!(sum.abs() <= SUM, "{what}: {name} sums to {sum:e}");
        assert!(norm(x) > SUM, "{what}: {name} is nothing");
    }
}

/// The W's of `at` at the dynamic point against the module's bars, and with
/// `control` the control's.
fn is_stationary(at: &'static [Of], control: bool) {
    let started = std::time::Instant::now();
    let method = Xms {
        betas: if control {
            &[Some(BETA), None]
        } else {
            &[Some(BETA)]
        },
        gradients: false,
        source: true,
        ..gated(at)
    };
    let (_, report) = run(&DYNAMIC, method);
    let took = started.elapsed().as_secs_f64();
    println!("{} W's in {took:.2} s", at.len());
    let stored = fd::read(TEST, &TAKEN, DYNAMIC.name);
    let guard = [&report.raw.energies[..], &report.energies].concat();
    let moved = fd::guard(TEST, &stored, &guard, GUARD);
    println!("the guard moved by {moved:.1e}");
    for (of, got) in at.iter().zip(report.got.chunks(1 + usize::from(control))) {
        let what = format!("{of:?}");
        holds(&what, &got[0], false);
        sums_to_zero(&what, &got[0]);
        let bar = moves(&what, &stored, &got[0], &report);
        if let Some(fixed) = got.get(1) {
            let off = terms(&stored.difference[0], fixed, &report);
            let off = off.iter().sum::<f64>().abs();
            println!("{what}: at the fixed weights' multipliers {off:.2e}");
            assert!(
                off >= CONTROL * bar,
                "{what}: without q and u, L moves along the orbitals by {off:e} alone"
            );
        }
    }
}

/// L at `got`'s multipliers along each of `stored`'s directions, at most
/// the bar this returns.
fn moves(what: &str, stored: &fd::Case, got: &Got, report: &Report) -> f64 {
    let n = report.weights.len();
    assert_eq!(stored.difference.len(), 1 + n + pairs(n).count());
    let bar = STATIONARY * got.norm.expect("the source's norm");
    for (k, parts) in stored.difference.iter().enumerate() {
        let terms = terms(parts, got, report);
        let off = terms.iter().sum::<f64>().abs();
        println!("{what}: dL along direction {k} {off:.2e} (bar {bar:.2e}); terms {terms:?}");
        assert!(
            off <= bar,
            "{what}: L moves along direction {k} by {off:e}, past {bar:e}: {terms:?}"
        );
    }
    bar
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_state_of_dynamic_weights_is_stationary() {
    is_stationary(&[Of::State(0)], false);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_other_state_and_the_coupling_of_dynamic_weights_are_stationary() {
    if fast_tests() {
        println!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    is_stationary(&[Of::State(2), Of::Coupling(0, 2)], true);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_a_zero_jacobian_it_is_the_fixed_weights() {
    let method = Xms {
        betas: &[None, Some(1e-9)],
        ..gated(&[Of::State(1)])
    };
    let (_, report) = run(&DOUBLET, method);
    let [fixed, dynamic] = &report.got[..] else {
        panic!("a W at both");
    };
    holds("fixed", fixed, true);
    holds("W′ = 0", dynamic, true);
    let all = |of: &Got| {
        let mut all = of.multipliers.concat();
        all.extend(&of.lagrangian.responded.mix);
        all
    };
    let (want, got) = (all(fixed), all(dynamic));
    let off: Vec<f64> = got.iter().zip(&want).map(|(x, y)| x - y).collect();
    let miss = norm(&off) / norm(&want);
    println!("{miss:.1e} off the fixed weights'");
    assert!(miss <= SAME, "W′ = 0 is {miss:e} off the fixed weights'");
}

/// The generator: L's parts at −2h, −h, h and 2h along each direction, their
/// five-point differences, and the guard's values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let case = generated(&DYNAMIC, XmsForward(Shift::Real(SHIFT)), TAKEN);
    let cases = BTreeMap::from([(DYNAMIC.name.to_owned(), case)]);
    fd::write(TEST, &TAKEN, &cases);
}
