//! `fb_mrpt::caspt2::nac::pair`'s h_PQ = R_Pᵀ (∇H_eff) R_Q on GPU 0 (tier
//! 4; `docs/caspt2_gradient.md`, "The coupling", "The bars"): XMS's
//! Lagrangian at W^PQ (`caspt2_xms_lagrangian_device.rs`'s method) through
//! `common::caspt2_point` to a nuclear gradient, over SA-3 CASSCFs at equal
//! weights and the real shift of 0.2.
//!
//! - **Each pair of the skew H₂CO's**, CAS(4,3), cc-pVDZ, against the
//!   five-point differences of H_eff (`caspt2_nac/h2co_skew_ccpvdz_sa3.json`'s
//!   `heff_coupling`), up to the sign s_P s_Q: within the larger of 1e-6
//!   hartree/bohr and twice the reference's error estimate.
//! - **h_QP is h_PQ** within 1e-10 of its norm, each solve stopped where the
//!   two may not be that far apart (`tight`), and its sum over the atoms is
//!   under 1e-8.
//! - **The gate**: the six blocks at most 1e-8, the Z-vector at
//!   [`Pair::tolerance`](fb_mrpt::caspt2::nac::Pair::tolerance).
//!
//! **States 1 and 2 of the H₂CO are held by the gradient, the gate off.**
//! Root 1 keeps a metric mode near 1e-7 of its class's largest, whose
//! rounding moves the active block there from 2.9e-10 to 4.7e-8, across the
//! gate's 1e-8 (`docs/measured/caspt2_gradient.md`).

use common::caspt2_point::{DOUBLET, EQUAL, Reference, run};
use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_core::testing::{fast_tests, max_abs_diff};

use crate::caspt2_fixture::numbers;
use crate::caspt2_sigma_ta_device::norm;
use crate::caspt2_xms_lagrangian_device::{Of, Xms, gated, holds, tight};
use crate::common;
use crate::nevpt2_reference::json;

/// A component against its reference, hartree/bohr.
const COMPONENT: f64 = 1e-6;
/// h_PQ's sum over the atoms.
const TRANSLATION: f64 = 1e-8;
/// h_QP against h_PQ, of its norm.
const SYMMETRIC: f64 = 1e-10;

/// h_PQ at each of `method`'s pairs at `reference`, and H_eff's
/// eigenvectors, a row a rotated state; the bars no reference enters are
/// held on each.
fn numerators(
    reference: &'static Reference,
    at: &'static [Of],
    method: Xms,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let started = std::time::Instant::now();
    let (mut couplings, report) = run(reference, method);
    println!(
        "{}: {} couplings in {:.2} s",
        reference.name,
        at.len(),
        started.elapsed().as_secs_f64()
    );
    assert_eq!(couplings.len(), at.len(), "a coupling a pair");
    // The harness's sum has V_nn's gradient, which goes with tr W = 0 here.
    let repulsion = nuclear_repulsion_gradient(&reference.case.water().molecule);
    for h in &mut couplings {
        h.iter_mut().zip(&repulsion).for_each(|(h, v)| *h -= v);
    }
    for ((of, got), h) in at.iter().zip(&report.got).zip(&couplings) {
        let what = format!("{} {of:?}", reference.name);
        holds(&what, got, true);
        assert_eq!(got.lagrangian.omega, 0.0, "{what}: the core is off");
        for axis in 0..3 {
            let sum: f64 = h.iter().skip(axis).step_by(3).sum();
            println!("{what}: axis {axis} sums to {sum:.1e}");
            assert!(
                sum.abs() <= TRANSLATION,
                "{what}: axis {axis} sums to {sum:e}"
            );
        }
    }
    (couplings, report.vectors)
}

/// `back`, h_QP, against `h`, h_PQ.
fn is_symmetric(h: &[f64], back: &[f64]) {
    let off: Vec<f64> = h.iter().zip(back).map(|(a, b)| a - b).collect();
    let miss = norm(&off) / norm(h);
    println!("h_QP is {miss:.1e} of h_PQ's norm {:.3e} off it", norm(h));
    assert!(miss <= SYMMETRIC, "h_QP is {miss:e} off h_PQ");
}

/// `h` = h_PQ against the committed differences, at the sign of the two
/// states' `vectors` against the reference's.
fn is_the_difference(h: &[f64], p: usize, q: usize, vectors: &[f64]) {
    let doc = json("caspt2_nac/h2co_skew_ccpvdz_sa3.json");
    let entry = (doc["heff_coupling"].as_array().expect("a pair each").iter())
        .find(|e| (e["bra"].as_u64(), e["ket"].as_u64()) == (Some(p as u64), Some(q as u64)))
        .expect("the pair's");
    let theirs = numbers(&doc["vectors"]);
    let n = 3;
    assert_eq!(theirs.len(), n * n, "three states");
    // A rotated state's own sign enters each term twice.
    let phase: f64 = (0..n)
        .map(|m| m * n)
        .map(|m| vectors[m + p] * vectors[m + q] * theirs[m + p] * theirs[m + q])
        .sum();
    let want: Vec<f64> = numbers(&entry["value"])
        .iter()
        .map(|v| v * phase.signum())
        .collect();
    let bars = numbers(&entry["error_estimate"]);
    assert_eq!(h.len(), want.len(), "a component each");
    println!(
        "h_{p}{q} is at most {:.1e} off the differences, whose estimate is at most {:.1e}; |h| \
         {:.3e}, the phases' product {phase:.1e}",
        max_abs_diff(h, &want),
        bars.iter().fold(0.0_f64, |l, b| l.max(*b)),
        norm(h),
    );
    for (at, ((got, want), bar)) in h.iter().zip(&want).zip(&bars).enumerate() {
        let off = (got - want).abs();
        assert!(
            off <= COMPONENT.max(2.0 * bar),
            "h_{p}{q}: component {at} is {got}, {off:e} off the difference {want}"
        );
    }
}

/// States 1 and 2: the water's plane is a symmetry, and it makes h_01 zero,
/// which has no norm to compare at.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_doublets_numerator_passes_the_gate_and_is_symmetric() {
    let at = &[Of::Coupling(1, 2), Of::Coupling(2, 1)];
    let (h, _) = numerators(&DOUBLET, at, tight(at));
    is_symmetric(&h[0], &h[1]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ground_states_numerators_pass_the_gate_and_are_the_differences() {
    if fast_tests() {
        return;
    }
    let at = &[Of::Coupling(0, 1), Of::Coupling(0, 2), Of::Coupling(2, 0)];
    let (h, vectors) = numerators(&EQUAL, at, tight(at));
    is_the_difference(&h[0], 0, 1, &vectors);
    is_the_difference(&h[1], 0, 2, &vectors);
    is_symmetric(&h[1], &h[2]);
}

/// The gate is off (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_thin_pairs_numerator_is_the_difference() {
    if fast_tests() {
        return;
    }
    let at = &[Of::Coupling(1, 2)];
    let mut ungated = gated(at);
    ungated.gate = false;
    let (h, vectors) = numerators(&EQUAL, at, ungated);
    is_the_difference(&h[0], 1, 2, &vectors);
}
