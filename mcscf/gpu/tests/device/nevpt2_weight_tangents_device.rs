//! **(a)** of the dynamic weights' slot of the QD-NEVPT2 Hessian's tangent
//! (`docs/nevpt2_hessian.md`, "Dynamic weights": the responses):
//! `hessian_tangents::weight_tangents`' ẇ = W′ Ė against the committed
//! five-point central difference of `dynamic_weights`' w(E + s Ė), at
//! seeded energies spread over about 1/β, every weight far over the floor,
//! and two seeded directions Ė, host arithmetic alone (a module of the
//! device binary for its references' helper, `tests/common/fd.rs`).
//!
//! **The step and the bars** (`writes_the_difference_references`): w is
//! smooth with derivatives of order βⁿ, so the stencil's truncation
//! h⁴ β⁵ |Ė|⁵ / 30 is about 8e-12 at h = 2⁻¹⁰ and β = 3, and its rounding
//! ε / h about 2e-13: ẇ is held at 1e-7 relative (the page's bar for every
//! tangent), and its sum over the roots at 1e-12 ("The bars": q, u and ẇ).
//! The guard is w(E), the same closed form at the same energies, at 1e-14.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use std::collections::BTreeMap;

use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::nevpt2::hessian_tangents::weight_tangents;

use crate::common::fd;

/// The module's name, its references' file.
const TEST: &str = "nevpt2_weight_tangents_device";
/// The step, the energies' seed and the directions' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 1.0 / 1024.0,
    seed: 3364,
    directions: [33641, 33642],
};
/// β, Eh⁻¹, and the roots.
const BETA: f64 = 3.0;
const ROOTS: usize = 4;
/// The reference's case.
const WEIGHTS: &str = "weights";

/// splitmix64's stream from `seed`, uniform in [-1, 1).
fn seeded(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
        })
        .collect()
}

/// The roots' energies: 0.1 Eh apart with a seeded jitter of 0.03, so the
/// weights at β = 3 run from 1 down to about 0.7 of the lowest's.
fn energies() -> Vec<f64> {
    let jitter = seeded(TAKEN.seed, ROOTS);
    (0..ROOTS)
        .map(|r| -1.0 + 0.1 * r as f64 + 0.03 * jitter[r])
        .collect()
}

/// The largest |a − b| over the largest |b|.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    worst / b.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// ẇ against the committed difference at 1e-7 relative, each direction's
/// sum over the roots at 1e-12, w(E) guarded at 1e-14.
#[test]
fn the_weight_tangent_is_the_difference_of_the_weights() {
    let dw = DynamicWeights::new(BETA).unwrap();
    let e = energies();
    let reference = fd::read(TEST, &TAKEN, WEIGHTS);
    let moved = fd::guard(TEST, &reference, &dw.weights(&e), 1e-14);
    let directions: Vec<f64> = TAKEN
        .directions
        .iter()
        .flat_map(|&seed| seeded(seed, ROOTS))
        .collect();
    let mut w_dot = vec![0.0; directions.len()];
    weight_tangents(Some(dw), &e, &directions, &mut w_dot).unwrap();
    let difference: Vec<f64> = reference.difference.concat();
    let error = relative(&w_dot, &difference);
    let sum = w_dot
        .as_chunks::<ROOTS>()
        .0
        .iter()
        .map(|c| c.iter().sum::<f64>().abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "ẇ against the difference: {error:.2e} relative; its largest sum {sum:.2e}; w moved \
         {moved:.2e}"
    );
    assert!(error < 1e-7, "ẇ is off the difference by {error:.2e}");
    assert!(sum < 1e-12, "ẇ sums to {sum:.2e}");
}

/// The five-point differences of w(E + s Ė) along `TAKEN`'s two
/// directions, and w(E) the guard. Written 2026-12-15 on the host, its
/// arithmetic the card's none.
#[test]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let dw = DynamicWeights::new(BETA).unwrap();
    let e = energies();
    let h = TAKEN.h;
    let difference = TAKEN
        .directions
        .iter()
        .map(|&seed| {
            let along = seeded(seed, ROOTS);
            let at = |s: f64| {
                let moved: Vec<f64> = (0..ROOTS).map(|r| e[r] + s * along[r]).collect();
                dw.weights(&moved)
            };
            let (m2, m1, p1, p2) = (at(-2.0 * h), at(-h), at(h), at(2.0 * h));
            (0..ROOTS)
                .map(|r| (m2[r] - 8.0 * m1[r] + 8.0 * p1[r] - p2[r]) / (12.0 * h))
                .collect()
        })
        .collect();
    let mut cases = BTreeMap::new();
    cases.insert(
        WEIGHTS.to_owned(),
        fd::Case {
            value: dw.weights(&e),
            difference,
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
