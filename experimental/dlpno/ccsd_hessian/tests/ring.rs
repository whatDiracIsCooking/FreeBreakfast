//! `ring`'s tangents against exact stencils on `common`'s seeded system
//! (#6584): the linear and the quadratic part apart, together, and a pair's
//! integrals, in each input alone and in all at once.
//!
//! The term is a polynomial of degree seven at most when all move, four
//! overlaps, two doubles and `(kc|ld)`: [`stencil`]'s eight points
//! differentiate it exactly, so what is left is rounding over the step, 1/8:
//! `common::BAR`, 1e-10 of the derivative's largest element.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;

use common::{
    Arrays, BAR, PAIRS, STEP, STRONG, System, max_abs, overlaps, randomized, rng, with_overlaps,
};
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::r2_ring::{RingParts, parts, ring_term};
use fb_dlpno_ccsd_gradient::ring::RingPoint;
use fb_dlpno_ccsd_hessian::ring::{RingDirection, parts_tangent, ring_term_tangent};

/// The eight-point central difference of `value` at 0 in steps of
/// [`STEP`], exact but for rounding for a polynomial of degree eight.
fn stencil(value: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let mut out = vec![0.0; value(0.0).len()];
    let weights = [0.8, -0.2, 4.0 / 105.0, -1.0 / 280.0];
    for (steps, weight) in (1..).map(f64::from).zip(weights) {
        for sign in [1.0, -1.0] {
            add(&mut out, sign * weight / STEP, &value(sign * steps * STEP));
        }
    }
    out
}

/// The largest error of `tangent` over the largest element of the
/// difference, within [`BAR`].
fn held(label: &str, tangent: &[f64], difference: &[f64]) -> f64 {
    let mut error = difference.to_vec();
    add(&mut error, -1.0, tangent);
    assert!(max_abs(difference) > 0.0, "{label}: nothing moves");
    let error = max_abs(&error) / max_abs(difference);
    assert!(error <= BAR, "{label}: off by {error:e}");
    error
}

/// `x + h v`, array by array.
fn moved<X: Arrays + Clone>(x: &X, h: f64, v: &X) -> X {
    let mut out = x.clone();
    for (x, v) in out.arrays_mut().into_iter().zip(v.arrays()) {
        add(x, h, v);
    }
    out
}

/// The term's tangent at every strong pair, `keep` the part of the integrals
/// left in, at the point and along v.
fn check_term(label: &str, seed: u64, keep: impl Fn(&mut RingParts)) {
    let system = System::new(seed);
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(10 * seed);
    let (mut x, t2, s) = (
        system.ring_parts.clone(),
        &system.amplitudes.t2,
        overlaps(eq),
    );
    let mut x_v = randomized(rng, &x, 1.0);
    x.iter_mut().chain(&mut x_v).for_each(&keep);
    let (t2_v, s_v) = (system.doubles(rng, 1.0), system.overlap_direction(rng));
    let at = RingPoint { parts: &x, t2 };
    let mut worst = [0.0_f64; 4];
    for (moving, worst) in worst.iter_mut().enumerate() {
        let on = [0, 1, 2].map(|input| moving == 3 || moving == input);
        let at_v = RingDirection {
            parts: on[0].then_some(&x_v),
            t2: on[1].then_some(&t2_v),
            spaces: on[2].then_some(&s_v),
        };
        for p in (0..PAIRS.len()).filter(|&p| STRONG[p]) {
            let tangent = ring_term_tangent(bases, p, &at, &at_v);
            let difference = stencil(|h| {
                let [of_x, of_t, of_s] = on.map(|on| if on { h } else { 0.0 });
                let bases = with_overlaps(eq, &moved(&s, of_s, &s_v)).bases;
                ring_term(&bases, p, &moved(&x, of_x, &x_v), &moved(t2, of_t, &t2_v))
            });
            let label = format!("{label} {p}, moving {on:?}");
            *worst = worst.max(held(&label, &tangent, &difference));
        }
    }
    println!("all: {label}, in the parts, t, S, all {worst:?}");
}

/// Without `(kc|ld)` the term is its linear part.
#[test]
fn the_linear_part() {
    check_term("linear", 6584, |x| x.exchange.fill(0.0));
}

/// Without `D⁰` it is its quadratic part, the missing pair 03 among the kl.
#[test]
fn the_quadratic_part() {
    check_term("quadratic", 65841, |x| {
        x.d.iter_mut().for_each(|d| d.fill(0.0));
    });
}

#[test]
fn the_whole_term() {
    check_term("ring", 65842, |_| ());
}

/// Weak pairs too, the empty one among them.
#[test]
fn one_pairs_integrals() {
    let system = System::new(65843);
    let rng = &mut rng(65844);
    let mut worst = 0.0_f64;
    for (p, (blocks, _)) in system.dressed.iter().enumerate() {
        let v = randomized(rng, blocks, 1.0);
        let tangent = parts_tangent(blocks, &v);
        if blocks.n == 0 {
            assert!(tangent.arrays().iter().all(|x| x.is_empty()));
            continue;
        }
        // The blocks a pair's integrals read, each alone, then all five.
        for only in 0..6 {
            let mut v = v.clone();
            for (at, x) in v.arrays_mut().into_iter().enumerate() {
                if only != 5 && only != at {
                    x.fill(0.0);
                }
            }
            let tangent = parts_tangent(blocks, &v).arrays().concat();
            let difference = stencil(|h| parts(&moved(blocks, h, &v)).arrays().concat());
            if [1, 2, 3].contains(&only) {
                assert!(max_abs(&tangent) == 0.0 && max_abs(&difference) == 0.0);
                continue;
            }
            worst = worst.max(held(&format!("parts {p}, {only}"), &tangent, &difference));
        }
    }
    println!("all: parts {worst:.1e}");
}
