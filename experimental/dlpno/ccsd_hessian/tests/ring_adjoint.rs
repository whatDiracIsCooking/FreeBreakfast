//! `ring_adjoint`'s tangents against exact stencils on `common`'s seeded
//! system (#6585): of `ring_term_adjoint` with the linear and the quadratic
//! part apart and together, and of `parts_adjoint`, in each input alone and
//! in all at once.
//!
//! When all move an adjoint is a polynomial of degree seven at most: the
//! term's seven factors and Λ, less the one it is the adjoint of.
//! [`stencil`]'s eight points differentiate it exactly, so what is left is
//! rounding over the step, 1/8: `common::BAR`, 1e-10 of the derivative's
//! largest element.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;

use common::{
    Arrays, BAR, PAIRS, STEP, STRONG, System, max_abs, overlaps, randomized, rng, with_overlaps,
};
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pno_integrals::Bases;
use fb_dlpno_ccsd::r2_ring::RingParts;
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::ring::{RingAdjoint, RingPoint, parts_adjoint, ring_term_adjoint};
use fb_dlpno_ccsd_hessian::ring::RingDirection;
use fb_dlpno_ccsd_hessian::ring_adjoint::{parts_adjoint_tangent, ring_term_adjoint_tangent};
use fb_dlpno_ccsd_hessian::spaces::Moving;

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

fn flat(x: &impl Arrays) -> Vec<f64> {
    x.arrays().concat()
}

/// The adjoints of the integrals, the doubles and the overlaps, from what
/// `run` adds.
fn adjoints(
    bases: &Bases,
    run: impl FnOnce(&mut RingAdjoint, &mut [Vec<f64>], &mut SpacesAdjoint),
) -> [Vec<f64>; 3] {
    let mut parts = RingAdjoint::zeros(bases);
    let mut t2 = AmplitudesAdjoint::zeros(bases).t2;
    let mut spaces = SpacesAdjoint::zeros(bases);
    run(&mut parts, &mut t2, &mut spaces);
    [flat(&parts.parts), flat(&t2), flat(&spaces)]
}

/// The adjoint's tangent at every strong pair, `keep` the part of the
/// integrals left in, at the point and along v.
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
    let (w, w_v) = (system.doubles(rng, 0.5), system.doubles(rng, 1.0));
    let at = RingPoint { parts: &x, t2 };
    // A row an input that moves, Λ the last before all; a column an output.
    let mut worst = [[0.0_f64; 3]; 5];
    for (moving, worst) in worst.iter_mut().enumerate() {
        let on = [0, 1, 2, 3].map(|input| moving == 4 || moving == input);
        let at_v = RingDirection {
            parts: on[0].then_some(&x_v),
            t2: on[1].then_some(&t2_v),
            spaces: on[2].then_some(&s_v),
        };
        for p in (0..PAIRS.len()).filter(|&p| STRONG[p]) {
            let is_linear = label == "linear";
            let label = format!("{label} {p}, moving {on:?}");
            let r_bar = Moving::new(&w[p], on[3].then_some(&w_v[p]));
            let tangent = adjoints(bases, |x, t, s| {
                ring_term_adjoint_tangent(bases, p, &at, &at_v, &r_bar, x, t, Some(s));
            });
            let alone = adjoints(bases, |x, t, _| {
                ring_term_adjoint_tangent(bases, p, &at, &at_v, &r_bar, x, t, None);
            });
            assert_eq!(tangent[..2], alone[..2], "{label}: to the bit");
            let along = |h: f64| {
                let [of_x, of_t, of_s, of_w] = on.map(|on| if on { h } else { 0.0 });
                let bases = with_overlaps(eq, &moved(&s, of_s, &s_v)).bases;
                let (x, t2) = (moved(&x, of_x, &x_v), moved(t2, of_t, &t2_v));
                let at = RingPoint { parts: &x, t2: &t2 };
                let w = moved(&w[p], of_w, &w_v[p]);
                adjoints(&bases, |x, t, s| {
                    ring_term_adjoint(&bases, p, &at, &w, x, t, Some(s));
                })
            };
            for (output, tangent) in tangent.iter().enumerate() {
                let of = stencil(|h| along(h)[output].clone());
                let label = format!("{label}, output {output}");
                // The term is linear in the integrals, and its linear part
                // in the doubles: their own adjoint does not read them.
                if moving == output && (moving == 0 || moving == 1 && is_linear) {
                    assert!(max_abs(tangent) == 0.0 && max_abs(&of) <= BAR, "{label}");
                    continue;
                }
                worst[output] = worst[output].max(held(&label, tangent, &of));
            }
        }
    }
    let inputs = ["the parts", "t", "S", "Λ", "all"];
    for (input, worst) in inputs.iter().zip(&worst) {
        println!("all: {label}, moving {input}, the parts', t's, S's {worst:?}");
    }
}

/// Without `(kc|ld)` the term is its linear part.
#[test]
fn the_linear_part() {
    check_term("linear", 6585, |x| x.exchange.fill(0.0));
}

/// Without `D⁰` it is its quadratic part, the missing pair 03 among the kl.
#[test]
fn the_quadratic_part() {
    check_term("quadratic", 65851, |x| {
        x.d.iter_mut().for_each(|d| d.fill(0.0));
    });
}

#[test]
fn the_whole_term() {
    check_term("ring", 65852, |_| ());
}

/// Weak pairs too, the empty one among them.
#[test]
fn one_pairs_integrals() {
    let system = System::new(65853);
    let rng = &mut rng(65854);
    let mut worst = 0.0_f64;
    for (p, (blocks, _)) in system.dressed.iter().enumerate() {
        let v = randomized(rng, blocks, 1.0);
        let bar = randomized(rng, &system.ring_parts[p], 0.5);
        let bar_v = randomized(rng, &bar, 1.0);
        for [of_b, of_bar] in [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
            let label = format!("parts {p}, B {of_b}, x̄ {of_bar}");
            let none = |x: &[f64]| vec![0.0; x.len()];
            let still = RingParts {
                exchange: none(&bar.exchange),
                d: [0, 1].map(|e| none(&bar.d[e])),
            };
            let mut blocks_v = blocks.clone();
            blocks_v.arrays_mut().into_iter().for_each(|x| x.fill(0.0));
            let (blocks_v, bar_v) = (moved(&blocks_v, of_b, &v), moved(&still, of_bar, &bar_v));
            for with_ov in [true, false] {
                let mut out = BlocksAdjoint::of(blocks);
                let bars = [&bar, &bar_v];
                parts_adjoint_tangent(blocks, &blocks_v, bars, &mut out, with_ov);
                if blocks.n == 0 {
                    continue;
                }
                let of = stencil(|h| {
                    let mut out = BlocksAdjoint::of(blocks);
                    let (blocks, bar) = (moved(blocks, h, &blocks_v), moved(&bar, h, &bar_v));
                    parts_adjoint(&blocks, &bar, &mut out, with_ov);
                    flat(&out)
                });
                worst = worst.max(held(&label, &flat(&out), &of));
            }
        }
    }
    println!("all: parts {worst:.1e}");
}
