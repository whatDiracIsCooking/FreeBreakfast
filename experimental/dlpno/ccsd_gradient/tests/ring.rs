//! `ring`'s adjoints against exact stencils on `common`'s seeded system
//! (#6211): the linear and the quadratic part apart, together, and a pair's
//! integrals. The bar is `common::BAR`, 1e-10, rounding over the step: four
//! overlaps and two doubles enter one product, so a function is of degree
//! four at most in any one array.

mod common;

use common::{Arrays, PAIRS, STRONG, System, check, dot, overlaps, randomized, rng, with_overlaps};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::r2_ring::{RingParts, parts, ring_term};
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::ring::{RingAdjoint, RingPoint, parts_adjoint, ring_term_adjoint};

/// The term's adjoints at every strong pair, at `at` for its integrals.
fn check_term(system: &System, label: &str, at: &Vec<RingParts>, seed: u64) {
    let (eq, bases) = (&system.equations, &system.equations.bases);
    let rng = &mut rng(seed);
    let (t2, point) = (&system.amplitudes.t2, overlaps(eq));
    let here = RingPoint { parts: at, t2 };
    let mut worst = [0.0_f64; 3];
    for p in (0..PAIRS.len()).filter(|&p| STRONG[p]) {
        let w = system.doubles(rng, 1.0).swap_remove(p);
        let mut bar = RingAdjoint::zeros(bases);
        let mut alone = bar.clone();
        let mut t_bar = AmplitudesAdjoint::zeros(bases).t2;
        let mut t_alone = t_bar.clone();
        let mut out = SpacesAdjoint::zeros(bases);
        ring_term_adjoint(bases, p, &here, &w, &mut bar, &mut t_bar, Some(&mut out));
        ring_term_adjoint(bases, p, &here, &w, &mut alone, &mut t_alone, None);
        assert_eq!(t_bar, t_alone, "to the bit");
        assert_eq!(bar.parts.arrays(), alone.parts.arrays(), "to the bit");

        let value = |bases: &Bases, at: &[RingParts], t2: &[Vec<f64>]| {
            dot(&w, &ring_term(bases, p, at, t2))
        };
        let v = randomized(rng, at, 1.0);
        let of_parts = check(&format!("{label} {p}, parts"), at, &v, &bar.parts, |x| {
            value(bases, x, t2)
        });
        let v = system.doubles(rng, 1.0);
        let of_t = check(&format!("{label} {p}, t"), t2, &v, &t_bar, |x| {
            value(bases, at, x)
        });
        let v = system.overlap_direction(rng);
        let of_s = check(&format!("{label} {p}, S"), &point, &v, &out, |x| {
            value(&with_overlaps(eq, x).bases, at, t2)
        });
        for (worst, error) in worst.iter_mut().zip([of_parts, of_t, of_s]) {
            *worst = worst.max(error);
        }
    }
    println!("all: {label}, in the parts, t, S {worst:?}");
}

/// Without `(kc|ld)` the term is its linear part.
#[test]
fn the_linear_part() {
    let system = System::new(6211);
    let mut at = system.ring_parts.clone();
    at.iter_mut().for_each(|x| x.exchange.fill(0.0));
    check_term(&system, "linear", &at, 62110);
}

/// Without `D⁰` it is its quadratic part, the missing pair 03 among the kl.
#[test]
fn the_quadratic_part() {
    let system = System::new(62111);
    let mut at = system.ring_parts.clone();
    at.iter_mut()
        .flat_map(|x| &mut x.d)
        .for_each(|d| d.fill(0.0));
    check_term(&system, "quadratic", &at, 62112);
}

#[test]
fn the_whole_term() {
    let system = System::new(62113);
    check_term(&system, "ring", &system.ring_parts, 62114);
}

/// Weak pairs too, the empty one among them.
#[test]
fn one_pairs_integrals() {
    let system = System::new(62115);
    let rng = &mut rng(62116);
    let mut worst = 0.0_f64;
    let mut sum = RingAdjoint::zeros(&system.equations.bases);
    for (p, (blocks, _)) in system.dressed.iter().enumerate() {
        let w = randomized(rng, &system.ring_parts[p], 1.0);
        let mut bar = BlocksAdjoint::of(blocks);
        let mut alone = bar.clone();
        parts_adjoint(blocks, &w, &mut bar, true);
        parts_adjoint(blocks, &w, &mut alone, false);
        assert!(alone.ov.iter().all(|&x| x == 0.0));
        alone.ov.clone_from(&bar.ov);
        assert_eq!(alone, bar, "to the bit");
        let v = randomized(rng, blocks, 1.0);
        let value = |b: &PairBlocks| {
            let x = parts(b);
            let both = w.arrays().into_iter().zip(x.arrays());
            both.map(|(w, x)| dot(w, x)).sum::<f64>()
        };
        if blocks.n > 0 {
            worst = worst.max(check(&format!("parts {p}, B"), blocks, &v, &bar, value));
        }
        // What two accumulators hold is summed field by field.
        let mut one = RingAdjoint::zeros(&system.equations.bases);
        one.parts[p] = w.clone();
        sum.add(&one);
        assert_eq!(sum.parts[p].arrays(), w.arrays());
    }
    println!("all: parts {worst:.1e}");
}
