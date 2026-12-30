#![expect(clippy::cast_possible_wrap, reason = "test sizes are literals")]

use super::*;
use crate::molecule::atom::Element;

fn at(x: f64, y: f64, z: f64, element: Element) -> Atom {
    Atom {
        position: Double3 { x, y, z },
        element,
    }
}

/// Water near its equilibrium geometry, in bohr.
fn water(charge: i32, multiplicity: i32) -> Molecule {
    Molecule::new(
        vec![
            at(0.0, 0.0, 0.2217, Element::O),
            at(0.0, 1.4309, -0.8867, Element::H),
            at(0.0, -1.4309, -0.8867, Element::H),
        ],
        charge,
        multiplicity,
    )
}

/// `EXPECT_DOUBLE_EQ`: within four ulps.
#[track_caller]
fn assert_double_eq(actual: f64, expected: f64) {
    let ulps = (actual.to_bits() as i64 - expected.to_bits() as i64).unsigned_abs();
    assert!(ulps <= 4, "{actual} vs {expected}: {ulps} ulps");
}

#[test]
fn distance_is_euclidean() {
    let origin = Double3::default();
    let p = Double3 {
        x: 3.0,
        y: 4.0,
        z: 12.0,
    };
    assert_double_eq(distance(origin, p), 13.0);
    let q = Double3 {
        x: 1.0,
        y: 2.0,
        z: 3.0,
    };
    assert_double_eq(distance(q, q), 0.0);
}

#[test]
fn electron_count_subtracts_charge() {
    assert_eq!(water(0, 1).total_nuclear_charge(), 10);
    assert_eq!(water(0, 1).electron_count(), 10);
    assert_eq!(water(1, 2).electron_count(), 9); // cation: one fewer electron
    assert_eq!(water(-1, 2).electron_count(), 11);
    assert_eq!(water(1, 2).multiplicity(), 2);
}

#[test]
fn atoms_keep_supplied_order() {
    let mol = water(0, 1);
    assert_eq!(mol.natoms(), 3);
    assert_eq!(mol.atoms()[0].element, Element::O);
    assert_eq!(mol.atoms()[1].position.y, 1.4309);
    assert_eq!(mol.atoms()[2].position.y, -1.4309);
}

#[test]
fn water_repulsion_sums_every_pair_once() {
    // O-H twice (Z = 8 * 1) plus H-H once (Z = 1 * 1), each over its
    // own distance.
    let r_oh = 1.4309_f64.hypot(0.2217 + 0.8867);
    let r_hh = 2.0 * 1.4309;
    let expected = (2.0 * 8.0 / r_oh) + (1.0 / r_hh);
    assert!((nuclear_repulsion_energy(&water(0, 1)) - expected).abs() <= 1e-14);
    // Charge and multiplicity are about electrons; the nuclei do not care.
    assert_eq!(
        nuclear_repulsion_energy(&water(1, 2)),
        nuclear_repulsion_energy(&water(0, 1))
    );
}

/// A water with no symmetry, bohr.
fn skew_water(at_: &[[f64; 3]]) -> Molecule {
    let elements = [Element::O, Element::H, Element::H];
    Molecule::new(
        at_.iter()
            .zip(elements)
            .map(|(p, e)| at(p[0], p[1], p[2], e))
            .collect(),
        0,
        1,
    )
}

/// The Hessian against a five-point difference of the gradient at
/// h = 1e-4 bohr, `(8 (g(+h) - g(-h)) - (g(+2h) - g(-2h))) / 12h`. Its
/// truncation, `h⁴ g⁽⁵⁾ / 30`, is under 1e-15 here: the gradient's
/// fourth derivative is about `6! Z_A Z_B / r⁶`, a few hundred at
/// `r = 1.8` bohr. What is left is rounding: a gradient entry is a sum
/// over the other atoms of terms of at most `S = max_A Σ_B Z_A Z_B / r²`
/// together, each rounded about eight times, so its error is at most
/// `ε = (8 + n_atom) u S`, which reaches the difference as `18 ε / 12h`.
/// Then the Hessian is symmetric to the bit, and each row sums to zero
/// to `1e-14` of its largest element.
///
/// It takes its difference every run, by decision, where the
/// rest of the tree's differences are committed references
/// (`docs/testing.md`, "Finite-difference references are generated, not
/// recomputed"): its 36 gradients are a closed form over three atoms,
/// microseconds, so a reference would save nothing and only go stale.
#[test]
fn the_repulsion_hessian_is_its_gradients_central_difference() {
    let base = [[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]];
    let m = skew_water(&base);
    let n3 = 9;
    let got = nuclear_repulsion_hessian(&m);
    let gradient_at = |c: usize, step: f64| {
        let mut p = base;
        p[c / 3][c % 3] += step;
        nuclear_repulsion_gradient(&skew_water(&p))
    };
    let atoms = m.atoms();
    let s = atoms
        .iter()
        .map(|a| {
            atoms
                .iter()
                .filter(|b| b.position != a.position)
                .map(|b| charge_product(a, b) / distance(a.position, b.position).powi(2))
                .sum::<f64>()
        })
        .fold(0.0_f64, f64::max);
    const H: f64 = 1e-4;
    let bar = 1.5 * (8.0 + 3.0) * f64::EPSILON / 2.0 * s / H;
    let mut worst = 0.0_f64;
    for c in 0..n3 {
        let (plus, minus) = (gradient_at(c, H), gradient_at(c, -H));
        let (plus2, minus2) = (gradient_at(c, 2.0 * H), gradient_at(c, -2.0 * H));
        for r in 0..n3 {
            let five = (8.0 * (plus[r] - minus[r]) - (plus2[r] - minus2[r])) / (12.0 * H);
            worst = worst.max((got[r * n3 + c] - five).abs());
        }
    }
    println!("V_nn: max |analytic - five-point| = {worst:.2e}, bar {bar:.2e}");
    assert!(worst <= bar, "{worst:e} > {bar:e}");
    let largest = fb_core::primitives::max_abs(&got);
    for r in 0..n3 {
        for c in 0..n3 {
            assert_eq!(got[r * n3 + c].to_bits(), got[c * n3 + r].to_bits());
        }
        let sum: f64 = got[r * n3..(r + 1) * n3].iter().sum();
        assert!(sum.abs() <= 1e-14 * largest, "row {r} sums to {sum:e}");
    }
}
