//! The Lebedev-Laikov rules on the unit sphere, the 32 of PySCF's
//! `LEBEDEV_ORDER` (6 to 5810 points), each a list of orbits of the
//! octahedral group with inversion expanded by one routine, `rule`.
//!
//! The orbit tables, `lebedev/tables.rs`, are Lebedev and Laikov's numbers
//! (V. I. Lebedev and D. N. Laikov, "A quadrature formula for the sphere of
//! the 131st algebraic order of accuracy", Doklady Mathematics 59 (1999)
//! 477-481, and the earlier rules it cites), as PySCF 2.14.0 carries them in
//! `pyscf/dft/LebedevGrid.py`. A script read each `MakeAngularGrid_<n>`
//! body there with Python's `ast`, followed its `a`, `b` and `v`
//! assignments, and wrote one orbit per `SphGenOh(code, a, b, v)` call in
//! call order, every number copied as its literal is written; codes 0 to 5
//! are `Orbit`'s `A1` to `D`, and each rule's degree is its
//! `LEBEDEV_ORDER` key. `rule` expands the orbits in that order, and each
//! orbit's points as `SphGenOh` lists them, so a rule's points are PySCF's
//! `MakeAngularGrid(n)`'s, one by one.
//!
//! `LEBEDEV_ORDER`'s `0: 1`, a single point at the origin of weight 1, is
//! no rule on the sphere and is not carried.

use fb_core::error_handling::{Error, Result};

mod tables;

use tables::RULES;

/// One orbit of the octahedral group with inversion, Lebedev and Laikov's
/// names: its representative point's free parameters, then the weight
/// every point of the orbit carries.
#[derive(Clone, Copy, Debug)]
enum Orbit {
    /// The 6 points (±1, 0, 0) and their permutations.
    A1(f64),
    /// The 12 points (0, ±1/√2, ±1/√2) and their permutations.
    A2(f64),
    /// The 8 points (±1/√3, ±1/√3, ±1/√3).
    A3(f64),
    /// The 24 points (±a, ±a, ±b), b = √(1 − 2a²), and their permutations.
    B(f64, f64),
    /// The 24 points (±a, ±b, 0), b = √(1 − a²), and their permutations.
    C(f64, f64),
    /// The 48 points (±a, ±b, ±c), c = √(1 − a² − b²), and their
    /// permutations.
    D(f64, f64, f64),
}

impl Orbit {
    const fn len(self) -> usize {
        match self {
            Orbit::A1(_) => 6,
            Orbit::A2(_) => 12,
            Orbit::A3(_) => 8,
            Orbit::B(..) | Orbit::C(..) => 24,
            Orbit::D(..) => 48,
        }
    }
}

// Each rule's orbits hold its point count, and the rules ascend.
const _: () = {
    let mut r = 0;
    while r < RULES.len() {
        let (_, points, orbits) = RULES[r];
        let mut total = 0;
        let mut o = 0;
        while o < orbits.len() {
            total += orbits[o].len();
            o += 1;
        }
        assert!(total == points);
        assert!(r == 0 || RULES[r - 1].1 < points);
        r += 1;
    }
};

/// Every carried rule's (degree, point count), ascending: the map between
/// the two, PySCF's `LEBEDEV_ORDER` without its one-point entry. A rule of
/// degree d integrates every polynomial of degree at most d on the sphere
/// exactly.
pub const ORDERS: [(u32, usize); RULES.len()] = {
    let mut orders = [(0, 0); RULES.len()];
    let mut r = 0;
    while r < RULES.len() {
        orders[r] = (RULES[r].0, RULES[r].1);
        r += 1;
    }
    orders
};

/// A Lebedev rule: unit vectors and their weights, in PySCF's order.
///
/// **The weights sum to 1**, as PySCF's `MakeAngularGrid` returns them:
/// `∫ f dΩ ≈ 4π Σᵢ wᵢ f(rᵢ)`. The 4π is the radial weight's
/// (`radial_weight = 4π r² dr`, `tests/data/README.md`), never the rule's.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// The points, each of unit length.
    pub directions: Vec<[f64; 3]>,
    /// One weight per point.
    pub weights: Vec<f64>,
}

/// The rule of `n_points` points; a count [`ORDERS`] does not hold is an
/// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind) error,
/// never the nearest rule.
pub fn rule(n_points: usize) -> Result<Rule> {
    let Some(&(_, _, orbits)) = RULES.iter().find(|r| r.1 == n_points) else {
        return Err(Error::config(format!(
            "no Lebedev rule has {n_points} points (the carried counts are {:?})",
            ORDERS.map(|o| o.1)
        )));
    };
    let mut rule = Rule {
        directions: Vec::with_capacity(n_points),
        weights: Vec::with_capacity(n_points),
    };
    for &orbit in orbits {
        expand(orbit, &mut rule);
    }
    Ok(rule)
}

/// Append `orbit`'s points to `rule`, in `SphGenOh`'s order: its
/// representative's permutations in turn, each with every sign of its
/// nonzero components, the first one's flipping fastest.
fn expand(orbit: Orbit, rule: &mut Rule) {
    let mut push = |p: [f64; 3], weight: f64| {
        let signed: Vec<usize> = (0..3).filter(|&i| p[i] != 0.0).collect();
        for mask in 0..1_u32 << signed.len() {
            let mut q = p;
            for (bit, &i) in signed.iter().enumerate() {
                if mask >> bit & 1 == 1 {
                    q[i] = -q[i];
                }
            }
            rule.directions.push(q);
            rule.weights.push(weight);
        }
    };
    match orbit {
        Orbit::A1(v) => {
            for p in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
                push(p, v);
            }
        }
        Orbit::A2(v) => {
            let a = 0.5_f64.sqrt();
            for p in [[0.0, a, a], [a, 0.0, a], [a, a, 0.0]] {
                push(p, v);
            }
        }
        Orbit::A3(v) => {
            let a = (1.0_f64 / 3.0).sqrt();
            push([a, a, a], v);
        }
        Orbit::B(a, v) => {
            let b = (1.0 - 2.0 * a * a).sqrt();
            for p in [[a, a, b], [a, b, a], [b, a, a]] {
                push(p, v);
            }
        }
        Orbit::C(a, v) => {
            let b = (1.0 - a * a).sqrt();
            for p in [
                [a, b, 0.0],
                [b, a, 0.0],
                [a, 0.0, b],
                [b, 0.0, a],
                [0.0, a, b],
                [0.0, b, a],
            ] {
                push(p, v);
            }
        }
        Orbit::D(a, b, v) => {
            let c = (1.0 - a * a - b * b).sqrt();
            for p in [
                [a, b, c],
                [a, c, b],
                [b, a, c],
                [b, c, a],
                [c, a, b],
                [c, b, a],
            ] {
                push(p, v);
            }
        }
    }
}
