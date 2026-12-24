//! `amplitudes`' `t^v` against four-point differences of `../ccsd`'s
//! amplitudes, solved again with every input of the residual moved along one
//! seeded direction (#6594), at the harness's points of h2o and h2o_dimer at
//! the defaults, the latter with weak pairs.
//!
//! **The bar**, [`BAR`], is the issue's, 1e-7 of the largest element of the
//! singles, of the strong pairs' doubles and of the weak ones' apart. The
//! re-solve's 1e-13 over a Δ of order one, over the step and over `t^v`'s own
//! 1e-2 is 1e-8 at the worst; the stencil's truncation is of order h⁴.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;
mod inputs;

use common::{Arrays, max_abs, rng};
use fb_dlpno_ccsd::energy::Solver;
use fb_dlpno_ccsd::linalg::{add, transposed};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::lambda::MAX_ITERATIONS;
use fb_dlpno_ccsd_hessian::amplitudes::solve;
use fb_dlpno_ccsd_hessian::harness::{Point as Harness, capture, load};
use fb_dlpno_ccsd_hessian::residual::Point;
use inputs::{Direction, classes, difference};

const BAR: f64 = 1e-7;
/// The solve's own.
const RESIDUAL: f64 = 1e-12;
/// The re-solved amplitudes'.
const SOLVER: Solver = Solver {
    residual: 1e-13,
    energy: 1e-12,
    max_iterations: 100,
};

fn check(molecule: &str, seed: u64) {
    let molecule = load(molecule).unwrap();
    let label = &molecule.name;
    let choices = capture(&molecule, &CcsdThresholds::default()).unwrap();
    let harness = Harness::reference(&molecule, &choices).unwrap();
    let stage = harness.orbital_stage().unwrap();
    let pairs = harness.unsolved(&stage.mp2.inputs, &stage.like).unwrap();
    let eq = &pairs.equations;
    let start = pairs.solution.amplitudes.clone();
    let here = eq.solve(start, &SOLVER).unwrap();
    let t = &here.amplitudes;

    let v = Direction::new(&mut rng(seed), eq, 0.05);
    let point = Point::new(eq, t);
    let got = solve(&point, v.tangent(), &v.exchange, RESIDUAL, MAX_ITERATIONS).unwrap();
    println!(
        "all: {label}: {} updates to {:.1e}, the amplitudes' {}",
        got.iterations, got.residual, here.iterations
    );
    assert!(got.residual <= RESIDUAL);

    // Its own residual, formed whole: every input and all of t^v at once.
    let left = point.residual_tangent(&got.t, Some(v.tangent())).unwrap();
    let square = |x: &&[f64]| x.iter().map(|x| x * x).sum::<f64>();
    let norm = left.arrays().iter().map(square).sum::<f64>().sqrt();
    println!("all: {label}: R^v along the whole {norm:.1e}");
    assert!(norm <= 2.0 * RESIDUAL, "{norm:e}");
    for (&[i, j], x) in eq.bases.pairs.iter().zip(&got.t.t2) {
        let n = x.len().isqrt();
        assert!(i != j || max_difference(x, &transposed(x, (n, n))) <= 1e-14 * max_abs(x));
    }

    let of = difference(|h| {
        let eq = v.moved(eq, h);
        let start = v.weak(&pairs.equations, &eq, t, h);
        classes(&eq, &eq.solve(start, &SOLVER).unwrap().amplitudes)
    });
    let names = ["t_i", "t_ij, strong", "t_ij, weak"];
    for ((name, got), of) in names.iter().zip(classes(eq, &got.t)).zip(&of) {
        if of.is_empty() {
            continue;
        }
        let error = max_difference(&got, of) / max_abs(of);
        println!("all: {label}, {name}: {error:.1e} of {:.1e}", max_abs(of));
        assert!(error <= BAR, "{label}, {name}: {error:e}");
    }
}

fn max_difference(x: &[f64], y: &[f64]) -> f64 {
    let mut off = x.to_vec();
    add(&mut off, -1.0, y);
    max_abs(&off)
}

#[test]
fn water() {
    check("h2o", 6594);
}

/// With weak pairs, whose `t_w^v` the others' equations read.
#[test]
fn the_water_dimer() {
    check("h2o_dimer", 65940);
}
