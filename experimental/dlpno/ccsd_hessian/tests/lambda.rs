//! `lambda`'s `λ^v` against four-point differences of
//! `ccsd_gradient::lambda::solve`'s multipliers with every input of the
//! residual moved along one seeded direction and the amplitudes solved again
//! there (#6595), at the harness's points of h2o and h2o_dimer at the
//! defaults, the latter with weak pairs, whose `λ_w` is taken with f whole.
//!
//! **The source** `s^v` is held apart, against the same difference of
//! `∂E_CCSD/∂t + Jᵀ λ` at fixed λ: no multiplier is solved for in it.
//!
//! **The bar**, [`BAR`], is the issue's, 1e-7 of the largest element of the
//! singles', of the strong pairs' and of the weak ones' apart: as
//! `amplitudes`', whose amplitudes these follow.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;
mod inputs;

use common::{Arrays, dot, max_abs, rng};
use fb_dlpno_ccsd::energy::{Amplitudes, Equations, Solver};
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::lambda;
use fb_dlpno_ccsd_gradient::lambda::{MAX_ITERATIONS, Multipliers, energy_adjoint};
use fb_dlpno_ccsd_gradient::residual::Point as Gradient;
use fb_dlpno_ccsd_hessian::harness::{Point as Harness, capture, load};
use fb_dlpno_ccsd_hessian::residual::Point;
use fb_dlpno_ccsd_hessian::{amplitudes, lambda as first_order};
use inputs::{Direction, classes, difference, weak_solution};

const BAR: f64 = 1e-7;
/// The solve's own.
const RESIDUAL: f64 = 1e-12;
/// What is solved again, amplitudes and multipliers.
const AGAIN: f64 = 1e-13;
const SOLVER: Solver = Solver {
    residual: AGAIN,
    energy: 1e-12,
    max_iterations: 100,
};

/// The multipliers, a weak pair's `λ_w` in its place, f being whole there:
/// `t̄_w` is what `solve` divided by the diagonal's Δ.
fn with_weak(eq: &Equations, x: &Multipliers) -> Amplitudes {
    let mut out = x.lambda.clone();
    for (p, weak) in x.weak.iter().enumerate() {
        let Some(weak) = weak else { continue };
        let space = &eq.bases.pair[p];
        let n = space.len();
        let [i, j] = eq.bases.pairs[p];
        let shift = eq.fock_diagonal[i] + eq.fock_diagonal[j];
        let e = |a: usize| space.fock[a + n * a];
        let t_bar: Vec<f64> = weak
            .exchange
            .iter()
            .enumerate()
            .map(|(at, x)| -x * (e(at % n) + e(at / n) - shift))
            .collect();
        out.t2[p] = weak_solution(eq, p, &t_bar);
    }
    out
}

/// The derivative as [`with_weak`] lays it out.
fn with_weak_tangent(x: &Multipliers) -> Amplitudes {
    let mut out = x.lambda.clone();
    for (x, weak) in out.t2.iter_mut().zip(&x.weak) {
        if let Some(weak) = weak {
            x.clone_from(&weak.exchange);
        }
    }
    out
}

/// What a weak pair's multiplier makes of itself and of the amplitudes,
/// `f̄ = sym(λ tᵀ + λᵀ t)` and `−⟨λ, t⟩`, every weak pair's.
fn weak_parts(eq: &Equations, lambda: &Amplitudes, t: &Amplitudes) -> [Vec<f64>; 2] {
    let mut out = [Vec::new(), Vec::new()];
    for p in (0..eq.pairs.len()).filter(|&p| !eq.strong[p]) {
        let (l, t) = (&lambda.t2[p], &t.t2[p]);
        let square = (eq.bases.pair[p].len(), eq.bases.pair[p].len());
        let mut half = matmul(l, square, false, t, square, true);
        add(&mut half, 1.0, &matmul(l, square, true, t, square, false));
        let mut f_bar = transposed(&half, square);
        add(&mut f_bar, 1.0, &half);
        out[0].extend(f_bar.iter().map(|x| 0.5 * x));
        out[1].push(-dot(l, t));
    }
    out
}

/// `∂E_CCSD/∂t + Jᵀ λ`, a weak pair's in it, a diagonal pair's symmetric part.
fn lagrangian(eq: &Equations, t: &Amplitudes, lambda: &Amplitudes) -> Amplitudes {
    let mut out = energy_adjoint(eq, t);
    out.add(&Gradient::new(eq, t).transpose(lambda).unwrap());
    symmetric_part(
        eq,
        Amplitudes {
            t1: out.t1,
            t2: out.t2,
        },
    )
}

fn symmetric_part(eq: &Equations, mut x: Amplitudes) -> Amplitudes {
    for (&[i, j], x) in eq.bases.pairs.iter().zip(&mut x.t2) {
        if i == j {
            let n = x.len().isqrt();
            let turned = transposed(x, (n, n));
            add(x, 1.0, &turned);
            x.iter_mut().for_each(|x| *x *= 0.5);
        }
    }
    x
}

fn held(label: &str, names: &[&str], got: &[Vec<f64>], of: &[Vec<f64>]) {
    assert_eq!([got.len(), of.len()], [names.len(); 2]);
    for ((name, got), of) in names.iter().zip(got).zip(of) {
        if of.is_empty() {
            continue;
        }
        let error = max_difference(got, of) / max_abs(of);
        println!("all: {label}, {name}: {error:.1e} of {:.1e}", max_abs(of));
        assert!(error <= BAR, "{label}, {name}: {error:e}");
    }
}

fn max_difference(x: &[f64], y: &[f64]) -> f64 {
    let mut off = x.to_vec();
    add(&mut off, -1.0, y);
    max_abs(&off)
}

fn check(molecule: &str, seed: u64) {
    let molecule = load(molecule).unwrap();
    let label = &molecule.name;
    let choices = capture(&molecule, &CcsdThresholds::default()).unwrap();
    let harness = Harness::reference(&molecule, &choices).unwrap();
    let stage = harness.orbital_stage().unwrap();
    let pairs = harness.unsolved(&stage.mp2.inputs, &stage.like).unwrap();
    let eq = &pairs.equations;
    let start = pairs.solution.amplitudes.clone();
    let t = &eq.solve(start, &SOLVER).unwrap().amplitudes;
    let at = lambda::solve(eq, t, AGAIN, MAX_ITERATIONS).unwrap();

    let v = Direction::new(&mut rng(seed), eq, 0.05);
    let point = Point::new(eq, t);
    let t_v = amplitudes::solve(&point, v.tangent(), &v.exchange, AGAIN, MAX_ITERATIONS).unwrap();
    let along = point.along(&t_v.t, Some(v.tangent()));
    let reverse = point.reverse(&at.lambda).unwrap();
    let source = first_order::source(&reverse, &along).unwrap();
    let got = first_order::solve(&reverse, &along, &at.weak, RESIDUAL, MAX_ITERATIONS).unwrap();
    println!(
        "all: {label}: {} updates to {:.1e}, the multipliers' {}",
        got.iterations, got.residual, at.iterations
    );
    assert!(got.residual <= RESIDUAL);

    // Its own residual, formed whole: (∂L/∂t)^v along λ^v, t^v and the inputs.
    let mut left = reverse
        .transpose_tangent(&along, Some(&got.lambda))
        .unwrap();
    left.add(&source);
    let fixed = reverse.transpose_tangent(&along, None).unwrap();
    for (x, y) in left.arrays_mut().into_iter().zip(fixed.arrays()) {
        add(x, -1.0, y);
    }
    let left = Amplitudes {
        t1: left.t1,
        t2: left.t2,
    };
    let classes_left = classes(eq, &symmetric_part(eq, left));
    let square = |x: &Vec<f64>| x.iter().map(|x| x * x).sum::<f64>();
    let norm = classes_left[..2].iter().map(square).sum::<f64>().sqrt();
    println!("all: {label}: (∂L/∂t)^v along the whole {norm:.1e}");
    assert!(norm <= 2.0 * RESIDUAL, "{norm:e}");
    for (&[i, j], x) in eq.bases.pairs.iter().zip(&got.lambda.t2) {
        let n = x.len().isqrt();
        assert!(i != j || max_difference(x, &transposed(x, (n, n))) <= 1e-14 * max_abs(x));
    }

    // One solve of the amplitudes a point for both differences.
    let of = difference(|h| {
        let moved = v.moved(eq, h);
        let t = moved
            .solve(v.weak(eq, &moved, t, h), &SOLVER)
            .unwrap()
            .amplitudes;
        let there = lambda::solve(&moved, &t, AGAIN, MAX_ITERATIONS).unwrap();
        let lambda = with_weak(&moved, &there);
        let mut out = classes(eq, &lambda);
        out.extend(classes(eq, &lagrangian(&moved, &t, &at.lambda)));
        out.extend(weak_parts(&moved, &lambda, &t));
        out
    });
    let weak = got.weak.iter().flatten();
    let parts = [
        weak.clone().flat_map(|x| x.fock.clone()).collect(),
        weak.map(|x| x.element).collect(),
    ];
    let source = Amplitudes {
        t1: source.t1,
        t2: source.t2,
    };
    let kinds = ["singles", "strong pairs", "weak pairs"];
    let got = classes(eq, &with_weak_tangent(&got));
    held(&format!("{label}, λ^v"), &kinds, &got, &of[..3]);
    let source = classes(eq, &symmetric_part(eq, source));
    held(&format!("{label}, s^v"), &kinds, &source, &of[3..6]);
    held(
        &format!("{label}, weak pairs"),
        &["f̄^v", "F̄_ii^v"],
        &parts,
        &of[6..],
    );
}

#[test]
fn water() {
    check("h2o", 6595);
}

/// With weak pairs, whose `λ_w^v` comes after `λ^v`.
#[test]
fn the_water_dimer() {
    check("h2o_dimer", 65950);
}
