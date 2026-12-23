//! `common::nevpt2_cubic::point` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The one parametrization at third order", "The
//! bars"): the NEVPT2 cubic harness's one-root point at `point::DOUBLET`,
//! the skew water cation's lowest doublet, CAS(5,4) at N_α = 3, N_β = 2 in
//! STO-3G, under SC and PC, by the water's checks
//! (`nevpt2_cubic_point_device`'s module doc), its own set `doublet_point`:
//!
//! - **t_A is the difference of the one parametrization** (check (a)),
//!   along the water's two seeded directions at its step and bar, into
//!   `nevpt2_cubic_point/doublet_point_fd.npy`; full directions under SC
//!   too, the difference being of the inputs, which SC's walk does not
//!   enter.
//! - **Stationarity**: the Lagrangian's Z-vector residual at or under
//!   `water::TOLERANCE` and its gate's blocks under 1e-8, SC and PC; the
//!   inputs at R₀ the point's within 1e-12.
//! - **A minimum** of E_cas: the coupled orbital-CI Hessian at the point
//!   (`Point::on`'s products on every unit vector of (κ_nr, c), the CI
//!   rows doubled as `nevpt2_cubic::responses`' A_cas, symmetrized) over
//!   κ_nr's pairs and the root's tangent in the full M_S = ½ layout has its
//!   least eigenvalue over [`MINIMUM`], the open-shell Hessian reference's
//!   gate on the same doublet (`tests/data/README.md`'s
//!   `nevpt2_hessian_open_shell/` row); its asymmetry under [`SYMMETRIC`]
//!   of its largest element.
//! - **The guard** (`doublet_point.json`): the water's names and bars, and
//!   the least eigenvalue recorded; the fast case holds it and fails it on
//!   a changed digest or energy.
//!
//! Slow: `the_doublets_guard_fails_on_a_changed_input` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::strings::StringSet;
use fb_mcscf::orbital_pairs::Pairs;
use fb_recipes::davidson::jacobi;
use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_point_device::{
    stationary_and_the_difference, the_guard_holds_and_fails_on_a_changed_input, write,
};

use common::nevpt2_cubic::point::{DOUBLET, Point};
use common::water::Contraction;

/// The set.
const SET: &str = "doublet_point";
/// The coupled Hessian's least eigenvalue's floor, hartree: the open-shell Hessian reference's.
const MINIMUM: f64 = 1e-4;
/// The coupled Hessian's asymmetry over the basis, of its largest element:
/// the products' rounding (the water's A_cas, 9e-16 in `responses.json`).
const SYMMETRIC: f64 = 1e-12;

/// The coupled Hessian's least eigenvalue and its asymmetry, from
/// `products` on the unit vectors of (κ_nr, c) at `point` (the module's
/// "A minimum").
fn least_curvature(point: &Point, products: &[Vec<f64>]) -> (f64, f64) {
    let dim = point.root.len();
    let n = products.len();
    let count = n - dim;
    // A, column-major: the orbital rows as they are, the CI rows doubled.
    let a: Vec<f64> = (products.iter())
        .flat_map(|column| {
            (column.iter().enumerate()).map(move |(i, y)| if i < count { *y } else { 2.0 * y })
        })
        .collect();
    // The basis: κ_nr's units, then the CI units projected off the root and
    // orthonormalized (the last dependent one dropped).
    let mut basis: Vec<Vec<f64>> = (0..count)
        .map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect())
        .collect();
    let mut ci: Vec<Vec<f64>> = vec![point.root.clone()];
    for j in 0..dim {
        let mut u: Vec<f64> = (0..dim).map(|i| f64::from(u8::from(i == j))).collect();
        for _ in 0..2 {
            for v in &ci {
                let along: f64 = u.iter().zip(v).map(|(a, b)| a * b).sum();
                u.iter_mut().zip(v).for_each(|(a, b)| *a -= along * b);
            }
        }
        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-6 {
            u.iter_mut().for_each(|x| *x /= norm);
            ci.push(u);
        }
    }
    basis.extend(ci[1..].iter().map(|u| {
        let mut v = vec![0.0; count];
        v.extend_from_slice(u);
        v
    }));
    let r = basis.len();
    assert_eq!(r, n - 1, "the root's tangent spans dim − 1");
    let apply = |u: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (j, x) in u.iter().enumerate() {
            out.iter_mut()
                .zip(&a[j * n..(j + 1) * n])
                .for_each(|(o, y)| *o += x * y);
        }
        out
    };
    let mut reduced = vec![0.0; r * r];
    for (j, u) in basis.iter().enumerate() {
        let y = apply(u);
        for (i, v) in basis.iter().enumerate() {
            reduced[i + r * j] = v.iter().zip(&y).map(|(a, b)| a * b).sum();
        }
    }
    let largest = reduced.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    let skew = (0..r * r).fold(0.0_f64, |l, k| {
        l.max((reduced[k] - reduced[k / r + r * (k % r)]).abs())
    });
    for i in 0..r {
        for j in 0..i {
            let mean = 0.5 * (reduced[i + r * j] + reduced[j + r * i]);
            (reduced[i + r * j], reduced[j + r * i]) = (mean, mean);
        }
    }
    let mut vectors = vec![0.0; r * r];
    jacobi(&mut reduced, &mut vectors, r);
    let least = (0..r).fold(f64::INFINITY, |l, i| l.min(reduced[i + r * i]));
    (least, skew / largest)
}

/// The two points, timed, and the SC point's coupled Hessian's least
/// eigenvalue and asymmetry.
fn points() -> (Point, Point, (f64, f64)) {
    let start = std::time::Instant::now();
    let w = DOUBLET.water();
    let n = Pairs::new(w.n_mo, w.n_core, w.n_act)
        .expect("the point's pairs")
        .count()
        + StringSet::new(w.n_act, w.electrons.0).unwrap().count()
            * StringSet::new(w.n_act, w.electrons.1).unwrap().count();
    let units: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect())
        .collect();
    let (sc, products) = Point::on(&DOUBLET, Contraction::Sc, &units);
    println!(
        "the SC point and its products on {n} units: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let start = std::time::Instant::now();
    let pc = Point::on(&DOUBLET, Contraction::Pc, &[]).0;
    println!("the PC point: {:.1} s", start.elapsed().as_secs_f64());
    let curvature = least_curvature(&sc, &products);
    (sc, pc, curvature)
}

/// The minimum gate (the module's "A minimum").
fn minimum((least, asymmetry): (f64, f64)) {
    println!("the coupled Hessian: least eigenvalue {least:.4e}, asymmetry {asymmetry:.1e}");
    assert!(
        asymmetry <= SYMMETRIC,
        "the coupled Hessian's asymmetry is {asymmetry:e}"
    );
    assert!(
        least > MINIMUM,
        "the doublet's point is no minimum: the coupled Hessian's least eigenvalue is {least:e}"
    );
}

/// Every check over the doublet's two points (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_point_is_a_stationary_minimum_and_its_tangents_are_the_difference() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc, curvature) = points();
    minimum(curvature);
    stationary_and_the_difference(SET, &sc, &pc);
}

/// The doublet's guard holds its committed manifest and fails it on a
/// changed input.
#[test]
fn the_doublets_guard_fails_on_a_changed_input() {
    the_guard_holds_and_fails_on_a_changed_input(SET);
}

/// The generator: the minimum gate, then the water's generator at the
/// doublet's points into `doublet_point_fd.npy` and `doublet_point.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !common::fd::writing() {
        return;
    }
    let (sc, pc, curvature) = points();
    minimum(curvature);
    let mut more = serde_json::Map::new();
    more.insert(
        "coupled_hessian".to_owned(),
        json!({"least": curvature.0, "asymmetry": curvature.1, "floor": MINIMUM}),
    );
    write(SET, &sc, &pc, more);
}
