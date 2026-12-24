//! `fb_grid::ks_cubic` in the tree's cc-pVDZ, `lda,vwn`, on
//! `tests/response.rs`'s seeded random molecules at a seeded random `D = C
//! Cᵀ`, level 1: check (a), the contraction with two seeded directions
//! against the five-point central difference of `ks_hessian::hessian_times`,
//! the grid and the AOs rebuilt at every displaced geometry and D's elements
//! unchanged; its total symmetry; a GGA refused by name; and the same bits
//! on one thread.

use fb_basis::BasisSet;
use fb_core::error_handling::ErrorKind;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks_cubic::cubic_times;
use fb_grid::ks_hessian::hessian_times;
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/clear_grid.rs"]
mod clear_grid;
mod common;
#[path = "common/fixed_density.rs"]
mod fixed_density;
#[path = "common/hessian_rounding.rs"]
mod hessian_rounding;

use clear_grid::{clear_grid, grid_along};
use common::{five_point, system};
use fixed_density::{basis, density_matrix};
use hessian_rounding::hessian_rounding;

const LEVEL: usize = 1;

const LDA: Functional = Functional::SlaterVwn5;

/// The difference's step (bohr, along a unit direction).
const H: f64 = 2e-3;

/// One of `tests/response.rs`'s seeded molecules, at a seeded D.
struct Case {
    z: Vec<u32>,
    nuclei: Vec<[f64; 3]>,
    basis: BasisSet,
    dm: Vec<f64>,
}

fn case(seed: u64, natm: usize) -> Case {
    let (z, nuclei) = system(seed, natm);
    let basis = basis(&z, &nuclei);
    let dm = density_matrix(seed, Ao::new(&basis).nao());
    Case {
        z,
        nuclei,
        basis,
        dm,
    }
}

/// A seeded random unit 3N-vector.
fn direction(rng: &mut XorShiftRng, n3: usize) -> Vec<f64> {
    let v: Vec<f64> = (0..n3).map(|_| rng.random_range(-1.0..1.0)).collect();
    let n = dot(&v, &v).sqrt();
    v.into_iter().map(|x| x / n).collect()
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Check (a) for `functional` on one system under `scheme`, at one seeded
/// pair of unit directions, and `⟨c, C(a, b)⟩ = ⟨a, C(b, c)⟩` at a third.
///
/// **The step and the bar** are `tests/ks_hessian.rs`'s, one derivative up:
/// the five-point difference is `D(h) = C(a, b) + K h⁴ + O(h⁶) + r(h)`,
/// `|r(h)| <= 1.5 δH / h`, δH the rounding of one component of `H b`
/// ([`hessian_rounding`]). `D(2h) − D(h) = 15 K h⁴ + r(2h) − r(h)` is taken
/// whole, so `bar = |D(2h) − D(h)| + 3 δH / h`, a component at a time, at
/// that file's h, on the points clear of SSF's switch for the stencil's
/// reach, 4 h.
///
/// The symmetry's bar is its 1e-10 of the products' norms: the two
/// contractions place different directions in the free index, so it is not
/// built in.
fn check(functional: Functional, scheme: Scheme, seed: u64, natm: usize) {
    const STENCIL: [f64; 6] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0];
    let mut rng = XorShiftRng::seed_from_u64(65430 + seed);
    let case = case(seed, natm);
    let [a, b, c] = [0; 3].map(|_| direction(&mut rng, 3 * natm));
    let (grid, keep) = clear_grid(scheme, &case.z, &case.nuclei, LEVEL, 4.0 * H);
    let cubic = |a: &[f64], b: &[f64]| {
        cubic_times(&grid, &case.basis, &case.dm, functional, a, b).expect("C(a, b)")
    };
    let ab = cubic(&a, &b);
    let products = STENCIL.map(|t| {
        let at: Vec<[f64; 3]> = (case.nuclei.iter().zip(a.chunks_exact(3)))
            .map(|(r, a)| [0, 1, 2].map(|k| r[k] + t * H * a[k]))
            .collect();
        let grid = grid_along(scheme, &case.z, &case.nuclei, LEVEL, &a, t * H, &keep);
        hessian_times(&grid, &basis(&case.z, &at), &case.dm, functional, &b).expect("H b")
    });
    let delta = hessian_rounding(functional, &grid, &case.basis, &case.dm);
    let what = format!("{functional:?}, {scheme:?}, seed {seed}");
    let (mut worst, mut least_bar, mut most_bar) = (0.0f64, f64::INFINITY, 0.0f64);
    for (i, x) in ab.iter().enumerate() {
        let at = |step: f64| {
            let t = (step / H).round();
            products[STENCIL.iter().position(|&s| s == t).expect("a point")][i]
        };
        let (fd, fd2) = (five_point(H, at), five_point(2.0 * H, at));
        let bar = (fd2 - fd).abs() + 3.0 * delta / H;
        let error = (x - fd).abs();
        assert!(
            error <= bar,
            "{what}, coordinate {i}: |C − fd| = {error:e} over bar {bar:e} (C = {x:e}, fd = {fd:e})"
        );
        worst = worst.max(error);
        least_bar = least_bar.min(bar);
        most_bar = most_bar.max(bar);
    }
    let bc = cubic(&b, &c);
    let scale = dot(&ab, &ab).sqrt() + dot(&bc, &bc).sqrt();
    let asymmetry = (dot(&c, &ab) - dot(&a, &bc)).abs();
    println!(
        "{what}: max |C| = {:.2e}, worst |C − fd| = {worst:.1e} (bars {least_bar:.1e} to \
         {most_bar:.1e}, δH {delta:.1e}); asymmetry {:.1e} of {scale:.1e}",
        largest(&ab),
        asymmetry / scale
    );
    assert!(
        asymmetry <= 1e-10 * scale,
        "{what}: |⟨c, C(a, b)⟩ − ⟨a, C(b, c)⟩| = {asymmetry:e} against {scale:e}"
    );
}

/// One test per system: a debug run of one is seconds.
macro_rules! systems {
    ($($name:ident: $functional:expr, $scheme:expr, $seed:expr, $natm:expr;)*) => {
        $(#[test] fn $name() { check($functional, $scheme, $seed, $natm); })*
    };
}

// `tests/response.rs`'s systems.
systems! {
    lda_matches_central_difference_52900: LDA, Scheme::Ssf, 52900, 3;
    lda_matches_central_difference_52901: LDA, Scheme::Ssf, 52901, 3;
    lda_matches_central_difference_52902: LDA, Scheme::Ssf, 52902, 4;
    lda_matches_central_difference_52903: LDA, Scheme::Ssf, 52903, 4;
    lda_under_the_original_scheme: LDA, Scheme::OriginalBecke, 52900, 3;
}

#[test]
fn a_gga_is_refused_by_name() {
    let case = case(52900, 3);
    let grid = MolecularGrid::new(&case.z, &case.nuclei, 0, Scheme::Ssf).expect("the grid");
    let zero = [0.0; 9];
    let error = cubic_times(&grid, &case.basis, &case.dm, Functional::Pbe, &zero, &zero)
        .expect_err("a GGA");
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.to_string().contains("Pbe"), "{error}");
}

/// One thread and the caller's pool give the same bits: the chunks are added
/// in point order whatever runs them.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let case = case(52900, 3);
    let grid = MolecularGrid::new(&case.z, &case.nuclei, LEVEL, Scheme::Ssf).expect("the grid");
    let mut rng = XorShiftRng::seed_from_u64(65431);
    let [a, b] = [0; 2].map(|_| direction(&mut rng, 9));
    let run = || cubic_times(&grid, &case.basis, &case.dm, LDA, &a, &b).expect("C(a, b)");
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool")
        .install(run);
    assert_eq!(run(), single);
}
