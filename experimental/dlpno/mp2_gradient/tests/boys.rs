//! `boys` against the functional itself (#5759): on seeded random symmetric
//! dipoles, not stationary, the Hessian's symmetry and its quadratic form
//! and the gradient against central differences of `L` under `exp(t A)`;
//! and the solve at the goldens' converged LMOs.
//!
//! The bars, by the issue. Symmetry: [`SYMMETRY_BAR`], rounding. The
//! differences: [`DIFFERENCE_BAR`], relative to the product of the
//! direction's length and the derivative's, along a direction with
//! `|A| = 1` (Frobenius). `L` holds the frequency 4 of a plane's angle, so
//! a step h in t leaves `(4 h/√2)²/12` = 6.7e-7 of the second difference at
//! 1e-3 and `(4 h/√2)²/6` = 1.3e-6 of the first: the gradient's step is
//! 1e-4. `notes/boys.md` has the scan.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::{Options, charge_center, dipole_integrals, localize};
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2_gradient::boys::{gradient, hessian_vector, pair_count, pair_index, solve};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const SYMMETRY_BAR: f64 = 1e-12;
const DIFFERENCE_BAR: f64 = 1e-6;
const HESSIAN_STEP: f64 = 1e-3;
const GRADIENT_STEP: f64 = 1e-4;
const SOLVE_BAR: f64 = 1e-10;
const CASES: u64 = 60;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Three seeded symmetric `n × n` matrices.
fn dipoles(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    (0..3)
        .flat_map(|_| {
            let a = uniform(rng, n * n);
            (0..n * n)
                .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// A seeded direction whose A has `|A| = 1`: `|v| = 1/√2`.
fn direction(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let mut v = uniform(rng, pair_count(n));
    let scale = (2.0 * dot(&v, &v)).sqrt();
    v.iter_mut().for_each(|x| *x /= scale);
    v
}

/// The orbitals turned by `exp(t A)`: its Taylor series, `|t A| ≤ 0.1`.
fn turned(v: &[f64], n: usize, t: f64) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for j in 1..n {
        for i in 0..j {
            a[j + i * n] = t * v[pair_index(i, j)];
            a[i + j * n] = -t * v[pair_index(i, j)];
        }
    }
    let mut term = vec![0.0; n * n];
    (0..n).for_each(|k| term[k * (n + 1)] = 1.0);
    let mut out = term.clone();
    for order in 1..16 {
        term = matmul(&term, (n, n), false, &a, (n, n), false);
        term.iter_mut().for_each(|x| *x /= f64::from(order));
        out.iter_mut().zip(&term).for_each(|(o, x)| *o += x);
    }
    out
}

/// `Σ_i |⟨i|r|i⟩|²` of the orbitals turned by `exp(t A)`.
fn functional(d: &[f64], n: usize, v: &[f64], t: f64) -> f64 {
    let u = turned(v, n, t);
    d.chunks_exact(n * n)
        .map(|dx| {
            let du = matmul(dx, (n, n), false, &u, (n, n), false);
            u.chunks_exact(n)
                .zip(du.chunks_exact(n))
                .map(|(u, du)| dot(u, du).powi(2))
                .sum::<f64>()
        })
        .sum()
}

/// The worst errors of the central differences at step `h`: the gradient's
/// and the Hessian's.
fn difference_errors(h: f64) -> [f64; 2] {
    let mut rng = XorShiftRng::seed_from_u64(57590);
    let mut worst = [0.0_f64; 2];
    for case in 0..CASES {
        let n = 2 + case as usize % 12;
        let d = dipoles(&mut rng, n);
        let a = direction(&mut rng, n);
        let [plus, zero, minus] = [h, 0.0, -h].map(|t| functional(&d, n, &a, t));
        let g: Vec<f64> = gradient(&d, n).iter().map(|q| 4.0 * q).collect();
        let h_a = hessian_vector(&d, n, &a);
        let first = (plus - minus) / (2.0 * h);
        let second = (plus - 2.0 * zero + minus) / (h * h);
        worst[0] = worst[0].max((first - dot(&g, &a)).abs() / (norm(&g) * norm(&a)));
        worst[1] = worst[1].max((second - dot(&h_a, &a)).abs() / (norm(&h_a) * norm(&a)));
    }
    worst
}

#[test]
fn the_hessian_is_symmetric() {
    let mut rng = XorShiftRng::seed_from_u64(5759);
    let mut worst = 0.0_f64;
    for case in 0..CASES {
        let n = 2 + case as usize % 12;
        let d = dipoles(&mut rng, n);
        let (a, b) = (direction(&mut rng, n), direction(&mut rng, n));
        let (h_a, h_b) = (hessian_vector(&d, n, &a), hessian_vector(&d, n, &b));
        let scale = (norm(&a) * norm(&h_b)).max(norm(&b) * norm(&h_a));
        worst = worst.max((dot(&a, &h_b) - dot(&b, &h_a)).abs() / scale);
    }
    println!("symmetry {worst:.1e}");
    assert!(worst <= SYMMETRY_BAR, "{worst:e}");
}

#[test]
fn the_derivatives_are_the_functionals_differences() {
    let first = difference_errors(GRADIENT_STEP)[0];
    let second = difference_errors(HESSIAN_STEP)[1];
    println!("gradient {first:.1e}  Hessian {second:.1e}");
    assert!(first <= DIFFERENCE_BAR, "gradient {first:e}");
    assert!(second <= DIFFERENCE_BAR, "Hessian {second:e}");
}

/// `D^x`, three `n × n`, in the goldens' converged LMOs, and n.
fn lmo_dipoles(name: &str) -> (Vec<f64>, usize) {
    let test = molecules::load(name).unwrap();
    let g = test.golden().unwrap();
    let origin = charge_center(&test.molecule);
    let ao = dipole_integrals(&test.basis().unwrap(), origin);
    let options = Options {
        tolerance: 1e-12,
        ..Options::default()
    };
    let lmo = localize(
        &ao,
        g.nao,
        g.valence(),
        g.valence_energies(),
        origin,
        &options,
    )
    .unwrap();
    (in_orbitals(&ao, g.nao, &lmo.coefficients), lmo.n)
}

fn in_orbitals(ao: &[f64], nao: usize, c: &[f64]) -> Vec<f64> {
    let n = c.len() / nao;
    ao.chunks_exact(nao * nao)
        .flat_map(|m| {
            let mc = matmul(m, (nao, nao), false, c, (nao, n), false);
            matmul(c, (nao, n), true, &mc, (nao, n), false)
        })
        .collect()
}

#[test]
fn the_solve_reaches_its_tolerance_at_the_goldens_lmos() {
    let mut rng = XorShiftRng::seed_from_u64(57591);
    for name in ["h2o", "h2o_dimer", "butane"] {
        let (d, n) = lmo_dipoles(name);
        let mut worst = 0.0_f64;
        for _ in 0..5 {
            let b = uniform(&mut rng, pair_count(n));
            let z = solve(&d, n, &b, SOLVE_BAR).unwrap();
            let h_z = hessian_vector(&d, n, &z);
            let r: Vec<f64> = h_z.iter().zip(&b).map(|(h, b)| h - b).collect();
            worst = worst.max(norm(&r) / norm(&b));
        }
        println!(
            "{name:9} rotations {:2}  |H z − b| / |b| {worst:.1e}",
            pair_count(n)
        );
        assert!(worst <= SOLVE_BAR, "{name}: {worst:e}");
    }
}

/// The canonical orbitals of water are a saddle (`mp2/notes/localize.md`);
/// one orbital has no rotation, and a tolerance under rounding is an error.
#[test]
fn a_saddle_is_an_error_and_one_orbital_is_no_solve() {
    let test = molecules::load("h2o").unwrap();
    let g = test.golden().unwrap();
    let ao = dipole_integrals(&test.basis().unwrap(), charge_center(&test.molecule));
    let d = in_orbitals(&ao, g.nao, g.valence());
    let b = vec![1.0; pair_count(g.n_valence())];
    let error = solve(&d, g.n_valence(), &b, SOLVE_BAR).unwrap_err();
    assert!(
        error.to_string().contains("not negative definite"),
        "{error}"
    );

    assert!(
        solve(&[0.3, 0.1, 0.2], 1, &[], SOLVE_BAR)
            .unwrap()
            .is_empty()
    );

    let (d, n) = lmo_dipoles("h2o");
    let error = solve(&d, n, &vec![1.0; pair_count(n)], 1e-30).unwrap_err();
    assert!(error.to_string().contains("iterations"), "{error}");
}
