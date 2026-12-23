//! `fock_gradient` (#5760): the forward `fock` against every SCF golden,
//! and the contracted derivative against the central difference of
//! `⟨M, fock⟩` over displaced geometries at seeded random M and D.
//!
//! The bars. The Fock matrix at a golden's density against `S C ε Cᵀ S`,
//! 1e-8 of its largest element: the golden's SCF convergence. The goldens
//! are the harness's; `../mp2`'s own stop short of the bar on two molecules
//! (`notes/fock_gradient.md`). The derivative against the difference along seeded unit directions at 1e-3
//! bohr, 1e-7 of the gradient's largest component, by the harness's
//! four-point stencil: the two-point one's h² truncation is past the bar on
//! cc-pVDZ's core exponents, as in `host_scf`'s own test of
//! `contract_gamma` (`notes/fock_gradient.md` has both). The translation
//! sum rule, 1e-10 of the largest component.

use fb_basis::molecule::Molecule;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{Golden, TestMolecule, load};
use fb_dlpno_mp2_gradient::fock_gradient::{fock, fock_gradient};
use fb_dlpno_mp2_gradient::harness::{OFFSETS, central_difference, converged, displaced};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const FOCK_BAR: f64 = 1e-8;
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-10;
const STEP: f64 = 1e-3;
const DIRECTIONS: usize = 4;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn random(name: &str, seed: u64) -> (TestMolecule, XorShiftRng, Vec<f64>, Vec<f64>) {
    let test = load(name).unwrap();
    let n = test.basis().unwrap().nao_sphe() as usize;
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let (d, m) = (symmetric(&mut rng, n), symmetric(&mut rng, n));
    (test, rng, d, m)
}

/// `test` with `by × v` added to its coordinates.
fn moved(test: &TestMolecule, v: &[f64], by: f64) -> TestMolecule {
    let mut atoms = test.molecule.atoms().to_vec();
    for (atom, v) in atoms.iter_mut().zip(v.as_chunks::<3>().0) {
        atom.position.x += by * v[0];
        atom.position.y += by * v[1];
        atom.position.z += by * v[2];
    }
    let molecule = Molecule::new(atoms, test.molecule.charge(), test.molecule.multiplicity());
    TestMolecule {
        molecule,
        ..test.clone()
    }
}

/// `(max |F[D] − S C ε Cᵀ S|, max |F|)` at the golden's density.
fn fock_error(test: &TestMolecule, golden: &Golden) -> (f64, f64) {
    let (n, m) = (golden.nao, golden.nmo);
    let occupied = golden.occupied();
    let o = (n, golden.n_occupied);
    let mut density = matmul(occupied, o, false, occupied, o, true);
    density.iter_mut().for_each(|x| *x *= 2.0);
    let f = fock(test, &density).unwrap();

    let sc = matmul(&golden.s, (n, n), false, &golden.c, (n, m), false);
    let mut sce = sc.clone();
    for (column, e) in sce.chunks_exact_mut(n).zip(&golden.mo_energy) {
        column.iter_mut().for_each(|x| *x *= e);
    }
    let want = matmul(&sce, (n, m), false, &sc, (n, m), true);
    let error = f
        .iter()
        .zip(&want)
        .fold(0.0_f64, |e, (x, y)| e.max((x - y).abs()));
    (error, max_abs(&want))
}

#[test]
fn fock_is_every_goldens_fock_matrix() {
    let mut tests: Vec<TestMolecule> = ["h2o", "h2o_dimer", "butane"]
        .map(|name| converged(name).unwrap())
        .into();
    for name in ["h2o_dimer", "butane"] {
        for direction in displaced(name).unwrap().directions {
            tests.extend(direction.points);
        }
    }
    assert_eq!(tests.len(), 3 + 32);
    for test in &tests {
        let (error, scale) = fock_error(test, &test.golden().unwrap());
        println!(
            "{:16} |ΔF| {error:.1e} of {scale:.1}: {:.1e}",
            test.name,
            error / scale
        );
        assert!(error <= FOCK_BAR * scale, "{}: {error:e}", test.name);
    }
}

#[test]
fn the_contracted_derivative_is_the_central_difference() {
    for (name, seed) in [("h2o", 57600), ("h2o_dimer", 57601)] {
        let (test, mut rng, d, m) = random(name, seed);
        let gradient = fock_gradient(&test, &d, &m).unwrap();
        let scale = max_abs(&gradient);
        for k in 0..DIRECTIONS {
            let mut v = uniform(&mut rng, gradient.len());
            let norm = dot(&v, &v).sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            let values = OFFSETS.map(|offset| {
                let at = moved(&test, &v, f64::from(offset) * STEP);
                dot(&m, &fock(&at, &d).unwrap())
            });
            let got = dot(&gradient, &v);
            let error = (got - central_difference(values, STEP)).abs() / scale;
            let two_point = (got - (values[2] - values[1]) / (2.0 * STEP)).abs() / scale;
            println!(
                "{name:10} {k}: scale {scale:.2e}  error {error:.1e}  (two-point {two_point:.1e})"
            );
            assert!(error <= DIFFERENCE_BAR, "{name} {k}: {error:e}");
        }
    }
}

#[test]
fn the_contracted_derivative_sums_to_zero_over_the_atoms() {
    for (name, seed) in [("h2o", 57602), ("h2o_dimer", 57603)] {
        let (test, _, d, m) = random(name, seed);
        let gradient = fock_gradient(&test, &d, &m).unwrap();
        let sum = (0..3)
            .map(|k| gradient.iter().skip(k).step_by(3).sum::<f64>().abs())
            .fold(0.0, f64::max);
        let scale = max_abs(&gradient);
        println!("{name:10} scale {scale:.2e}  sum rule {:.1e}", sum / scale);
        assert!(sum <= SUM_RULE_BAR * scale, "{name}: {sum:e}");
    }
}

#[test]
fn only_the_symmetric_part_of_the_matrix_enters() {
    let (test, mut rng, d, m) = random("h2o", 57604);
    let n = d.len().isqrt();
    let skew = uniform(&mut rng, n * n);
    let shifted: Vec<f64> = (0..n * n)
        .map(|k| m[k] + skew[k] - skew[k / n + (k % n) * n])
        .collect();
    let a = fock_gradient(&test, &d, &m).unwrap();
    let b = fock_gradient(&test, &d, &shifted).unwrap();
    let error = a
        .iter()
        .zip(&b)
        .fold(0.0_f64, |e, (x, y)| e.max((x - y).abs()));
    // Rounding: the same symmetric matrix to a few ulp.
    assert!(error <= 1e-13 * max_abs(&a), "{error:e}");
}
