//! `fb_host_scf::three_center_gradient` (#5660): the derivatives of
//! `(μν|P)` contracted with a density and a fitting vector, and with a
//! packed `Γ`, against a central difference of `three_center`'s tensor
//! contracted the same way, on every molecule of `molecules.json`
//! (cc-pVDZ against cc-pVDZ-JKFIT, each aux shell moving with its atom) and
//! on water in `reference/three_center.py`'s sets through g and l = 8; the
//! per-aux-function derivative of a seeded all-s set at off-atom centres
//! against the same difference of its one column; and the translation sum
//! rule over every centre.
//!
//! The bars are of each gradient's largest element: 1e-7 against the
//! difference at a step of 1e-3 bohr (its h² truncation; the rounding ε/h
//! is below it), 1e-12 for the sum rule. No reference file is read but the
//! molecules and `three_center`'s high-l sets: the difference is the
//! reference.

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_basis::{BasisSet, ShellStamp};
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::three_center::{pair_count, tensor_into};
use fb_host_scf::three_center_gradient::{Gradient, atoms_of, contract_gamma, contract_product};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

const STEP: f64 = 1e-3;

/// The central difference's stencil at [`STEP`]: the five-point one,
/// `f' = (f(-2h) - 8 f(-h) + 8 f(h) - f(2h)) / (12 h)`, whose truncation is
/// `h⁴`. The three-point one's `h²` truncation at this step is 2e-7 to
/// 1.6e-6 of the largest element here (cc-pVDZ's tight core exponents), and
/// falls as `h²` (#5660's PR measured it); the rounding `ε/h` is below the
/// bar for both.
const STENCIL: [(f64, f64); 4] = [
    (-2.0, 1.0 / 12.0),
    (-1.0, -8.0 / 12.0),
    (1.0, 8.0 / 12.0),
    (2.0, -1.0 / 12.0),
];

/// The derivative at 0 of the two values of `f(by)`, by [`STENCIL`].
fn central_difference(f: impl Fn(f64) -> [f64; 2]) -> [f64; 2] {
    let mut out = [0.0; 2];
    for (at, weight) in STENCIL {
        let values = f(at * STEP);
        for (o, v) in out.iter_mut().zip(values) {
            *o += weight * v / STEP;
        }
    }
    out
}
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-12;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// The tensor of `basis` and `aux`.
fn tensor(basis: &BasisSet, aux: &BasisSet) -> Vec<f64> {
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let mut out = vec![f64::NAN; pair_count(n) * naux];
    tensor_into(basis, aux, &mut out);
    out
}

/// A shell of `(l, exponents, coefficients)` at `at`, primitive-normalized.
fn shell(l: i32, exponents: &[f64], coefficients: &[f64], at: [f64; 3]) -> fb_basis::Shell {
    let [x, y, z] = at;
    ShellStamp::zipped(l, exponents, coefficients)
        .primitive_normalized()
        .place(Double3 { x, y, z })
}

/// The packed `Γ_kP = (D_μν + D_νμ) c_P` (`D_μμ c_P` on the diagonal) of
/// the product form.
fn product_gamma(density: &[f64], c: &[f64], n: usize) -> Vec<f64> {
    let mut gamma = vec![0.0; pair_count(n) * c.len()];
    for mu in 0..n {
        for nu in 0..=mu {
            let weight = if mu == nu {
                density[mu + n * mu]
            } else {
                density[mu + n * nu] + density[nu + n * mu]
            };
            let k = lower_index(mu, nu);
            for (g, x) in gamma[k * c.len()..(k + 1) * c.len()].iter_mut().zip(c) {
                *g = weight * x;
            }
        }
    }
    gamma
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Seeded inputs: a symmetric `D`, a `c` and a packed `Γ`.
fn inputs(rng: &mut ChaCha8Rng, n: usize, naux: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut d: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    for mu in 0..n {
        for nu in 0..mu {
            d[nu + n * mu] = d[mu + n * nu];
        }
    }
    let c = (0..naux).map(|_| rng.random_range(-1.0..1.0)).collect();
    let gamma = (0..pair_count(n) * naux)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    (d, c, gamma)
}

/// The sum rule's worst direction over every centre: each atom's
/// derivative and those of the aux functions that name no atom, of the
/// largest element.
fn sum_rule(gradient: &Gradient, aux: &BasisSet, aux_atoms: &[Option<usize>]) -> f64 {
    let mut total = [0.0; 3];
    for atom in gradient.atoms.chunks_exact(3) {
        for (t, x) in total.iter_mut().zip(atom) {
            *t += x;
        }
    }
    for (index, atom) in aux_atoms.iter().enumerate() {
        if atom.is_some() {
            continue;
        }
        let first = aux.ao_offset_sphe(index as u32) as usize;
        let count = aux.shells()[index].function_count_sphe() as usize;
        for p in first..first + count {
            for (t, x) in total.iter_mut().zip(&gradient.aux[3 * p..3 * p + 3]) {
                *t += x;
            }
        }
    }
    let scale = gradient
        .atoms
        .iter()
        .chain(&gradient.aux)
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    total.iter().fold(0.0_f64, |m, x| m.max(x.abs())) / scale
}

/// `test` with atom `atom` moved by `by` along axis `axis`.
fn displaced(test: &TestMolecule, atom: usize, axis: usize, by: f64) -> TestMolecule {
    let mut atoms: Vec<Atom> = test.molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match axis {
        0 => r.x += by,
        1 => r.y += by,
        _ => r.z += by,
    }
    let molecule = Molecule::new(atoms, test.molecule.charge(), test.molecule.multiplicity());
    TestMolecule {
        molecule,
        ..test.clone()
    }
}

/// The central difference, per atom and axis, of both contractions of the
/// tensor of `sets(test)`: `(product, gamma)`, each `3N`.
fn difference(
    test: &TestMolecule,
    sets: &dyn Fn(&TestMolecule) -> (BasisSet, BasisSet),
    product: &[f64],
    gamma: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let natoms = test.molecule.atoms().len();
    let (mut by_product, mut by_gamma) = (vec![0.0; 3 * natoms], vec![0.0; 3 * natoms]);
    for atom in 0..natoms {
        for axis in 0..3 {
            let [p, g] = central_difference(|by| {
                let (basis, aux) = sets(&displaced(test, atom, axis, by));
                let eri3 = tensor(&basis, &aux);
                [dot(&eri3, product), dot(&eri3, gamma)]
            });
            by_product[3 * atom + axis] = p;
            by_gamma[3 * atom + axis] = g;
        }
    }
    (by_product, by_gamma)
}

/// Both forms on `sets(test)` against the difference, and the sum rule:
/// `(product error, gamma error, sum rule)`.
fn check_atoms(
    label: &str,
    test: &TestMolecule,
    sets: &dyn Fn(&TestMolecule) -> (BasisSet, BasisSet),
    rng: &mut ChaCha8Rng,
) -> [f64; 3] {
    let (basis, aux) = sets(test);
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let aux_atoms = atoms_of(&aux);
    assert!(aux_atoms.iter().all(Option::is_some), "{label}");
    let (d, c, gamma) = inputs(rng, n, naux);

    let start = Instant::now();
    let by_product = contract_product(&basis, &aux, &aux_atoms, &d, &c);
    let product_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let by_gamma = contract_gamma(&basis, &aux, &aux_atoms, &gamma);
    let gamma_seconds = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let (want_product, want_gamma) = difference(test, sets, &product_gamma(&d, &c, n), &gamma);
    let difference_seconds = start.elapsed().as_secs_f64();

    let errors = [
        relative_error(&by_product.atoms, &want_product),
        relative_error(&by_gamma.atoms, &want_gamma),
        sum_rule(&by_product, &aux, &aux_atoms).max(sum_rule(&by_gamma, &aux, &aux_atoms)),
    ];
    println!(
        "{label:13} nao {n:3} naux {naux:4}  D⊗c {:.2e} ({product_seconds:.3} s)  \
         Γ {:.2e} ({gamma_seconds:.3} s)  sum {:.2e}  difference {difference_seconds:.3} s",
        errors[0], errors[1], errors[2]
    );
    assert!(errors[0] <= DIFFERENCE_BAR, "{label}: D⊗c {:e}", errors[0]);
    assert!(errors[1] <= DIFFERENCE_BAR, "{label}: Γ {:e}", errors[1]);
    assert!(
        errors[2] <= SUM_RULE_BAR,
        "{label}: sum rule {:e}",
        errors[2]
    );
    errors
}

#[test]
fn both_forms_match_the_difference_on_every_molecule() {
    let mut rng = ChaCha8Rng::seed_from_u64(5660);
    let sets = |t: &TestMolecule| (t.basis().unwrap(), t.aux().unwrap());
    let mut worst = [0.0_f64; 3];
    for test in molecules::all().unwrap() {
        let errors = check_atoms(&test.name, &test, &sets, &mut rng);
        for (w, e) in worst.iter_mut().zip(errors) {
            *w = w.max(e);
        }
    }
    println!(
        "largest: D⊗c {:.2e}  Γ {:.2e}  sum {:.2e}",
        worst[0], worst[1], worst[2]
    );
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// One of `three_center/high_l.json`'s sets (`orbital` or `aux`) on its
/// molecule's atoms, grouped by atom.
fn high_l(test: &TestMolecule, which: &str) -> BasisSet {
    let table = molecules::read_json("three_center/high_l.json").unwrap();
    let (mut shells, mut offsets) = (Vec::new(), vec![0]);
    for a in test.molecule.atoms() {
        let r = a.position;
        for entry in table[which][a.element.symbol()].as_array().unwrap() {
            let l = entry[0].as_i64().unwrap() as i32;
            shells.push(shell(
                l,
                &numbers(&entry[1]),
                &numbers(&entry[2]),
                [r.x, r.y, r.z],
            ));
        }
        offsets.push(shells.len() as u32);
    }
    BasisSet::with_atoms(shells, offsets, "")
}

#[test]
fn every_class_through_g_and_l8_matches_the_difference() {
    let mut rng = ChaCha8Rng::seed_from_u64(56600);
    let table = molecules::read_json("three_center/high_l.json").unwrap();
    let test = molecules::load(table["molecule"].as_str().unwrap()).unwrap();
    let sets = |t: &TestMolecule| (high_l(t, "orbital"), high_l(t, "aux"));
    let (basis, aux) = sets(&test);
    let top = |b: &BasisSet| b.shells().iter().map(|s| s.angular_momentum()).max();
    assert_eq!((top(&basis), top(&aux)), (Some(4), Some(8)));
    check_atoms("high_l", &test, &sets, &mut rng);
}

/// A seeded all-s set of `count` centres at least 0.7 bohr from every
/// atom, within 2 bohr of the molecule's box, exponents log-uniform in
/// 0.05–20, coefficient 1, grouped by no atom.
fn off_atom_points(
    test: &TestMolecule,
    count: usize,
    rng: &mut ChaCha8Rng,
) -> Vec<(f64, [f64; 3])> {
    let atoms: Vec<[f64; 3]> = test
        .molecule
        .atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let low: [f64; 3] =
        std::array::from_fn(|k| atoms.iter().map(|r| r[k]).fold(f64::MAX, f64::min) - 2.0);
    let high: [f64; 3] =
        std::array::from_fn(|k| atoms.iter().map(|r| r[k]).fold(f64::MIN, f64::max) + 2.0);
    let mut points = Vec::new();
    while points.len() < count {
        let r: [f64; 3] = std::array::from_fn(|k| rng.random_range(low[k]..high[k]));
        let near = atoms.iter().any(|a| {
            let d: f64 = (0..3).map(|k| (a[k] - r[k]).powi(2)).sum();
            d.sqrt() < 0.7
        });
        if near {
            continue;
        }
        let exponent = (rng.random_range(0.05_f64.ln()..20.0_f64.ln())).exp();
        points.push((exponent, r));
    }
    points
}

fn points_set(points: &[(f64, [f64; 3])]) -> BasisSet {
    BasisSet::new(
        points
            .iter()
            .map(|&(exponent, r)| shell(0, &[exponent], &[1.0], r))
            .collect(),
    )
}

#[test]
fn the_per_aux_derivative_of_off_atom_points_matches_the_difference() {
    const POINTS: usize = 16;
    let mut rng = ChaCha8Rng::seed_from_u64(56601);
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let n = basis.nao_sphe() as usize;
        let points = off_atom_points(&test, POINTS, &mut rng);
        let aux = points_set(&points);
        let aux_atoms = atoms_of(&aux);
        assert!(aux_atoms.iter().all(Option::is_none));
        let (d, c, gamma) = inputs(&mut rng, n, POINTS);
        let product = product_gamma(&d, &c, n);

        let start = Instant::now();
        let by_product = contract_product(&basis, &aux, &aux_atoms, &d, &c);
        let by_gamma = contract_gamma(&basis, &aux, &aux_atoms, &gamma);
        let seconds = start.elapsed().as_secs_f64();

        // Each point's own column, moved alone: `(k|P)` over the pairs.
        let mut want_product = vec![0.0; 3 * POINTS];
        let mut want_gamma = vec![0.0; 3 * POINTS];
        let column = |p: usize, of: &[f64]| -> Vec<f64> {
            (0..pair_count(n)).map(|k| of[k * POINTS + p]).collect()
        };
        for (p, &(exponent, r)) in points.iter().enumerate() {
            let (product_p, gamma_p) = (column(p, &product), column(p, &gamma));
            for axis in 0..3 {
                let [x, y] = central_difference(|by| {
                    let mut moved = r;
                    moved[axis] += by;
                    let eri3 = tensor(&basis, &points_set(&[(exponent, moved)]));
                    [dot(&eri3, &product_p), dot(&eri3, &gamma_p)]
                });
                want_product[3 * p + axis] = x;
                want_gamma[3 * p + axis] = y;
            }
        }
        let errors = [
            relative_error(&by_product.aux, &want_product),
            relative_error(&by_gamma.aux, &want_gamma),
            sum_rule(&by_product, &aux, &aux_atoms).max(sum_rule(&by_gamma, &aux, &aux_atoms)),
        ];
        println!(
            "{:13} {POINTS} points  D⊗c {:.2e}  Γ {:.2e}  sum {:.2e}  ({seconds:.3} s)",
            test.name, errors[0], errors[1], errors[2]
        );
        assert!(
            errors[0] <= DIFFERENCE_BAR,
            "{}: D⊗c {:e}",
            test.name,
            errors[0]
        );
        assert!(
            errors[1] <= DIFFERENCE_BAR,
            "{}: Γ {:e}",
            test.name,
            errors[1]
        );
        assert!(
            errors[2] <= SUM_RULE_BAR,
            "{}: sum rule {:e}",
            test.name,
            errors[2]
        );
    }
}
