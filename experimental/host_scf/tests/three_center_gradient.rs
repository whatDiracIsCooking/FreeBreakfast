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
//!
//! Under `erf(ω r) / r` at ω = 0.3 (#6533), on the same four systems, the
//! tensor's derivative contracted with a seeded `Γ` and the metric's with a
//! seeded `M` against the difference of `tensor_into_with` and
//! `metric_with`, to a bar derived from the step, and the uncontracted
//! `derivative_into_with` against the first of them.

mod three_center_common;

use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::three_center::{Operator, metric_with, pair_count, tensor_into_with};
use fb_host_scf::three_center_derivative::derivative_into_with;
use fb_host_scf::three_center_gradient::{
    Gradient, atoms_of, contract_gamma, contract_gamma_with, contract_metric_with, contract_product,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use three_center_common::{
    dot, element_rounding, five_point, high_l, high_l_molecule, inputs, product_gamma, rounding,
    shell, systems, tensor, truncation,
};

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

#[test]
fn every_class_through_g_and_l8_matches_the_difference() {
    let mut rng = ChaCha8Rng::seed_from_u64(56600);
    let test = high_l_molecule();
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

/// `Σ |a_i b_i|`.
fn dot_abs(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x * y).abs()).sum()
}

/// The bar, by analysis, is `three_center_common`'s truncation plus
/// rounding of the five-point stencil, summed over the elements a
/// contraction takes: `h⁴ / (30 ℓ⁴) Σ |Γ ∂(k|P)| + 1.5 δ Σ |Γ (k|P)| / h`,
/// the first at its largest coordinate. `erf(ω r) / r` is no steeper than
/// the `1 / r` that `ℓ` was derived for. The metric has no uncontracted
/// derivative to sum, so its first sum is bounded by `s Σ |M (P|Q)|`: its
/// elements change over the length `1 / ω` or longer, `s = ω`.
#[test]
fn the_attenuated_derivatives_match_the_difference() {
    const OMEGA: f64 = 0.3;
    let operator = Operator::LongRange { omega: OMEGA };
    let tensor_under = |basis: &BasisSet, aux: &BasisSet| -> Vec<f64> {
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let mut out = vec![f64::NAN; pair_count(n) * naux];
        tensor_into_with(basis, aux, operator, &mut out);
        out
    };
    let mut rng = ChaCha8Rng::seed_from_u64(6533);
    for (label, test, sets) in systems() {
        let (basis, aux) = sets(&test);
        let aux_atoms = atoms_of(&aux);
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let (_, _, gamma) = inputs(&mut rng, n, naux);
        let m: Vec<f64> = (0..naux * naux)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        // Of M's symmetric part, over the packed pairs, each once.
        let m_packed: Vec<f64> = (0..naux)
            .flat_map(|p| (0..=p).map(move |q| (p, q)))
            .map(|(p, q)| {
                let both = m[p + naux * q] + m[q + naux * p];
                if p == q { 0.5 * both } else { both }
            })
            .collect();

        let got = contract_gamma_with(&basis, &aux, &aux_atoms, operator, &gamma);
        let got_metric = contract_metric_with(&aux, operator, &m);

        let coordinates = 3 * test.molecule.atoms().len();
        let (mut uncontracted, mut slope) = (Vec::new(), 0.0_f64);
        let mut buffer = vec![f64::NAN; gamma.len()];
        for x in 0..coordinates {
            derivative_into_with(&basis, &aux, &aux_atoms, operator, x, &mut buffer);
            uncontracted.push(dot(&buffer, &gamma));
            slope = slope.max(dot_abs(&buffer, &gamma));
        }

        let (mut want, mut want_metric) = (Vec::new(), Vec::new());
        for x in 0..coordinates {
            let both = five_point(STEP, |by| {
                let (basis, aux) = sets(&displaced(&test, x / 3, x % 3, by));
                vec![
                    dot(&tensor_under(&basis, &aux), &gamma),
                    dot(&metric_with(&aux, operator), &m_packed),
                ]
            });
            want.push(both[0]);
            want_metric.push(both[1]);
        }

        let delta = element_rounding(&test, &basis, &aux);
        let size = dot_abs(&tensor_under(&basis, &aux), &gamma);
        let size_metric = dot_abs(&metric_with(&aux, operator), &m_packed);
        let bar = truncation(STEP, slope) + rounding(STEP, delta * size);
        let bar_metric =
            truncation(STEP, OMEGA * size_metric) + rounding(STEP, delta * size_metric);
        let largest_difference = |got: &[f64], want: &[f64]| {
            assert_eq!(got.len(), want.len());
            got.iter()
                .zip(want)
                .fold(0.0_f64, |w, (g, x)| w.max((g - x).abs()))
        };
        let error = largest_difference(&got.atoms, &want);
        let error_metric = largest_difference(&got_metric, &want_metric);
        let consistent = relative_error(&uncontracted, &got.atoms);
        let sum = sum_rule(&got, &aux, &aux_atoms);
        println!(
            "{label:13} Γ {error:.1e} (bar {bar:.1e}, slope {slope:.1e})  M {error_metric:.1e} (bar \
             {bar_metric:.1e})  uncontracted {consistent:.1e}  sum {sum:.1e}"
        );
        assert!(error <= bar, "{label}: Γ {error:e} over {bar:e}");
        assert!(
            error_metric <= bar_metric,
            "{label}: M {error_metric:e} over {bar_metric:e}"
        );
        assert!(consistent <= SUM_RULE_BAR, "{label}: {consistent:e}");
        assert!(sum <= SUM_RULE_BAR, "{label}: sum rule {sum:e}");
    }
}
