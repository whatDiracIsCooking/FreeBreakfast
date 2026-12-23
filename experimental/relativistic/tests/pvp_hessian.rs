//! `fb_relativistic::pvp_hessian` (#5638): the two contracted nuclear
//! Hessians, `p·Vp`'s at a seeded random symmetric `M` and `pV×p`'s at a
//! seeded random antisymmetric triple, each column against a central
//! difference of `pvp_gradient`'s gradient at the same matrices, with the
//! symmetry and the translation sum rule, on water and H2S in uncontracted
//! cc-pVDZ.
//!
//! The difference is `D(h) = (g(h) - g(-h)) / 2h` at `h = 1e-3` bohr, one
//! Richardson level `(4 D(h) - D(2h)) / 3`: its truncation is
//! `h⁴ g⁽⁵⁾ / 30`, and the gradient's rounding `ε` reaches it as about
//! `1.5 ε / h`. `ε` is measured here as the change in the gradient under a
//! rigid translation of the molecule (zero in exact arithmetic). Bars, of
//! each Hessian's largest element: 1e-7 for the difference, 1e-10 for
//! `H = Hᵀ` and for `sum_B H_AB = 0`.

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::molecules::{self, Contraction, TestMolecule};
use fb_relativistic::pvp_gradient::{pvp_gradient, pvxp_gradient};
use fb_relativistic::pvp_hessian::{pvp_hessian, pvxp_hessian};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MOLECULES: [&str; 2] = ["water", "h2s"];
const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SYMMETRY_BAR: f64 = 1e-10;
const SUM_RULE_BAR: f64 = 1e-10;
const LABELS: [&str; 2] = ["pvp", "pvxp"];

/// A seeded random `n × n` column-major matrix, symmetric (`sign = 1`) or
/// antisymmetric (`sign = -1`), entries in `[-1, 1)`.
fn random_matrix(rng: &mut ChaCha8Rng, n: usize, sign: f64) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let value: f64 = rng.random_range(-1.0..1.0);
            if i == j {
                m[i + n * i] = if sign > 0.0 { value } else { 0.0 };
            } else {
                m[i + n * j] = value;
                m[j + n * i] = sign * value;
            }
        }
    }
    m
}

/// `test` with every atom moved by `shift(atom)`.
fn moved(test: &TestMolecule, shift: impl Fn(usize) -> [f64; 3]) -> TestMolecule {
    let mut atoms = test.molecule.atoms().to_vec();
    for (atom, a) in atoms.iter_mut().enumerate() {
        let [x, y, z] = shift(atom);
        a.position.x += x;
        a.position.y += y;
        a.position.z += z;
    }
    let molecule = Molecule::new(atoms, test.molecule.charge(), test.molecule.multiplicity());
    TestMolecule {
        molecule,
        ..test.clone()
    }
}

/// The two gradients, `p·Vp`'s at `m` and `pV×p`'s at `triple`, of
/// `test` uncontracted.
fn gradients(test: &TestMolecule, m: &[f64], triple: &[Vec<f64>; 3]) -> [Vec<f64>; 2] {
    let basis = test.basis(Contraction::Uncontracted).unwrap();
    let charges = point_charges(&test.molecule);
    [
        pvp_gradient(&basis, &charges, m),
        pvxp_gradient(&basis, &charges, triple.each_ref().map(|m| Some(&m[..]))),
    ]
}

/// `max |x|`.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |s, v| s.max(v.abs()))
}

#[test]
fn hessians_match_a_difference_of_the_gradient_and_are_symmetric() {
    let mut rng = ChaCha8Rng::seed_from_u64(5638);
    let mut worst = (0.0_f64, String::new());
    for name in MOLECULES {
        let start = Instant::now();
        let test = molecules::load(name).unwrap();
        let charges = point_charges(&test.molecule);
        let natoms = test.molecule.atoms().len();
        let n3 = 3 * natoms;
        let basis = test.basis(Contraction::Uncontracted).unwrap();
        let n = basis.nao_sphe() as usize;
        let m = random_matrix(&mut rng, n, 1.0);
        let triple: [Vec<f64>; 3] = std::array::from_fn(|_| random_matrix(&mut rng, n, -1.0));
        let analytic = [
            pvp_hessian(&basis, &charges, &m),
            pvxp_hessian(&basis, &charges, triple.each_ref().map(|m| Some(&m[..]))),
        ];
        let analytic_time = start.elapsed();
        let mut numeric = [vec![0.0; n3 * n3], vec![0.0; n3 * n3]];
        for atom in 0..natoms {
            for k in 0..3 {
                let at = |s: f64| {
                    let shifted = moved(&test, |a| {
                        let mut d = [0.0; 3];
                        if a == atom {
                            d[k] = s * STEP;
                        }
                        d
                    });
                    gradients(&shifted, &m, &triple)
                };
                let (plus, minus, plus2, minus2) = (at(1.0), at(-1.0), at(2.0), at(-2.0));
                let column = 3 * atom + k;
                for o in 0..2 {
                    for row in 0..n3 {
                        let d1 = (plus[o][row] - minus[o][row]) / (2.0 * STEP);
                        let d2 = (plus2[o][row] - minus2[o][row]) / (4.0 * STEP);
                        numeric[o][row * n3 + column] = (4.0 * d1 - d2) / 3.0;
                    }
                }
            }
        }
        // The gradient's rounding: its change under a rigid translation.
        let here = gradients(&test, &m, &triple);
        let away = gradients(&moved(&test, |_| [0.31, -0.17, 0.23]), &m, &triple);
        for o in 0..2 {
            let label = format!("{name} uncontracted {}", LABELS[o]);
            let h = &analytic[o];
            let scale = largest(h);
            let error = h
                .iter()
                .zip(&numeric[o])
                .fold(0.0_f64, |s, (a, b)| s.max((a - b).abs()))
                / scale;
            let symmetry = (0..n3)
                .flat_map(|i| (0..n3).map(move |j| (i, j)))
                .fold(0.0_f64, |s, (i, j)| {
                    s.max((h[i * n3 + j] - h[j * n3 + i]).abs())
                })
                / scale;
            let sum = (0..n3)
                .flat_map(|row| (0..3).map(move |l| (row, l)))
                .map(|(row, l)| {
                    (0..natoms)
                        .map(|b| h[row * n3 + 3 * b + l])
                        .sum::<f64>()
                        .abs()
                })
                .fold(0.0_f64, f64::max)
                / scale;
            let rounding = here[o]
                .iter()
                .zip(&away[o])
                .fold(0.0_f64, |s, (a, b)| s.max((a - b).abs()));
            println!(
                "{label:26} n {n:3}  max |H| {scale:.3e}  vs difference {error:.2e}  \
                 symmetry {symmetry:.2e}  sum rule {sum:.2e}  gradient rounding {rounding:.1e} \
                 (over h, of max |H|: {:.1e})",
                1.5 * rounding / STEP / scale
            );
            assert!(error <= DIFFERENCE_BAR, "{label}: {error:e} of the largest");
            assert!(symmetry <= SYMMETRY_BAR, "{label}: symmetry {symmetry:e}");
            assert!(sum <= SUM_RULE_BAR, "{label}: sum rule {sum:e}");
            if error > worst.0 {
                worst = (error, label);
            }
        }
        println!(
            "{name}: the two analytic Hessians {:.2} s, case {:.2} s",
            analytic_time.as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
    }
    println!("largest vs difference: {:.2e} ({})", worst.0, worst.1);
}
