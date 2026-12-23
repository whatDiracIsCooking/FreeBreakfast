//! `fb_relativistic::pvp_gradient` (#5453): the four contracted nuclear
//! gradients, `p·Vp`'s and each `pV×p` component's, at a seeded random `M`
//! of the right symmetry, against a central difference of `pvp`'s forward
//! function, and the translation sum rule, on water and H2S in cc-pVDZ
//! contracted and uncontracted.
//!
//! The difference is `D(h) = (s(h) - s(-h)) / 2h` at `h = 1e-3` bohr, one
//! Richardson level `(4 D(h) - D(2h)) / 3`, `s` the contraction
//! `sum M ⊙ O` of the operator at the displaced geometry: its truncation
//! error is `O(h⁴)`. Bars, of each gradient's largest element: 1e-7 for
//! the difference, 1e-11 for `sum_A g_A = 0`.

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::molecules::{self, Contraction, TestMolecule};
use fb_relativistic::pvp::{components, pvp, pvxp};
use fb_relativistic::pvp_gradient::{pvp_gradient, pvxp_gradient};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MOLECULES: [&str; 2] = ["water", "h2s"];
const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-11;
const LABELS: [&str; 4] = ["pvp", "pvxp_x", "pvxp_y", "pvxp_z"];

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

/// `sum M ⊙ O` of each of the four operators at `test`'s geometry with
/// atom `atom`'s coordinate `k` moved by `shift`.
fn contractions(
    test: &TestMolecule,
    contraction: Contraction,
    m: &[Vec<f64>; 4],
    (atom, k, shift): (usize, usize, f64),
) -> [f64; 4] {
    let mut atoms = test.molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match k {
        0 => r.x += shift,
        1 => r.y += shift,
        _ => r.z += shift,
    }
    let molecule = Molecule::new(atoms, test.molecule.charge(), test.molecule.multiplicity());
    let moved = TestMolecule {
        molecule,
        ..test.clone()
    };
    let basis = moved.basis(contraction).unwrap();
    let n = basis.nao_sphe() as usize;
    let mut charges = point_charges(&moved.molecule);
    let own = charges.remove(atom);
    let first = basis.atom_shell_offset(atom as u32);
    let end = first + basis.atom_shell_count(atom as u32);
    let ao = basis.ao_offset_sphe(first) as usize..if end < basis.nshells() {
        basis.ao_offset_sphe(end) as usize
    } else {
        n
    };
    // Only the terms that hold the moved atom, as a bra, a ket or the
    // nucleus, change; the others are constant, and their rounding over 2h
    // would be all they add (the module's notes). Of the moved nucleus's
    // terms, its own one-centre block moves rigidly and is left out too.
    let others = components(&basis, &charges);
    let alone = components(&basis, std::slice::from_ref(&own));
    let mut g: [Vec<f64>; 9] = std::array::from_fn(|_| vec![0.0; n * n]);
    for ((g, others), alone) in g.iter_mut().zip(&others).zip(&alone) {
        for nu in 0..n {
            for mu in 0..n {
                let (bra, ket) = (ao.contains(&mu), ao.contains(&nu));
                let at = mu + n * nu;
                if bra || ket {
                    g[at] += others[at];
                }
                if !(bra && ket) {
                    g[at] += alone[at];
                }
            }
        }
    }
    let [x, y, z] = pvxp(&g);
    let operators = [pvp(&g), x, y, z];
    std::array::from_fn(|o| operators[o].iter().zip(&m[o]).map(|(a, b)| a * b).sum())
}

#[test]
fn gradients_match_a_central_difference_and_sum_to_zero() {
    let mut rng = ChaCha8Rng::seed_from_u64(5453);
    let mut worst = (0.0_f64, String::new());
    let mut worst_sum = (0.0_f64, String::new());
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let charges = point_charges(&test.molecule);
        let natoms = test.molecule.atoms().len();
        for contraction in Contraction::ALL {
            let start = Instant::now();
            let basis = test.basis(contraction).unwrap();
            let n = basis.nao_sphe() as usize;
            let m: [Vec<f64>; 4] = std::array::from_fn(|o| {
                random_matrix(&mut rng, n, if o == 0 { 1.0 } else { -1.0 })
            });
            let analytic: [Vec<f64>; 4] = std::array::from_fn(|o| match o {
                0 => pvp_gradient(&basis, &charges, &m[0]),
                c => {
                    let mut which = [None; 3];
                    which[c - 1] = Some(&m[c][..]);
                    pvxp_gradient(&basis, &charges, which)
                }
            });
            let analytic_time = start.elapsed();
            let mut numeric: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; 3 * natoms]);
            for atom in 0..natoms {
                for k in 0..3 {
                    let at = |s: f64| contractions(&test, contraction, &m, (atom, k, s * STEP));
                    let (plus, minus, plus2, minus2) = (at(1.0), at(-1.0), at(2.0), at(-2.0));
                    for o in 0..4 {
                        let d1 = (plus[o] - minus[o]) / (2.0 * STEP);
                        let d2 = (plus2[o] - minus2[o]) / (4.0 * STEP);
                        numeric[o][3 * atom + k] = (4.0 * d1 - d2) / 3.0;
                    }
                }
            }
            for o in 0..4 {
                let label = format!("{name} {} {}", contraction.label(), LABELS[o]);
                let scale = analytic[o].iter().fold(0.0_f64, |s, g| s.max(g.abs()));
                let error = analytic[o]
                    .iter()
                    .zip(&numeric[o])
                    .fold(0.0_f64, |s, (a, b)| s.max((a - b).abs()))
                    / scale;
                let sum = (0..3)
                    .map(|k| {
                        (0..natoms)
                            .map(|a| analytic[o][3 * a + k])
                            .sum::<f64>()
                            .abs()
                    })
                    .fold(0.0_f64, f64::max)
                    / scale;
                println!(
                    "{label:34} n {n:3}  max |g| {scale:.3e}  vs difference {error:.2e}  \
                     sum rule {sum:.2e}"
                );
                assert!(error <= DIFFERENCE_BAR, "{label}: {error:e} of the largest");
                assert!(sum <= SUM_RULE_BAR, "{label}: sum rule {sum:e}");
                if error > worst.0 {
                    worst = (error, label.clone());
                }
                if sum > worst_sum.0 {
                    worst_sum = (sum, label);
                }
            }
            println!(
                "{name} {}: the four analytic gradients {:.2} s, case {:.2} s",
                contraction.label(),
                analytic_time.as_secs_f64(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    println!("largest vs difference: {:.2e} ({})", worst.0, worst.1);
    println!("largest sum rule: {:.2e} ({})", worst_sum.0, worst_sum.1);
}
