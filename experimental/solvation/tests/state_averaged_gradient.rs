//! `fb_solvation::state_averaged_gradient` (#5899), every molecule and method
//! in water, at seeded random symmetric densities.
//!
//! - **(a)** `explicit` with nuclei against the central difference of
//!   `nonequilibrium::state_averaged`'s `g_I` at the same fixed densities,
//!   the surface rebuilt at each displacement: 1e-7 of the largest element.
//!   The difference is `tests/surface_gradient.rs`' five-point one at
//!   1e-4 bohr, for its reasons.
//! - The form without nuclei is what a density added to the state's adds to
//!   the form with them, which the difference holds: 1e-12.
//! - At one density it is `gradient::solvent_gradient`: 1e-12.
//! - Translation 1e-11, and a quarter turn about z 1e-10, an exact symmetry
//!   of the discretized cavity (`tests/gradient.rs`); both forms.
//! - At a converged state-averaged CASSCF's densities (`casscf/gradient.py`,
//!   #5903), each root's and its multipliers', against
//!   `casscf/explicit.py`: 1e-9 hartree/bohr.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::energy::Pcm;
use fb_solvation::gradient::solvent_gradient;
use fb_solvation::matrices::Method;
use fb_solvation::nonequilibrium::state_averaged;
use fb_solvation::reference;
use fb_solvation::state_averaged_gradient::explicit;
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const EQUALITY_BAR: f64 = 1e-12;
const TRANSLATION_BAR: f64 = 1e-11;
const TURN_BAR: f64 = 1e-10;
const GOLDEN_BAR: f64 = 1e-9;
const STEP: f64 = 1e-4;
const EPSILON: f64 = 78.3553;
/// The first state's weight in `D̄`; the second has the rest.
const WEIGHT: f64 = 0.3;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn difference(a: &[f64], b: &[f64]) -> f64 {
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

/// `test` with each atom at `place(atom, position)`.
fn moved(test: &TestMolecule, place: impl Fn(usize, [f64; 3]) -> [f64; 3]) -> TestMolecule {
    let atoms = test.molecule.atoms().iter().enumerate().map(|(i, a)| {
        let [x, y, z] = place(i, [a.position.x, a.position.y, a.position.z]);
        Atom {
            position: Double3 { x, y, z },
            element: a.element,
        }
    });
    let molecule = Molecule::new(atoms.collect(), 0, 1);
    TestMolecule {
        molecule,
        ..test.clone()
    }
}

/// Two seeded states and their average.
fn densities(nao: usize) -> [Vec<f64>; 3] {
    let mut rng = ChaCha8Rng::seed_from_u64(5899);
    let mut density = || {
        let mut d = vec![0.0; nao * nao];
        for mu in 0..nao {
            for nu in 0..=mu {
                let x = rng.random_range(-1.0..1.0);
                d[mu + nao * nu] = x;
                d[nu + nao * mu] = x;
            }
        }
        d
    };
    let (a, b) = (density(), density());
    let states = a.iter().zip(&b);
    let mean = states.map(|(a, b)| WEIGHT * a + (1.0 - WEIGHT) * b);
    let mean = mean.collect();
    [a, b, mean]
}

fn pcm(test: &TestMolecule, method: Method) -> Pcm {
    let basis = test.basis().unwrap();
    Pcm::new(&test.molecule, &basis, method, EPSILON, &Options::default()).unwrap()
}

fn nao(test: &TestMolecule) -> usize {
    test.basis().unwrap().nao_sphe() as usize
}

fn check_difference(name: &str) {
    let test = molecules::load(name).unwrap();
    let [a, b, mean] = densities(nao(&test));
    let size = 3 * test.molecule.atoms().len();
    for (key, method) in METHODS {
        let here = pcm(&test, method);
        let want: Vec<f64> = (0..size)
            .into_par_iter()
            .map(|c| {
                let at = |t: f64| {
                    let place = |atom, mut r: [f64; 3]| {
                        if atom == c / 3 {
                            r[c % 3] += t * STEP;
                        }
                        r
                    };
                    let there = pcm(&moved(&test, place), method);
                    assert_eq!(
                        there.surface.len(),
                        here.surface.len(),
                        "a displacement moved the kept set"
                    );
                    state_averaged(&there, &[&a, &b], &[WEIGHT, 1.0 - WEIGHT]).energies[0]
                };
                let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
                (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * STEP)
            })
            .collect();
        let got = explicit(&here, &a, &mean, true).unwrap();
        let scale = largest(got.iter().copied());
        let error = difference(&got, &want) / scale;
        println!("{name:13} {key:7} {error:.1e} of {scale:.3}");
        assert!(error <= BAR, "{name} {key}: {error:e}");
    }
}

#[test]
fn the_derivative_is_the_states_energys_water() {
    check_difference("water");
}

#[test]
fn the_derivative_is_the_states_energys_formaldehyde() {
    check_difference("formaldehyde");
}

#[test]
fn the_derivative_is_the_states_energys_h2s() {
    check_difference("h2s");
}

/// `check` over every molecule and method at once.
fn every_case(check: impl Fn(&TestMolecule, &str, Method) + Sync) {
    let tests = molecules::all().unwrap();
    let cases = tests
        .iter()
        .flat_map(|t| METHODS.map(|(key, m)| (t, key, m)));
    let cases: Vec<_> = cases.collect();
    cases.par_iter().for_each(|(t, key, m)| check(t, key, *m));
}

#[test]
fn the_two_forms_and_the_one_state_limit() {
    every_case(|test, key, method| {
        let [a, b, mean] = densities(nao(test));
        let sum: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
        let pcm = pcm(test, method);
        let one = solvent_gradient(&pcm, &mean).unwrap();
        let got = explicit(&pcm, &mean, &mean, true).unwrap();
        let limit = difference(&got, &one) / largest(one.iter().copied());

        let state = explicit(&pcm, &a, &mean, true).unwrap();
        let added = explicit(&pcm, &b, &mean, false).unwrap();
        let both = explicit(&pcm, &sum, &mean, true).unwrap();
        let expected: Vec<f64> = state.iter().zip(&added).map(|(s, a)| s + a).collect();
        let forms = difference(&both, &expected) / largest(added.iter().copied());
        println!(
            "{:13} {key:7} one state {limit:.1e}, the forms {forms:.1e}",
            test.name
        );
        assert!(limit.max(forms) <= EQUALITY_BAR, "{} {key}", test.name);
    });
}

/// `r -> (−y, x, z)`.
fn quarter_turn(_: usize, r: [f64; 3]) -> [f64; 3] {
    [-r[1], r[0], r[2]]
}

/// `d` of the molecule turned by [`quarter_turn`]: each function goes to
/// another of its shell, up to sign (cc-pVDZ stops at d).
fn turned_density(basis: &BasisSet, d: &[f64]) -> Vec<f64> {
    let mut image = Vec::new();
    for shell in basis.shells() {
        let first = image.len();
        let map: &[(usize, f64)] = match shell.angular_momentum() {
            0 => &[(0, 1.0)],
            // x -> y, y -> −x, z -> z.
            1 => &[(1, 1.0), (0, -1.0), (2, 1.0)],
            // xy -> −xy, yz -> −xz, z² -> z², xz -> yz, x²−y² -> −(x²−y²).
            2 => &[(0, -1.0), (3, -1.0), (2, 1.0), (1, 1.0), (4, -1.0)],
            l => panic!("no turn for l = {l}"),
        };
        image.extend(map.iter().map(|(k, sign)| (first + k, *sign)));
    }
    let n = image.len();
    let mut out = vec![0.0; n * n];
    for (nu, (to_nu, sign_nu)) in image.iter().enumerate() {
        for (mu, (to_mu, sign_mu)) in image.iter().enumerate() {
            out[to_mu + n * to_nu] = sign_mu * sign_nu * d[mu + n * nu];
        }
    }
    out
}

#[test]
fn both_forms_are_translation_and_rotation_invariant() {
    every_case(|test, key, method| {
        let basis = test.basis().unwrap();
        let [a, _, mean] = densities(nao(test));
        let (turned_a, turned_mean) = (turned_density(&basis, &a), turned_density(&basis, &mean));
        let (here, there) = (pcm(test, method), pcm(&moved(test, quarter_turn), method));
        for nuclei in [true, false] {
            let got = explicit(&here, &a, &mean, nuclei).unwrap();
            let image = explicit(&there, &turned_a, &turned_mean, nuclei).unwrap();
            let scale = largest(got.iter().copied());
            let sums = (0..3).map(|k| got.iter().skip(k).step_by(3).sum::<f64>());
            let shift = largest(sums) / scale;
            let rows = got.as_chunks::<3>().0.iter();
            let turned: Vec<f64> = rows.flat_map(|g| quarter_turn(0, *g)).collect();
            let spin = difference(&turned, &image) / scale;
            println!(
                "{:13} {key:7} nuclei {nuclei:5} translation {shift:.1e}, quarter turn {spin:.1e}",
                test.name
            );
            assert!(shift <= TRANSLATION_BAR, "{} {key}: {shift:e}", test.name);
            assert!(spin <= TURN_BAR, "{} {key}: {spin:e}", test.name);
        }
    });
}

#[test]
fn it_matches_the_casscf_prototypes_at_its_densities() {
    for name in ["water", "formaldehyde"] {
        for (key, method) in &METHODS[..2] {
            let stem = format!("../../casscf/data/gradient/{name}_{key}");
            let golden = reference::read_json(&format!("{stem}.json")).unwrap();
            let atoms = golden["atoms"].as_array().unwrap();
            let test = molecules::load(name).unwrap();
            assert_eq!(test.molecule.atoms().len(), atoms.len());
            let test = moved(&test, |atom, _| {
                [0, 1, 2].map(|k| atoms[atom]["position"][k].as_f64().unwrap())
            });
            let pcm = pcm(&test, *method);

            let densities = reference::read_reference(&format!("{stem}_d")).unwrap();
            let mut densities = densities.data.chunks_exact(nao(&test).pow(2));
            let mean = densities.next().unwrap();
            for (root, want) in golden["roots"].as_array().unwrap().iter().enumerate() {
                // The root's, and its multipliers' orbital and CI shares.
                for (part, want) in want["explicit"].as_array().unwrap().iter().enumerate() {
                    let d = densities.next().unwrap();
                    let got = explicit(&pcm, d, mean, part == 0).unwrap();
                    let error = largest(
                        (0..got.len()).map(|c| got[c] - want[c / 3][c % 3].as_f64().unwrap()),
                    );
                    println!(
                        "{name:13} {key:7} root {root} part {part}: {error:.1e} of {:.1e}",
                        largest(got.iter().copied())
                    );
                    assert!(error <= GOLDEN_BAR, "{name} {key} {root} {part}: {error:e}");
                }
            }
            assert!(densities.next().is_none());
        }
    }
}
