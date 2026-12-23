//! `fb_solvation::gradient` (#5673).
//!
//! - **(a)** At a seeded random symmetric density, every molecule, method
//!   and solvent, against the central difference of `G` at the same fixed
//!   density, the surface rebuilt at each displacement: 1e-7 hartree/bohr.
//!   The difference is `tests/surface_gradient.rs`' five-point one at
//!   1e-4 bohr, for its reasons.
//! - At the converged solvated densities, against
//!   `pyscf.solvent.pcm.PCM.grad`: 1e-7 hartree/bohr.
//! - Translation, and a quarter turn about z, at the seeded density: 1e-10
//!   of the largest element. The quarter turn is in the octahedral group,
//!   which maps a Lebedev rule onto itself, so it is an exact symmetry of
//!   the discretized cavity where a general turn is not.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::energy::Pcm;
use fb_solvation::esp::{aux_set, electronic, nuclear};
use fb_solvation::gradient::solvent_gradient;
use fb_solvation::matrices::{Matrices, Method, Solver};
use fb_solvation::reference;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-10;
const STEP: f64 = 1e-4;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn cases() -> Vec<(String, Method, f64)> {
    let solvents = reference::solvents().unwrap();
    let case = |(key, method): &(&str, Method)| {
        let method = *method;
        let key = (*key).to_owned();
        solvents
            .iter()
            .map(move |s| (format!("{key}_{}", s.name), method, s.epsilon))
            .collect::<Vec<_>>()
    };
    METHODS.iter().flat_map(case).collect()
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

fn seeded_density(nao: usize) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(5673);
    let mut d = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..=mu {
            let x = rng.random_range(-1.0..1.0);
            d[mu + nao * nu] = x;
            d[nu + nao * mu] = x;
        }
    }
    d
}

/// `G` of every case at `d`: `Pcm::term`'s energy, the surface, S, D, A and
/// the potential built once for the six.
fn energies(test: &TestMolecule, d: &[f64], points: usize) -> Vec<f64> {
    let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
    assert_eq!(surface.len(), points, "a displacement moved the kept set");
    let electrons = electronic(&test.basis().unwrap(), &aux_set(&surface), d);
    let nuclei = nuclear(&test.molecule, &surface);
    let v: Vec<f64> = nuclei.iter().zip(&electrons).map(|(n, e)| n + e).collect();
    let matrices = Matrices::new(&surface);
    cases()
        .iter()
        .map(|(_, method, epsilon)| {
            let q = Solver::new(&matrices, *method, *epsilon).solve(&v);
            0.5 * q.iter().zip(&v).map(|(q, v)| q * v).sum::<f64>()
        })
        .collect()
}

fn check_difference(name: &str) {
    let test = molecules::load(name).unwrap();
    let basis = test.basis().unwrap();
    let d = seeded_density(basis.nao_sphe() as usize);
    let options = Options::default();
    let points = Surface::new(&test.molecule, &options).unwrap().len();
    let size = 3 * test.molecule.atoms().len();
    let want: Vec<Vec<f64>> = (0..size)
        .into_par_iter()
        .map(|c| {
            let at = |t: f64| {
                let place = |atom, mut r: [f64; 3]| {
                    if atom == c / 3 {
                        r[c % 3] += t * STEP;
                    }
                    r
                };
                energies(&moved(&test, place), &d, points)
            };
            let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
            (0..p1.len())
                .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * STEP))
                .collect()
        })
        .collect();
    for (i, (case, method, epsilon)) in cases().iter().enumerate() {
        let pcm = Pcm::new(&test.molecule, &basis, *method, *epsilon, &options).unwrap();
        let got = solvent_gradient(&pcm, &d).unwrap();
        let error = largest((0..size).map(|c| got[c] - want[c][i]));
        println!(
            "{name:13} {case:14} {error:.1e} of {:.3}",
            largest(got.iter().copied())
        );
        assert!(error <= BAR, "{name} {case}: {error:e}");
    }
}

#[test]
fn the_gradient_is_the_energys_derivative_water() {
    check_difference("water");
}

#[test]
fn the_gradient_is_the_energys_derivative_formaldehyde() {
    check_difference("formaldehyde");
}

#[test]
fn the_gradient_is_the_energys_derivative_h2s() {
    check_difference("h2s");
}

#[test]
fn the_gradient_at_the_converged_densities_matches_pyscf() {
    for test in molecules::all().unwrap() {
        let golden = reference::read_json(&format!("gradient/{}.json", test.name)).unwrap();
        let basis = test.basis().unwrap();
        for (case, method, epsilon) in cases() {
            let options = Options::default();
            let d = reference::read_reference(&format!("scf/{}_{case}_d", test.name)).unwrap();
            let pcm = Pcm::new(&test.molecule, &basis, method, epsilon, &options).unwrap();
            let got = solvent_gradient(&pcm, &d.data).unwrap();
            let error = largest(
                (0..got.len()).map(|c| got[c] - golden[&case][c / 3][c % 3].as_f64().unwrap()),
            );
            let norm = got.iter().map(|g| g * g).sum::<f64>().sqrt();
            println!("{:13} {case:14} |g| {norm:.6}  {error:.1e}", test.name);
            assert!(error <= BAR, "{} {case}: {error:e}", test.name);
        }
    }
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
fn the_gradient_is_translation_and_rotation_invariant() {
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let d = seeded_density(basis.nao_sphe() as usize);
        let turned = moved(&test, quarter_turn);
        let (turned_basis, turned_d) = (turned.basis().unwrap(), turned_density(&basis, &d));
        for (case, method, epsilon) in cases() {
            let options = Options::default();
            let pcm = Pcm::new(&test.molecule, &basis, method, epsilon, &options).unwrap();
            let got = solvent_gradient(&pcm, &d).unwrap();
            let scale = largest(got.iter().copied());
            let shift = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum::<f64>()));

            let pcm = Pcm::new(&turned.molecule, &turned_basis, method, epsilon, &options).unwrap();
            let image = solvent_gradient(&pcm, &turned_d).unwrap();
            let rows = got.as_chunks::<3>().0.iter();
            let spin = largest(rows.zip(image.as_chunks::<3>().0).flat_map(|(g, t)| {
                let g = quarter_turn(0, *g);
                [0, 1, 2].map(|k| g[k] - t[k])
            }));
            let worst = shift.max(spin) / scale;
            println!(
                "{:13} {case:14} translation {:.1e}, quarter turn {:.1e}",
                test.name,
                shift / scale,
                spin / scale
            );
            assert!(worst <= INVARIANCE_BAR, "{} {case}: {worst:e}", test.name);
        }
    }
}
