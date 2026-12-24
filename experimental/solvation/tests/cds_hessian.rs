//! `fb_solvation::cds_hessian` (#6398), in both solvents: the three
//! molecules, each at three seeded displacements of up to 0.2 bohr a
//! coordinate, and fifteen of `tests/cds.rs`' sixteen clusters, which hold all
//! eleven elements the tensions name and open every bond switch; the last has
//! a pair on the brink of touching.
//!
//! - **(a)** Against the five-point difference of
//!   `cds_gradient::free_energy_gradient` at 1e-4 bohr: 1e-7 hartree/bohr².
//! - **(c)** Symmetric as it stands: 1e-12; its sums over the atoms zero:
//!   1e-10; and times an infinitesimal turn, the turned gradient: 1e-10.
//! - Where two accessible spheres touch, and where three meet in a point, an
//!   error that names them; past the stated distance, and where another
//!   sphere covers the place, the difference's matrix again.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_host_scf::molecules;
use fb_integrals_host::df_hessian::{sum_rule, symmetrize};
use fb_solvation::cds_gradient::free_energy_gradient;
use fb_solvation::cds_hessian::free_energy_hessian;
use fb_solvation::reference;
use fb_solvation::smd::{self, Solvent};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

const BAR: f64 = 1e-7;
const SYMMETRY_BAR: f64 = 1e-12;
const INVARIANCE_BAR: f64 = 1e-10;
const STEP: f64 = 1e-4;
const SEED: u64 = 6398;
/// The cluster whose atoms 2 and 14 are within 1e-3 Å of a contact.
const TOUCHING: usize = 14;

/// The routine's bohr, angstrom.
const BOHR: f64 = 0.529_177_249_24;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn atom(element: Element, [x, y, z]: [f64; 3]) -> Atom {
    Atom {
        position: Double3 { x, y, z },
        element,
    }
}

fn positions(molecule: &Molecule) -> Vec<f64> {
    let atoms = molecule.atoms().iter();
    atoms
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

/// `molecule` with each coordinate `3 A + k` moved by `by`'s.
fn moved(molecule: &Molecule, by: &[f64]) -> Molecule {
    let there: Vec<f64> = positions(molecule)
        .iter()
        .zip(by)
        .map(|(r, by)| r + by)
        .collect();
    let atoms = molecule.atoms().iter().zip(there.as_chunks::<3>().0);
    Molecule::new(atoms.map(|(a, r)| atom(a.element, *r)).collect(), 0, 1)
}

/// The five-point difference of the gradient at `step`, bohr.
fn difference(molecule: &Molecule, solvent: &Solvent, step: f64) -> Vec<f64> {
    let size = 3 * molecule.atoms().len();
    let mut out = Vec::new();
    for c in 0..size {
        let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| {
            let mut by = vec![0.0; size];
            by[c] = t * step;
            free_energy_gradient(&moved(molecule, &by), solvent).unwrap()
        });
        out.extend((0..size).map(|r| (8.0 * (p1[r] - m1[r]) - (p2[r] - m2[r])) / (12.0 * step)));
    }
    out
}

fn error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    largest(got.iter().zip(want).map(|(a, b)| a - b))
}

/// `tests/cds.rs`' clusters.
fn clusters() -> Vec<Molecule> {
    let table = reference::read_json("cds/clusters.json").unwrap();
    let table = table["clusters"].as_array().unwrap().iter();
    let molecule = |cluster: &Value| {
        let atoms = cluster["atoms"].as_array().unwrap().iter().map(|entry| {
            let r = [0, 1, 2].map(|k| entry[1][k].as_f64().unwrap());
            atom(Element::from_symbol(entry[0].as_str().unwrap()), r)
        });
        Molecule::new(atoms.collect(), 0, 1)
    };
    table.map(molecule).collect()
}

fn cases() -> Vec<(String, Molecule)> {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut cases = Vec::new();
    for test in molecules::all().unwrap() {
        for i in 0..3 {
            let size = 3 * test.molecule.atoms().len();
            let by: Vec<f64> = (0..size).map(|_| rng.random_range(-0.2..0.2)).collect();
            cases.push((format!("{} {i}", test.name), moved(&test.molecule, &by)));
        }
    }
    for (i, cluster) in clusters().into_iter().enumerate() {
        if i != TOUCHING {
            cases.push((format!("cluster {i}"), cluster));
        }
    }
    cases
}

/// The largest distance of `molecule`'s Hessian from the difference, and its
/// matrix.
fn matched(name: &str, molecule: &Molecule, solvent: &Solvent) -> (f64, Vec<f64>) {
    let h = free_energy_hessian(molecule, solvent).unwrap();
    let error = error(&h, &difference(molecule, solvent, STEP));
    assert!(error <= BAR, "{name} in {}: {error:e}", solvent.name);
    (error, h)
}

#[test]
fn the_hessian_is_the_gradients_derivative_symmetric_and_invariant() {
    for (name, molecule) in cases() {
        let (r, size) = (positions(&molecule), 3 * molecule.atoms().len());
        for solvent in smd::solvents().unwrap() {
            let (error, h) = matched(&name, &molecule, &solvent);
            let skew = symmetrize(&mut h.clone(), size);
            let shift = sum_rule(&h, size);
            // H (ω × R) = ω × g, about each axis.
            let g = free_energy_gradient(&molecule, &solvent).unwrap();
            let turn = |v: &[f64], axis: usize| -> Vec<f64> {
                let (l, m) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut out = vec![0.0; v.len()];
                for (out, v) in out.chunks_exact_mut(3).zip(v.chunks_exact(3)) {
                    (out[l], out[m]) = (-v[m], v[l]);
                }
                out
            };
            let spin = largest((0..3).flat_map(|axis| {
                let (by, want) = (turn(&r, axis), turn(&g, axis));
                let rows = h.chunks_exact(size);
                let got = rows.map(|row| row.iter().zip(&by).map(|(h, r)| h * r).sum::<f64>());
                got.zip(want).map(|(a, b)| a - b).collect::<Vec<_>>()
            }));
            println!(
                "{name:14} {:8} |H|∞ {:.2e}  difference {error:.1e}  asymmetry {skew:.1e}  \
                 translation {shift:.1e}  turn {spin:.1e}",
                solvent.name,
                largest(h.iter().copied())
            );
            assert!(skew <= SYMMETRY_BAR, "{name}: asymmetry {skew:e}");
            assert!(shift <= INVARIANCE_BAR, "{name}: translation {shift:e}");
            assert!(spin <= INVARIANCE_BAR, "{name}: turn {spin:e}");
        }
    }
}

/// `atoms`, their positions in angstrom.
fn angstrom(atoms: &[(Element, [f64; 3])]) -> Molecule {
    let atoms = atoms.iter().map(|(e, r)| atom(*e, r.map(|x| x / BOHR)));
    Molecule::new(atoms.collect(), 0, 1)
}

/// The error of `molecule`, which holds all of `says`.
fn refused(molecule: &Molecule, says: &[&str]) {
    for solvent in smd::solvents().unwrap() {
        let error = free_energy_hessian(molecule, &solvent).unwrap_err();
        let error = error.to_string();
        println!("{error}");
        for word in says {
            assert!(error.contains(word), "{error}: no {word}");
        }
    }
}

fn answered(name: &str, molecule: &Molecule) {
    for solvent in smd::solvents().unwrap() {
        let (error, h) = matched(name, molecule, &solvent);
        let size = largest(h);
        println!(
            "{name}: {} |H|∞ {size:.2e}, difference {error:.1e}",
            solvent.name
        );
    }
}

/// The accessible radii, angstrom: the routine's are single-precision.
fn accessible(vdw: f32) -> f64 {
    f64::from(vdw) + 0.4
}

/// Angstrom, off a contact; [`free_energy_hessian`] refuses within 1e-3.
const INSIDE: f64 = 5e-4;
const OUTSIDE: f64 = 2e-3;

#[test]
fn a_pair_at_the_touching_distance_is_refused_unless_it_is_covered() {
    let (c, i, h) = (accessible(1.70), accessible(1.98), accessible(1.20));
    let far = (Element::O, [9.0, 0.0, 0.0]);
    // A direction off every axis.
    let along = |d: f64| [2.0, -3.0, 6.0].map(|x| x / 7.0 * d);
    for (pair, touch) in [
        ([Element::C, Element::C], 2.0 * c),
        ([Element::I, Element::H], i - h),
    ] {
        let at = |d: f64| angstrom(&[far, (pair[0], [0.0; 3]), (pair[1], along(d))]);
        let names = [
            format!("{} 1", pair[0].symbol()),
            format!("{} 2", pair[1].symbol()),
        ];
        for off in [0.0, INSIDE, -INSIDE] {
            refused(&at(touch + off), &[&names[0], &names[1], "touch"]);
        }
        for off in [OUTSIDE, -OUTSIDE] {
            answered("off a contact", &at(touch + off));
        }
    }
    let midpoint = (Element::O, along(c));
    let bridged = [
        (Element::C, [0.0; 3]),
        (Element::C, along(2.0 * c)),
        midpoint,
    ];
    answered("a covered contact", &angstrom(&bridged));
    refused(&clusters()[TOUCHING], &["N 2", "C 14", "touch"]);
}

#[test]
fn three_spheres_that_meet_in_a_point_are_refused_unless_it_is_covered() {
    // Three carbons about the point, `r` from it.
    let c = accessible(1.70);
    let ring = |r: f64| {
        [0.0_f64, 1.0, 2.0].map(|k| {
            let (sin, cos) = (k * std::f64::consts::TAU / 3.0 + 0.3).sin_cos();
            (Element::C, [r * cos, r * sin, 0.0])
        })
    };
    // Its two circles' gap on a sphere is 3.5 times as wide.
    for off in [0.0, 0.5 * INSIDE, -0.5 * INSIDE] {
        refused(
            &angstrom(&ring(c + off)),
            &["C 0", "C 1", "C 2", "one point"],
        );
    }
    for off in [OUTSIDE, -OUTSIDE] {
        answered("off a point", &angstrom(&ring(c + off)));
    }
    let mut capped = ring(c).to_vec();
    capped.push((Element::O, [0.0, 0.0, 0.5]));
    answered("a covered point", &angstrom(&capped));
    // The two points where they meet 0.03 Å above and below the plane, a
    // fourth covering the plane but not the upper: refused by that vertex.
    let mut half = ring(c - 0.5 * INSIDE).to_vec();
    half.push((Element::O, [0.0, 0.0, 0.01 - accessible(1.52)]));
    refused(&angstrom(&half), &["C 0", "C 1", "C 2", "one point"]);
    half[3].1[2] += 0.04;
    answered("two covered points", &angstrom(&half));

    // Four about a vertex, on one side of it: no two meet it alone.
    let corner = |x: f64, y: f64| (Element::C, [x, y, -0.5].map(|x| x * c / 1.5));
    let four = [
        corner(1.0, 1.0),
        corner(-1.0, 1.0),
        corner(-1.0, -1.0),
        corner(1.0, -1.0),
    ];
    refused(
        &angstrom(&four),
        &["C 0", "C 1", "C 2", "C 3", "share a point"],
    );
}
