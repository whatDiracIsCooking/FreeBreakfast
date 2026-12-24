//! `fb_solvation::stationary` (#6404): the three molecules in vacuum and, in
//! water, in C-PCM and IEF-PCM.
//!
//! - At each committed relaxed geometry, a fresh SCF: the projected gradient
//!   1e-6 hartree/bohr; the translations 0.1 cm⁻¹, in vacuum the rotations
//!   too; the projected wavenumbers against PySCF's Hessian there
//!   (`reference/stationary.py`), 0.1 cm⁻¹.
//! - `relax` from the package's geometries, water in every model and the
//!   others in IEF-PCM, ends at the committed ones: 1e-7 bohr.
//! - Where a point leaves the kept set, on water's way to its minimum, the
//!   gradient is continuous: to 1e-9 hartree/bohr, `relax`'s own bar.
//! - A diatomic's and a linear triatomic's modes in closed form.
//!
//! By hand, `--ignored`: `relaxed_geometries` writes the committed ones and
//! prints the README's tables; `reference/stationary.py` comes after it.

use std::collections::BTreeMap;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::frame::rotations;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::stationary::{
    Cavity, Mode, Model, Relaxed, frequencies, projected_gradient, relax, torque,
};
use fb_solvation::surface::{Options, Surface};
use serde_json::{Value, json};

const GRADIENT_BAR: f64 = 1e-6;
const WAVENUMBER_BAR: f64 = 0.1;
const GEOMETRY_BAR: f64 = 1e-7;
const CONTINUITY_BAR: f64 = 1e-9;

const CASES: [(&str, Option<Method>); 3] = [
    ("vacuum", None),
    ("cpcm", Some(Method::CPcm)),
    ("iefpcm", Some(Method::IefPcm)),
];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `test`'s sets, in water by `method`.
fn model(test: &TestMolecule, method: Option<Method>, options: &Options) -> Model {
    let solvents = reference::solvents().unwrap();
    let epsilon = solvents.iter().find(|s| s.name == "water").unwrap().epsilon;
    Model {
        basis: test.basis_name.clone(),
        aux: test.aux_name.clone(),
        cavity: method.map(|method| Cavity {
            method,
            epsilon,
            options: options.clone(),
        }),
    }
}

fn coordinates(molecule: &Molecule) -> Vec<f64> {
    let positions = molecule.positions().into_iter();
    positions.flat_map(|r| [r.x, r.y, r.z]).collect()
}

fn at(molecule: &Molecule, coordinates: &[f64]) -> Molecule {
    let atoms = molecule.atoms().iter().zip(coordinates.as_chunks::<3>().0);
    let atoms = atoms.map(|(atom, &[x, y, z])| Atom {
        position: Double3 { x, y, z },
        element: atom.element,
    });
    Molecule::new(atoms.collect(), 0, 1)
}

/// The committed relaxed geometry.
fn committed(test: &TestMolecule, case: &str) -> Molecule {
    let table = reference::read_json("stationary/geometries.json").unwrap();
    let rows = table[&test.name][case].as_array().unwrap().iter();
    let r: Vec<f64> = rows
        .flat_map(|row| [0, 1, 2].map(|k| row[k].as_f64().unwrap()))
        .collect();
    at(&test.molecule, &r)
}

fn wavenumbers(modes: &[Mode]) -> Vec<f64> {
    modes.iter().map(|m| m.wavenumber).collect()
}

/// The translations of a full list of modes, and its rotations.
fn rigid(modes: &[Mode]) -> [Vec<f64>; 2] {
    let mut rest: Vec<Mode> = modes.to_vec();
    rest.retain(|m| m.translation + m.rotation > 0.5);
    let (first, second): (Vec<Mode>, Vec<Mode>) =
        rest.iter().partition(|m| m.translation > m.rotation);
    [first, second].map(|modes| wavenumbers(&modes))
}

fn check(name: &str) {
    let test = molecules::load(name).unwrap();
    let golden = reference::read_json("stationary/frequencies.json").unwrap();
    for (case, method) in CASES {
        let molecule = committed(&test, case);
        let got = model(&test, method, &Options::default())
            .evaluate(&molecule)
            .unwrap();
        let gradient = largest(projected_gradient(&molecule, &got.gradient));
        let masses = molecule.masses();
        let all = frequencies(&molecule, &got.hessian, &masses, false).unwrap();
        let [translations, rotations] = rigid(&all);
        assert_eq!([translations.len(), rotations.len()], [3, 3]);
        let modes = frequencies(&molecule, &got.hessian, &masses, true).unwrap();
        let want = golden[name][case].as_array().unwrap();
        assert_eq!(modes.len(), want.len());
        let pyscf = largest(
            modes
                .iter()
                .zip(want)
                .map(|(m, w)| m.wavenumber - w.as_f64().unwrap()),
        );
        let (translation, rotation) = (largest(translations), largest(rotations));
        println!(
            "{name:13} {case:7} projected gradient {gradient:.1e}  translations \
             {translation:.1e}  rotations {rotation:.1e}  PySCF {pyscf:.1e} cm⁻¹"
        );
        assert!(gradient <= GRADIENT_BAR, "{name} {case}: {gradient:e}");
        assert!(
            translation <= WAVENUMBER_BAR,
            "{name} {case}: {translation}"
        );
        assert!(pyscf <= WAVENUMBER_BAR, "{name} {case}: PySCF {pyscf}");
        if method.is_none() {
            assert!(rotation <= WAVENUMBER_BAR, "{name}: {rotation}");
        }
    }
}

#[test]
fn the_relaxed_point_and_its_frequencies_water() {
    check("water");
}

#[test]
fn the_relaxed_point_and_its_frequencies_formaldehyde() {
    check("formaldehyde");
}

#[test]
fn the_relaxed_point_and_its_frequencies_h2s() {
    check("h2s");
}

#[test]
fn relax_ends_at_the_committed_geometries() {
    let cases = CASES.map(|(case, method)| ("water", case, method));
    let ief = Some(Method::IefPcm);
    let others = [("formaldehyde", "iefpcm", ief), ("h2s", "iefpcm", ief)];
    for (name, case, method) in cases.into_iter().chain(others) {
        let test = molecules::load(name).unwrap();
        let model = model(&test, method, &Options::default());
        let relaxed = relax(&test.molecule, &model).unwrap();
        let want = coordinates(&committed(&test, case));
        let got = coordinates(&relaxed.molecule);
        let error = largest(got.iter().zip(want).map(|(a, b)| a - b));
        println!("{name:13} {case:7} {error:.1e} bohr, {}", path(&relaxed));
        assert!(error <= GEOMETRY_BAR, "{name} {case}: {error:e}");
    }
}

/// The gradients and the kept counts on the way.
fn path(relaxed: &Relaxed) -> String {
    let steps = relaxed.steps.iter();
    let steps: Vec<String> = steps
        .map(|s| format!("{:.0e} ({})", s.gradient, s.points))
        .collect();
    steps.join(", ")
}

#[test]
fn the_gradient_is_continuous_where_a_point_leaves_the_kept_set() {
    let test = molecules::load("water").unwrap();
    let options = Options::default();
    let ends = [
        coordinates(&test.molecule),
        coordinates(&committed(&test, "cpcm")),
    ];
    let there = |t: f64| {
        let pairs = ends[0].iter().zip(&ends[1]);
        let r: Vec<f64> = pairs.map(|(a, b)| a + t * (b - a)).collect();
        at(&test.molecule, &r)
    };
    let kept = |t: f64| Surface::new(&there(t), &options).unwrap().len();
    let (mut before, mut after) = (0.0, 1.0);
    let first = kept(before);
    assert_ne!(first, kept(after), "the kept set is the same at both ends");
    while after - before > 1e-13 {
        let middle = 0.5 * (before + after);
        if kept(middle) == first {
            before = middle;
        } else {
            after = middle;
        }
    }
    let model = model(&test, Some(Method::CPcm), &options);
    let [a, b] = [before, after].map(|t| model.evaluate(&there(t)).unwrap());
    let jump = |a: &[f64], b: &[f64]| largest(a.iter().zip(b).map(|(a, b)| a - b));
    let gradient = jump(&a.gradient, &b.gradient);
    println!(
        "{} to {} points: energy {:.1e}, gradient {gradient:.1e}, Hessian {:.1e}",
        a.points,
        b.points,
        a.energy - b.energy,
        jump(&a.hessian, &b.hessian)
    );
    assert_ne!(a.points, b.points);
    assert!(gradient <= CONTINUITY_BAR, "{gradient:e}");
}

/// Springs between neighbours of a row, 0.3 hartree/bohr² along it, and
/// nothing across: the stretches in closed form, and the count.
#[test]
fn a_linear_molecule_keeps_one_mode_more() {
    let row = |elements: &[Element]| {
        // Along a direction off every axis.
        let atoms = elements
            .iter()
            .zip([0.0, 2.0, 4.0])
            .map(|(element, d)| Atom {
                position: Double3 {
                    x: 0.5 + d * 2.0 / 7.0,
                    y: d * 3.0 / 7.0,
                    z: d * 6.0 / 7.0,
                },
                element: *element,
            });
        Molecule::new(atoms.collect(), 0, 1)
    };
    let spring = 0.3;
    let hessian = |atoms: usize| {
        let u = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
        let size = 3 * atoms;
        let mut h = vec![0.0; size * size];
        for bond in 1..atoms {
            for (a, b, sign) in [
                (bond, bond, 1.0),
                (bond - 1, bond - 1, 1.0),
                (bond, bond - 1, -1.0),
                (bond - 1, bond, -1.0),
            ] {
                for k in 0..3 {
                    for l in 0..3 {
                        h[(3 * a + k) * size + 3 * b + l] += sign * spring * u[k] * u[l];
                    }
                }
            }
        }
        h
    };
    let wave = |inverse_mass: f64| {
        (spring * inverse_mass / ELECTRON_MASSES_PER_DALTON).sqrt() * WAVENUMBERS_PER_HARTREE
    };
    let check = |elements: &[Element], want: &[f64]| {
        let molecule = row(elements);
        let modes = frequencies(
            &molecule,
            &hessian(elements.len()),
            &molecule.masses(),
            true,
        )
        .unwrap();
        let got = wavenumbers(&modes);
        assert_eq!(got.len(), want.len());
        // The bends have no spring: a root of rounding.
        assert!(
            largest(got.iter().zip(want).map(|(a, b)| a - b)) <= 1e-2,
            "{got:?}"
        );
    };
    let [h, c, o] = [1.007_825_032_23, 12.0, 15.994_914_619_57];
    check(&[Element::C, Element::O], &[wave(1.0 / c + 1.0 / o)]);
    check(
        &[Element::O, Element::C, Element::O],
        &[0.0, 0.0, wave(1.0 / o), wave(1.0 / o + 2.0 / c)],
    );
    check(&[Element::H, Element::H], &[wave(2.0 / h)]);
}

/// A molecule's bonds to its first atom, angstrom, and the angles there.
fn shape(molecule: &Molecule) -> String {
    let r = molecule.positions();
    let arm = |i: usize| [r[i].x - r[0].x, r[i].y - r[0].y, r[i].z - r[0].z];
    let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
    let length = |i: usize| dot(arm(i), arm(i)).sqrt();
    let mut out = String::new();
    for i in 1..r.len() {
        out += &format!(" {:.4}", length(i) * 0.529_177_210_903);
    }
    for i in 1..r.len() {
        for j in 1..i {
            let cosine = dot(arm(i), arm(j)) / (length(i) * length(j));
            out += &format!(" {:.2}°", cosine.acos().to_degrees());
        }
    }
    out
}

fn list(x: &[f64], digits: usize) -> String {
    let x: Vec<String> = x.iter().map(|x| format!("{x:.digits$}")).collect();
    x.join(" ")
}

/// [`relaxed_geometries`]' line of one run, and its wavenumbers.
fn report(label: &str, relaxed: &Relaxed) -> Vec<f64> {
    let (molecule, got) = (&relaxed.molecule, &relaxed.evaluation);
    let masses = molecule.masses();
    let all = frequencies(molecule, &got.hessian, &masses, false).unwrap();
    let modes = wavenumbers(&frequencies(molecule, &got.hessian, &masses, true).unwrap());
    let mut internal = all.clone();
    internal.retain(|m| m.translation + m.rotation < 0.5);
    let moved: Vec<f64> = internal
        .iter()
        .zip(&modes)
        .map(|(a, b)| a.wavenumber - b)
        .collect();
    let [_, rotations] = rigid(&all);
    println!(
        "{label:28} {} points  E {:.8} {}\n    ν {}\n    torque {:.1e}  rotations {}  \
         projecting moves {:.1e}\n    {}",
        got.points,
        got.energy,
        shape(molecule),
        list(&modes, 2),
        largest(torque(molecule, &got.gradient)),
        list(&rotations, 1),
        largest(moved),
        path(relaxed),
    );
    modes
}

#[test]
#[ignore = "by hand, in some 11 min: writes geometries.json, prints the README's tables"]
fn relaxed_geometries() {
    let mut table: BTreeMap<String, BTreeMap<&str, Value>> = BTreeMap::new();
    for test in molecules::all().unwrap() {
        for (case, method) in CASES {
            let counts: &[usize] = if method.is_some() {
                &[302, 110, 590]
            } else {
                &[302]
            };
            for &points_per_sphere in counts {
                let options = Options {
                    points_per_sphere,
                    ..Options::default()
                };
                let relaxed = relax(&test.molecule, &model(&test, method, &options)).unwrap();
                let label = format!("{} {case} {points_per_sphere}", test.name);
                let modes = report(&label, &relaxed);
                if points_per_sphere == 302 {
                    let r = coordinates(&relaxed.molecule);
                    let rows = json!(r.as_chunks::<3>().0);
                    table
                        .entry(test.name.clone())
                        .or_default()
                        .insert(case, rows);
                }
                // The same molecule in other frames: turned, that is.
                if case != "iefpcm" || points_per_sphere == 590 {
                    continue;
                }
                let mut spread: Vec<[f64; 2]> = modes.iter().map(|m| [*m; 2]).collect();
                for frame in rotations(4, 6404) {
                    let options = Options {
                        frame,
                        ..options.clone()
                    };
                    let turned = relax(&relaxed.molecule, &model(&test, method, &options));
                    let modes = report(&format!("  {label}, turned"), &turned.unwrap());
                    for (s, m) in spread.iter_mut().zip(modes) {
                        *s = [s[0].min(m), s[1].max(m)];
                    }
                }
                let ranges: Vec<f64> = spread.iter().map(|s| s[1] - s[0]).collect();
                println!("  {label}: ranges over the frames {}", list(&ranges, 2));
            }
        }
    }
    let path = reference::reference_dir().join("stationary/geometries.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let text = serde_json::to_string_pretty(&table).unwrap();
    std::fs::write(path, text + "\n").unwrap();
}
