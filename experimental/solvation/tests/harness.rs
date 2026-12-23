//! The reference harness (#5665): the solvents and each molecule's surface
//! summary are readable and are the milestone's set; the kept counts at
//! gly5 and gly10; and `Options::radii` (#5896). The surface itself is
//! `tests/surface.rs`'s.

use std::path::Path;

use fb_basis::molecule::Molecule;
use fb_host_scf::molecules;
use fb_solvation::reference;
use fb_solvation::surface::{Options, Surface};

#[test]
fn the_references_are_the_milestone_set() {
    let solvents = reference::solvents().unwrap();
    let listed: Vec<(&str, f64)> = solvents
        .iter()
        .map(|s| (s.name.as_str(), s.epsilon))
        .collect();
    assert_eq!(listed, [("water", 78.3553), ("toluene", 2.3741)]);

    let table = reference::read_json("harness.json").unwrap();
    for test in molecules::all().unwrap() {
        let entry = &table[&test.name];
        let points = entry["points"].as_u64().unwrap();
        let area = entry["area"].as_f64().unwrap();
        println!("{:13} {points} points, {area:.6} bohr²", test.name);
        // 302 points a sphere, some of them inside another sphere.
        assert!(points > 302 && points < 302 * u64::from(test.molecule.natoms()));
        assert!(area > 0.0);
    }
}

#[test]
fn the_kept_counts_at_scale_match_pyscf() {
    let table = reference::read_json("harness.json").unwrap();
    for name in ["gly5", "gly10"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/data")
            .join(format!("{name}.xyz"));
        let molecule = fb_io::xyz::read_xyz(&path, 0, 1).unwrap();
        for points_per_sphere in [110, 194, 302] {
            let options = Options {
                points_per_sphere,
                ..Options::default()
            };
            let kept = Surface::new(&molecule, &options).unwrap().len();
            let want = table["at_scale"][name][points_per_sphere.to_string()].as_u64();
            println!("{name:5} {points_per_sphere}: {kept} points");
            assert_eq!(Some(kept as u64), want, "{name} at {points_per_sphere}");
        }
    }
}

/// The largest element-by-element difference of two surfaces' arrays,
/// relative; the points' and the normals' to 1 bohr.
fn difference(a: &Surface, b: &Surface) -> f64 {
    assert_eq!(a.owners, b.owners);
    let relative = |x: &[f64], y: &[f64]| {
        let each = x.iter().zip(y).map(|(x, y)| ((x - y) / y).abs());
        each.fold(0.0, f64::max)
    };
    let absolute = |x: &[[f64; 3]], y: &[[f64; 3]]| {
        let each = x.as_flattened().iter().zip(y.as_flattened());
        each.map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    };
    [
        absolute(&a.points, &b.points),
        absolute(&a.normals, &b.normals),
        relative(&a.switching, &b.switching),
        relative(&a.areas, &b.areas),
        relative(&a.zetas, &b.zetas),
        relative(&a.radii, &b.radii),
    ]
    .into_iter()
    .fold(0.0, f64::max)
}

#[test]
fn given_radii_replace_the_scaled_table() {
    let atom_radii = |molecule: &Molecule, surface: &Surface| -> Vec<f64> {
        (0..molecule.atoms().len())
            .map(|atom| surface.radii[surface.owners.iter().position(|o| *o == atom).unwrap()])
            .collect()
    };
    for test in molecules::all().unwrap() {
        let default = Surface::new(&test.molecule, &Options::default()).unwrap();
        let radii = atom_radii(&test.molecule, &default);
        // The default table's radii, then twice them against twice the scale;
        // the scale beside given radii is read by nothing.
        for (factor, scale) in [(1.0, 1.2), (2.0, 2.4)] {
            let table = Options {
                scale,
                ..Options::default()
            };
            let given = Options {
                radii: Some(radii.iter().map(|r| factor * r).collect()),
                ..Options::default()
            };
            let want = Surface::new(&test.molecule, &table).unwrap();
            let got = Surface::new(&test.molecule, &given).unwrap();
            let error = difference(&got, &want);
            println!("{:13} radii times {factor}: {error:.1e}", test.name);
            assert!(error <= 1e-15, "{}: {error:e}", test.name);
        }
    }
}
