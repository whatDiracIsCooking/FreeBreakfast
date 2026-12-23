//! `fb_solvation::surface` (#5666) against `pyscf.solvent.pcm`'s
//! `gen_surface`, point by point in its order, at 302 and at 50 points a
//! sphere.
//!
//! The bar is 1e-12, relative: each quantity is a closed form in the
//! geometry. Coordinates and normals are held to it of the column's largest
//! element, `F`, the areas, the widths and the radii element by element.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_host_scf::molecules;
use fb_solvation::reference;
use fb_solvation::surface::{Options, Surface};

const BAR: f64 = 1e-12;

fn largest(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(0.0, |m, x| m.max(x.abs()))
}

#[test]
fn the_surface_matches_pyscf_point_by_point() {
    let summary = reference::read_json("harness.json").unwrap();
    for test in molecules::all().unwrap() {
        for points_per_sphere in [302, 50] {
            let options = Options {
                points_per_sphere,
                ..Options::default()
            };
            let got = Surface::new(&test.molecule, &options).unwrap();
            let want =
                reference::read_reference(&format!("surface/{}_{points_per_sphere}", test.name))
                    .unwrap();
            let n = got.len();
            assert_eq!(want.shape, [n, 11], "{}: the kept count", test.name);
            let column = |c: usize| &want.data[c * n..(c + 1) * n];
            let error = |c: usize, x: &dyn Fn(usize) -> f64| {
                largest((0..n).map(|p| x(p) - column(c)[p])) / largest(column(c).iter().copied())
            };
            let mut worst = 0.0_f64;
            for k in 0..3 {
                worst = worst.max(error(k, &|p| got.points[p][k]));
                worst = worst.max(error(3 + k, &|p| got.normals[p][k]));
            }
            let each =
                |c: usize, x: &[f64]| largest((0..n).map(|p| (x[p] - column(c)[p]) / column(c)[p]));
            for (c, x) in [
                (6, &got.switching),
                (7, &got.areas),
                (8, &got.zetas),
                (9, &got.radii),
            ] {
                worst = worst.max(each(c, x));
            }
            #[expect(clippy::cast_precision_loss, reason = "an atom index")]
            let owned = (0..n).all(|p| got.owners[p] as f64 == column(10)[p]);
            assert!(owned, "{}: the owners", test.name);
            let area: f64 = got.areas.iter().sum();
            println!(
                "{:13} {points_per_sphere:3}: {n:3} points, area {area:.6}, error {worst:.1e}, \
                 smallest F {:.1e}",
                test.name,
                got.switching.iter().fold(1.0_f64, |m, f| m.min(*f)),
            );
            assert!(worst <= BAR, "{}: {worst:e}", test.name);
            if points_per_sphere == 302 {
                let entry = &summary[&test.name];
                assert_eq!(entry["points"].as_u64(), Some(n as u64));
                let total = entry["area"].as_f64().unwrap();
                assert!((area - total).abs() <= BAR * total);
            }
        }
    }
}

#[test]
fn a_cavity_pyscf_has_no_radius_or_width_for_is_refused() {
    let atom = |element| Atom {
        position: Double3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        element,
    };
    let iron = Molecule::new(vec![atom(Element::from_symbol("Fe"))], 0, 1);
    assert!(Surface::new(&iron, &Options::default()).is_err());
    let neon = Molecule::new(vec![atom(Element::from_symbol("Ne"))], 0, 1);
    for (points_per_sphere, carried) in [(302, true), (74, false), (300, false)] {
        let options = Options {
            points_per_sphere,
            ..Options::default()
        };
        assert_eq!(Surface::new(&neon, &options).is_ok(), carried);
    }
}
