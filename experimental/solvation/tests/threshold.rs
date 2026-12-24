//! What a point costs where it leaves the kept set (#5909), on gly5 at 302
//! points a sphere, C-PCM and IEF-PCM in water; no module of its own.
//!
//! The kept point of the smallest `w F` is 3e6 times over the threshold, so
//! the atom whose sphere it is deepest in is moved towards it until
//! `w F = 1e-16`, 7e-4 bohr on. The two sides of the drop
//! are neighbouring floating-point displacements, so what `G` changes by
//! between them is the drop and rounding.
//!
//! The potential is fixed by the geometry, of the size a neutral solute's
//! is: the nuclei's, and on each atom a monopole that screens its nucleus to
//! a seeded charge and a seeded dipole, all moving with their atoms. Bare
//! nuclei would make `G` hundreds of hartree, with no 1e-12 left in it.
//!
//! The bars: the jump of `G` 1e-12 hartree and of its derivative 1e-8
//! hartree/bohr, the README's bounds `v² F` and `v² ∂F` with a margin; the
//! derivative against the five-point difference of `G` at 1e-4 bohr on
//! either side, 1e-7, `surface_gradient`'s.

use std::f64::consts::PI;
use std::path::Path;

use fb_basis::molecule::atom::Atom;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::types::Double3;
use fb_solvation::matrices::{Matrices, Method, Solver};
use fb_solvation::surface::{Options, Surface};
use fb_solvation::surface_gradient::SurfaceGradient;
use libm::erf;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const ENERGY_BAR: f64 = 1e-12;
const SLOPE_BAR: f64 = 1e-8;
const DIFFERENCE_BAR: f64 = 1e-7;
const STEP: f64 = 1e-4;
const EPSILON: f64 = 78.3553;
const METHODS: [Method; 2] = [Method::CPcm, Method::IefPcm];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| a[k] - b[k])
}

fn position(atom: &Atom) -> [f64; 3] {
    [atom.position.x, atom.position.y, atom.position.z]
}

/// gly5 with one atom moving along a line, and its multipoles.
struct Line {
    molecule: Molecule,
    atom: usize,
    /// The unit vector it moves along.
    along: [f64; 3],
    /// Each atom's net charge and dipole.
    multipoles: Vec<(f64, [f64; 3])>,
}

impl Line {
    fn at(&self, t: f64) -> Molecule {
        let atoms = self.molecule.atoms().iter().enumerate().map(|(i, a)| {
            let by = if i == self.atom { t } else { 0.0 };
            let [x, y, z] = [0, 1, 2].map(|k| position(a)[k] + by * self.along[k]);
            Atom {
                position: Double3 { x, y, z },
                element: a.element,
            }
        });
        Molecule::new(atoms.collect(), 0, 1)
    }

    fn surface(&self, t: f64) -> Surface {
        Surface::new(&self.at(t), &Options::default()).unwrap()
    }

    /// The potential at every point, and its derivative along the line.
    fn potential(&self, t: f64, surface: &Surface) -> (Vec<f64>, Vec<f64>) {
        let molecule = self.at(t);
        let points = surface.points.iter().zip(&surface.zetas);
        points
            .zip(&surface.owners)
            .map(|((point, zeta), owner)| {
                let (mut v, mut slope) = (0.0, 0.0);
                for (i, (atom, (charge, dipole))) in
                    molecule.atoms().iter().zip(&self.multipoles).enumerate()
                {
                    let d = minus(*point, position(atom));
                    let r = dot(&d, &d).sqrt();
                    let nucleus = f64::from(nuclear_charge(atom));
                    // The monopole −Z + charge screens the nucleus.
                    let net = nucleus + (charge - nucleus);
                    let (smeared, m) = (erf(zeta * r), dot(&d, dipole));
                    v += net * smeared / r + m / r.powi(3);
                    // ∂d/∂t is the line where the point moves and the atom
                    // does not, and the negative in the other case.
                    let sign = f64::from(u8::from(*owner == self.atom))
                        - f64::from(u8::from(i == self.atom));
                    let gauss = 2.0 / PI.sqrt() * zeta * r * (-(zeta * r).powi(2)).exp();
                    let radial = net * (gauss - smeared) / r.powi(3) - 3.0 * m / r.powi(5);
                    let gradient = [0, 1, 2].map(|k| radial * d[k] + dipole[k] / r.powi(3));
                    slope += sign * dot(&gradient, &self.along);
                }
                (v, slope)
            })
            .unzip()
    }
}

/// `G` at a displacement, its derivative along the line where asked, and the
/// charges.
struct Side {
    energy: f64,
    slope: f64,
    charges: Vec<f64>,
}

/// Both methods at `t`.
fn sides(line: &Line, t: f64, with_slope: bool) -> [Side; 2] {
    let (molecule, surface) = (line.at(t), line.surface(t));
    let (v, dv) = line.potential(t, &surface);
    let m = Matrices::new(&surface);
    let g = SurfaceGradient::new(&molecule, &surface, &Options::default()).unwrap();
    METHODS.map(|method| {
        let solver = Solver::new(&m, method, EPSILON);
        let q = solver.solve(&v);
        let mut slope = 0.0;
        if with_slope {
            // ∂G = q_sym · ∂v + ½ (pᵀ ∂R v − pᵀ ∂K q).
            let (p, transposed) = (solver.adjoint(&v), solver.solve_transpose(&v));
            let (k, r) = (
                g.k(&m, method, EPSILON, &p, &q),
                g.r(&m, method, EPSILON, &p, &v),
            );
            let surface: Vec<f64> = r.iter().zip(&k).map(|(r, k)| 0.5 * (r - k)).collect();
            slope = 0.5 * (dot(&q, &dv) + dot(&transposed, &dv))
                + dot(&surface[3 * line.atom..3 * line.atom + 3], &line.along);
        }
        Side {
            energy: 0.5 * dot(&q, &v),
            slope,
            charges: q,
        }
    })
}

/// `w_P F_P`, the threshold's own number, from the area.
fn kept_weight(surface: &Surface, p: usize) -> f64 {
    surface.areas[p] / surface.radii[p].powi(2)
}

/// The kept point of the smallest `w F`.
fn smallest(surface: &Surface) -> usize {
    (0..surface.len())
        .min_by(|p, q| kept_weight(surface, *p).total_cmp(&kept_weight(surface, *q)))
        .unwrap()
}

/// The line, and the neighbouring displacements on it with the point kept
/// and with it dropped.
struct Drop {
    line: Line,
    point: [f64; 3],
    kept: f64,
    dropped: f64,
}

fn drop_on_gly5() -> Drop {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/gly5.xyz");
    let molecule = fb_io::xyz::read_xyz(&path, 0, 1).unwrap();
    let start = Surface::new(&molecule, &Options::default()).unwrap();
    let edge = smallest(&start);
    let (point, owner) = (start.points[edge], start.owners[edge]);
    // The atom whose sphere the point is deepest in, by its own radius.
    let depth = |atom: usize| {
        let radius = start.radii[start.owners.iter().position(|o| *o == atom).unwrap()];
        let d = minus(point, position(&molecule.atoms()[atom]));
        dot(&d, &d).sqrt() / radius
    };
    let atom = (0..molecule.atoms().len())
        .filter(|atom| *atom != owner && start.owners.contains(atom))
        .min_by(|a, b| depth(*a).total_cmp(&depth(*b)))
        .unwrap();
    let towards = minus(point, position(&molecule.atoms()[atom]));
    let length = dot(&towards, &towards).sqrt();
    let mut rng = ChaCha8Rng::seed_from_u64(5909);
    let line = Line {
        atom,
        along: towards.map(|x| x / length),
        multipoles: (molecule.atoms().iter())
            .map(|_| {
                let mut uniform = || rng.random_range(-0.5..0.5);
                (uniform(), [uniform(), uniform(), uniform()])
            })
            .collect(),
        molecule,
    };
    // Neighbouring displacements with the point kept and dropped.
    let has = |t: f64| line.surface(t).points.contains(&point);
    let (mut kept, mut dropped) = (0.0, 0.01);
    assert!(has(kept) && !has(dropped));
    loop {
        let middle = 0.5 * (kept + dropped);
        if middle == kept || middle == dropped {
            break;
        }
        *(if has(middle) { &mut kept } else { &mut dropped }) = middle;
    }
    println!(
        "{} points, the smallest w F {:.1e} at F {:.1e}, on atom {owner} in atom {atom}'s sphere; \
         dropped {kept:.3e} bohr on",
        start.len(),
        kept_weight(&start, edge),
        start.switching[edge],
    );
    Drop {
        line,
        point,
        kept,
        dropped,
    }
}

#[test]
fn a_dropped_point_costs_under_the_bounds() {
    let Drop {
        line,
        point,
        kept,
        dropped,
    } = drop_on_gly5();
    let surface = line.surface(kept);
    assert_eq!(
        line.surface(dropped).len() + 1,
        surface.len(),
        "one point leaves"
    );
    let p = surface.points.iter().position(|r| *r == point).unwrap();
    let (v, _) = line.potential(kept, &surface);
    println!(
        "at the drop F {:.2e}, v {:.3} there and {:.3} at most",
        surface.switching[p],
        v[p],
        v.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
    );
    let (before, after) = (sides(&line, kept, true), sides(&line, dropped, true));
    for (i, method) in METHODS.into_iter().enumerate() {
        let (a, b) = (&before[i], &after[i]);
        let (jump, slope) = ((b.energy - a.energy).abs(), (b.slope - a.slope).abs());
        println!(
            "{method:?}: G {:.6}, jump {jump:.1e} (the charge {:.1e}); ∂G {:.6}, jump {slope:.1e}",
            a.energy, a.charges[p], a.slope,
        );
        assert!(jump <= ENERGY_BAR, "{method:?}: {jump:e}");
        assert!(slope <= SLOPE_BAR, "{method:?}: {slope:e}");
    }
}

#[test]
#[ignore = "over a minute in debug: 97 s on a shared 4-core machine"]
fn the_derivative_is_the_difference_on_either_side_of_the_drop() {
    let Drop {
        line,
        kept,
        dropped,
        ..
    } = drop_on_gly5();
    let n = line.surface(kept).len();
    // The stencil reaches 2 steps, so it stays on its side of the drop.
    for (which, center, count) in [
        ("kept", kept - 2.5 * STEP, n),
        ("dropped", dropped + 2.5 * STEP, n - 1),
    ] {
        let got = sides(&line, center, true);
        let ts = [1.0, -1.0, 2.0, -2.0].map(|s| center + s * STEP);
        for t in ts {
            assert_eq!(
                line.surface(t).len(),
                count,
                "a displacement moved the kept set"
            );
        }
        let [p1, m1, p2, m2] = ts.map(|t| sides(&line, t, false));
        for (i, method) in METHODS.into_iter().enumerate() {
            let want = (8.0 * (p1[i].energy - m1[i].energy) - (p2[i].energy - m2[i].energy))
                / (12.0 * STEP);
            let error = (got[i].slope - want).abs();
            println!("{method:?}, {which}: ∂G {want:.6}, off by {error:.1e}");
            assert!(error <= DIFFERENCE_BAR, "{method:?} {which}: {error:e}");
        }
    }
}
