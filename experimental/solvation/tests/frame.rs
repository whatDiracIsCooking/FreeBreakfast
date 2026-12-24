//! `fb_solvation::frame` (#5924).
//!
//! **The atoms and the frame turned together**, seeded rotations of every
//! molecule: the kept count is the same, the areas' sum and `G` the same to
//! 1e-12, relative, and `SurfaceGradient`'s contractions and the second
//! derivatives' the turned ones, 1e-11 of the largest element. `G` is at the
//! nuclei's potential plus a seeded dipole on each atom, turned with them.
//!
//! **The atoms alone turned** is no symmetry; it is the atoms at rest in the
//! frame turned back, which [`spread`] samples and the first test's bars
//! hold too. The spread of `G` at the vacuum density is printed, not gated.

use fb_basis::molecule::Molecule;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{self, core_hamiltonian, rhf};
use fb_solvation::double_layer_hessian;
use fb_solvation::energy::Pcm;
use fb_solvation::esp::nuclear;
use fb_solvation::frame::{rotations, spread, turn, turned};
use fb_solvation::matrices::{Matrices, Method, Solver};
use fb_solvation::surface::{Options, Surface};
use fb_solvation::surface_gradient::SurfaceGradient;
use fb_solvation::surface_hessian::SurfaceHessian;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-12;
const CONTRACTION_BAR: f64 = 1e-11;
const EPSILON: f64 = 78.3553;
const METHODS: [Method; 3] = [Method::CPcm, Method::IefPcm, Method::SsVPe];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn seeded(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn options(points_per_sphere: usize) -> Options {
    Options {
        points_per_sphere,
        ..Options::default()
    }
}

/// The nuclei's potential and `dipoles[A]` on each atom.
fn potential(molecule: &Molecule, dipoles: &[[f64; 3]], surface: &Surface) -> Vec<f64> {
    let mut v = nuclear(molecule, surface);
    for (v, point) in v.iter_mut().zip(&surface.points) {
        for (atom, dipole) in molecule.atoms().iter().zip(dipoles) {
            let r = atom.position;
            let d = [point[0] - r.x, point[1] - r.y, point[2] - r.z];
            let r2: f64 = d.iter().map(|x| x * x).sum();
            *v += d.iter().zip(dipole).map(|(d, m)| d * m).sum::<f64>() / (r2 * r2.sqrt());
        }
    }
    v
}

/// The kept count, the area and `G` of each method.
fn measured(molecule: &Molecule, dipoles: &[[f64; 3]], options: &Options) -> (usize, Vec<f64>) {
    let surface = Surface::new(molecule, options).unwrap();
    let v = potential(molecule, dipoles, &surface);
    let m = Matrices::new(&surface);
    let mut out = vec![surface.areas.iter().sum()];
    for method in METHODS {
        let q = Solver::new(&m, method, EPSILON).solve(&v);
        out.push(0.5 * q.iter().zip(&v).map(|(q, v)| q * v).sum::<f64>());
    }
    (surface.len(), out)
}

#[test]
fn the_atoms_and_the_frame_turned_together_are_the_same_cavity() {
    let mut rng = ChaCha8Rng::seed_from_u64(5924);
    for test in molecules::all().unwrap() {
        let molecule = &test.molecule;
        let dipoles: Vec<[f64; 3]> = molecule
            .atoms()
            .iter()
            .map(|_| [(); 3].map(|()| rng.random_range(-1.0..1.0)))
            .collect();
        for points in [110, 302] {
            let start = options(points);
            let (n, want) = measured(molecule, &dipoles, &start);
            let mut worst = 0.0_f64;
            let mut alone = 0.0_f64;
            for u in rotations(4, 59_240) {
                let spun: Vec<[f64; 3]> = dipoles.iter().map(|m| turn(&u, *m)).collect();
                let (both, both_options) = turned(molecule, &start, u);
                let mut check =
                    |molecule: &Molecule, dipoles: &[[f64; 3]], options, want: &(_, Vec<f64>)| {
                        let got = measured(molecule, dipoles, options);
                        assert_eq!(got.0, want.0, "{}: the kept count", test.name);
                        let error = largest(got.1.iter().zip(&want.1).map(|(g, w)| (g - w) / w));
                        worst = worst.max(error);
                        assert!(error <= BAR, "{}: {error:e}", test.name);
                    };
                check(&both, &spun, &both_options, &(n, want.clone()));
                // The atoms alone, against the atoms at rest in the frame
                // turned back.
                let back = [0, 1, 2].map(|i| [0, 1, 2].map(|j| u[j][i]));
                let rest = Options {
                    frame: back,
                    ..start.clone()
                };
                let rest = measured(molecule, &dipoles, &rest);
                check(&both, &spun, &start, &rest);
                alone = alone.max(largest([(rest.1[1] - want[1]) / want[1]]));
            }
            println!(
                "{:13} {points}: {worst:.1e}; the atoms alone move G by {alone:.1e}",
                test.name
            );
        }
    }
}

/// `x` a row of vectors, one an atom, each turned.
fn turn_each(u: &[[f64; 3]; 3], x: &[f64]) -> Vec<f64> {
    x.as_chunks::<3>()
        .0
        .iter()
        .flat_map(|x| turn(u, *x))
        .collect()
}

/// A second derivative, row major and symmetric, turned on both sides.
fn turn_both(u: &[[f64; 3]; 3], x: &[f64], size: usize) -> Vec<f64> {
    let transpose = |x: &[f64]| -> Vec<f64> {
        (0..size * size)
            .map(|i| x[i % size * size + i / size])
            .collect()
    };
    let rows =
        |x: &[f64]| -> Vec<f64> { x.chunks_exact(size).flat_map(|r| turn_each(u, r)).collect() };
    transpose(&rows(&transpose(&rows(x))))
}

#[test]
fn the_derivatives_turn_with_the_frame() {
    let mut rng = ChaCha8Rng::seed_from_u64(59_241);
    let u = rotations(1, 59_242)[0];
    for test in molecules::all().unwrap() {
        let start = options(302);
        let size = 3 * test.molecule.atoms().len();
        let surface = Surface::new(&test.molecule, &start).unwrap();
        // A surface charge vanishes with F (`surface_gradient`'s test).
        let mut vector = || -> Vec<f64> {
            let x = seeded(&mut rng, surface.len());
            x.iter()
                .zip(&surface.switching)
                .map(|(x, f)| x * f)
                .collect()
        };
        let (a, b) = (vector(), vector());
        let of = |molecule: &Molecule, options: &Options| {
            let surface = Surface::new(molecule, options).unwrap();
            let m = Matrices::new(&surface);
            let g = SurfaceGradient::new(molecule, &surface, options).unwrap();
            let h = SurfaceHessian::new(molecule, &surface, options).unwrap();
            let mut first = vec![g.s(&a, &b), g.d(&a, &b), g.area(&a)];
            for method in METHODS {
                first.push(g.k(&m, method, EPSILON, &a, &b));
                first.push(g.r(&m, method, EPSILON, &a, &b));
            }
            let second = vec![
                h.s(&a, &b),
                h.area(&a),
                double_layer_hessian::d(molecule, &surface, &a, &b),
            ];
            (first, second)
        };
        let (molecule, options) = turned(&test.molecule, &start, u);
        let (want, got) = (of(&test.molecule, &start), of(&molecule, &options));
        let pairs = (want.0.iter().map(|x| turn_each(&u, x)).zip(&got.0))
            .chain(want.1.iter().map(|x| turn_both(&u, x, size)).zip(&got.1));
        let mut worst = 0.0_f64;
        for (want, got) in pairs {
            let scale = largest(want.iter().copied());
            let error = largest(want.iter().zip(got).map(|(w, g)| w - g));
            // C-PCM's R is constant.
            worst = worst.max(if scale == 0.0 { error } else { error / scale });
        }
        println!("{:13} {worst:.1e}", test.name);
        assert!(worst <= CONTRACTION_BAR, "{}: {worst:e}", test.name);
    }
}

#[test]
fn the_rotations_are_uniform() {
    let count = 20_000_u16;
    let mut first = [[0.0; 3]; 3];
    let mut second = [[0.0; 3]; 3];
    for u in rotations(count.into(), 59_243) {
        for i in 0..3 {
            for j in 0..3 {
                first[i][j] += u[i][j] / f64::from(count);
                second[i][j] += u[i][j] * u[i][j] / f64::from(count);
            }
        }
    }
    // Standard errors √(1/3 / count) = 0.004 and √(4/45 / count) = 0.002.
    assert!(largest(first.into_iter().flatten()) < 0.02, "{first:?}");
    let off = largest(second.into_iter().flatten().map(|x| x - 1.0 / 3.0));
    assert!(off < 0.01, "{second:?}");
}

/// The spread of `G` at the vacuum density over 32 orientations, the same
/// ones at every point count: a measurement.
fn print_the_spread(counts: &[usize]) {
    let tests = molecules::all().unwrap();
    let mut cases = Vec::new();
    for (at, _) in tests.iter().enumerate() {
        for method in [Method::CPcm, Method::IefPcm] {
            cases.extend(counts.iter().map(|points| (at, method, *points)));
        }
    }
    let densities: Vec<Vec<f64>> = tests
        .par_iter()
        .map(|test| {
            let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
            let core = core_hamiltonian(&basis, &test.molecule);
            let options = rhf::Options::default();
            rhf(&test.molecule, &basis, &aux, &core, None, &options)
                .unwrap()
                .density
        })
        .collect();
    let lines: Vec<String> = cases
        .into_par_iter()
        .map(|(at, method, points)| {
            let (test, basis) = (&tests[at], tests[at].basis().unwrap());
            let g = |options: &Options| {
                let pcm = Pcm::new(&test.molecule, &basis, method, EPSILON, options)?;
                Ok(pcm.term(&densities[at]).1)
            };
            let still = g(&options(points)).unwrap();
            let s = spread(&options(points), 32, 59_244, g).unwrap();
            assert!(s.lowest < s.highest && s.highest < 0.0);
            format!(
                "{:13} {method:?} {points:3}: G {:.4} mEh at rest, range {:.2} μEh, rms {:.2} μEh\n",
                test.name,
                1e3 * still,
                1e6 * (s.highest - s.lowest),
                1e6 * s.deviation,
            )
        })
        .collect();
    print!("{}", lines.concat());
}

#[test]
fn the_spread_over_orientations_at_110_points() {
    print_the_spread(&[110]);
}

#[test]
#[ignore = "a measurement, two minutes in debug on a shared 4-core machine"]
fn the_spread_over_orientations_at_every_count() {
    print_the_spread(&[110, 194, 302, 590]);
}
