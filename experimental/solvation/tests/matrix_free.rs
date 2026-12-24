//! `fb_solvation::matrix_free` (#5905) against `matrices`' stored matrices:
//! the same linear maps by another route, at a seeded vector. An element is
//! held to 1e-12 of the sum of its terms' magnitudes, `matrices`' own
//! measure, S's diagonal being unbounded.

use faer::MatRef;
use fb_host_scf::molecules;
use fb_solvation::matrices::{Matrices, Method};
use fb_solvation::matrix_free::Operator;
use fb_solvation::reference;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const BAR: f64 = 1e-12;

const METHODS: [Method; 4] = [Method::CPcm, Method::Cosmo, Method::IefPcm, Method::SsVPe];

fn vector(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

/// The worst element of `got − M x` over its row's `Σ_Q |M_PQ x_Q|`.
fn error(got: &[f64], m: MatRef<'_, f64>, x: &[f64]) -> f64 {
    assert_eq!((got.len(), x.len()), (m.nrows(), m.ncols()));
    got.iter()
        .enumerate()
        .map(|(p, got)| {
            let terms = (0..x.len()).map(|q| m[(p, q)] * x[q]);
            let (want, scale) = terms.fold((0.0, 0.0), |(w, s), t| (w + t, s + t.abs()));
            (got - want).abs() / scale
        })
        .fold(0.0, f64::max)
}

#[test]
fn every_product_is_the_stored_matrix_s() {
    let mut rng = ChaCha8Rng::seed_from_u64(5905);
    for test in molecules::all().unwrap() {
        for points_per_sphere in [50, 302] {
            let options = Options {
                points_per_sphere,
                ..Options::default()
            };
            let surface = Surface::new(&test.molecule, &options).unwrap();
            let m = Matrices::new(&surface);
            let x = vector(&mut rng, surface.len());
            let mut worst = 0.0_f64;
            let mut check = |label: &str, got: &[f64], m: MatRef<'_, f64>| {
                let e = error(got, m, &x);
                assert!(e <= BAR, "{} {points_per_sphere} {label}: {e:e}", test.name);
                worst = worst.max(e);
            };
            for solvent in reference::solvents().unwrap() {
                for method in METHODS {
                    let op = Operator::new(&surface, method, solvent.epsilon);
                    let (k, r) = m.k_and_r(method, solvent.epsilon);
                    let label = |what: &str| format!("{method:?} {} {what}", solvent.name);
                    check(&label("S"), &op.s(&x), m.s.as_ref());
                    check(&label("D"), &op.d(&x), m.d.as_ref());
                    check(&label("Dt"), &op.d_transpose(&x), m.d.transpose());
                    check(&label("K"), &op.k(&x), k.as_ref());
                    check(&label("Kt"), &op.k_transpose(&x), k.transpose());
                    check(&label("R"), &op.r(&x), r.as_ref());
                    check(&label("Rt"), &op.r_transpose(&x), r.transpose());
                    for (p, got) in op.k_diagonal().iter().enumerate() {
                        let want = k[(p, p)];
                        assert!((got - want).abs() <= BAR * want.abs(), "{method:?} K_PP");
                    }
                }
            }
            println!("{:13} {:4} points: {worst:.1e}", test.name, surface.len());
        }
    }
}

#[test]
fn the_transposes_are_the_transposes() {
    let mut rng = ChaCha8Rng::seed_from_u64(59_050);
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let mut worst = 0.0_f64;
    for test in molecules::all().unwrap() {
        let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
        let (x, y) = (
            vector(&mut rng, surface.len()),
            vector(&mut rng, surface.len()),
        );
        for solvent in reference::solvents().unwrap() {
            for method in METHODS {
                let op = Operator::new(&surface, method, solvent.epsilon);
                for (what, left, right) in [
                    ("K", dot(&y, &op.k(&x)), dot(&op.k_transpose(&y), &x)),
                    ("R", dot(&y, &op.r(&x)), dot(&op.r_transpose(&y), &x)),
                ] {
                    let error = (left - right).abs() / left.abs();
                    worst = worst.max(error);
                    assert!(error <= BAR, "{} {method:?} {what}: {error:e}", test.name);
                }
            }
        }
    }
    println!("<y, M x> − <Mᵀ y, x>: {worst:.1e}");
}
