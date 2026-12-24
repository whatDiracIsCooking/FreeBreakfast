//! `fb_solvation::iterative` (#5906) against `matrices::Solver`'s LU.
//!
//! The bars. A relative residual `t` of the scaled equations leaves an error
//! of up to `κ t` in the scaled charges, κ the scaled matrix's condition
//! number: that bound is held at the default `t = 1e-10`, against κ from the
//! singular values. #5906's 1e-9 of the largest charge is under `κ t` there
//! (κ is up to 80), and a solute's potential, smooth over the surface, comes
//! close to the bound; it is held at `t = 1e-12`.

use std::path::Path;

use faer::{Mat, MatRef};
use fb_basis::molecule::Molecule;
use fb_core::error_handling::ErrorKind;
use fb_host_scf::molecules;
use fb_solvation::esp::nuclear;
use fb_solvation::iterative::{self, Solver};
use fb_solvation::matrices::{self, Matrices, Method};
use fb_solvation::matrix_free::Operator;
use fb_solvation::reference;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const BAR: f64 = 1e-9;

const METHODS: [Method; 4] = [Method::CPcm, Method::Cosmo, Method::IefPcm, Method::SsVPe];

fn vector(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

/// The largest `|got − want|` over the largest `|want|`.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    let largest = |x: &mut dyn Iterator<Item = f64>| x.fold(0.0_f64, |m, x| m.max(x.abs()));
    largest(&mut got.iter().zip(want).map(|(g, w)| g - w)) / largest(&mut want.iter().copied())
}

/// Tight enough for [`BAR`] at the κ of these surfaces.
const TIGHT: iterative::Options = iterative::Options {
    tolerance: 1e-12,
    max_iterations: 500,
    restart: 100,
};

/// The three solves against the factor's, cold and from 1e-3 away.
fn compare(solver: &Solver<'_>, lu: &matrices::Solver, v: &[f64], label: &str) {
    let nearby = |x: &[f64]| -> Vec<f64> {
        let sign = |p: usize| if p.is_multiple_of(2) { 1.0 } else { -1.0 };
        x.iter()
            .enumerate()
            .map(|(p, x)| x * (1.0 + 1e-3 * sign(p)))
            .collect()
    };
    let q = solver.solve(v, None).unwrap();
    let t = solver.solve_transpose(v, None).unwrap();
    let warm_q = solver.solve(v, Some(&nearby(&q.x))).unwrap();
    let warm_p = solver.adjoint(v, Some(&nearby(&t.p.x))).unwrap();
    assert!(warm_q.iterations < q.iterations && warm_p.iterations < t.p.iterations);
    let (want_q, want_p) = (lu.solve(v), lu.adjoint(v));
    let errors = [
        relative(&q.x, &want_q),
        relative(&warm_q.x, &want_q),
        relative(&t.p.x, &want_p),
        relative(&warm_p.x, &want_p),
        relative(&t.charges, &lu.solve_transpose(v)),
    ];
    println!(
        "{label}: {:.1e}; iterations {} / {}, from 1e-3 away {} / {}",
        errors.iter().fold(0.0_f64, |m, e| m.max(*e)),
        q.iterations,
        t.p.iterations,
        warm_q.iterations,
        warm_p.iterations,
    );
    assert!(errors.iter().all(|e| *e <= BAR), "{label}: {errors:?}");
}

/// κ of `k` with its diagonal scaled to one, and that scaling's `K_PP^(1/2)`.
fn scaled_condition(k: MatRef<'_, f64>) -> (f64, Vec<f64>) {
    let root: Vec<f64> = (0..k.nrows()).map(|p| k[(p, p)].abs().sqrt()).collect();
    let scaled = Mat::from_fn(k.nrows(), k.ncols(), |p, q| k[(p, q)] / (root[p] * root[q]));
    let values = scaled.singular_values().unwrap();
    (values[0] / values[values.len() - 1], root)
}

#[test]
fn every_solve_is_the_factor_s() {
    let mut rng = ChaCha8Rng::seed_from_u64(5906);
    for test in molecules::all().unwrap() {
        let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
        let m = Matrices::new(&surface);
        let vectors = [
            ("seeded", vector(&mut rng, surface.len())),
            ("nuclear", nuclear(&test.molecule, &surface)),
        ];
        for solvent in reference::solvents().unwrap() {
            for method in METHODS {
                let lu = matrices::Solver::new(&m, method, solvent.epsilon);
                let operator = Operator::new(&surface, method, solvent.epsilon);
                let (kappa, root) = scaled_condition(m.k_and_r(method, solvent.epsilon).0.as_ref());
                let default = iterative::Options::default();
                for (which, v) in &vectors {
                    let label = format!("{:12} {:7} {method:?} {which}", test.name, solvent.name);
                    compare(&Solver::new(operator, TIGHT), &lu, v, &label);
                    // The scaled charges' error at the default tolerance.
                    let got = Solver::new(operator, default).solve(v, None).unwrap();
                    let want = lu.solve(v);
                    let norm = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>();
                    let error = norm(&mut (0..v.len()).map(|p| (got.x[p] - want[p]) * root[p]));
                    let size = norm(&mut (0..v.len()).map(|p| want[p] * root[p]));
                    let amplification = (error / size).sqrt() / default.tolerance;
                    println!(
                        "    at 1e-10: {:.1e}, {} iterations; scaled {amplification:.1} of κ {kappa:.1}",
                        relative(&got.x, &want),
                        got.iterations,
                    );
                    assert!(
                        amplification <= kappa,
                        "{label}: {amplification} of {kappa}"
                    );
                }
            }
        }
    }
}

fn gly5() -> Molecule {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/gly5.xyz");
    fb_io::xyz::read_xyz(&path, 0, 1).unwrap()
}

#[test]
#[ignore = "over a minute in debug: 192 s on a shared 4-core machine"]
fn every_solve_is_the_factor_s_at_gly5() {
    let molecule = gly5();
    let surface = Surface::new(&molecule, &Options::default()).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(59_060);
    let vectors = [
        ("seeded", vector(&mut rng, surface.len())),
        ("nuclear", nuclear(&molecule, &surface)),
    ];
    let m = Matrices::new(&surface);
    for method in [Method::CPcm, Method::IefPcm] {
        let lu = matrices::Solver::new(&m, method, 78.3553);
        let operator = Operator::new(&surface, method, 78.3553);
        let solver = Solver::new(operator, TIGHT);
        for (which, v) in &vectors {
            compare(&solver, &lu, v, &format!("gly5 {method:?} {which}"));
        }
    }
}

#[test]
fn the_transpose_solve_is_the_transpose() {
    let mut rng = ChaCha8Rng::seed_from_u64(59_061);
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let mut worst = 0.0_f64;
    for test in molecules::all().unwrap() {
        let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
        let v = vector(&mut rng, surface.len());
        let y = vector(&mut rng, surface.len());
        for solvent in reference::solvents().unwrap() {
            for method in METHODS {
                let operator = Operator::new(&surface, method, solvent.epsilon);
                let solver = Solver::new(operator, TIGHT);
                // ⟨y, K⁻¹ x⟩ at x = R v.
                let left = dot(&y, &solver.solve(&v, None).unwrap().x);
                let p = solver.adjoint(&y, None).unwrap().x;
                let right = dot(&p, &operator.r(&v));
                let error = (left - right).abs() / left.abs();
                worst = worst.max(error);
                assert!(error <= BAR, "{} {method:?}: {error:e}", test.name);
            }
        }
    }
    println!("<y, K⁻¹ x> − <K⁻ᵀ y, x>: {worst:.1e}");
}

/// Too few iterations are an error, and so is a tolerance rounding cannot
/// reach; a restart changes nothing but the count, and a zero right-hand
/// side has zero charges from any start.
#[test]
fn the_budget_the_restart_and_a_zero_potential() {
    let test = molecules::load("water").unwrap();
    let coarse = Options {
        points_per_sphere: 110,
        ..Options::default()
    };
    let surface = Surface::new(&test.molecule, &coarse).unwrap();
    let v = nuclear(&test.molecule, &surface);
    for method in METHODS {
        let solver = |options| Solver::new(Operator::new(&surface, method, 78.3553), options);
        let default = TIGHT;
        let whole = solver(default).solve(&v, None).unwrap();
        for options in [
            iterative::Options {
                max_iterations: whole.iterations - 1,
                ..default
            },
            iterative::Options {
                tolerance: 1e-20,
                ..default
            },
        ] {
            let error = solver(options).solve(&v, None).unwrap_err();
            assert_eq!(error.kind, ErrorKind::MaxIterationsExceeded, "{method:?}");
        }
        let restarted = solver(iterative::Options {
            restart: 5,
            ..default
        })
        .solve(&v, None)
        .unwrap();
        println!(
            "{method:?}: {} iterations, restarted every 5 {}",
            whole.iterations, restarted.iterations
        );
        assert!(relative(&restarted.x, &whole.x) <= BAR);
        let zero = solver(default)
            .solve(&vec![0.0; v.len()], Some(&whole.x))
            .unwrap();
        assert!(zero.iterations == 0 && zero.x.iter().all(|q| *q == 0.0));
    }
}
