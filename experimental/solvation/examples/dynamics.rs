//! Long trajectories on the solvated surface (#6399): the table of the
//! README's `dynamics`.
//!
//! ```bash
//! cargo run --locked --release --example dynamics [-- <steps> <femtoseconds>]
//! ```
//!
//! Water and formaldehyde in vacuum and in IEF-PCM water at 110, 302 and 590
//! points a sphere, turning about a general axis, 600 steps of 0.5 fs by
//! default. The deviations are from the first value, the drift is the slope
//! of the energy's least-squares line, and `halves` is its mean over the
//! second half less that over the first.

use std::f64::consts::TAU;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf;
use fb_solvation::dynamics::{Model, Solvent, Trajectory, rotating};
use fb_solvation::matrices::Method;
use fb_solvation::surface;

/// Atomic units of time in a femtosecond.
const FEMTOSECOND: f64 = 41.341_373_335;
const EPSILON: f64 = 78.3553;

fn norm(a: [f64; 3]) -> f64 {
    a.iter().map(|a| a * a).sum::<f64>().sqrt()
}

fn mean(x: &[f64]) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "a trajectory's steps")]
    let count = x.len() as f64;
    x.iter().sum::<f64>() / count
}

/// The slope of `y`'s least-squares line, its points `every` apart.
fn slope(y: &[f64], every: f64) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "a trajectory's steps")]
    let t: Vec<f64> = (0..y.len()).map(|i| i as f64 * every).collect();
    let (center, middle) = (mean(&t), mean(y));
    let products = t.iter().zip(y).map(|(t, y)| (t - center) * (y - middle));
    products.sum::<f64>() / t.iter().map(|t| (t - center).powi(2)).sum::<f64>()
}

/// One trajectory's row; `turn` is the femtoseconds of a whole turn.
fn run(test: &TestMolecule, turn: f64, points: Option<usize>, steps: usize, dt: f64) -> String {
    let start = Instant::now();
    let orbital = fb_io::basis::resolve_basis(&test.basis_name).expect("carried");
    let fitting = fb_io::basis::resolve_aux_basis(&test.aux_name).expect("carried");
    let model = Model {
        basis: orbital.primitive_normalized(),
        aux: fitting.primitive_normalized(),
        solvent: points.map(|points_per_sphere| Solvent {
            method: Method::IefPcm,
            epsilon: EPSILON,
            cavity: surface::Options {
                points_per_sphere,
                ..surface::Options::default()
            },
        }),
        scf: rhf::Options {
            tolerance: 1e-10,
            ..rhf::Options::default()
        },
    };
    let axis = [3.0, -1.0, 2.0];
    let omega = axis.map(|a| a / norm(axis) * TAU / (turn * FEMTOSECOND));
    let velocities = rotating(&test.molecule, omega);
    let mut trajectory =
        Trajectory::new(model, test.molecule.clone(), velocities).expect("the SCF converges");
    let first = trajectory.angular_momentum();
    let mut energies = vec![trajectory.energy()];
    let (mut linear, mut angular) = (0.0_f64, 0.0_f64);
    let (mut dropped, mut gained, mut builds) = (0, 0, 0);
    for _ in 0..steps {
        let crossings = trajectory
            .step(dt * FEMTOSECOND)
            .expect("the SCF converges");
        dropped += crossings.dropped;
        gained += crossings.gained;
        builds += trajectory.scf().iterations;
        energies.push(trajectory.energy());
        linear = linear.max(norm(trajectory.linear_momentum()));
        let now = trajectory.angular_momentum();
        angular = angular.max(norm([0, 1, 2].map(|k| now[k] - first[k])));
    }
    let deviations: Vec<f64> = energies.iter().map(|e| 1e6 * (e - energies[0])).collect();
    let largest = deviations.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    let (early, late) = deviations.split_at(deviations.len() / 2);
    let label = points.map_or("vacuum".to_owned(), |points| points.to_string());
    #[expect(clippy::cast_precision_loss, reason = "a trajectory's builds")]
    let builds = builds as f64 / steps as f64;
    format!(
        "| {} | {label} | {largest:.2} | {:+.2} | {:+.3} | {:.4} | {linear:.1e} | {dropped} / \
         {gained} | {builds:.1} | {:.0} |",
        test.name,
        slope(&deviations, dt * 1e-3),
        mean(late) - mean(early),
        100.0 * angular / norm(first),
        start.elapsed().as_secs_f64(),
    )
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (steps, dt) = match arguments.as_slice() {
        [] => (600, 0.5),
        [steps, dt] => (
            steps.parse().expect("the steps"),
            dt.parse().expect("the femtoseconds of a step"),
        ),
        _ => panic!("nothing, or the steps and the femtoseconds of each"),
    };
    println!(
        "{steps} steps of {dt} fs, {} threads",
        rayon::current_num_threads()
    );
    println!(
        "| Molecule | Points | largest \\|ΔE\\|, μEh | drift, μEh/ps | halves, μEh | largest \
         \\|ΔL\\|, % | largest \\|P\\| | dropped / gained | builds a step | seconds |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    // 0.84 and 0.38 mEh of rotation, ½ ω · I ω.
    let cases: Vec<(&str, f64, Option<usize>)> = [("water", 300.0), ("formaldehyde", 1000.0)]
        .into_iter()
        .flat_map(|(name, turn)| {
            [None, Some(110), Some(302), Some(590)].map(|points| (name, turn, points))
        })
        .collect();
    // A trajectory a thread, each on that thread alone, so that its seconds
    // are its own; the longest first.
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(vec![String::new(); cases.len()]);
    rayon::broadcast(|_| {
        let alone = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        let alone = alone.expect("a pool of one thread");
        while let Some(case) = cases.len().checked_sub(1 + next.fetch_add(1, Relaxed)) {
            let (name, turn, points) = cases[case];
            let test = molecules::load(name).expect("the molecule reads");
            let row = alone.install(|| run(&test, turn, points, steps, dt));
            eprintln!("{row}");
            rows.lock().expect("no run panicked")[case] = row;
        }
    });
    println!("{}", rows.into_inner().expect("no run panicked").join("\n"));
}
