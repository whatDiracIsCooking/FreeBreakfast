//! `fb_solvation::dynamics` (#6399): water turning about a general axis for
//! 50 fs in IEF-PCM water, 110 points a sphere, at steps of 0.5 and 0.25 fs.
//!
//! - The total energy's largest deviation falls by a factor in [3.5, 4.5],
//!   velocity Verlet's second order, points crossing the drop threshold all
//!   the while. On a surface with a jump, or a gradient that is not its own,
//!   it would not;
//! - the total linear momentum stays zero to 1e-10 a.u.;
//! - the last step's SCF, started from the step before, is the one the SAD
//!   density leads to: the energy to 1e-10 hartree and its gradient to 1e-8
//!   hartree/bohr.
//!
//! The long trajectories are `examples/dynamics.rs`'.

use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf;
use fb_solvation::dynamics::{Model, Solvent, Trajectory, rotating};
use fb_solvation::matrices::Method;
use fb_solvation::surface;

const ORDER: std::ops::RangeInclusive<f64> = 3.5..=4.5;
const MOMENTUM_BAR: f64 = 1e-10;
const ENERGY_BAR: f64 = 1e-10;
const GRADIENT_BAR: f64 = 1e-8;

/// Atomic units of time in a femtosecond.
const FEMTOSECOND: f64 = 41.341_373_335;
/// Radians per atomic unit of time: a turn in 300 fs, 0.84 mEh.
const OMEGA: [f64; 3] = [4.06e-4, -1.35e-4, 2.71e-4];

fn model(test: &TestMolecule) -> Model {
    let orbital = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
    let fitting = fb_io::basis::resolve_aux_basis(&test.aux_name).unwrap();
    Model {
        basis: orbital.primitive_normalized(),
        aux: fitting.primitive_normalized(),
        solvent: Some(Solvent {
            method: Method::IefPcm,
            epsilon: 78.3553,
            cavity: surface::Options {
                points_per_sphere: 110,
                ..surface::Options::default()
            },
        }),
        scf: rhf::Options {
            tolerance: 1e-10,
            ..rhf::Options::default()
        },
    }
}

/// `steps` steps of `dt` femtoseconds: the largest deviation of the total
/// energy, that of the linear momentum's components, the points that crossed
/// the threshold, and the trajectory.
fn run(test: &TestMolecule, steps: usize, dt: f64) -> (f64, f64, usize, Trajectory) {
    let velocities = rotating(&test.molecule, OMEGA);
    let mut trajectory = Trajectory::new(model(test), test.molecule.clone(), velocities).unwrap();
    let first = trajectory.energy();
    let (mut energy, mut momentum, mut crossed) = (0.0_f64, 0.0_f64, 0);
    for _ in 0..steps {
        let crossings = trajectory.step(dt * FEMTOSECOND).unwrap();
        crossed += crossings.dropped + crossings.gained;
        energy = energy.max((trajectory.energy() - first).abs());
        for p in trajectory.linear_momentum() {
            momentum = momentum.max(p.abs());
        }
    }
    println!(
        "{steps} steps of {dt} fs: |ΔE| {:.3} μEh  |P| {momentum:.1e}  {crossed} crossings  {} \
         builds last",
        1e6 * energy,
        trajectory.scf().iterations
    );
    (energy, momentum, crossed, trajectory)
}

#[test]
fn verlet_is_second_order_on_the_solvated_surface() {
    let test = molecules::load("water").unwrap();
    let (coarse, coarse_momentum, crossed, _) = run(&test, 100, 0.5);
    let (fine, fine_momentum, _, last) = run(&test, 200, 0.25);
    println!("the deviations' ratio {:.3}", coarse / fine);
    assert!(crossed > 0, "no point crossed the threshold");
    assert!(ORDER.contains(&(coarse / fine)), "{}", coarse / fine);
    let momentum = coarse_momentum.max(fine_momentum);
    assert!(momentum <= MOMENTUM_BAR, "{momentum:e}");

    let fresh = Trajectory::new(
        model(&test),
        last.molecule().clone(),
        vec![0.0; 3 * last.molecule().atoms().len()],
    )
    .unwrap();
    let energy = (fresh.scf().energy - last.scf().energy).abs();
    let each = fresh.gradient().iter().zip(last.gradient());
    let gradient = each.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!(
        "from the SAD density: ΔE {energy:.1e}  Δg {gradient:.1e}  {} builds against {}",
        fresh.scf().iterations,
        last.scf().iterations
    );
    assert!(energy <= ENERGY_BAR, "{energy:e}");
    assert!(gradient <= GRADIENT_BAR, "{gradient:e}");
}
