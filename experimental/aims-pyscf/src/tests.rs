//! The acceptance checks. Each needs PySCF: without it a test fails and says
//! so, unless `FB_AIMS_PYSCF_SKIP=1`, under which it prints `SKIP` and
//! returns (README, "Telling a skipped run").

use super::*;

const THREADS: usize = 2;

fn backend(test: &str) -> Option<Pyscf> {
    match Pyscf::new() {
        Ok(pyscf) => Some(pyscf),
        Err(err) if std::env::var_os("FB_AIMS_PYSCF_SKIP").is_some() => {
            eprintln!("SKIP {test}: PySCF is not importable: {err}");
            None
        }
        Err(err) => panic!(
            "{test} needs PySCF, which is not importable (set FB_AIMS_PYSCF_SKIP=1 to skip): {err}"
        ),
    }
}

fn settings() -> Settings {
    Settings {
        threads: THREADS,
        ..Settings::default()
    }
}

/// A warm call at the converged geometry, from that point's own orbitals and
/// CI vectors, returns the same energies within the solver's 1e-9 hartree
/// and needs fewer macro iterations than the cold call.
#[test]
fn warm_call_at_the_converged_geometry() {
    let Some(pyscf) = backend("warm_call_at_the_converged_geometry") else {
        return;
    };
    let (problem, settings, x) = (ethylene::problem(), settings(), ethylene::geometry());
    let cold = pyscf
        .evaluate(&problem, &settings, &x, Some(1), None)
        .unwrap();
    let warm = pyscf
        .evaluate(&problem, &settings, &x, Some(1), Some(&cold.converged))
        .unwrap();
    for (c, w) in cold.energies.iter().zip(&warm.energies) {
        assert!((c - w).abs() <= 1e-9, "cold {c}, warm {w}");
    }
    assert!(
        warm.iterations < cold.iterations,
        "warm {} iterations, cold {}",
        warm.iterations,
        cold.iterations
    );
}

/// The returned gradient of each state against a central difference of the
/// same state's energy, h = 1e-3 bohr, at 3 seeded displacements of ethylene
/// of up to 0.05 bohr per coordinate.
///
/// The bar, 1e-5 hartree/bohr, is the sum of two terms. The stencil's is
/// `h² |∂³E| / 6`: about 2e-7 for a third derivative of 1 hartree/bohr³, a
/// bond stretch's order. The convergence's is the larger: a state's energy,
/// unlike the average, is not stationary in the orbitals, so each displaced
/// energy carries an error first-order in the orbitals' residual,
/// `|∂E_I/∂κ| |δκ|`, and the difference divides it by `2h`. At
/// `conv_tol_grad` = 1e-7 the residual's floor was 2e-8 to 9e-8 in the
/// prototype, and the difference's error up to 1.4e-6; at PySCF's default
/// `sqrt(conv_tol)` = 1e-5 it was 1.1e-5, over the bar. The run's worst is
/// printed beside the bar.
///
/// The displaced energies are cold, each from its own RHF, so that the
/// reference shares no start with the gradient's point. Warm from the centre
/// they differed: at seed 5181's coordinate 2 the warm difference was 2.0e-5
/// off, the cold one 3.2e-7 (README, "What the probe found").
#[test]
fn gradient_against_central_difference() {
    let Some(pyscf) = backend("gradient_against_central_difference") else {
        return;
    };
    const H: f64 = 1e-3;
    const BAR: f64 = 1e-5;
    const STENCIL: f64 = H * H / 6.0;
    let (problem, settings) = (ethylene::problem(), settings());
    let mut worst = 0.0_f64;
    for seed in [5181, 5182, 5183] {
        let x = ethylene::displaced(seed, 0.05);
        let centre = pyscf
            .evaluate(&problem, &settings, &x, Some(0), None)
            .unwrap();
        let other = pyscf
            .evaluate(&problem, &settings, &x, Some(1), Some(&centre.converged))
            .unwrap();
        let gradients = [centre.gradient.unwrap(), other.gradient.unwrap()];
        for k in 0..x.len() {
            let energy = |step: f64| {
                let mut moved = x.clone();
                moved[k] += step;
                pyscf
                    .evaluate(&problem, &settings, &moved, None, None)
                    .unwrap()
                    .energies
            };
            let (plus, minus) = (energy(H), energy(-H));
            for (state, gradient) in gradients.iter().enumerate() {
                let difference = (plus[state] - minus[state]) / (2.0 * H);
                let error = (difference - gradient[k]).abs();
                worst = worst.max(error);
                assert!(
                    error <= BAR,
                    "seed {seed}, coordinate {k}, state {state}: analytic {}, difference {difference}",
                    gradient[k]
                );
            }
        }
    }
    eprintln!(
        "gradient against central difference: worst {worst:.2e} hartree/bohr, bar {BAR:.0e} \
         (stencil h²/6 = {STENCIL:.1e} per unit third derivative)"
    );
}
