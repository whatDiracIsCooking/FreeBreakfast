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

/// The state whose gradient is wanted, and nothing more.
fn gradient(state: usize) -> Want<'static> {
    Want {
        gradient: Some(state),
        ..Want::default()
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
        .evaluate(&problem, &settings, &x, &gradient(1), None)
        .unwrap();
    let warm = pyscf
        .evaluate(&problem, &settings, &x, &gradient(1), Some(&cold.converged))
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
            .evaluate(&problem, &settings, &x, &gradient(0), None)
            .unwrap();
        let other = pyscf
            .evaluate(
                &problem,
                &settings,
                &x,
                &gradient(1),
                Some(&centre.converged),
            )
            .unwrap();
        let gradients = [centre.gradient.unwrap(), other.gradient.unwrap()];
        for k in 0..x.len() {
            let energy = |step: f64| {
                let mut moved = x.clone();
                moved[k] += step;
                pyscf
                    .evaluate(&problem, &settings, &moved, &Want::default(), None)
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

/// `d_01·v` against the central difference of the state overlap,
/// `[O_01(R−hv, R+hv) − O_10(R−hv, R+hv)] / (4h)`, h = 1e-3 bohr, after
/// aligning each displaced state's sign by the overlap's diagonal, at 3
/// seeded geometries of ethylene twisted 30° off planarity and 3 seeded
/// directions; and `d_10 = −d_01` within 1e-8 at each.
///
/// The bar is `1e-4 |d_01·v| + 1e-6`. The stencil's error is
/// `(h²/6) ⟨φ_0|(v·∇)³φ_1⟩` and its kin, relative to `d_01·v` of order
/// `h² / ℓ²` for a length ℓ over which the states change: 1e-4 for ℓ of
/// 0.1 bohr, a twisted π system's shortest. The 1e-6 is the convergence's:
/// a residual `r` in a displaced point's orbitals or CI vectors moves `O_01`
/// by about `r / λ`, λ the SA Hessian's smallest eigenvalue (0.034 here),
/// and the difference divides it by `4h`. PySCF's own solvers left `r` at
/// 8e-7 in the CI and 1e-7 in the orbitals, which put seed 5182 1.7e-5 off
/// (4.2e-4 relative, #5261); the Newton polish takes it under 1e-10
/// (`Settings::polish_tol`), and the error left is the stencil's h²: 1.6e-5
/// to 2.3e-5 relative here, falling fourfold per halving of h in the
/// prototype.
/// The overlap takes the
/// core–active MO overlap in exactly (README, "The state overlap"):
/// neglected, it moved the difference by up to 1.7e-7 (1.4e-6 relative) in
/// the prototype, against largest elements of 4e-4 to 9e-4 at 2h. The
/// run's estimate, error and bar are printed per geometry, with the largest
/// core–active MO overlap element at the stencil's 2h.
#[test]
fn couplings_against_overlap_difference() {
    let Some(pyscf) = backend("couplings_against_overlap_difference") else {
        return;
    };
    const H: f64 = 1e-3;
    let (problem, settings) = (ethylene::problem(), settings());
    let (mut worst, mut core_active) = (0.0_f64, 0.0_f64);
    for seed in [5182, 5183, 5184] {
        let x = ethylene::twisted(30.0, seed, 0.05);
        let v = ethylene::direction(seed + 1000);
        let want = Want {
            couplings: vec![(0, 1), (1, 0)],
            ..Want::default()
        };
        let centre = pyscf
            .evaluate(&problem, &settings, &x, &want, None)
            .unwrap();
        let (d01, d10) = (&centre.couplings[0], &centre.couplings[1]);
        assert_eq!((d01.0, d01.1, d10.0, d10.1), (0, 1, 1, 0));
        for (a, b) in d01.2.iter().zip(&d10.2) {
            assert!((a + b).abs() <= 1e-8, "seed {seed}: d_01 {a}, d_10 {b}");
        }
        let moved =
            |step: f64| -> Vec<f64> { x.iter().zip(&v).map(|(x, v)| x + step * v).collect() };
        let against = |carried: &Converged, at: &[f64]| {
            let want = Want {
                overlap: Some(carried),
                ..Want::default()
            };
            pyscf
                .evaluate(&problem, &settings, at, &want, None)
                .unwrap()
        };
        let minus = against(&centre.converged, &moved(-H));
        let plus = against(&minus.converged, &moved(H));
        let o_cm = minus.overlap.unwrap().states;
        let o_mp = plus.overlap.unwrap();
        core_active = core_active.max(o_mp.core_active);
        let o_mp = o_mp.states;
        let sign = |o: &Matrix, i: usize| o.data[i * o.cols + i].signum();
        // The minus point's states aligned to the centre's, the plus point's
        // to the minus point's and so to the centre's.
        let sm = [sign(&o_cm, 0), sign(&o_cm, 1)];
        let sp = [sign(&o_mp, 0) * sm[0], sign(&o_mp, 1) * sm[1]];
        let aligned = |i: usize, j: usize| sm[i] * sp[j] * o_mp.data[i * o_mp.cols + j];
        let estimate = (aligned(0, 1) - aligned(1, 0)) / (4.0 * H);
        let analytic: f64 = d01.2.iter().zip(&v).map(|(d, v)| d * v).sum();
        let error = (estimate - analytic).abs();
        let bar = 1e-4 * analytic.abs() + 1e-6;
        eprintln!(
            "seed {seed}: d_01·v {analytic:.9e}, difference {estimate:.9e}, error {error:.2e}, bar {bar:.2e}"
        );
        worst = worst.max(error / bar);
        assert!(
            error <= bar,
            "seed {seed}: analytic {analytic}, difference {estimate}"
        );
    }
    eprintln!(
        "couplings against overlap difference: worst error {worst:.2} of its bar; \
         largest core–active MO overlap element at 2h = {:.0e} bohr: {core_active:.2e}",
        2.0 * H
    );
}

/// The overlap of a point with itself, taken by a warm call at the carried
/// point's geometry from its own orbitals and CI vectors, is the identity
/// within 1e-8 once each current state's sign is aligned by the diagonal:
/// no sign is fixed, and PySCF's warm call may return a CI vector negated.
#[test]
fn overlap_with_itself_is_the_identity() {
    let Some(pyscf) = backend("overlap_with_itself_is_the_identity") else {
        return;
    };
    let (problem, settings) = (ethylene::problem(), settings());
    let x = ethylene::twisted(30.0, 5182, 0.05);
    let carried = pyscf
        .evaluate(&problem, &settings, &x, &Want::default(), None)
        .unwrap();
    let want = Want {
        overlap: Some(&carried.converged),
        ..Want::default()
    };
    let same = pyscf
        .evaluate(&problem, &settings, &x, &want, Some(&carried.converged))
        .unwrap();
    let overlap = same.overlap.unwrap();
    let o = &overlap.states;
    assert_eq!((o.rows, o.cols), (2, 2));
    for i in 0..2 {
        for j in 0..2 {
            let aligned = o.data[i * 2 + j] * o.data[j * 2 + j].signum();
            let identity = if i == j { 1.0 } else { 0.0 };
            assert!(
                (aligned - identity).abs() <= 1e-8,
                "O_{i}{j} {} (aligned {aligned})",
                o.data[i * 2 + j]
            );
        }
    }
    eprintln!(
        "overlap with itself: {:?}, core–active {:.1e}",
        o.data, overlap.core_active
    );
}
