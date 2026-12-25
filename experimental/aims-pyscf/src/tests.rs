//! The acceptance checks. Each needs PySCF: without it a test fails and says
//! so, unless `FB_AIMS_PYSCF_SKIP=1`, under which it prints `SKIP` and
//! returns (README, "Telling a skipped run").

use super::*;

mod under_a_pulse;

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
        gradients: vec![state],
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
        let gradients = [&centre.gradients[0].1, &other.gradients[0].1];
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

/// The tests of the trait's backend ([`electronic::SaCasscf`]), through
/// `fb_aims`' [`Electronic`] alone.
mod through_the_trait {
    use fb_aims::electronic::{self as aims, Electronic, Persist};
    use fb_aims::gaussian::Gaussian;
    use fb_aims::trajectory::Tbf;

    use super::{backend, settings};
    use crate::electronic::SaCasscf;
    use crate::{Calls, Converged, ethylene, hessian};

    fn sa_casscf(test: &str) -> Option<SaCasscf> {
        let pyscf = backend(test)?;
        Some(SaCasscf::new(pyscf, ethylene::problem(), settings()))
    }

    fn calls(s: &SaCasscf) -> Calls {
        s.pyscf().calls().unwrap()
    }

    /// The calls `s` made since `before`.
    fn since(s: &SaCasscf, before: Calls) -> Calls {
        let now = calls(s);
        Calls {
            casscf: now.casscf - before.casscf,
            gradients: now.gradients - before.gradients,
            couplings: now.couplings - before.couplings,
            overlaps: now.overlaps - before.overlaps,
        }
    }

    fn only_overlap() -> aims::Want {
        aims::Want {
            overlap: true,
            ..aims::Want::default()
        }
    }

    /// (a) Through the trait, at 2 seeded geometries of ethylene twisted 30°
    /// and displaced up to 0.05 bohr (seeds 5185, 5186): `Point::gradient`
    /// of each state against a central difference of `Point::energies`,
    /// every coordinate, h = 1e-3, bar 1e-5 hartree/bohr; and
    /// `Point::coupling(0, 1)·v` against the overlap's central difference
    /// along a seeded direction, h = 1e-3, bar `1e-4 |d_01·v| + 1e-6`. Both
    /// bars are the low-level tests' (`gradient_against_central_difference`,
    /// `couplings_against_overlap_difference`), whose analysis holds here
    /// unchanged: the trait adds no arithmetic but the overlap's reshaping.
    /// The displaced energies are cold (no carried point), as there; the
    /// overlap's points are warm, each from the point it is taken against.
    ///
    /// The central call asks for both gradients and the pair, and the count
    /// shows exactly those kernels ran; each displaced energy's call asks
    /// for nothing, and returns and runs no gradient, coupling or overlap.
    #[test]
    fn gradients_and_couplings_against_differences() {
        let Some(mut s) = sa_casscf("gradients_and_couplings_against_differences") else {
            return;
        };
        const H: f64 = 1e-3;
        const GRADIENT_BAR: f64 = 1e-5;
        let (mut worst_gradient, mut worst_coupling) = (0.0_f64, 0.0_f64);
        for seed in [5185, 5186] {
            let x = ethylene::twisted(30.0, seed, 0.05);
            let want = aims::Want {
                gradients: vec![0, 1],
                couplings: vec![(0, 1)],
                ..aims::Want::default()
            };
            let before = calls(&s);
            let (centre, carried) = s.evaluate(&x, &want, None).unwrap();
            assert_eq!(
                since(&s, before),
                Calls {
                    casscf: 1,
                    gradients: 2,
                    couplings: 1,
                    overlaps: 0
                }
            );
            assert!(centre.overlap.is_none());
            let before = calls(&s);
            for k in 0..x.len() {
                let mut energy = |step: f64| {
                    let mut moved = x.clone();
                    moved[k] += step;
                    let (p, _) = s.evaluate(&moved, &aims::Want::default(), None).unwrap();
                    assert!(p.gradients.iter().all(Option::is_none));
                    assert!(p.couplings.is_empty() && p.overlap.is_none());
                    p.energies
                };
                let (plus, minus) = (energy(H), energy(-H));
                for state in 0..2 {
                    let analytic = centre.gradient(state).unwrap()[k];
                    let difference = (plus[state] - minus[state]) / (2.0 * H);
                    let error = (difference - analytic).abs();
                    worst_gradient = worst_gradient.max(error);
                    assert!(
                        error <= GRADIENT_BAR,
                        "seed {seed}, coordinate {k}, state {state}: analytic {analytic}, difference {difference}"
                    );
                }
            }
            assert_eq!(
                since(&s, before),
                Calls {
                    casscf: 2 * x.len(),
                    ..Calls::default()
                }
            );

            let v = ethylene::direction(seed + 1000);
            let moved =
                |step: f64| -> Vec<f64> { x.iter().zip(&v).map(|(x, v)| x + step * v).collect() };
            let (minus, at_minus) = s
                .evaluate(&moved(-H), &only_overlap(), Some(&carried))
                .unwrap();
            let (plus, _) = s
                .evaluate(&moved(H), &only_overlap(), Some(&at_minus))
                .unwrap();
            let (o_cm, o_mp) = (minus.overlap.unwrap(), plus.overlap.unwrap());
            let sm = [o_cm[0][0].signum(), o_cm[1][1].signum()];
            let sp = [o_mp[0][0].signum() * sm[0], o_mp[1][1].signum() * sm[1]];
            let aligned = |i: usize, j: usize| sm[i] * sp[j] * o_mp[i][j];
            let estimate = (aligned(0, 1) - aligned(1, 0)) / (4.0 * H);
            let d = centre.coupling(0, 1).unwrap();
            let analytic: f64 = d.iter().zip(&v).map(|(d, v)| d * v).sum();
            let error = (estimate - analytic).abs();
            let bar = 1e-4 * analytic.abs() + 1e-6;
            eprintln!(
                "seed {seed}: d_01·v {analytic:.9e}, difference {estimate:.9e}, error {error:.2e}, bar {bar:.2e}"
            );
            worst_coupling = worst_coupling.max(error / bar);
            assert!(
                error <= bar,
                "seed {seed}: analytic {analytic}, difference {estimate}"
            );
        }
        eprintln!(
            "through the trait: gradient worst {worst_gradient:.2e} hartree/bohr (bar {GRADIENT_BAR:.0e}), \
             coupling worst {worst_coupling:.2} of its bar"
        );
    }

    /// What is not wanted is neither in the `Point` nor computed: an
    /// energies-only call with a carried point (its start) runs no
    /// overlap; an overlap-only call no gradient or coupling; a call for
    /// state 1's gradient returns no state 0 gradient and runs one kernel.
    #[test]
    fn unasked_products_are_absent_and_not_computed() {
        let Some(mut s) = sa_casscf("unasked_products_are_absent_and_not_computed") else {
            return;
        };
        let x = ethylene::twisted(30.0, 5187, 0.05);
        let (_, carried) = s.evaluate(&x, &aims::Want::default(), None).unwrap();
        let y = ethylene::twisted(30.0, 5188, 0.05);

        let before = calls(&s);
        let (p, _) = s
            .evaluate(&y, &aims::Want::default(), Some(&carried))
            .unwrap();
        assert_eq!(p.gradients, vec![None, None]);
        assert!(p.couplings.is_empty() && p.overlap.is_none());
        assert_eq!(
            since(&s, before),
            Calls {
                casscf: 1,
                ..Calls::default()
            }
        );

        let before = calls(&s);
        let (p, _) = s.evaluate(&y, &only_overlap(), Some(&carried)).unwrap();
        assert_eq!(p.gradients, vec![None, None]);
        assert!(p.couplings.is_empty());
        assert_eq!(p.overlap.as_ref().map(Vec::len), Some(2));
        assert_eq!(
            since(&s, before),
            Calls {
                casscf: 1,
                overlaps: 1,
                ..Calls::default()
            }
        );

        let before = calls(&s);
        let want = aims::Want {
            gradients: vec![1, 1],
            ..aims::Want::default()
        };
        let (p, _) = s.evaluate(&y, &want, None).unwrap();
        assert!(p.gradient(0).is_none() && p.gradient(1).is_some());
        assert!(p.couplings.is_empty() && p.overlap.is_none());
        assert_eq!(
            since(&s, before),
            Calls {
                casscf: 1,
                gradients: 1,
                ..Calls::default()
            }
        );
    }

    /// The backend, each result kept.
    struct Recording<'a> {
        inner: &'a mut SaCasscf,
        made: Vec<(aims::Point, Converged)>,
    }

    impl Electronic for Recording<'_> {
        type Carried = Converged;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &aims::Want,
            carried: Option<&Converged>,
        ) -> Result<(aims::Point, Converged), aims::Error> {
            let made = self.inner.evaluate(geometry, want, carried)?;
            self.made.push(made.clone());
            Ok(made)
        }
    }

    const STATE: usize = 1;

    /// The backend whose first call returns `first`, a result it made for
    /// the same call, with state `STATE`'s sign flipped by hand, as PySCF
    /// might have returned it: the carried point's CI vector, the couplings
    /// with that state and the overlap's column for it negated. Later calls
    /// are the backend's own.
    struct Flipped<'a> {
        inner: &'a mut SaCasscf,
        first: Option<(aims::Point, Converged)>,
    }

    impl Electronic for Flipped<'_> {
        type Carried = Converged;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &aims::Want,
            carried: Option<&Converged>,
        ) -> Result<(aims::Point, Converged), aims::Error> {
            let Some((mut point, mut made)) = self.first.take() else {
                return self.inner.evaluate(geometry, want, carried);
            };
            assert_eq!(
                made.geometry, geometry,
                "the first call is the recorded one"
            );
            made.ci[STATE].data.iter_mut().for_each(|x| *x = -*x);
            for (i, j, d) in &mut point.couplings {
                if *i == STATE || *j == STATE {
                    d.iter_mut().for_each(|x| *x = -*x);
                }
            }
            for row in point.overlap.iter_mut().flatten() {
                row[STATE] = -row[STATE];
            }
            Ok((point, made))
        }
    }

    /// A TBF on state 1 at rest at twisted ethylene (seed 5189), dt = 20
    /// a.u., stepped twice by the backend (`a`) and, from a clone of its
    /// first point, twice with state 1's sign flipped by hand in the first
    /// step's result (`b`): so `b`'s second step is taken from a carried
    /// point whose CI vector was flipped. The flip is recovered: after the
    /// first step `b`'s `signs()[1]` is `a`'s negated and state 0's is
    /// `a`'s, and at both steps `b`'s aligned `d_01` and its states as the
    /// TBF holds them, `signs[J] · c_J`, are `a`'s within 1e-6.
    ///
    /// `b`'s first step replays `a`'s first result, flipped: two calls with
    /// the same inputs can return states of different signs (PySCF's
    /// states are fixed only up to a sign, and the polish's last rotation
    /// takes its sign from a near-diagonal 2 × 2 whose off-diagonal is
    /// rounding), so a second call would mix PySCF's flips into the hand's.
    /// The signs at the second step, two independent calls, are not
    /// compared; what the TBF holds is.
    ///
    /// The bar: the second steps differ only in their start, the flipped CI
    /// vector or not. Polished to a gradient of 1e-10
    /// (`Settings::polish_tol`), the two points differ by about `1e-10 / λ`
    /// (λ = 0.034, the SA Hessian's smallest eigenvalue), 3e-9 in the CI
    /// vectors and of that order relative in `d_01`; 1e-6 holds it with
    /// room, while a missed flip is off by `2 |d_01|` (0.67 here) and by
    /// twice the CI vector's largest element.
    #[test]
    fn tbf_recovers_a_flipped_carried_sign() {
        let Some(mut s) = sa_casscf("tbf_recovers_a_flipped_carried_sign") else {
            return;
        };
        const DT: f64 = 20.0;
        const BAR: f64 = 1e-6;
        let x = ethylene::twisted(30.0, 5189, 0.05);
        let masses: Vec<f64> = hessian::masses(s.pyscf(), &s.problem().symbols)
            .unwrap()
            .into_iter()
            .flat_map(|m| [m; 3])
            .collect();
        // The widths do not enter the motion.
        let g = Gaussian::new(x.clone(), vec![0.0; x.len()], 0.0, vec![1.0; x.len()]);
        let first = Tbf::new(&mut s, g, STATE, &masses, vec![(0, 1)]).unwrap();
        let (mut a, mut b) = (first.clone(), first);
        let mut recording = Recording {
            inner: &mut s,
            made: Vec::new(),
        };
        let mut steps = Vec::new();
        for _ in 0..2 {
            a.step(&mut recording, DT).unwrap();
            steps.push(a.clone());
        }
        let first = recording.made.swap_remove(0);
        let mut flipped = Flipped {
            inner: &mut s,
            first: Some(first),
        };
        for (n, a) in steps.iter().enumerate() {
            b.step(&mut flipped, DT).unwrap();
            if n == 0 {
                assert_eq!(b.signs()[0], a.signs()[0]);
                assert_eq!(
                    b.signs()[STATE],
                    -a.signs()[STATE],
                    "the flip is not in the signs"
                );
            }
            let (da, db) = (
                a.point().coupling(0, 1).unwrap(),
                b.point().coupling(0, 1).unwrap(),
            );
            let norm = da.iter().map(|d| d * d).sum::<f64>().sqrt();
            let off = da
                .iter()
                .zip(db)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            let mut states = 0.0_f64;
            for j in 0..2 {
                let (ca, cb) = (&a.carried().ci[j].data, &b.carried().ci[j].data);
                for (x, y) in ca.iter().zip(cb) {
                    states = states.max((a.signs()[j] * x - b.signs()[j] * y).abs());
                }
            }
            eprintln!(
                "step {}: signs {:?} against {:?}, |d_01| {norm:.3e}, aligned d_01 off by {off:.1e}, \
                 states off by {states:.1e}",
                n + 1,
                b.signs(),
                a.signs()
            );
            assert!(norm > 1e3 * BAR, "|d_01| = {norm} is too small to tell");
            assert!(off <= BAR, "step {}: aligned d_01 off by {off}", n + 1);
            assert!(states <= BAR, "step {}: states off by {states}", n + 1);
        }
    }

    /// Each refusal is its named variant, before PySCF is called; a CASSCF
    /// stopped at its one-macro-iteration cap is `NotConverged`; and the carried
    /// point reads back to the bit.
    #[test]
    fn refusals_and_the_carried_bytes() {
        let Some(mut s) = sa_casscf("refusals_and_the_carried_bytes") else {
            return;
        };
        let x = ethylene::geometry();
        let before = calls(&s);
        let refused =
            |s: &mut SaCasscf, x: &[f64], want: aims::Want| s.evaluate(x, &want, None).unwrap_err();
        assert_eq!(
            refused(&mut s, &x[..17], aims::Want::default()),
            aims::Error::Geometry {
                expected: 18,
                got: 17
            }
        );
        let state = aims::Want {
            gradients: vec![2],
            ..aims::Want::default()
        };
        assert_eq!(
            refused(&mut s, &x, state),
            aims::Error::State {
                state: 2,
                states: 2
            }
        );
        let pair = aims::Want {
            couplings: vec![(1, 1)],
            ..aims::Want::default()
        };
        assert_eq!(refused(&mut s, &x, pair), aims::Error::Pair { state: 1 });
        assert_eq!(refused(&mut s, &x, only_overlap()), aims::Error::NoCarried);
        assert_eq!(since(&s, before), Calls::default());

        let (_, carried) = s.evaluate(&x, &aims::Want::default(), None).unwrap();
        let bytes = s.carried_out(&carried);
        assert_eq!(s.carried_in(&bytes).unwrap(), carried);
        assert!(s.carried_in(&bytes[..bytes.len() - 1]).is_err());
        assert!(s.carried_in(&[bytes.as_slice(), &[0; 8]].concat()).is_err());
        let other = Converged {
            geometry: vec![0.0; 3],
            ..carried.clone()
        };
        assert!(matches!(
            s.evaluate(&x, &aims::Want::default(), Some(&other)),
            Err(aims::Error::Backend(_))
        ));

        let pyscf = backend("refusals_and_the_carried_bytes").unwrap();
        let capped = crate::Settings {
            max_cycle_macro: 1,
            ..settings()
        };
        let mut short = SaCasscf::new(pyscf, ethylene::problem(), capped);
        let stopped = short
            .evaluate(
                &ethylene::twisted(30.0, 5190, 0.05),
                &aims::Want::default(),
                None,
            )
            .unwrap_err();
        assert!(
            matches!(stopped, aims::Error::NotConverged { .. }),
            "{stopped:?}"
        );
    }
}

/// One TBF on S1 of ethylene (#5189, README, "One TBF") and of methaniminium
/// (#7078, "A second molecule"), from the S0 minimum: energy conservation
/// against Verlet's estimate, its `dt²` law, and no root flip.
mod one_tbf {
    use std::path::Path;

    use fb_aims::gaussian::Gaussian;
    use fb_aims::initial::Widths;
    use fb_aims::trajectory::Tbf;

    use super::{backend, settings};
    use crate::config::Config;
    use crate::electronic::SaCasscf;
    use crate::trajectory::{Record, advance, begin, momentum, per_coordinate};
    use crate::{Converged, Problem, Pyscf, Want, ethylene, hessian};

    /// S1, the ππ* state, as the issue asks.
    const STATE: usize = 1;
    /// The issue's coarse step, a.u.; the halving check takes `DT / 2`.
    const DT: f64 = 10.0;
    /// 12 steps of `DT` and 24 of `DT / 2`, 120 a.u. each, from one cold
    /// start: 37 calls at about 2.4 s (with the overlap and the polish; 2
    /// PySCF threads, `nproc` 2), about 90 s, under the issue's two minutes.
    const STEPS: usize = 12;
    /// The seeded start's kinetic energy, hartree, and its seed.
    const KINETIC: f64 = 0.01;
    const SEED: u64 = 5189;
    /// No root flip on this path: every step's `U_JJ` is above this.
    const OVERLAP_BAR: f64 = 0.9;

    /// What a step leaves for the checks: its record, the centre, the
    /// gradient of the TBF's state and the converged point.
    struct Taken {
        record: Record,
        centre: Vec<f64>,
        gradient: Vec<f64>,
        converged: Converged,
    }

    fn taken(tbf: &Tbf<Converged>, record: Record) -> Taken {
        Taken {
            record,
            centre: tbf.gaussian().centre.clone(),
            gradient: tbf.point().gradient(STATE).unwrap().to_vec(),
            converged: tbf.carried().clone(),
        }
    }

    /// `steps` steps of `dt` from `start`, its first point included.
    fn path(
        backend: &mut SaCasscf,
        mut tbf: Tbf<Converged>,
        first: &Record,
        dt: f64,
        steps: usize,
    ) -> Vec<Taken> {
        let mut out = vec![taken(&tbf, first.clone())];
        for n in 1..=steps {
            let record =
                advance(backend, &mut tbf, dt).unwrap_or_else(|e| panic!("dt {dt}, step {n}: {e}"));
            out.push(taken(&tbf, record));
        }
        out
    }

    /// The largest `|E_n − E_0|`.
    fn excursion(path: &[Taken]) -> f64 {
        let e0 = path[0].record.total();
        path.iter()
            .map(|t| (t.record.total() - e0).abs())
            .fold(0.0, f64::max)
    }

    /// Velocity Verlet's leading-order excursion, `2 Δt² max|H₂|` with
    /// `|H₂| ≤ |vᵀ∇∇E v|/12 + ∇Eᵀ M⁻¹ ∇E/24` (`fb_aims::trajectory`'s
    /// `check_energy`; Hairer, Lubich & Wanner 2006, IX.8). The curvature
    /// along the path is the largest force change per step: with the
    /// step's mean velocity `v̄ = (x_{n+1} − x_n)/Δt` (exact in Verlet),
    /// `vᵀ∇∇E v ≈ v̄ · (∇E_{n+1} − ∇E_n)/Δt`, which costs no call. Its
    /// error is the next order in `Δt`, `(ω Δt)²` relative, about 2e-2 at
    /// the C–H stretch's ω = 0.0155 and Δt = 10.
    fn verlet_estimate(path: &[Taken], masses: &[f64], dt: f64) -> f64 {
        let force = |t: &Taken| -> f64 {
            t.gradient
                .iter()
                .zip(masses)
                .map(|(g, m)| g * g / m)
                .sum::<f64>()
                / 24.0
        };
        let mut h2 = force(&path[0]);
        for w in path.windows(2) {
            let curvature: f64 = (0..masses.len())
                .map(|k| {
                    let v = (w[1].centre[k] - w[0].centre[k]) / dt;
                    v * (w[1].gradient[k] - w[0].gradient[k]) / dt
                })
                .sum();
            h2 = h2.max(curvature.abs() / 12.0 + force(&w[0]).max(force(&w[1])));
        }
        2.0 * dt * dt * h2
    }

    /// From the S0 minimum `x0` of `problem` with the seeded
    /// momentum of [`KINETIC`] hartree, on S1: at Δt = 10 the total
    /// energy's largest excursion over `steps` steps is within
    /// [`verlet_estimate`]; at Δt = 5 over the same time it is smaller
    /// by `(10/5)² = 4` to the next order (3 to 5, the issue's band); and
    /// every step's overlap diagonal exceeds [`OVERLAP_BAR`] at both steps.
    /// Returns the Δt = 10 path.
    fn conserved(pyscf: Pyscf, problem: Problem, x0: Vec<f64>, steps: usize) -> Vec<Taken> {
        let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols).unwrap());
        let widths = Widths::default().per_coordinate(&problem.symbols).unwrap();
        let p0 = momentum(&masses, KINETIC, SEED);
        let mut backend_ = SaCasscf::new(pyscf, problem, settings());
        let gaussian = Gaussian::new(x0, p0, 0.0, widths);
        let (tbf, first) = begin(&mut backend_, gaussian, STATE, &masses).unwrap();
        assert!((first.kinetic - KINETIC).abs() <= 1e-12 * KINETIC);

        let coarse = path(&mut backend_, tbf.clone(), &first, DT, steps);
        let fine = path(&mut backend_, tbf, &first, DT / 2.0, 2 * steps);
        for (dt, path) in [(DT, &coarse), (DT / 2.0, &fine)] {
            for (n, t) in path.iter().enumerate().skip(1) {
                for (j, u) in t.record.overlap.iter().enumerate() {
                    assert!(
                        *u > OVERLAP_BAR,
                        "root flip: dt {dt}, step {n}, U_{j}{j} = {u} not above {OVERLAP_BAR}"
                    );
                }
            }
        }
        let smallest = coarse
            .iter()
            .chain(&fine)
            .flat_map(|t| t.record.overlap.iter().copied())
            .fold(f64::INFINITY, f64::min);
        let (e10, e5) = (excursion(&coarse), excursion(&fine));
        let bar = verlet_estimate(&coarse, &masses, DT);
        let ratio = e10 / e5;
        let warm = |p: &[Taken]| {
            p[1..].iter().map(|t| t.record.iterations).sum::<usize>() as f64 / (p.len() - 1) as f64
        };
        println!(
            "dt {DT}: excursion {e10:.3e}, Verlet estimate {bar:.3e} ({:.3} of it); \
             dt {}: excursion {e5:.3e}, estimate {:.3e}; ratio {ratio:.3}; \
             smallest U_JJ {smallest:.6}; iterations cold {}, warm mean {:.2} and {:.2}",
            e10 / bar,
            DT / 2.0,
            verlet_estimate(&fine, &masses, DT / 2.0),
            first.iterations,
            warm(&coarse),
            warm(&fine)
        );
        assert!(
            e10 <= bar,
            "excursion {e10:e} over the Verlet estimate {bar:e}"
        );
        // The estimate is the excursion's own order, not a loose bound.
        assert!(e10 >= 1e-3 * bar, "excursion {e10:e}, estimate {bar:e}");
        assert!(
            (3.0..=5.0).contains(&ratio),
            "dt² law: excursions {e10:e} at dt {DT}, {e5:e} at dt {}, ratio {ratio}",
            DT / 2.0
        );
        coarse
    }

    #[test]
    fn energy_is_conserved_on_s1_of_ethylene() {
        let Some(pyscf) = backend("energy_is_conserved_on_s1_of_ethylene") else {
            return;
        };
        conserved(pyscf, ethylene::problem(), hessian::ethylene_s0(), STEPS);
    }

    /// The least share of either active orbital in the π p functions of C and
    /// N: over half, so neither is more a σ orbital than a π one.
    const PI_BAR: f64 = 0.5;

    /// `examples/methaniminium.toml`'s molecule at its S0 minimum.
    fn methaniminium() -> (Problem, Vec<f64>) {
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let c = Config::load(&examples.join("methaniminium.toml")).unwrap();
        (c.problem(), c.geometry().unwrap())
    }

    /// Methaniminium for 200 a.u., to ethylene's bar; its active orbitals are
    /// π and π* at every step.
    #[test]
    fn energy_is_conserved_on_s1_of_methaniminium() {
        let Some(pyscf) = backend("energy_is_conserved_on_s1_of_methaniminium") else {
            return;
        };
        let (problem, x0) = methaniminium();
        let path = conserved(pyscf.again(), problem.clone(), x0, 20);
        let mut least = f64::INFINITY;
        for (n, t) in path.iter().enumerate() {
            let (a, _) = pyscf.pi_share(&problem, &t.converged, &[0, 1]).unwrap();
            assert!(a > PI_BAR, "step {n}: {a} of an active orbital is pi");
            least = least.min(a);
        }
        println!("least pi share of an active orbital over the path: {least:.4}");
    }

    /// `Pyscf::pi_share` tells π from σ. At the minima of ethylene, turned out
    /// of every plane of the axes, and of methaniminium both active orbitals
    /// are π; with a σ orbital of the core in the place of either, the least
    /// share is 0 and the most still a π orbital's.
    #[test]
    fn the_active_orbitals_are_pi_and_a_sigma_one_is_seen() {
        let Some(pyscf) = backend("the_active_orbitals_are_pi_and_a_sigma_one_is_seen") else {
            return;
        };
        let turned = ethylene::turned(&hessian::ethylene_s0(), &[1.0, 2.0, -0.5], 40.0);
        for (problem, x) in [(ethylene::problem(), turned), methaniminium()] {
            let made = pyscf.evaluate(&problem, &settings(), &x, &Want::default(), None);
            let mut point = made.unwrap().converged;
            let (least, most) = pyscf.pi_share(&problem, &point, &[0, 1]).unwrap();
            println!("{:?}: pi shares {least:.4} to {most:.4}", problem.symbols);
            assert!(least > 0.9 && most < 1.0 + 1e-12, "{least} {most}");
            // 16 electrons: orbitals 0 to 6 doubly occupied, 7 and 8 active.
            for active in [7, 8] {
                let mut mixed = point.clone();
                for row in mixed.mo.data.chunks_exact_mut(point.mo.cols) {
                    row.swap(6, active);
                }
                let (least, most) = pyscf.pi_share(&problem, &mixed, &[0, 1]).unwrap();
                assert!(least < 1e-6 && most > 0.9, "{active}: {least} {most}");
            }
            assert!(pyscf.pi_share(&problem, &point, &[0, 6]).is_err());
            point.geometry.truncate(3);
            assert!(pyscf.pi_share(&problem, &point, &[0, 1]).is_err());
        }
    }
}

/// Spawning on ethylene from a start beside the twisted-pyramidalised
/// intersection (#5190, README, "Spawning on ethylene").
mod spawning_on_ethylene {
    use std::collections::HashSet;
    use std::time::Instant;

    use fb_aims::basis::{Coupling, Elements, Propagator};
    use fb_aims::electronic::{self as aims, Electronic, Overlaps, Point};
    use fb_aims::gaussian::Gaussian;
    use fb_aims::initial::Widths;
    use fb_aims::run::{self, Counted, Outcome};
    use fb_aims::spawn::{self, Direction};

    use super::{backend, settings};
    use crate::electronic::SaCasscf;
    use crate::spawning::{self, Error, STATES};
    use crate::trajectory::per_coordinate;
    use crate::{Converged, Frame, ethylene, hessian};

    /// The step, a.u.: #5189's.
    const DT: f64 = 10.0;
    /// The readout. The coupling's maximum is near t = 45 on the start's
    /// straight path and `Λ` is above `Λ_spawn` from t = 0 (README), so the
    /// first child is made at its maximum (t = 40, seen at t = 50) and
    /// propagated back to t = 0, and the rebuilt basis runs to t = 50 again:
    /// about 55 calls, about 200 s at 2 PySCF threads.
    const TIME: f64 = 50.0;
    /// The issue's bar on a child's classical energy against its parent's,
    /// the CASSCF's energy tolerance.
    const ENERGY_BAR: f64 = 1e-8;
    /// The lower state's population at the readout is above this: a child
    /// with no population would hold rounding, under 1e-15.
    const LOWER_BAR: f64 = 1e-6;

    /// One call: the geometry's bits, the request, and the carried point's
    /// geometry and CI vectors' bits.
    type Call = (
        Vec<u64>,
        Vec<usize>,
        Vec<(usize, usize)>,
        bool,
        Option<Vec<u64>>,
    );

    /// [`SaCasscf`], logging every call.
    struct Logged {
        inner: SaCasscf,
        calls: Vec<Call>,
        /// The two points of every overlap: their geometries', orbitals' and
        /// CI vectors' bits.
        overlaps: Vec<[Vec<u64>; 2]>,
    }

    impl Overlaps for Logged {
        fn between(&mut self, a: &Converged, b: &Converged) -> Result<Vec<Vec<f64>>, aims::Error> {
            let bits = |c: &Converged| {
                let ci = c.ci.iter().flat_map(|c| &c.data);
                let all = c.geometry.iter().chain(&c.mo.data).chain(ci);
                all.map(|x| x.to_bits()).collect()
            };
            self.overlaps.push([bits(a), bits(b)]);
            self.inner.between(a, b)
        }
    }

    impl Electronic for Logged {
        type Carried = Converged;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &aims::Want,
            carried: Option<&Converged>,
        ) -> Result<(Point, Converged), aims::Error> {
            let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let carried_bits = carried.map(|c| {
                let mut b = bits(&c.geometry);
                for ci in &c.ci {
                    b.extend(bits(&ci.data));
                }
                b
            });
            self.calls.push((
                bits(geometry),
                want.gradients.clone(),
                want.couplings.clone(),
                want.overlap,
                carried_bits,
            ));
            self.inner.evaluate(geometry, want, carried)
        }
    }

    /// One TBF on S1 at `spawning::beside_seam` (ethylene twisted 90° and
    /// its second CH2 pyramidalised 120°, the two angles moving at 0.02 and
    /// −0.08 °/a.u.: toward the crossing near 114° and off the mirror plane
    /// along the coupling), widths from `fb_aims::initial::Widths`, run by
    /// `fb_aims::run::run_overlapping` at `spawning::settings(DT, TIME, mode, direction)`
    /// by the mode's propagator (`spawning::propagator`) over a backend in its
    /// frame (`spawning::frame`),
    /// with `elements` (centroid elements screened at 1e-3, `Spawning::new`,
    /// the evaluation cache on), its acceptance common to every run checked:
    ///
    /// - a child is spawned and propagated back; every child's classical
    ///   energy is its parent's within [`ENERGY_BAR`] (`β` is solved from
    ///   the direction's energies and the child's energy is its own
    ///   start's: both cold- or warm-converged to the polish's 1e-10, so they
    ///   agree to about 1e-11); every back-propagation's excursion is within
    ///   its Verlet estimate `spawn::Back::verlet_bar`;
    /// - the norm's drift is within the integrator's bound `Outcome::norm_bound`,
    ///   and 1e-12 for rounding under the orthonormal propagator, whose bound is 0;
    /// - no call is made twice (the same geometry and request from the same
    ///   carried point) across the rebuild, no overlap of two points either,
    ///   and `Counted` counts the calls;
    /// - the two populations sum to the norm within 1e-12 of it.
    ///
    /// `Elements::Quadrature` is refused by name before any call. Returns
    /// the outcome and the backend, `None` for a skipped run.
    fn beside_the_seam(
        test: &str,
        mode: Coupling,
        direction: Direction,
        elements: Elements,
    ) -> Option<(Outcome<Converged>, Counted<Logged>)> {
        let pyscf = backend(test)?;
        let problem = ethylene::problem();
        let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols).unwrap());
        let widths = Widths::default().per_coordinate(&problem.symbols).unwrap();
        let settings = crate::Settings {
            frame: spawning::frame(None, mode).unwrap(),
            ..settings()
        };
        let sa = SaCasscf::new(pyscf, problem, settings);
        let mut counted = Counted::new(Logged {
            inner: sa,
            calls: Vec::new(),
            overlaps: Vec::new(),
        });
        let (x0, p0) = spawning::beside_seam(&masses);
        let gaussian = Gaussian::new(x0, p0, 0.0, widths);

        let settings = run::Settings {
            elements,
            propagator: spawning::propagator(None, None, mode).unwrap(),
            prune: None,
            ..spawning::settings(DT, TIME, mode, direction)
        };
        let quadrature = run::Settings {
            elements: Elements::Quadrature(3),
            ..settings
        };
        let refused = spawning::basis(&mut counted, gaussian.clone(), 1, &masses, &quadrature);
        assert_eq!(refused.unwrap_err(), Error::Quadrature(3));
        assert!(counted.inner.calls.is_empty());

        let began = Instant::now();
        let basis = spawning::basis(&mut counted, gaussian, 1, &masses, &settings).unwrap();
        let o = run::run_overlapping(&mut counted, basis, STATES, &settings).unwrap();
        let wall = began.elapsed().as_secs_f64();

        for s in &o.spawns {
            println!(
                "spawn at t {} (joined {}): {} -> {} on {}, energy error {:.3e}, back {} steps, \
                 excursion {:.3e}, Verlet estimate {:.3e}",
                s.time,
                s.joined,
                s.parent,
                s.child,
                s.state,
                s.energy_error,
                s.back.steps,
                s.back.energy_excursion,
                s.back.verlet_bar
            );
        }
        let norm = o.basis.norm();
        let populations = o.basis.populations(STATES);
        let kernels = counted.inner.inner.pyscf().calls().unwrap();
        println!(
            "{mode:?}, {direction:?}, {elements:?}: {} TBFs, {} refusals, {} overlapped, {} screened; norm \
             {norm:.12}, drift {:.3e}, bound {:.3e}; populations {populations:?}; {} evaluations \
             ({} with a coupling), {} overlaps, {} retried cold; PySCF {kernels:?}; {wall:.1} s",
            o.basis.tbfs().len(),
            o.refusals.len(),
            o.overlapped,
            o.basis.record().screened,
            o.norm_drift,
            o.norm_bound,
            counted.count.total,
            counted.count.coupling,
            counted.count.overlaps,
            counted.inner.inner.retries()
        );

        assert!(
            o.spawns.iter().any(|s| s.back.steps > 0),
            "no child propagated back: {:?}, refusals {:?}",
            o.spawns,
            o.refusals
        );
        for s in &o.spawns {
            assert!(
                s.energy_error.abs() <= ENERGY_BAR,
                "child {}: energy error {:e}",
                s.child,
                s.energy_error
            );
            assert!(
                s.back.energy_excursion <= s.back.verlet_bar,
                "child {}: back-propagation excursion {:e} over its estimate {:e}",
                s.child,
                s.back.energy_excursion,
                s.back.verlet_bar
            );
        }
        // The orthonormal step's bound is what it projected out, here 0, so
        // 1e-12 is allowed for rounding; the midpoint's bound is held as it is.
        let rounding = match settings.propagator {
            Propagator::Orthonormal { .. } => 1e-12,
            Propagator::Midpoint => 0.0,
        };
        assert!(
            o.norm_drift <= o.norm_bound + rounding,
            "norm drift {:e} over its bound {:e}",
            o.norm_drift,
            o.norm_bound
        );

        let mut seen = HashSet::new();
        for call in &counted.inner.calls {
            assert!(
                seen.insert(call),
                "evaluated twice: geometry {:?}, gradients {:?}, couplings {:?}",
                call.0
                    .iter()
                    .map(|b| f64::from_bits(*b))
                    .collect::<Vec<_>>(),
                call.1,
                call.2
            );
        }
        assert_eq!(counted.count.total, counted.inner.calls.len());
        let points: HashSet<_> = counted.inner.overlaps.iter().collect();
        assert_eq!(points.len(), counted.inner.overlaps.len());
        assert_eq!(counted.count.overlaps, points.len());

        let sum: f64 = populations.iter().sum();
        assert!((sum - norm).abs() <= 1e-12 * norm, "{sum} against {norm}");
        Some((o, counted))
    }

    /// [`beside_the_seam`] in mode `Vector` along `d` (#5190), and the
    /// lower state's population is above [`LOWER_BAR`] at the readout.
    #[test]
    fn a_child_is_spawned_beside_the_seam() {
        let Some((o, _)) = beside_the_seam(
            "a_child_is_spawned_beside_the_seam",
            Coupling::Vector,
            Direction::Coupling,
            Elements::Centroid,
        ) else {
            return;
        };
        let lower = o.basis.populations(STATES)[0] / o.basis.norm();
        assert!(lower > LOWER_BAR, "lower population {lower:e}");
    }

    /// [`beside_the_seam`] in mode `Overlap` along the gradient difference
    /// (#5423): neither the run nor a spawn asks for a coupling, so PySCF
    /// runs no coupling kernel and `Counted` counts no coupling evaluation.
    #[test]
    fn a_child_is_spawned_beside_the_seam_in_mode_overlap() {
        let Some((_, counted)) = beside_the_seam(
            "a_child_is_spawned_beside_the_seam_in_mode_overlap",
            Coupling::Overlap,
            Direction::GradientDifference,
            Elements::Centroid,
        ) else {
            return;
        };
        let kernels = counted.inner.inner.pyscf().calls().unwrap();
        assert_eq!(kernels.couplings, 0, "{kernels:?}");
        assert_eq!(counted.count.coupling, 0);
    }

    /// [`beside_the_seam`] in mode `Vector` along `d` with
    /// `Elements::Centres` (#5425): no pair makes a call, so `Counted`'s
    /// total is exactly what the record gives for the TBFs and the spawns
    /// alone (as `fb_aims::run`'s `derived`, with no centroid): the initial
    /// TBF's evaluation, each TBF's steps from the point it joined, per
    /// spawn the direction's evaluation and the child's start, for a first
    /// child the Verlet estimate's two at the spawn and, propagated back,
    /// one a step and two a step back (and the parent's repeated spawn met
    /// again there, refused as overlapped, a lookup unless capped), one
    /// direction's evaluation per refusal but a capped one, and one per
    /// repeated spawn refused as overlapped. No pair-end is screened: the
    /// screen has no effect.
    #[test]
    fn a_child_is_spawned_beside_the_seam_at_the_centres() {
        let Some((o, counted)) = beside_the_seam(
            "a_child_is_spawned_beside_the_seam_at_the_centres",
            Coupling::Vector,
            Direction::Coupling,
            Elements::Centres,
        ) else {
            return;
        };
        assert_eq!(o.basis.elements(), Elements::Centres);
        assert_eq!(o.basis.record().screened, 0);
        no_pair_evaluated(&o, &counted);
    }

    /// [`beside_the_seam`] in mode `Crude` along `d` (#6240), the couplings
    /// and overlaps following the nuclei: as at the centres, the count of
    /// evaluations is the record's with none for a pair, so none was at a
    /// centroid; and the overlaps between two TBFs' points are one for each
    /// pair at each point from the later of its two joins.
    #[test]
    fn a_child_is_spawned_beside_the_seam_in_mode_crude() {
        let Some((o, counted)) = beside_the_seam(
            "a_child_is_spawned_beside_the_seam_in_mode_crude",
            Coupling::Crude,
            Direction::Coupling,
            Elements::Centroid,
        ) else {
            return;
        };
        assert_eq!(counted.inner.inner.frame(), Frame::Follow);
        assert_eq!(o.basis.record().screened, 0);
        let (joined, steps) = no_pair_evaluated(&o, &counted);
        let pairs: usize = (0..joined.len())
            .flat_map(|b| (0..b).map(move |a| (a, b)))
            .map(|(a, b)| steps - joined[a].max(joined[b]) + 1)
            .sum();
        assert_eq!(counted.count.overlaps, pairs, "TBFs joined at {joined:?}");
    }

    /// `Counted`'s total is what `o`'s record gives for the TBFs and the
    /// spawns alone (`a_child_is_spawned_beside_the_seam_at_the_centres`).
    /// Returns the point each TBF joined at, and the run's steps.
    fn no_pair_evaluated(o: &Outcome<Converged>, counted: &Counted<Logged>) -> (Vec<usize>, usize) {
        let steps = (TIME / DT).round() as usize;
        let mut joined = vec![0; o.basis.tbfs().len()];
        for s in &o.spawns {
            joined[s.child] = (s.joined / DT).round() as usize;
        }
        let tbf_steps: usize = joined.iter().map(|&j| steps - j).sum();
        let capped = |t: f64| {
            o.refusals
                .iter()
                .any(|(r, why)| *r == t && matches!(why, spawn::Refusal::Capped(_)))
        };
        let spawns: usize = o
            .spawns
            .iter()
            .map(|s| match (s.back.verlet_bar > 0.0, s.back.steps) {
                (false, _) => 2,
                (true, 0) => 4,
                (true, back) => 3 + 3 * back + usize::from(capped(s.time)),
            })
            .sum();
        let refused = o
            .refusals
            .iter()
            .filter(|(_, r)| !matches!(r, spawn::Refusal::Capped(_)))
            .count();
        assert_eq!(
            counted.count.total,
            1 + tbf_steps + spawns + refused + o.overlapped,
            "TBF steps {tbf_steps}, spawns {spawns}, refused {refused}, overlapped {}",
            o.overlapped
        );
        (joined, steps)
    }
}

/// The `aims` binary's configuration, its average, and a PySCF run stopped
/// and resumed (README, "The `aims` binary").
mod the_aims_binary {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use fb_aims::checkpoint::LATEST;
    use fb_aims::electronic::{Signs, Surrogate};
    use fb_aims::grid::Packet;
    use fb_aims::hessian::Hessian;
    use fb_aims::initial::{self, NormalModes};
    use fb_aims::model::{Cone, Diabatic};
    use fb_aims::run::{self, Ended, Files, POPULATIONS, StoppedBy, TBFS};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use fb_aims::basis::{Coupling, Elements, Propagator};
    use fb_aims::spawn::Direction;
    use fb_aims::trajectory::Flip;

    use super::{THREADS, backend};
    use crate::config::{self, Begin, Config, Error};
    use crate::ensemble;
    use crate::spawning::{SWARM_SCALE, members};
    use crate::{Frame, Settings};

    pub(super) fn examples() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples")
    }

    pub(super) fn example() -> String {
        fs::read_to_string(examples().join("ethylene.toml")).unwrap()
    }

    /// The example in mode `"vector"`, whose propagator is the midpoint.
    pub(super) fn vector_example() -> String {
        example().replace("dt = 10.0", "mode = \"vector\"\ndt = 10.0")
    }

    /// A fresh directory for `test`'s files.
    pub(super) fn scratch(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fb-aims-pyscf-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    pub(super) fn refusal(text: &str) -> String {
        match Config::parse(text, &examples()) {
            Err(Error::Config(m)) => m,
            other => panic!("not refused: {other:?}"),
        }
    }

    /// The example parses; an unknown key, in a table or at the top, a
    /// value out of range and an unknown mode, direction or elements are
    /// refused naming the key.
    #[test]
    fn a_config_with_an_unknown_key_is_refused_by_name() {
        let text = example();
        let c = Config::parse(&text, &examples()).unwrap();
        assert_eq!(c.problem().symbols, crate::ethylene::problem().symbols);
        assert_eq!(c.sampling.hessian, examples().join("ethylene-s0.hessian"));
        assert_eq!(c.run_dir(7), examples().join("ethylene-runs/sample-7"));

        let typo = text.replace("dt = 10.0", "dt = 10.0\ntimestep = 5.0");
        let m = refusal(&typo);
        assert!(m.contains("unknown field `timestep`"), "{m}");
        let table = format!("{text}\n[solver]\nthreads = 4\n");
        let m = refusal(&table);
        assert!(m.contains("unknown field `solver`"), "{m}");
        let width = text.replace("# widths = {", "widths = { O = -1.0 } # {");
        let m = refusal(&width);
        assert!(m.contains("dynamics.widths.O"), "{m}");
        let state = text.replace("initial_state = 1", "initial_state = 2");
        let m = refusal(&state);
        assert!(m.contains("dynamics.initial_state = 2"), "{m}");

        // The mode and the direction: `Crude` along `d` by default, the
        // others by name, and an unknown name refused naming the key and
        // the names allowed (#5423).
        let s = c.settings();
        assert_eq!(s.mode, Coupling::Crude);
        assert_eq!(s.spawning.direction, Direction::Coupling);
        let named = text.replace(
            "dt = 10.0",
            "dt = 10.0\nmode = \"overlap\"\ndirection = \"gradient-difference\"",
        );
        let s = Config::parse(&named, &examples()).unwrap().settings();
        assert_eq!(s.mode, Coupling::Overlap);
        assert_eq!(s.spawning.direction, Direction::GradientDifference);
        let momentum = text.replace("dt = 10.0", "dt = 10.0\ndirection = \"momentum\"");
        let s = Config::parse(&momentum, &examples()).unwrap().settings();
        assert_eq!(s.spawning.direction, Direction::Momentum);
        let mode = text.replace("dt = 10.0", "dt = 10.0\nmode = \"scalar\"");
        let m = refusal(&mode);
        assert!(
            m.contains(r#"dynamics.mode = "scalar": not one of "vector", "overlap""#),
            "{m}"
        );
        let direction = text.replace("dt = 10.0", "dt = 10.0\ndirection = \"d\"");
        let m = refusal(&direction);
        assert!(
            m.contains(
                r#"dynamics.direction = "d": not one of "coupling", "gradient-difference", "momentum""#
            ),
            "{m}"
        );

        // The elements: at the centroid by default, at the centres by name,
        // `"quadrature"` and an unknown name refused naming the key, all
        // before any PySCF call (#5425).
        assert_eq!(c.settings().elements, Elements::Centroid);
        let text = vector_example();
        let centres = text.replace("dt = 10.0", "dt = 10.0\nelements = \"centres\"");
        let s = Config::parse(&centres, &examples()).unwrap().settings();
        assert_eq!(s.elements, Elements::Centres);
        let quadrature = text.replace("dt = 10.0", "dt = 10.0\nelements = \"quadrature\"");
        let m = refusal(&quadrature);
        assert!(
            m.contains(r#"dynamics.elements = "quadrature": refused with the SA-CASSCF backend"#),
            "{m}"
        );
        let unknown = text.replace("dt = 10.0", "dt = 10.0\nelements = \"centre\"");
        let m = refusal(&unknown);
        assert!(
            m.contains(r#"dynamics.elements = "centre": not one of "centroid", "centres""#),
            "{m}"
        );
    }

    /// `[dynamics] substeps` (#5427): 4 by default, the count given into
    /// the settings, and 0 or a value that is not a count refused naming
    /// the key.
    #[test]
    fn a_config_s_substeps_are_at_least_one() {
        let text = example();
        let c = Config::parse(&text, &examples()).unwrap();
        assert_eq!(c.settings().substeps, 4);
        let one = text.replace("dt = 10.0", "dt = 10.0\nsubsteps = 1");
        let s = Config::parse(&one, &examples()).unwrap().settings();
        assert_eq!(s.substeps, 1);
        let zero = text.replace("dt = 10.0", "dt = 10.0\nsubsteps = 0");
        let m = refusal(&zero);
        assert!(m.contains("dynamics.substeps = 0"), "{m}");
        let bad = text.replace("dt = 10.0", "dt = 10.0\nsubsteps = \"four\"");
        let m = refusal(&bad);
        assert!(m.contains("substeps"), "{m}");
        let typo = text.replace("dt = 10.0", "dt = 10.0\nsubstep = 4");
        let m = refusal(&typo);
        assert!(m.contains("unknown field `substep`"), "{m}");
    }

    /// The keys of mode `"crude"` (#6240): it brings the overlaps and
    /// couplings that follow the nuclei and the sampling Hessian as the
    /// common curvature, itself; `curvature = false` leaves that out. What
    /// does not go together is refused naming the key: `frame = "space"`
    /// and other elements in the mode, a curvature out of it.
    #[test]
    fn a_config_s_mode_crude_brings_its_frame_and_curvature() {
        let text = example();
        let with = |keys: &str| text.replace("dt = 10.0", &format!("dt = 10.0\n{keys}"));
        let parsed = |keys: &str| Config::parse(&with(keys), &examples()).unwrap();
        let plain = parsed("mode = \"vector\"");
        assert_eq!(parsed(""), parsed("mode = \"crude\""));
        assert_eq!(plain.frame(), Frame::Space);
        assert_eq!(plain.start(0).unwrap().curvature, None);
        assert_eq!(
            parsed("mode = \"vector\"\nframe = \"follow\"").frame(),
            Frame::Follow
        );

        let crude = parsed("mode = \"crude\"");
        assert_eq!(crude.settings().mode, Coupling::Crude);
        assert_eq!(crude.frame(), Frame::Follow);
        let hessian = Hessian::load(examples().join("ethylene-s0.hessian")).unwrap();
        let start = crude.start(0).unwrap();
        assert_eq!(start.curvature, Some(hessian.matrix));
        assert_eq!(start.gaussian, plain.start(0).unwrap().gaussian);
        let flat = parsed("mode = \"crude\"\ncurvature = false");
        assert_eq!(flat.start(0).unwrap().curvature, None);

        assert!(plain.settings().spawning.span && crude.settings().spawning.span);
        let state = parsed("mode = \"crude\"\nrefuse_by = \"state\"");
        assert!(!state.settings().spawning.span);

        for (keys, refused) in [
            (
                "mode = \"vector\"\nrefuse_by = \"state\"",
                "dynamics.refuse_by = \"state\": refused outside mode \"crude\"",
            ),
            (
                "mode = \"crude\"\nrefuse_by = \"span\"",
                "dynamics.refuse_by = \"span\": not one of \"basis\", \"state\"",
            ),
            (
                "mode = \"crude\"\nframe = \"space\"",
                "dynamics.frame = \"space\": refused in mode \"crude\"",
            ),
            (
                "frame = \"lab\"",
                "dynamics.frame = \"lab\": not one of \"space\", \"follow\"",
            ),
            (
                "elements = \"centres\"",
                "dynamics.elements = \"centres\": refused in mode \"crude\"",
            ),
            (
                "mode = \"vector\"\ncurvature = true",
                "dynamics.curvature = true: refused outside mode \"crude\"",
            ),
        ] {
            let m = refusal(&with(keys));
            assert!(m.contains(refused), "{m}");
        }
    }

    /// `[dynamics] propagator` and `cut` (#6240), of any mode: by default the
    /// mode's, the orthonormal one in mode `"crude"` and the midpoint in the
    /// others; the orthonormal one at the cut given or `spawning::CUT`,
    /// and a cut out of (0, 1), one for the midpoint and an unknown name
    /// refused naming the key.
    #[test]
    fn a_config_s_propagator_and_its_cut() {
        let text = example();
        let with = |keys: &str| text.replace("dt = 10.0", &format!("dt = 10.0\n{keys}"));
        let read = |keys: &str| {
            let c = Config::parse(&with(keys), &examples()).unwrap();
            c.settings().propagator
        };
        let cut = crate::spawning::CUT;
        assert_eq!(read(""), Propagator::Orthonormal { cut });
        assert_eq!(read("cut = 1e-4"), Propagator::Orthonormal { cut: 1e-4 });
        assert_eq!(read("propagator = \"midpoint\""), Propagator::Midpoint);
        for mode in ["vector", "overlap"] {
            assert_eq!(read(&format!("mode = {mode:?}")), Propagator::Midpoint);
        }
        assert_eq!(
            read("mode = \"vector\"\npropagator = \"orthonormal\""),
            Propagator::Orthonormal { cut }
        );
        assert_eq!(
            read("mode = \"crude\"\npropagator = \"orthonormal\"\ncut = 1e-4"),
            Propagator::Orthonormal { cut: 1e-4 }
        );
        for (keys, refused) in [
            (
                "mode = \"vector\"\ncut = 1e-4",
                "dynamics.cut = 0.0001: the \"midpoint\"",
            ),
            (
                "propagator = \"orthonormal\"\ncut = 1.0",
                "dynamics.cut = 1: not between 0 and 1",
            ),
            (
                "propagator = \"euler\"",
                "dynamics.propagator = \"euler\": not one of \"midpoint\", \"orthonormal\"",
            ),
        ] {
            let m = refusal(&with(keys));
            assert!(m.contains(refused), "{m}");
        }
    }

    /// A swarm (`spawning::members`) holds its packet first and the smaller
    /// swarm of its seed, and the packet projected onto it is that member
    /// alone, all of it captured.
    #[test]
    fn a_swarm_s_first_member_is_its_packet() {
        let start = Config::parse(&example(), &examples()).unwrap().start(0);
        let packet = start.unwrap().gaussian;
        let of = |n| members(&packet, n, 6240, SWARM_SCALE);
        assert_eq!(of(1), std::slice::from_ref(&packet));
        assert_eq!(of(3), of(5)[..3]);
        let swarm = initial::swarm(&packet, of(5), crate::spawning::CUT, 0.0).unwrap();
        assert!((swarm.captured - 1.0).abs() < 1e-12);
        for (k, c) in swarm.amplitudes.iter().enumerate() {
            let first = if k == 0 { 1.0 } else { 0.0 };
            assert!((c - first).norm() < 1e-12, "amplitude {k}: {c}");
        }
    }

    /// A run in mode `"crude"` stopped at point 1 and resumed from a file
    /// that says nothing of it, in mode `"vector"`, is still the stopped
    /// one: its mode, frame, propagator, curvature, root flips and pruning are the checkpoint's,
    /// and its populations, energies and evaluations the uninterrupted
    /// run's within
    /// `a_resumed_pyscf_run_matches_the_uninterrupted_one`'s bars.
    #[test]
    fn a_resumed_crude_run_takes_its_checkpoint_s_settings() {
        if backend("a_resumed_crude_run_takes_its_checkpoint_s_settings").is_none() {
            return;
        }
        let root = scratch("resume-crude");
        let short = example().replace("time = 400.0", "time = 20.0");
        let keys = "dt = 10.0\nmode = \"crude\"\npropagator = \"orthonormal\"\ncut = 1e-5\n\
                    refuse_by = \"state\"\nflip = \"follow\"\nprune = { time = 5.0 }\n\
                    norm_step = 0.5\nnorm_run = 0.25";
        let short = short.replace("every = 5 ", "every = 1 ");
        let mut whole = Config::parse(&short.replace("dt = 10.0", keys), &examples()).unwrap();
        whole.output.dir = root.join("whole");
        let mut cut = whole.clone();
        cut.output.dir = root.join("cut");
        let mut silent = Config::parse(&vector_example(), &examples()).unwrap();
        silent.dynamics.time = whole.dynamics.time;
        silent.output.every = 1;
        silent.output.dir = root.join("cut");
        let settings = Settings {
            threads: THREADS,
            ..Settings::default()
        };
        let run = |c: &Config, begin, stop| {
            let ran = config::run(c, 0, settings.clone(), begin, stop, Instant::now()).unwrap();
            (ran.ended, ran.backend)
        };
        let (Ended::Done(a), counted) = run(&whole, Begin::Start, None) else {
            panic!("not run to its readout");
        };
        let (stopped, _) = run(&cut, Begin::Start, Some(1));
        assert!(matches!(stopped, Ended::Stopped { point: 1, .. }));
        let (Ended::Done(b), resumed) = run(&silent, Begin::Resume, None) else {
            panic!("not resumed to its readout");
        };
        assert_eq!(resumed.count, counted.count);
        assert_eq!(resumed.inner.frame(), Frame::Follow);
        assert_eq!(b.basis.mode(), Coupling::Crude);
        assert_eq!(b.basis.propagator(), Propagator::Orthonormal { cut: 1e-5 });
        let k = whole.start(0).unwrap().curvature;
        assert_eq!(b.basis.curvature(), k.as_deref());
        assert_eq!(b.basis.flip(), Flip::Follow);
        assert_eq!(silent.settings().flip, Flip::Refuse);
        // The last checkpoint, the resumed run's own, has the first piece's bounds.
        let held = fs::read_to_string(cut.run_dir(0).join(LATEST)).unwrap();
        let first = fs::read_to_string(whole.run_dir(0).join(LATEST)).unwrap();
        let bounds = |text: &str| -> Vec<String> {
            let of = |l: &&str| l.starts_with("norm_step ") || l.starts_with("norm_run ");
            text.lines().filter(of).map(str::to_owned).collect()
        };
        assert_eq!(bounds(&held), bounds(&first));
        assert_eq!(bounds(&held).len(), 2);
        assert!(bounds(&held).iter().all(|l| !l.ends_with(" -")), "{held}");
        assert_eq!(
            (silent.dynamics.norm_step, silent.dynamics.norm_run),
            (None, None)
        );
        // The rows of a run that prunes have its column to the end.
        let rows = lines(&cut.run_dir(0), POPULATIONS);
        assert_eq!(rows.iter().map(Vec::len).collect::<Vec<_>>(), [5, 5, 5]);
        for (x, y) in a.basis.tbfs().iter().zip(b.basis.tbfs()) {
            assert!((x.energy() - y.energy()).abs() <= 1e-8);
        }
        for (x, y) in a.populations(2).iter().zip(b.populations(2)) {
            assert!((x - y).abs() <= 1e-6);
        }
    }

    /// The example's Hessian with its mode 3 turned imaginary
    /// (`H − 2ω² M^½ l lᵀ M^½`): sampling it is refused naming the file
    /// and the mode, now the lowest, 0.
    #[test]
    fn a_hessian_with_an_imaginary_mode_is_refused_by_name() {
        let dir = scratch("imaginary");
        let mut hessian = Hessian::load(examples().join("ethylene-s0.hessian")).unwrap();
        let modes = NormalModes::new(&hessian).unwrap();
        let (l, w) = (modes.mode(3), modes.frequencies()[3]);
        let root: Vec<f64> = modes.coordinate_masses().iter().map(|m| m.sqrt()).collect();
        let d = l.len();
        for i in 0..d {
            for j in 0..d {
                hessian.matrix[i * d + j] -= 2.0 * w * w * root[i] * l[i] * l[j] * root[j];
            }
        }
        let path = dir.join("imaginary.hessian");
        hessian.save(&path).unwrap();
        let text = example().replace(
            "hessian = \"ethylene-s0.hessian\"",
            &format!("hessian = {:?}", path.to_str().unwrap()),
        );
        let c = Config::parse(&text, &examples()).unwrap();
        let Err(Error::Config(m)) = c.start(0) else {
            panic!("an imaginary mode was sampled");
        };
        assert!(m.contains("sampling.hessian"), "{m}");
        assert!(m.contains(path.to_str().unwrap()), "{m}");
        assert!(
            m.contains("normal mode 0 has an imaginary frequency"),
            "{m}"
        );
        // The example's own Hessian samples, deterministically.
        let ok = Config::parse(&example(), &examples()).unwrap();
        assert_eq!(ok.start(3).unwrap().gaussian, ok.start(3).unwrap().gaussian);
        assert_ne!(ok.start(3).unwrap().gaussian, ok.start(4).unwrap().gaussian);
    }

    /// Three seeded runs on the cone (`fb_aims`' model surface, a
    /// surrogate backend), written by `run::start`: `ensemble::average` of
    /// their directories equals the mean of their outcomes' populations at
    /// every state, exactly (the files' `{:e}` reads back to the bits, and
    /// the sums are in the same order), and its error the standard error
    /// computed here.
    #[test]
    fn average_of_three_model_runs_is_their_mean() {
        let root = scratch("average");
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let settings = run::Settings {
            mode: fb_aims::basis::Coupling::Vector,
            spawning: fb_aims::spawn::Spawning::new(fb_aims::spawn::Direction::Coupling),
            dt: 2.0,
            time: 400.0,
            elements: fb_aims::basis::Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Default::default(),
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        };
        let mut finals = vec![];
        let mut dirs = vec![];
        for k in 0..3_u64 {
            let mut s = Surrogate::new(model, Signs::Seeded(5191 + k));
            let g = run::wigner(&mut ChaCha8Rng::seed_from_u64(5191 + k), &packet);
            let basis = run::alone(&mut s, g, 1, &masses, 2, &settings).unwrap();
            let files = Files {
                dir: root.join(format!("sample-{k}")),
                every: 25,
                stop: None,
                ..Default::default()
            };
            let Ended::Done(o) = run::start(&mut s, basis, 2, &settings, &files).unwrap() else {
                panic!("no stop was set");
            };
            println!(
                "run {k}: {} spawns, populations {:?}",
                o.spawns.len(),
                o.populations(2)
            );
            finals.push(o.populations(2));
            dirs.push(files.dir);
        }
        let rows = ensemble::average(&dirs).unwrap();
        assert_eq!(rows.len(), 201);
        let last = rows.last().unwrap();
        assert_eq!((last.t, last.runs), (400.0, 3));
        for s in 0..2 {
            let mean = (finals[0][s] + finals[1][s] + finals[2][s]) / 3.0;
            let squares: f64 = finals.iter().map(|p| (p[s] - mean).powi(2)).sum();
            let error = (squares / 2.0).sqrt() / 3.0_f64.sqrt();
            assert_eq!(last.mean[s], mean, "state {s}");
            assert!((last.error[s] - error).abs() <= 1e-15, "state {s}");
        }
        assert!(finals.iter().any(|p| p[0] > 1e-3), "no population moved");

        // A run cut short counts until it stops; a run of another dt is refused.
        let short = root.join("short");
        fs::create_dir_all(&short).unwrap();
        let text = fs::read_to_string(dirs[0].join(POPULATIONS)).unwrap();
        let head: Vec<&str> = text.lines().take(11).collect();
        fs::write(short.join(POPULATIONS), head.join("\n") + "\n").unwrap();
        let rows = ensemble::average(&[dirs[1].clone(), short.clone()]).unwrap();
        assert_eq!((rows[9].runs, rows[10].runs), (2, 1));
        assert!(rows[10].error[0].is_nan());
        let mut shifted: Vec<String> = text.lines().map(str::to_owned).collect();
        let second = shifted[2].split_once(' ').unwrap().1.to_owned();
        shifted[2] = format!("3e0 {second}");
        fs::write(short.join(POPULATIONS), shifted.join("\n") + "\n").unwrap();
        let m = ensemble::average(&[dirs[1].clone(), short.clone()]).unwrap_err();
        assert!(m.contains("short") && m.contains("point 1"), "{m}");
    }

    /// `(t, values)` per line of the output file `name` in `dir`.
    pub(super) fn lines(dir: &Path, name: &str) -> Vec<Vec<f64>> {
        fs::read_to_string(dir.join(name))
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
            .collect()
    }

    /// The example's sample 0 to t = 60 (6 steps of 10 a.u.), once
    /// uninterrupted and once stopped at point 3 (its checkpoint written)
    /// and resumed in a new backend: at every point after the stop the TBFs'
    /// classical and adiabatic energies agree within 1e-8 hartree and the
    /// populations and norm within 1e-6. The restored start is the stopped
    /// run's CASSCF to the bit (`Persist`), but PySCF's threaded sums differ
    /// from run to run, so each point reconverges to the polish's 1e-10
    /// orbital+CI gradient, an energy error of its square; the bars are
    /// that difference carried through the steps' Verlet motion with a
    /// margin of orders, not a fit to a run.
    ///
    /// The third run is stopped by `output.wall` (#7077): a limit shorter than a
    /// step, so that each piece takes one, and the readout ends the sixth.
    #[test]
    fn a_resumed_pyscf_run_matches_the_uninterrupted_one() {
        if backend("a_resumed_pyscf_run_matches_the_uninterrupted_one").is_none() {
            return;
        }
        const STOP: usize = 3;
        let root = scratch("resume");
        let text = vector_example()
            .replace("time = 400.0", "time = 60.0")
            .replace("every = 5", "every = 1");
        let mut whole = Config::parse(&text, &examples()).unwrap();
        whole.output.dir = root.join("whole");
        let mut cut = whole.clone();
        cut.output.dir = root.join("cut");
        let settings = Settings {
            threads: THREADS,
            ..Settings::default()
        };
        let began = Instant::now();
        let now = Instant::now;
        let ran = config::run(&whole, 0, settings.clone(), Begin::Start, None, now()).unwrap();
        assert!(matches!(ran.ended, Ended::Done(_)));
        let stop = Some(STOP);
        let stopped = config::run(&cut, 0, settings.clone(), Begin::Start, stop, now()).unwrap();
        assert!(matches!(stopped.ended, Ended::Stopped { point: STOP, .. }));
        let resumed = config::run(&cut, 0, settings.clone(), Begin::Resume, None, now()).unwrap();
        assert!(matches!(resumed.ended, Ended::Done(_)));
        assert!(resumed.resumed.unwrap().refused.is_none());
        println!(
            "{} evaluations uninterrupted, {} stopped and resumed; {:.1} s",
            ran.backend.count.total,
            resumed.backend.count.total,
            began.elapsed().as_secs_f64()
        );
        assert_eq!(ran.backend.count, resumed.backend.count);

        let mut limited = whole.clone();
        limited.output.dir = root.join("limited");
        limited.output.wall = Some(1e-3);
        let mut begin = Begin::Start;
        for piece in 1..=6 {
            let ran_on = config::run(&limited, 0, settings.clone(), begin, None, now()).unwrap();
            begin = Begin::Resume;
            match ran_on.ended {
                Ended::Stopped { point, by } => {
                    assert_eq!((point, by), (piece, StoppedBy::Deadline));
                }
                Ended::Done(_) => {
                    assert_eq!(piece, 6);
                    assert_eq!(ran.backend.count, ran_on.backend.count);
                }
            }
        }
        println!("cut by the limit at every point:");
        same(&whole, &limited);
        println!("stopped at point {STOP}:");
        same(&whole, &cut);
    }

    /// The bars of `a_resumed_pyscf_run_matches_the_uninterrupted_one`.
    fn same(whole: &Config, cut: &Config) {
        let (pa, pb) = (
            lines(&whole.run_dir(0), POPULATIONS),
            lines(&cut.run_dir(0), POPULATIONS),
        );
        assert_eq!(pa.len(), 7);
        assert_eq!(pa.len(), pb.len());
        let mut worst_population: f64 = 0.0;
        for (a, b) in pa.iter().zip(&pb) {
            assert_eq!(a[0], b[0]);
            for (x, y) in a[1..].iter().zip(&b[1..]) {
                worst_population = worst_population.max((x - y).abs());
            }
        }
        let (ta, tb) = (lines(&whole.run_dir(0), TBFS), lines(&cut.run_dir(0), TBFS));
        assert_eq!(ta.len(), tb.len());
        let d = 18;
        let mut worst_energy: f64 = 0.0;
        for (a, b) in ta.iter().zip(&tb) {
            assert_eq!(a[..3], b[..3], "t, TBF and state");
            let energies = std::iter::once(3).chain(4 + 2 * d..a.len());
            for k in energies {
                worst_energy = worst_energy.max((a[k] - b[k]).abs());
            }
        }
        println!(
            "worst energy difference {worst_energy:.3e} hartree, \
             worst population or norm difference {worst_population:.3e}"
        );
        assert!(worst_energy <= 1e-8, "{worst_energy:e}");
        assert!(worst_population <= 1e-6, "{worst_population:e}");
    }
}

/// `[dynamics.refine]` and the step refinement over `SaCasscf` (#5426;
/// README, "Step refinement").
mod refinement {
    use std::fs;
    use std::time::Instant;

    use fb_aims::basis::Coupling;
    use fb_aims::checkpoint::LATEST;
    use fb_aims::gaussian::Gaussian;
    use fb_aims::initial::Widths;
    use fb_aims::refine::Refine;
    use fb_aims::run::{self, Ended, Files, POPULATIONS, TBFS};
    use fb_aims::spawn::Direction;

    use super::the_aims_binary::{example, examples, lines, refusal, scratch, vector_example};
    use super::{THREADS, backend, settings};
    use crate::Settings;
    use crate::config::{self, Begin, Config};
    use crate::electronic::SaCasscf;
    use crate::spawning::{self, STATES};
    use crate::trajectory::{momentum, per_coordinate};
    use crate::{ethylene, hessian};

    /// Absent, no refinement; a table, its keys over `Refine::default()`;
    /// an unknown key, `levels = 0`, `least` past `levels` and a
    /// non-positive `energy` refused naming the key.
    #[test]
    fn a_refine_table_is_read_and_checked_by_name() {
        let text = example();
        let c = Config::parse(&text, &examples()).unwrap();
        assert_eq!(c.settings().refine, None);
        let with = |table: &str| text.replace("\n[sampling]", &format!("\n{table}\n[sampling]"));
        let s = Config::parse(&with("[dynamics.refine]"), &examples())
            .unwrap()
            .settings();
        assert_eq!(s.refine, Some(Refine::default()));
        let s = Config::parse(
            &with("[dynamics.refine]\nlevels = 4\nenergy = inf\nleast = 1\ncoupling = 2"),
            &examples(),
        )
        .unwrap()
        .settings();
        assert_eq!(
            s.refine,
            Some(Refine {
                levels: 4,
                energy: f64::INFINITY,
                least: 1,
                coupling: 2,
            })
        );
        let m = refusal(&with("[dynamics.refine]\nhalvings = 2"));
        assert!(m.contains("unknown field `halvings`"), "{m}");
        let m = refusal(&with("[dynamics.refine]\nlevels = 0"));
        assert!(m.contains("dynamics.refine.levels = 0"), "{m}");
        let m = refusal(&with("[dynamics.refine]\nleast = 4"));
        assert!(
            m.contains("dynamics.refine.least = 4: past levels = 3"),
            "{m}"
        );
        let m = refusal(&with("[dynamics.refine]\ncoupling = 4"));
        assert!(
            m.contains("dynamics.refine.coupling = 4: past levels = 3"),
            "{m}"
        );
        let m = refusal(&with("[dynamics.refine]\nenergy = 0.0"));
        assert!(m.contains("dynamics.refine.energy = 0"), "{m}");
        let m = refusal(&with("[dynamics.refine]\nenergy = nan"));
        assert!(m.contains("dynamics.refine.energy = NaN"), "{m}");
    }

    /// #5420's identity over the real backend: the example's sample 0 to
    /// t = 60 at dt = 10 with `least = 1` (every interval two substeps of
    /// 5), against the same sample at dt = 5 unrefined. At every point of
    /// the coarse grid every TBF's classical and adiabatic energies agree
    /// within 1e-8 hartree and the populations and norm within 1e-6: the
    /// two runs evaluate the same geometries from the same carried points,
    /// and differ only by PySCF's threaded sums, each point reconverged to
    /// the polish's 1e-10 gradient and carried through the steps, the bar
    /// of `a_resumed_pyscf_run_matches_the_uninterrupted_one`. No substep
    /// is refused, no child is spawned (the shared points would then
    /// differ), and the two make the same evaluations.
    #[test]
    fn a_refined_pyscf_run_is_the_finer_grid() {
        if backend("a_refined_pyscf_run_is_the_finer_grid").is_none() {
            return;
        }
        let root = scratch("refined");
        let text = vector_example().replace("time = 400.0", "time = 60.0");
        let mut fine = Config::parse(&text, &examples()).unwrap();
        fine.dynamics.dt = 5.0;
        fine.output.dir = root.join("fine");
        let refined = text.replace(
            "\n[sampling]",
            "\n[dynamics.refine]\nleast = 1\n\n[sampling]",
        );
        let mut coarse = Config::parse(&refined, &examples()).unwrap();
        coarse.output.dir = root.join("coarse");
        let settings = Settings {
            threads: THREADS,
            ..Settings::default()
        };
        let began = Instant::now();
        let go = |c: &Config| {
            let ran =
                config::run(c, 0, settings.clone(), Begin::Start, None, Instant::now()).unwrap();
            let Ended::Done(o) = ran.ended else {
                panic!("no stop was set");
            };
            (o, ran.backend.count)
        };
        let (a, a_count) = go(&coarse);
        let (b, b_count) = go(&fine);
        println!(
            "{} evaluations refined at dt = 10, {} at dt = 5; rejections {:?}; {:.1} s",
            a_count.total,
            b_count.total,
            a.rejections,
            began.elapsed().as_secs_f64()
        );
        assert_eq!(a.rejections.total(), 0, "{:?}", a.rejections);
        assert!(a.spawns.is_empty() && b.spawns.is_empty());
        assert_eq!(a_count, b_count);

        let shared = |rows: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            rows.into_iter()
                .filter(|r| (r[0] / coarse.dynamics.dt).fract() == 0.0)
                .collect()
        };
        let pa = lines(&coarse.run_dir(0), POPULATIONS);
        let pb = shared(lines(&fine.run_dir(0), POPULATIONS));
        assert_eq!(pa.len(), 7);
        assert_eq!(pa.len(), pb.len());
        let mut worst_population: f64 = 0.0;
        for (x, y) in pa.iter().zip(&pb) {
            assert_eq!(x[0], y[0]);
            for (u, v) in x[1..].iter().zip(&y[1..]) {
                worst_population = worst_population.max((u - v).abs());
            }
        }
        let ta = lines(&coarse.run_dir(0), TBFS);
        let tb = shared(lines(&fine.run_dir(0), TBFS));
        assert_eq!(ta.len(), tb.len());
        let d = 18;
        let mut worst_energy: f64 = 0.0;
        for (x, y) in ta.iter().zip(&tb) {
            assert_eq!(x[..3], y[..3], "t, TBF and state");
            for k in std::iter::once(3).chain(4 + 2 * d..x.len()) {
                worst_energy = worst_energy.max((x[k] - y[k]).abs());
            }
        }
        println!(
            "at the {} shared points: worst energy difference {worst_energy:.3e} hartree, worst \
             population or norm difference {worst_population:.3e}",
            pa.len()
        );
        assert!(worst_energy <= 1e-8, "{worst_energy:e}");
        assert!(worst_population <= 1e-6, "{worst_population:e}");
        fs::remove_dir_all(&root).unwrap();
    }

    /// Not gated (README, "Step refinement"): #5189's TBF, one on S1 from
    /// `hessian::ethylene_s0()` with `trajectory::momentum`'s 0.01 hartree
    /// of seed 5189, through `fb_aims::run` at dt = 10 to t = 1000 with
    /// spawning on and refinement at `Refine::default()`. Prints the time
    /// it reaches, the rejections by trigger, or the floor's error; its
    /// populations and TBFs per point are in the directory it names, and
    /// a run cut short is resumed there from its checkpoint (every 5
    /// points) by the same command.
    #[test]
    #[ignore = "by hand: #5189's TBF on S1 refined, minutes of PySCF"]
    fn one_tbf_on_s1_from_planarity_refined() {
        let pyscf = backend("one_tbf_on_s1_from_planarity_refined").unwrap();
        let problem = ethylene::problem();
        let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols).unwrap());
        let widths = Widths::default().per_coordinate(&problem.symbols).unwrap();
        let p0 = momentum(&masses, 0.01, 5189);
        let gaussian = Gaussian::new(hessian::ethylene_s0(), p0, 0.0, widths);
        let mut sa = SaCasscf::new(pyscf, problem, settings());
        let settings = run::Settings {
            refine: Some(Refine::default()),
            ..spawning::settings(10.0, 1000.0, Coupling::Vector, Direction::Coupling)
        };
        let files = Files {
            dir: std::env::temp_dir().join("fb-aims-pyscf-planarity"),
            every: 5,
            stop: None,
            ..Default::default()
        };
        let began = Instant::now();
        let wall = || began.elapsed().as_secs_f64();
        let ended = if files.dir.join(LATEST).exists() {
            println!("resuming in {}", files.dir.display());
            run::resume(&mut sa, &files).map(|(ended, _)| ended)
        } else {
            println!("starting in {}", files.dir.display());
            let basis = spawning::basis(&mut sa, gaussian, 1, &masses, &settings).unwrap();
            run::start(&mut sa, basis, STATES, &settings, &files)
        };
        match ended {
            Ok(Ended::Stopped { .. }) => unreachable!("no stop was set"),
            Ok(Ended::Done(o)) => println!(
                "reached t = 1000: {} TBFs, {} spawns, rejections {:?}, populations {:?}, {} \
                 retried cold; {:.1} s",
                o.basis.tbfs().len(),
                o.spawns.len(),
                o.rejections,
                o.populations(STATES),
                sa.retries(),
                wall()
            ),
            Err(e) => println!(
                "stopped: {e}; {} retried cold; {:.1} s",
                sa.retries(),
                wall()
            ),
        }
    }
}

/// The `[dynamics] selection` key (#5431): its refusals, and a model run
/// with selection on stopped and resumed (README, "Selection").
mod selection {
    use std::fs;

    use fb_aims::electronic::{Signs, Surrogate};
    use fb_aims::grid::Packet;
    use fb_aims::model::{Cone, Diabatic};
    use fb_aims::run::{self, AMPLITUDES, Ended, Files, POPULATIONS, TBFS};
    use fb_aims::selection::Selection;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::the_aims_binary::{example, examples, refusal, scratch, vector_example};
    use crate::config::Config;
    use crate::spawning::SELECTION_EPSILON;

    /// Absent, none; each name read, seeded by `sampling.seed` on the
    /// sample's stream; an unknown name and a negative or NaN `epsilon`
    /// refused naming the key, by `Config::parse`, before any PySCF call.
    #[test]
    fn a_selection_key_is_read_and_checked_by_name() {
        let text = example();
        let c = Config::parse(&text, &examples()).unwrap();
        assert_eq!(c.dynamics.selection, "none");
        assert_eq!(c.settings().selection, None);
        assert_eq!(c.selection(7), None);
        let with = |keys: &str| text.replace("dt = 10.0", &format!("dt = 10.0\n{keys}"));
        let c = Config::parse(&with("selection = \"energy\""), &examples()).unwrap();
        let energy = |stream| {
            Some(Selection::Energy {
                epsilon: SELECTION_EPSILON,
                seed: 5191,
                stream,
            })
        };
        assert_eq!(c.settings().selection, energy(0));
        assert_eq!(c.selection(7), energy(7));
        let c = Config::parse(
            &with("selection = \"decoherence\"\nselection_epsilon = 0.0"),
            &examples(),
        )
        .unwrap();
        assert_eq!(
            c.selection(3),
            Some(Selection::Decoherence {
                epsilon: 0.0,
                seed: 5191,
                stream: 3,
            })
        );
        let m = refusal(&with("selection = \"ssaims\""));
        assert!(
            m.contains(
                r#"dynamics.selection = "ssaims": not one of "none", "energy", "decoherence""#
            ),
            "{m}"
        );
        let m = refusal(&with("selection = \"energy\"\nselection_epsilon = -1e-4"));
        assert!(m.contains("dynamics.selection_epsilon = -0.0001"), "{m}");
        let m = refusal(&with("selection_epsilon = nan"));
        assert!(m.contains("dynamics.selection_epsilon = NaN"), "{m}");
        let m = refusal(&with("selection_epsilons = 1.0"));
        assert!(m.contains("unknown field `selection_epsilons`"), "{m}");
    }

    /// The harness of `average_of_three_model_runs_is_their_mean` with
    /// selection on: the example with `selection = "energy"` at `epsilon`
    /// 1e-4, dt = 2 to t = 600, gives each of three cone runs its settings
    /// (`Config::selection`, sample k on stream k) and its directory
    /// (`Config::run_dir`). The run of the first sample to select, stopped
    /// between two of its selections (or before its only one) and resumed
    /// by a surrogate seeded otherwise, equals the uninterrupted one to the
    /// bit, its selections included, and the output files are byte for
    /// byte the same.
    #[test]
    fn a_resumed_selected_model_run_is_the_uninterrupted_one() {
        let root = scratch("selection");
        let text = vector_example()
            .replace("dt = 10.0", "dt = 2.0\nselection = \"energy\"")
            .replace("time = 400.0", "time = 600.0")
            .replace(
                "dir = \"ethylene-runs\"",
                &format!("dir = {:?}", root.to_str().unwrap()),
            )
            .replace("every = 5 ", "every = 25 ");
        let config = Config::parse(&text, &examples()).unwrap();
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let model = Cone::STANDARD;
        let masses = vec![model.mass(); 2];
        let begin = |k: u64, s: &mut Surrogate<Cone>, settings: &run::Settings| {
            let g = run::wigner(&mut ChaCha8Rng::seed_from_u64(5191 + k), &packet);
            run::alone(s, g, 1, &masses, 2, settings)
                .unwrap()
                .with_screen(config.dynamics.screen)
        };
        let files = |dir, stop| Files {
            dir,
            every: config.output.every,
            stop,
            ..Default::default()
        };
        let mut chosen = None;
        for k in 0..3_u64 {
            let settings = run::Settings {
                selection: config.selection(k),
                ..config.settings()
            };
            let mut s = Surrogate::new(model, Signs::Seeded(5191 + k));
            let b = begin(k, &mut s, &settings);
            let whole = files(config.run_dir(k), None);
            let Ended::Done(o) = run::start(&mut s, b, 2, &settings, &whole).unwrap() else {
                panic!("no stop was set");
            };
            println!(
                "run {k}: {} spawns, {} selections at t = {:?}, {} TBFs, populations {:?}",
                o.spawns.len(),
                o.selections.len(),
                o.selections.iter().map(|x| x.time).collect::<Vec<_>>(),
                o.basis.tbfs().len(),
                o.populations(2)
            );
            if chosen.is_none() && !o.selections.is_empty() {
                chosen = Some((k, settings, o));
            }
        }
        let (k, settings, whole) = chosen.expect("a run that selects");
        let points: Vec<usize> = whole
            .selections
            .iter()
            .map(|x| (x.time / settings.dt).round() as usize)
            .collect();
        let stop = points
            .windows(2)
            .find(|w| w[1] > w[0] + 1)
            .map_or(points[0] - 1, |w| w[0] + 1);
        let cut = root.join("cut");
        let mut s = Surrogate::new(model, Signs::Seeded(5191 + k));
        let b = begin(k, &mut s, &settings);
        let ended = run::start(&mut s, b, 2, &settings, &files(cut.clone(), Some(stop))).unwrap();
        assert!(matches!(ended, Ended::Stopped { point, .. } if point == stop));
        let mut other = Surrogate::new(model, Signs::Seeded(1));
        let (ended, _) = run::resume(&mut other, &files(cut.clone(), None)).unwrap();
        let Ended::Done(resumed) = ended else {
            panic!("no stop was set");
        };
        assert_eq!(resumed.spawns, whole.spawns);
        assert_eq!(resumed.refusals, whole.refusals);
        assert_eq!(resumed.selections, whole.selections);
        assert_eq!(resumed.norm_drift.to_bits(), whole.norm_drift.to_bits());
        assert_eq!(resumed.norm_bound.to_bits(), whole.norm_bound.to_bits());
        assert_eq!(resumed.basis.amplitudes(), whole.basis.amplitudes());
        assert_eq!(resumed.basis.tbfs().len(), whole.basis.tbfs().len());
        for (x, y) in resumed.basis.tbfs().iter().zip(whole.basis.tbfs()) {
            assert_eq!(x.gaussian(), y.gaussian());
            assert_eq!(x.point(), y.point());
            assert_eq!(x.carried(), y.carried());
        }
        for name in [POPULATIONS, TBFS, AMPLITUDES] {
            let read = |dir: &std::path::Path| fs::read(dir.join(name)).unwrap();
            assert_eq!(read(&cut), read(&config.run_dir(k)), "{name}");
        }
        println!("sample {k}: stopped at point {stop}, the selections at points {points:?}");
        fs::remove_dir_all(&root).unwrap();
    }
}

/// The polish beside the seam (#5598): from the state PySCF's CASSCF left
/// at the back-propagation of "Spawning on ethylene"'s t = 40 child (the
/// call `spawn --elements centres` refused run to run), the polish reaches
/// `polish_tol` within `polish_max_cycle` steps. The call's geometry and
/// warm guess were captured from a refused run; the CASSCF's own result
/// varies with PySCF's threaded sums, so the state it handed the polish is
/// the input here: the one of 85 kernel runs at that call (2 PySCF
/// threads) whose polish stopped at its cap (README, "Settings"). Before the fix its GMRES step
/// took |g| from 4.4e-7 to 1.1e-4 and the exact steps then went to 6.4e-5,
/// 2.0e-4 and 9.9e-5; from the step undone one exact step reaches 2.7e-11.
mod polish_beside_the_seam {
    use numpy::{PyArray1, PyArrayMethods};
    use pyo3::prelude::*;
    use pyo3::types::PyList;

    use super::{backend, settings};
    use crate::ethylene;

    /// Builds the SA-CASSCF at the geometry with the given orbitals and CI
    /// vectors, as `evaluate` does, and polishes it on one thread (so the
    /// run is deterministic).
    const POLISH: &std::ffi::CStr = cr#"
from pyscf import lib, mcscf, scf


def polished(sa, symbols, basis, ncas, nelecas, nstates, two_s, geometry, mo, ci, tol, cycles):
    lib.num_threads(1)
    mol = sa._molecule(symbols, geometry, basis)
    na = (nelecas + two_s) // 2
    mc = mcscf.CASSCF(scf.RHF(mol), ncas, (na, nelecas - na))
    mc = mc.state_average_([1.0 / nstates] * nstates)
    mc.fix_spin_(ss=0.25 * two_s * (two_s + 2))
    mc.mo_coeff, mc.ci = mo, list(ci)
    return sa._polish(mc, tol, cycles)
"#;

    /// The geometry, bohr, `3 · natom`, as bits.
    #[rustfmt::skip]
    const GEOMETRY: [u64; 18] = [
        0xbf578444221215bd, 0xbf35a82315e4b9f4, 0x3ff424810e6c5625, 0xbf5e1db395e11b41,
        0x3f4e29c67b724912, 0xbff41525f16fd256, 0xbffc19db94a2471f, 0xbf945622e7060391,
        0x400297e7c05bcfd2, 0x3ffc1090fb459af9, 0x3f94cac4141f99b0, 0x4002979de2b63be3,
        0x3fee4f31c53e2ee7, 0x3ffc1171457832e5, 0xbfe8296d206f7a5a, 0x3fedef727f36241a,
        0xbffc300d4b0c1635, 0xbfe7f3742de370c4,
    ];
    /// The MO coefficients PySCF's CASSCF left, AO by MO, as bits.
    #[rustfmt::skip]
    const MO: [u64; 1296] = [
        0x3fefe02d2e89a199, 0xbf827a78d69905eb, 0xbfc42a52f5ffa8d4, 0xbfbe567431f8b69a,
        0x3f82051fcd965da6, 0xbf56803ac2e26bb2, 0x3fae663e842becfe, 0x3f0bb1afec746d59,
        0x3f3c2cbd3afc67e1, 0xbfb4d3f29f91e11c, 0xbfb79fe70d361e57, 0x3f71ce8ec50c326c,
        0x3f534a30f8fe2045, 0x3fb4fd743d0306f7, 0x3f79634b657d0af1, 0xbf29f4521c862716,
        0xbf48ac324e070d89, 0xbf761273ea149afa, 0x3f980d2a58457f99, 0xbfb360068d378fbd,
        0xbfa817d9d1e1346d, 0xbf9e24d8f7cc6788, 0x3f90d14f8fef9f1c, 0xbf24998e5aa0ad8b,
        0x3f119956c33bab4c, 0x3f54904724cf2984, 0xbf36293ce9275571, 0x3f2111375d7bf354,
        0x3f72add010f111e8, 0x3f9810a649351eef, 0xbfa52ff95dc553f5, 0x3f42b56bed4de6c2,
        0xbf929f36e9c09819, 0x3f24fa9981fba64a, 0xbf12f88176ff52f6, 0x3fb0599c5ebbca5d,
        0x3f998f2062d8d3e9, 0xbf4428f62ac05b87, 0x3fd2f77577aab8bf, 0x3fce558c6d47edbe,
        0xbf9c25a622e0f5f8, 0x3f71e0bcbe65696e, 0xbfbd27f201e7a00e, 0xbf868218da804c63,
        0xbf44364aac141bba, 0x3fbfd35e003ce553, 0x3fac9184377e0b76, 0xbfb132f92f5005c3,
        0x3f8980f17b40866e, 0xbfb50cff77cae231, 0x3fc8167528fa9eaf, 0xbf80ebbf8aee2067,
        0xbf9790ad01b417bd, 0xbfcc0ea7ab7d53af, 0x3fc0155cd6ec7b29, 0xbfdb4943f84acd9f,
        0xbfe5adbaaf74a951, 0xbf85224e55704416, 0xbff4e082520e050e, 0x3fab84b081dc27b8,
        0xbfe11b25d88d645e, 0xbff89bd94becde62, 0xbf7cc52c66391f90, 0xbf6409ef516c8120,
        0xbf701bc4e2882498, 0xbf78b3f5ad3dfc5c, 0xbfe3f5de7b673121, 0x3f8a4ad4eb3e7b24,
        0x3fc5ac273914fda1, 0x3f6b880ec4730b3f, 0xbfc084fbcc23b8e1, 0xbfd5ab3174cfe3e4,
        0xbf8cba83b1c91446, 0x3f71bb9c12e15ff4, 0x3fd076ab2f80f805, 0x3fd3b642e84f4295,
        0xbf874cb69a0f026b, 0x3f5e5c1d0f207f7b, 0xbfd2bcbe56ee2d07, 0xbfabdb718b674e65,
        0xbf74200f355b1bdf, 0x3fed5b3aa7f8415b, 0x3ffec51483280867, 0x3fcd49386fc44e3f,
        0xbfba0f3a1d430487, 0xc00657a8119086a4, 0x3fba69e73eb78b55, 0x3f8ba538a50bbf98,
        0x3fbd8c78af3134f3, 0x3ff22384a86fa561, 0x3fd67e7dddaf7613, 0x3ff407d492212115,
        0x3ffefcd5b8a4ece2, 0x3fc08e06f9ef02d4, 0x400e4eef790fdfe4, 0xbfbe7a43bb77deb8,
        0xbff76fc8443e75dc, 0x400f336ef8dd6553, 0x3f814c91bd4eeffa, 0xbf9933e3e16e3963,
        0xbfd73814c62f6177, 0xbff802805aac57d5, 0x3fe6160420736816, 0xbf98bb42555c6a9b,
        0x3fe0c985588e76c2, 0xbf56c569c6612e91, 0xbfd530938ade4dc3, 0xbffe362b4e9f7b83,
        0x3f38338e8a896204, 0x3f0fb3a99945c714, 0x3f9aa28fdc331561, 0xbfa3655f849beb15,
        0x3fdb9112b46f8335, 0xbfafa9e1473e54ee, 0xbfb407a2daee4b4d, 0xbfb2b04d3fe8951f,
        0xbf74be887a9a6703, 0x3fbb527b0ed144c7, 0xbfa6a37122cc6b3c, 0x3fd712382b0c5536,
        0xbfb475c0c4463d39, 0x3f74814be0f8750f, 0x3fb1999a7db458a7, 0x3f774e3eb4f316af,
        0x3f93ad3ba0fa8e12, 0x3fb6b14c698f0f47, 0xbfe504cd889c69b4, 0xbfccf1ac41969a5d,
        0xbfe085d5dfe29d1a, 0x3fe7c7e68f5581f7, 0x3fd4af02f621dd7b, 0xbf8957fc59c2e293,
        0xbfc06830ee839386, 0xbfaf1b8c9cede924, 0xbf637069f3ae1f6c, 0xbf574b15e883a7a8,
        0x3fc5f250983da23d, 0xbfc3f67498e883fd, 0xbfa82964eaaa5784, 0xbf6f424f29214a94,
        0xbf962f2a5c5328e0, 0x3f491e16337b89e2, 0xbf76534f3674e2b0, 0x3f89bbb40998d243,
        0xbee2d407ddc2e385, 0xbeb2034a6aa0d3e4, 0xbef31aed436e0158, 0xbf34870def08b89f,
        0x3fa143fc729ab40b, 0x3fcb81688b3557b3, 0xbf6a28be8a7595b9, 0x3f482206c2c3edfe,
        0x3fe10379ab37208f, 0x3f4b034e2e1f554d, 0x3f4cc41036db34e0, 0x3f9cd2fd7e463aee,
        0x3fbce59f93f66f6e, 0xbf5bc575f6355cab, 0xbf57975be5a04b4c, 0xbfd9a1d12ccc88b2,
        0xbfefbfa7fcab06ae, 0x3fba8611f43ec89c, 0xbf844f5e51d5ccaa, 0x3f5d5f9320aafa0c,
        0xbf69009eacf9c55b, 0x3f83364044b50a8b, 0x3f79b35703332779, 0x3fb3bceff2662cc4,
        0x3eeb249817d17726, 0xbf334de86390c2b1, 0x3fc50875615d3348, 0xbfb3bae70d3aa5b1,
        0x3f666bee24138e8c, 0x3f45f8133250c81a, 0xbf43ce6a93bad5f5, 0xbf9c632897bfd0dd,
        0x3f424acc838c0126, 0xbfc59a4374674a78, 0xbf5d7141193bbe20, 0xbf0651d76d34780c,
        0xbf3a66f870c27ffb, 0x3f4c06663ecbfb95, 0xbfc0f62a066d0534, 0x3fd30a577292b89b,
        0x3fb7c4377f8f3a02, 0xbf89923b874d4fa5, 0x3fd5bc0003ae6b88, 0x3f6de22a2f0eb7da,
        0x3f59f812bbc22fa9, 0x3fb07ad9ecf95aa7, 0x3fc9fa0aadc14ce3, 0x3f945b81cfda1e17,
        0xbf803ca9f8791157, 0x3fbd2217ddbb0bda, 0xbfe34fda2ef0909b, 0x3f5895326b231180,
        0xbf83b63250eb2bc9, 0xbfb49f378fc89353, 0x3fa51e0eba4004d7, 0xbfdae432bbecb28b,
        0x3fd42014561d9bb0, 0x3fd8fedaf1fdb8e6, 0xbfe1206cc9d4788b, 0x3f6aa850d39c03b9,
        0xbfca69f49a3dc3e6, 0x3fd938ceea711947, 0x3f602659572e9957, 0x3f69b1ece5962857,
        0x3f5145e080e4e9a0, 0x3fb156cb0b159f5c, 0x3fd0f9480bd95c94, 0xbf68d7f279d27b1a,
        0xbfb4f4ad80cf9ad7, 0xbf271b21590de40a, 0x3fba80d754623946, 0x3fe9f40f0d3f32e7,
        0xbf4639cb773a6ab7, 0xbf435e4488a873b2, 0x3f9e2d9547a1775a, 0xbf814b88b2154487,
        0x3fcda78608cf9778, 0xbfa12003586a67ab, 0xbfb49a6103eb7f3c, 0x3fb147b2147bc81e,
        0xbf726bfd7440be23, 0x3fdfaff5caaa5872, 0xbfd26e1ee4019e60, 0x3ff999ff7525437e,
        0xbfd65452a33034a5, 0x3fbedcde80c1e769, 0xbfc051af1d46facd, 0xbf8380967a0f2de2,
        0xbfa33aaa44569b94, 0xbfcf947d5621f756, 0x400211fbcadde502, 0x3fea719fe8ea6099,
        0x3feb6e23e95dfd44, 0xbff35c24aef9e631, 0xbfec136ac8d9c85b, 0x3f99345197fcb0cc,
        0x3fe43aa57e9ebe69, 0x3fd4a41b6441f617, 0x3f7476e7904cfb48, 0x3f8b37dfbe300f8a,
        0x3ff133a76d3eb85a, 0x3f916957fe0d145c, 0x3fc2eb0d0e053a39, 0xbf60c723850f54a1,
        0xbfa188e8f708b11e, 0x3f69391ceb6c7140, 0x3fb48198a2b345f9, 0xbf9e3eacc7bf1f18,
        0x3edee8c5acb9e4dd, 0x3ec5ea847a39d5d2, 0xbeecc73978d32187, 0xbf2576aba97a6252,
        0x3f923e6c3d1ec78b, 0x3fbce0ce9e40aa34, 0xbf65ae2810f1b6d5, 0x3f6d7e59a331ee49,
        0x3fe67aaa657e98a6, 0x3f70dc4ef98613e5, 0xbf2658cddd6ea350, 0x3fa85858933599fd,
        0x3fc0f13d81d0fdbe, 0xbf57a947ac7a46ad, 0x3f4ee14b0331ab2a, 0x3fd131c4fc4cac26,
        0x3ff5e681e3f69726, 0xbfc2a2a42a97700e, 0x3f9d549972349775, 0x3f6b18ed410446c7,
        0x3f751d85909ac67f, 0xbf910df817890792, 0xbf8bd2de9fc69e03, 0xbfc38d2696193be9,
        0xbef10ce1d99cdddd, 0x3f535023f758a950, 0xbf9351684a34fccb, 0x3fb985383b90f98b,
        0x3f8715f3ff1ef147, 0xbf78b36740842a41, 0x3f63f8bf575615ca, 0x3fc60fbbdb280c7b,
        0xbf6a384aec4913cd, 0xbfcb164bf039c94b, 0xbf50915ac1d0fd61, 0xbf49733f5cdb39ef,
        0x3f43a1b2c7d2ecb7, 0xbf62e2b18b21bb96, 0xbf9a8ade6e089fb2, 0x3fb89da1c36071aa,
        0x3f8d2c7028e6212e, 0xbf5f921c7a1cbc7b, 0x3fcd0c4db3689976, 0x3f9f0990ce2df93c,
        0x3f67b3d257f94bed, 0x3fdbb94f61a4e314, 0x3fe33093b4038211, 0xbfca8253c7c6831c,
        0x3fa9a8e16855212d, 0x4005460cb1066ed4, 0x3ff57d1e0f80a34d, 0xbf904a73f570fd0d,
        0xbf965230688f0b6c, 0xbfcd7aa84d674845, 0xbfd9c23d5b02c6a8, 0x3fcd950c62fc4bf4,
        0xbfec4a841d759562, 0xbfe36b738aaf1635, 0xbfcdf2af68a6835a, 0x3f8df7684594792b,
        0x3ffe2f84800ff82a, 0xbff3257e0be1b43d, 0x3f6e16238e4d50fb, 0x3f7dbb47e002b9e8,
        0x3fbc8313ed7fc422, 0x3fde9e0a0347e667, 0xbfc9d81164fbbff7, 0x3f93078ce48f1a46,
        0x3fd3f5e54a3e43b6, 0xbf2c44351e42ada6, 0x3fc8e7a6455ebeff, 0x3ff1329721e473ff,
        0x3ee35513d9c8de1b, 0xbebbb4e47243c475, 0x3f2e3a734e17a64e, 0x3f4282124009f389,
        0x3f5aa19795c2416d, 0x3f86df2cd1111b6b, 0x3f202818f90da426, 0x3effac9f861b2514,
        0xbf38609f5c4e95cd, 0xbeef0e39f3f2174b, 0xbf378f91578a1691, 0xbf72e0de9978eed4,
        0xbf95f5a91a28984e, 0xbf32736e7d2ae1c5, 0xbf526f1022b5e564, 0xbfb1037dfad53f85,
        0x3f4fecc5d2bf1160, 0x3f20dc5b12327d0c, 0x3f187f314e4b2f8b, 0xbf5f1350c1f422fe,
        0xbf68e2ea4933d58a, 0xbf6a041e406d14cc, 0x3f5ae532a3aca79f, 0xbfae30f7e4f7c31d,
        0xbf5404d8e382ece5, 0xbf66940bf1a9f6a1, 0x3fc95df42e7a657f, 0x3fef7d12f41ebfcd,
        0xbf813bbb32fd85b2, 0xbf92a474ea7207db, 0x3f82210e533764fb, 0xbfb39b46aded0a5d,
        0x3f9185fdf353b519, 0x3fa0fe00d234eaf8, 0x3f470204c5cd5172, 0x3f24b119e81f0eab,
        0xbec56515fc5b4bb4, 0xbeaba99dffac9b60, 0x3f141c3cee77758e, 0xbefc1a67cf38af3b,
        0xbf6df6934b36c841, 0xbf9de1041cbfce86, 0xbf1d61647299d564, 0xbf24dbeee6de6e60,
        0x3f7faaf0cbcb9bc2, 0x3f00ca0b82c4e70f, 0xbf29d75219c17796, 0xbf705abe5f6858e1,
        0xbf920f35cb835a9b, 0x3f3055f928d855ee, 0x3f3e2f8567011665, 0x3fb918d98d6547bc,
        0xbf707063edf9d90e, 0x3f32e44260b0118c, 0xbf47203545baf4ce, 0xbf52d1dce9c8d8ab,
        0x3f537081c8e2d72d, 0xbf613d4af68923d6, 0x3f542471034550c1, 0x3fa2b63ef85cf4b5,
        0xbf62caaad56326ac, 0xbf60da04feee4cd3, 0x3fe3fadf90764114, 0xbfc71f904854eac7,
        0x3f7aa1a451f79cb1, 0x3f8482058fd6c24e, 0xbf7bead494cfaef9, 0xbfe0ada3fa92f0b9,
        0x3f841847647841d7, 0x3fe6c819b11d10f1, 0x3f91d4c0dda1a5b2, 0xbf32ad0ecf0f077c,
        0x3f4429a3749df6aa, 0xbf47f3c91f929d05, 0x3f8e9c0efdc5ee9e, 0xbf888be1260e31ed,
        0xbf7cdf135768dac1, 0x3f50a2802e7c241e, 0xbf8691d2dbda8db4, 0xbf7184a481168c14,
        0xbf04ce91c27c29c3, 0x3f8d94b677cbe63a, 0xbf7b5913c2c4ac32, 0xbf812281757d5633,
        0x3f5efe93d8add22e, 0x3f8f0fb3e2c74138, 0x3fa67fb0067ad7f2, 0xbf4d2a212bd6f67a,
        0x3f4c9839a325d78b, 0x3f899deda38067e9, 0x3faad721ec27d199, 0xbfbee7238fa8e949,
        0x3f9165ddcfb993df, 0x3fa07e5abace8784, 0xbfa8e3be5094fe32, 0x3f38fb184d3f6be5,
        0xbfc102d4e962df62, 0x3fc0eb9ca89b3fe2, 0x3f4654dd015939c8, 0xbf5adf45496f91a4,
        0xbfb15f2dc8b4193e, 0xbfc76a077a15dd8b, 0x3fe121cacd129eb5, 0xbf972e8a0a14100a,
        0xbfe0db1696a34263, 0xbf552b6f99610f13, 0xbfb1f208ce66a957, 0xbff0fe4a38930593,
        0xbf1985b7767dc056, 0x3f1452a0456b8063, 0xbf6f32cabb3ba250, 0x3f5c3628c3d77aa3,
        0x3f99957b2c4c2d46, 0xbf6b3944db6a297a, 0xbf894a63cca5a57f, 0xbfa8d3bebb5a5d00,
        0xbf26a26f91553f14, 0xbf7cce7c403ea9b6, 0x3f6cac570db76e79, 0xbf488b230f9bf9d7,
        0x3f3508f2f7427a91, 0x3f7c9a4ef927e014, 0x3f7c0dc8455291f3, 0xbf37f8e74f95304d,
        0xbf7cf564fb3089c0, 0xbfb15fcdefc25dc2, 0xbfc0416431ae7707, 0xbfae12c51fa1d31d,
        0x3fbe5dcf78d6bcad, 0xbfc5c743121e10e2, 0xbf90188d4922d7c4, 0x3f5a89638c213c81,
        0xbfabda5703041f67, 0xbf858257aef425a1, 0xbf7db25599cf992a, 0x3f4def2049c0d778,
        0x3fda4090e3971313, 0xbfd293382eae42e8, 0xbfb9c4538c447a9d, 0xbf6fec32d7631657,
        0xbfa68688919bbd68, 0xbf9396f7fac432c1, 0x3ff10b116abcf928, 0xbfb35687e9759411,
        0x3f39998338430219, 0x3f13845c64d50c26, 0x3f7bab56c31b3ebf, 0x3f9999acd12948d4,
        0x3f75b1489dcbbb02, 0xbf42cdfa1ef6681b, 0x3f772e5f2c7a2db7, 0xbf7131741cceff4e,
        0xbee6cfc292e9b46f, 0x3f8791e21d334b16, 0xbf8f0cdfc1a731ed, 0xbf643cd49414c664,
        0x3f42f3de367acc6b, 0xbf9b66c098d4b89f, 0xbfa3bbd6682b5f60, 0xbf3c6081189c093d,
        0xbf71a1ce3e41b794, 0xbfa48bc9d63e49a7, 0x3f9e19affc0acb27, 0xbfbbb8a803b0854e,
        0xbfc12bcd2f90507f, 0xbfb6ba21b5ea3255, 0x3f95cf6e8409395d, 0xbf62696161833bee,
        0x3fc41adf11f3a96a, 0x3f82430d6f0adb94, 0x3f1f6ea211ba52ba, 0xbf9988270286cf0c,
        0xbfc35b9537713fc8, 0xbfe1c0b4efefc35e, 0x3fe0b238dcf6aafc, 0x3f793054f5abfd15,
        0x3fe7b952e1e84bdb, 0x3f6807de233f6d88, 0xbf88fe5bd11246f1, 0x3f92e14afd668dc5,
        0x3f81c8216437e3fb, 0x3fefdfe2d1c568df, 0xbfc2183e5455bbe6, 0x3fbabc1878a8274c,
        0x3f989ba1e3b53338, 0xbf6fb127c6026268, 0xbfb220ae81515a7a, 0x3fb5283ccaabb4b7,
        0xbf3b56dfc32799dc, 0xbfb6cfbcd61de884, 0x3fb0387ed2210807, 0x3f9f29e5df483327,
        0xbf808df42378174d, 0xbfb6cb51eabf9e65, 0x3fa5355c57f4fe8e, 0xbf01761c75e199c1,
        0x3f74902723b4d700, 0x3fa8863b63ec3949, 0x3f92eec5afa5f6d1, 0x3f608111a148f245,
        0x3f932499be3687a7, 0xbf6ae28ddb87d67a, 0x3fa9817f553f8d49, 0x3f2cc7d4cec1d48a,
        0xbfb040b76c9083f6, 0xbfb00c7a50dd8f8a, 0xbf43fac9ed939ac2, 0xbf572883f2730482,
        0xbf927cb3d24ae49c, 0xbfb1c1def2274a9f, 0xbfa08b66b353c3bb, 0xbf3ed19758b4d8bc,
        0x3f84236fe3128dbc, 0x3f31fdd57a6ac5c6, 0xbf9bbae7c31ab3b4, 0xbfae0c7b8d61b976,
        0x3f2fba1a01d59fbf, 0x3f99f50e96d014aa, 0x3fd0b7095d8f41f9, 0xbfc92eb0641b8e38,
        0xbfad6b877b13d81c, 0x3f82bcffc86bd9e4, 0x3fbda71004340e7d, 0xbfc49dffcbb6bb84,
        0x3f497bd5d221cc89, 0x3fa77a9c2a01a167, 0xbf9a3a78467724ef, 0xbfa588cad012354c,
        0x3f82e11407b833e3, 0x3fa67b69e718977f, 0x3fc063bad03387a5, 0xbf68c9554827cea3,
        0xbf87160df9b3f9f1, 0xbfb9ec6740d791c0, 0x3fcbddc74add4a59, 0x3fcbd21307f5a97e,
        0xbfe6737d9df5298d, 0xbfd6c87a9fcdd5a6, 0x3fc83e5afb7f91b7, 0x3f84a1d2cf393216,
        0xbffdba985691bf94, 0x3fedd7ac390bd17e, 0xbf6dc6164a3279f4, 0xbf8a8d09eaa69dde,
        0xbfc71e429515bbb1, 0xbfdaf0d9cb610f2c, 0xbfe400e39ed9b08a, 0x3f90b2005d5a35e6,
        0x3fe1d05a285ccf9e, 0x3f7442ba0a6d455e, 0xbfc6c0c9465807f8, 0x3fd3d472e7cd145c,
        0x3f4806a86f065196, 0xbf9034b35a0683a4, 0x3fc5473e3089a9c8, 0xbfcca90249582834,
        0xbfa3841f243e8e7c, 0x3f7c0f3820b55b58, 0x3fd7711a5afc4398, 0xbfd59bcc62e1fef9,
        0x3f636652ac37b332, 0x3ffae233530aa213, 0xbff0ffed1a45d43c, 0xbfe58ded8374754d,
        0x3fc8113fd45204b2, 0x400bb3b992517cf9, 0xbfc24b388f7b6f11, 0xbf6516f65a144515,
        0xbfb45cb2eba3f62b, 0xbfe8c82f2c2f5b61, 0xbfe79afc15c48248, 0xbfda9b4f5ef278b3,
        0x3fe12a0deb659a49, 0x3fdef1ad13b7a1bf, 0xbff9220fb8e61e5e, 0x3f83ab3a51092e98,
        0x4015b7f5f1aa26a3, 0xc00706a4843c9d40, 0x3f898c35196d5c77, 0x3faa1d6bb615ca66,
        0x3fe7c9e016f80c51, 0x400124ddb1a351fc, 0x3fec7c15371a8eaf, 0x3f773159d3a4dcac,
        0xbfe6cee2bcfbf358, 0xbf81ee1d1eb62373, 0x3feba0b981fb9739, 0x3fff28decbd5087f,
        0x3f054f42a920ec65, 0x3f54d246d5054b7f, 0x3fa8a4546133c40d, 0xbfb25fd97c82d4e0,
        0x3fbea41443f080a0, 0xbf91e23aac131934, 0x3fc12addda68470b, 0x3fdc8ba4c568dca5,
        0x3f312e9b632b2365, 0x3fc2ab1d067a069c, 0xbfb404c2b725e59b, 0xbfb8171640e78882,
        0x3f96816345436468, 0xbfa1b9007b052377, 0xbfbac16f86f48248, 0x3f714ff88ca11ca5,
        0x3fb8957f17429e39, 0x3fee90bb86f6ac19, 0xbfb8fe8bd097db8a, 0x3faf51c29e350458,
        0xbfd1c2605fe3fb35, 0xbfd48eb3a513e6b0, 0xbfd4608caaeef5d0, 0x3f87f5571be31aeb,
        0x3f9bb26e267ce2e8, 0x3fc36f67c8d372c9, 0xbf62d311fe953047, 0x3f550c3dfbb49420,
        0x3fc410e6c6b44a71, 0x3f7566e032ba8dd9, 0xbf831099f4256211, 0x3f5bdd51bc1827e6,
        0x3f92b8c770369b6b, 0xbf5e46d62a07c1bd, 0x3fc526afde9c0bd2, 0xbf9849bf8b6069d2,
        0xbecafe0989e40292, 0xbee422c663f10879, 0xbf106b4eee2aa82c, 0xbf4171d2a4c70063,
        0x3faa4200767fb904, 0x3fd7a94f075827c2, 0x3f3f4d49359019d1, 0x3f522e0256fd78f9,
        0xbfcf780d3b3cf8ab, 0xbf423c9d25c78ca9, 0x3f74b17eb38ab4e7, 0x3fb19bb0729aa832,
        0x3fd407302d56def9, 0xbf65c74bbe4c2234, 0xbf752c67d7568e15, 0xbfe218420f94b838,
        0x3fd48230fadae20b, 0xbfa032a891188c85, 0xbf65c739e164133d, 0xbf5873473b7774cd,
        0x3f70d55e02e6dbd9, 0x3f82300d5449c81a, 0x3f9894cf09f77336, 0x3fef21b714323040,
        0x3f84ce8b851a0fa6, 0x3f888fb08b2ad46e, 0x3fbe11acf7ab9786, 0xbfa066669805f534,
        0x3f550f724da1c6bb, 0x3f45fa7345246d80, 0x3f5318568b49681d, 0x3fa0606639c0f1a5,
        0xbf259e710ebcbce5, 0x3fc79177070a123a, 0x3f71f53fe84fb676, 0xbf528620e951f474,
        0xbf3e2bf5b0113b3b, 0x3f66bf0ca39dfccf, 0x3fc4afefb6fa9673, 0xbf95c865b6b38601,
        0xbfadd8c84a5cee3b, 0x3f7ea86e1a65aa1e, 0xbfd9a286fbadadaf, 0x3fc31a58027450a9,
        0xbf5a4e3aae0b18f1, 0xbfb22ef3cb820f34, 0xbfa4699305b2885d, 0xbf997b3d7c478c48,
        0x3f7b8abcbc518840, 0x3fc37c60501b3085, 0x3fdcb547a4b647c1, 0xbf7a5914556a1382,
        0x3f916397cb2b4736, 0x3fc71fe3b71a924b, 0x3fd000d32a1bb839, 0xbfe914e600bbcfbf,
        0x3fd15b73610a3a6b, 0x3fc801378898dc6c, 0xbfb302f9380475bd, 0xbf7db6059eff7acc,
        0xbfa2c319ddb2a272, 0x3fd8545ac3de61e3, 0x3f48bd4d1cccf354, 0x3f5eb0ff8d039773,
        0x3facad65cc22ad05, 0x3fc17172288ee5a2, 0xbfd12bba51104b60, 0x3f8a6853e447f15c,
        0x3fd30e536c05a83a, 0x3f58028ce35b2927, 0x3fab468081302fd8, 0x3fe8e5b0dc076efe,
        0xbf498ecb63462b31, 0xbf5c1a0faad7982e, 0x3f91d0bb5201ccd3, 0xbf9e9fa6f9e213fe,
        0x3f9f85cec876003c, 0xbf76f6dc095d623f, 0x3fb4cf4168a7ac78, 0x3fd936e4f81bbb07,
        0x3f6473f3f5e308c9, 0x3fded97522fc16ab, 0xbfd3a6a3d14f7cd0, 0xbfe7aeacfea839f8,
        0x3fc62e11fd00acdb, 0xbfc477e74a5a4eb9, 0x3fa6a4143945329a, 0x3f73d2280fbcbc5f,
        0xbfbb05839831aadb, 0xbff15fa6c252a8ae, 0xbfe9aaa43a97c5eb, 0xbfce5552e67257b9,
        0x3fe08a3a206b6eb5, 0x3fe2bacd764f6487, 0x3fdc36d9090e007a, 0xbf98f924a504c796,
        0x3fd11a6d953cd936, 0xbfb82261d0e27ba5, 0x3f6097365a47d7c6, 0x3f7566c9bfd58eec,
        0xbfd6d59bb49b14db, 0x3fd50407b8413409, 0x3fc7e235c8da9352, 0x3f6d66f23b2e57cd,
        0xbfa01b460478ffd4, 0xbf717feab61da5fc, 0x3fc9d936e2f8fab5, 0xbf9c2c2cdf524df5,
        0x3efa9d8b94f9ab5e, 0x3ee26c88b5f2674d, 0xbf270804520f76d6, 0xbf2e314decf146bd,
        0x3f8fd995218ab39a, 0x3fbdb3ecbe0534ca, 0x3f2dd6f3502cf977, 0xbf3675dc7e90154b,
        0xbfcfe320617aec19, 0xbf44a2d94f7b692a, 0x3f94c96ba7b28538, 0x3fd4235fcce56696,
        0x3ff74513a026bb32, 0xbf838710d07af287, 0x3f7b6fef3671a7ee, 0x3ff751c2e4ba5a04,
        0xbfe14ce03d798f17, 0x3fa87a4cec8acc55, 0x3f72e9c3790fb90a, 0xbf83c58d3ebb4a46,
        0xbf848bb08bdd2fee, 0xbf857b2501fe1619, 0xbfa11a377f99c598, 0xbff3fd0e777656ee,
        0xbf92eed4d53ae949, 0xbf95dc05a22184e6, 0x3fb0bb4d952be1ba, 0x3fd49c4a8838aca5,
        0xbf772a1b5eeefa4a, 0xbf7df18c8809ba23, 0x3f68da8a93786904, 0x3fd0a253454122ab,
        0xbf78da18d2340333, 0x3fdfdf9d317378e9, 0x3f82c58261324560, 0xbf602ef71f1c00cf,
        0x3f50c411d70c2165, 0xbf71a4ae3343e063, 0x3f9201ee81101af0, 0xbf8a7b8a020c39ef,
        0xbf870c3abe8568fe, 0x3f4f5892f3ba20af, 0xbfc39b4c7f7bd8f9, 0x3fc653846b5a1883,
        0x3f4a1b0be5f217a1, 0x3fbc63e4eeef08fd, 0xbfcdc9d7dca13fe9, 0xbfc5f39e8130bf11,
        0x3faaa9c21ca43363, 0x400268a781f0ed31, 0xbfe6e8a46c81aab0, 0x3ed96e1e8d009ede,
        0xbfb3b5b049be9a2e, 0xbfe86acfe1f84c3e, 0xbfe5cf44be8f2dac, 0x3fd680d26086ad20,
        0xbfe7cb699d59641c, 0xbfce56be4fcf63ce, 0xbff10dcdbbe656db, 0x3f9a338451235811,
        0x400043a275a12ebb, 0xbff37bdb12f959c1, 0x3f728c70cf60efe8, 0x3f92f5dcbd0a29a9,
        0x3fce4805562ee32b, 0x3fee58eeecf8e559, 0x3fdba733509d60d5, 0xbf484b3194154cc2,
        0xbfdcd4f8c498973b, 0xbf71b61ce8bb7645, 0x3fd77ec17894db95, 0x3ff05e0093e77b91,
        0xbeac55b5f5e575fa, 0x3ed2a19148fa95c7, 0x3f11fdf4eb421314, 0xbf23e213bbbb2169,
        0x3f71fc8472625a7d, 0x3fa03a8764512493, 0x3f2d088a21eaa1a8, 0x3ef975e0af524ef8,
        0xbf9facf7587525b4, 0xbf185afd2e312da1, 0xbf0ef9ebaa135f5d, 0xbf203e24c626abd6,
        0xbf3f856e915ed903, 0x3f2d8be81fccba69, 0xbf4316c18deaf2f9, 0xbfb59de095d1ee54,
        0x3f970a373acdc6c5, 0xbf5927ca9421fc6d, 0xbf508dae87172a18, 0x3f403934223b84a3,
        0x3f3d8e376880f11a, 0xbf5c6018e3dec9e4, 0xbf5cfa35796424bd, 0xbfc4ecafe6dddd15,
        0xbf70f2a9bba67218, 0xbf712059a976a41d, 0x3fd1f415e3ba22a0, 0xbfa9c4bf0eee8f26,
        0x3f799f241a99139f, 0xbf762fa58a593c08, 0x3f8c1054920d3d07, 0x3fee61805ef16346,
        0xbf9816c00b29d393, 0x3fde738495863371, 0x3f8567e3d18bf8bd, 0xbf63d9166318571e,
        0x3ec42bf9c26d62a5, 0xbeb867a2ba38ac2d, 0xbf17f9aa0357a351, 0x3ef1871b4bc5de1b,
        0x3f74a9111f25469e, 0x3fa2482992848043, 0xbf18c2d4a355584d, 0x3f07d108670ece6b,
        0x3f8a3dcdfb92bbd2, 0xbed7a8126cbf3ec6, 0x3f3bfd7f5e31ffaf, 0x3f7a98416c6a10c6,
        0x3f9d428600b79014, 0xbf358be1f42d35f0, 0xbf37bc4952d78f39, 0xbfb4a63b7b2ea275,
        0xbfa163b152403f12, 0x3f6dac54f7227335, 0xbf200661d3387d6c, 0x3f53683238406336,
        0xbf42f89fce16013a, 0x3f500f54ad96a042, 0xbf5d7692d290bc44, 0xbfb33266c5deb59e,
        0x3f5293d01e002fbe, 0x3f4d2c1040e0b45c, 0xbfe0f532a1c3e311, 0x3fb1656188b68453,
        0xbf8270f12ab1fabb, 0x3f62dcdf0501940d, 0xbf6a6d6fdf6aa740, 0xbfca48535c9dacf8,
        0x3f69eb2a633bcbc7, 0x3fef30ef04be1aed, 0x3f91b60474802f08, 0xbf63af2d289deba1,
        0xbf3577e945fd95f6, 0x3f44e75e3b2ae3da, 0x3f88bebe044c541a, 0x3f8183a71a9e272c,
        0xbf80c36ff4398bd3, 0x3f5307b96f034628, 0xbfa7baeaf865b2ec, 0xbf7251d4f8359a15,
        0xbf34c9f03417cb41, 0x3f8347451ab8f2ac, 0xbf789ed72e5b165f, 0xbf5fbfda4438ee88,
        0x3f446d5ebb58f2d3, 0x3f5cce941b9c68f4, 0x3fb375c83e487042, 0xbf466b22d9dcbca0,
        0xbf5d3c669f2ef752, 0xbf942b3e50d3a768, 0xbf8d1b268106e283, 0x3fb49d03e371ff47,
        0xbfb72179d657074b, 0xbfa94a1d69c5f601, 0xbf9a922873ee9ff9, 0x3f68580a824031ff,
        0x3f735786625f60a8, 0xbfbaaed422398139, 0xbf34769a6d54323c, 0xbf4147341cad18c3,
        0xbfb1b904c666aea2, 0xbfb4c042c1f45986, 0x3fdc9637899bf1b8, 0xbf907b04f24b05d7,
        0xbfdb9ca08e9605da, 0xbf4b9bb516a5d84a, 0x3fbc4345531204f3, 0x3ff2ae2c8ddc66f5,
        0xbf0d76d8abd254b3, 0x3f21b0fd89880063, 0x3f818d187b047eb1, 0xbf7e9fa3d614121f,
        0x3f90bd836704d8ab, 0xbf643ff97ac28151, 0xbf5c63c7260ae421, 0x3f9a6fec6f92b611,
        0xbf058370e9b28d8b, 0x3f86dff0e1779655, 0xbf8191a24228de0a, 0x3f829809f47c3ac6,
        0xbf6001a58ef9dddf, 0x3f7bee803ff504fc, 0xbf824b8e430f5f34, 0x3f3ce797b035b0c7,
        0x3f741526e7d5100b, 0x3fa625e19ffe4da8, 0x3fad42a86d6190fb, 0x3f879806a6abc6cd,
        0xbfb05ab3853ee3a6, 0x3fbd9fa6307a5f27, 0x3f9aba37c339432b, 0xbf57a7a10e0ea8df,
        0x3f8b91c14815001e, 0xbf760c11551dbddb, 0x3f773bcc5ac6154c, 0xbf6d6ae06ab93c8b,
        0xbfe831fdad2eae82, 0x3fcc58f1edc4b80d, 0xbfa367ad877414bb, 0x3f7b03d796ad2479,
        0x3fa5de1b0868698e, 0xbf913cfadb1b83bd, 0x3fe8fc5b9f511925, 0xbfb5e258277d07cf,
        0x3f0b2819ef7fe108, 0xbf074f0096c61908, 0xbf8270105872a591, 0x3f7ffb75546a6d82,
        0x3f6530e428ca058d, 0xbf23a43892636b1d, 0xbf7a1743b694cfa4, 0x3f6a50c6250bacb3,
        0x3ecaace3e78dcd4a, 0x3f6a6be2f270b8f3, 0xbf8aa123ee5b8d26, 0xbf6e012a2508cd2a,
        0x3f4ed7a853931e98, 0xbf9e0cb8c7b6a39f, 0x3f86b0f5806f4564, 0xbf47e2612ff5b73a,
        0xbf61dbeaac755f61, 0xbf98b50a01ab8219, 0xbf95b991f1518b59, 0x3f894e603349b211,
        0xbf9d238482353eea, 0x3f719499beee7724, 0xbfc0255cc6ee2751, 0xbf555363b482b09f,
        0x3fc95fcb4cb0c805, 0x3fc3939535f927be, 0x3f7fefaac5ee4d5d, 0xbf7917d2348322bf,
        0xbfd36596f765fbc6, 0xbfe6d70d08c46d3f, 0xbfe17d4d37679690, 0xbf7614a581717483,
        0xbfd6672d65687ebe, 0x3f7422637bd59767, 0xbfc32e982e8ce604, 0x3faf7691c6669951,
        0xbf363a476b59cc44, 0xbf28bc72a1209515, 0x3fb0ae8601d0ea8a, 0x3fc8d50c4dc6de51,
        0xbfc8b1a7cd30a59c, 0x3f9bf62bbf509856, 0x3fbe9a3eadf1e4d4, 0x3fbf582685c01707,
        0x3f07a5bf68fd0e2f, 0x3f9c9437c930ad5f, 0xbfb0e7f18eb41cc8, 0xbf9bd2e97d0d8e45,
        0x3f7582c0a4d70f50, 0xbfb55d99c57b8774, 0xbfc940a5c32bdeab, 0xbf61a17333edc9e5,
        0xbf88ef88a6592b22, 0xbfba43a6d8004347, 0x3fe2b898df751fb6, 0xbfcea9d62d7e73a5,
        0xbfe84082f92ee756, 0x3fc71537ef31ee54, 0x3fdb3bc4cf0a75b5, 0xbf8c639e9ceab011,
        0x3fd631aa4466bf03, 0x3f9a41d267fff946, 0xbf5949f98f3aa0e2, 0x3f713c9ad6d971b5,
        0x3fe46b18b53ef058, 0x3fbb545022a5d67d, 0xbfd11575e513d041, 0xbf8486c8b52cf715,
        0xbfdeeb8b47f861ee, 0xbf7c341aeaa47415, 0x3fde38990c43504e, 0xbfaaa1115fd63184,
        0x3f6477e52de70a43, 0x3f2d3cb16c80edf8, 0x3f8a085807e756e0, 0x3fb708864a44424f,
        0xbfbae1c06078f2f9, 0x3f8f76766397f0dd, 0x3fc02aec7f72beb3, 0x3fcea52204e3abe1,
        0x3f62e0baa7666318, 0xbfcb2371f7b28871, 0xbff952ac031a3b8c, 0x3ffb0650e9463152,
        0xbfd627fb1ff27b17, 0xbfd3fe009ec942e3, 0xbfc30b934d95d811, 0x3f70394f2323cb8c,
        0xbfa403f8593d67f4, 0xbfd92c4fe9ffd2e3, 0x3fe7bfd8a2fc233e, 0x3fc3c3dc879d9649,
        0x3fef56ad7d5ec166, 0xbfe5fc0090394d3c, 0xbff69de39912050a, 0x3fa771ec6ae8193b,
        0xbfe2337a8a0848d0, 0xbfd3113b5f62e650, 0xbf6196c2523bdb23, 0x3f7c5504bb68867b,
        0x3fd06ed3fdca82c4, 0x3fb4ad795d7e07bc, 0xbf62230d61801175, 0x3f77a79f8b8f644d,
        0x3f91c448681348dd, 0x3f74fdb20c1b599d, 0xbfc768645e8e5bbb, 0xbfa38d9aa80cf5d4,
        0xbf2edd21c765c674, 0xbecc81dbd5ee7e68, 0x3fb3740493b4b7f2, 0x3fc5d6cd1820061b,
        0x3fce93cf051ad908, 0xbfa0c8dc57204efa, 0x3f741fb2e4f163c5, 0xbfc15f36bb2def23,
        0x3f30f59f4e4af21e, 0x3f8223cd072ce1cd, 0xbfaa61ff27c97209, 0xbf505bd34e1a24c3,
        0xbf41d5ba98127c3d, 0xbfaac243df61a9fd, 0xbfc88836b9a824c4, 0xbf2b9a197f49257d,
        0xbf86dd65bfb9d8f5, 0xbfb72c49f0e06415, 0xbfd0e4e81220ff28, 0xbfe330ba21cdd23e,
        0xbfb6c21cb00fd3b3, 0xbfeceb5727f2eda8, 0x3fd4fad54e244925, 0x3f506be1717987a3,
        0x3fa7014b490ece7a, 0xbfb969d1bb8d5724, 0xbf70911fbcb4167b, 0xbf500c62138f88c8,
        0xbfdedf18ab43df67, 0x3fe066f47c85e82d, 0xbfcb139ebf73aa3d, 0x3f65acf15c79ddf7,
        0xbfd9b7850705ae4d, 0x3f68f21161774ac4, 0xbfdd364ee0aec6d2, 0x3f85869b9097d582,
        0x3f68614abede8a6c, 0x3f3ec2f09b943856, 0xbf7839729d1a6698, 0x3fb516a6e23f9474,
        0x3fc487cb733b9f86, 0xbf96d4551237aafe, 0x3f998b717abe1c4a, 0xbfd18b02ed858e2d,
        0xbf5ab6bdf617e2fb, 0xbff212a73b19afe4, 0xbff17a138d12620f, 0xbffa70ab064873ca,
        0x3fd8c0cb2932b490, 0xbfdc15877b60b6cf, 0xbfd0752eb541fa22, 0x3f7e61aac59c6c26,
        0x3fa24771706db3d6, 0x3fd5f0ebd4bba6b9, 0xbfe4738df2642ba8, 0xbfd346f4f8e26bec,
        0xbfdcf8fe9066c75c, 0x3ff9dd5df5baf08e, 0xbfd6c3766551501b, 0x3f6b56e09b300bb4,
        0xbfeceb563d9fb965, 0xbfe3d36b0d0ea1ff, 0xbf74b7bc09d76c40, 0xbf71f5f4c2e07175,
        0xbfcffe4f0d8d13a3, 0xbfc602bfb46ffaf4, 0xbfc367b901faa750, 0xbf68bb4b5a68eac2,
        0xbf97b4e336bf1201, 0xbf488497b037f78b, 0x3fbb7035640abb47, 0xbf8ad97d7b43a549,
        0x3f27e4351ef0c208, 0xbf327ae36d76ec40, 0x3fbdc54f8e0f7995, 0xbfb8d253b497f04a,
        0x3faee65403d1495f, 0x3fcd9f0367e98242, 0x3fb98c4f46ff2d9c, 0x3fbc1ecad20d39b3,
        0xbfbc3c0e06184f9e, 0xbfafdd856dd0296c, 0x3fa966381bef24d3, 0x3f8e36ccc779a57e,
        0xbf9df925c2dd1cfb, 0x3fc0efedb5112feb, 0xbfc505620a4400ac, 0xbfdb10083ac5fcde,
        0x3fc724428e808078, 0x3fc60ba7e6f9ba2f, 0x3fcb739fe1ac454f, 0xbfb083f2c8247a98,
        0x3fd31c85f4d2941b, 0x3fb6b7f5395cd491, 0x3fdc60c295c04ec4, 0xbfe6590dc1184a28,
        0xbfd81d9016b957a4, 0xbfe02016bf509332, 0x3fb9c011434bff5c, 0xbfc592368c571ad0,
        0xbfba35cb477c9869, 0xbfe16656d84a87d3, 0xbfc4376ff4cfee1b, 0xbfe0474ee17651c5,
        0xbfbfe99c2cff60ea, 0xbfdc01fe39f38344, 0xbfc60de523848fd9, 0x3fc012a257c3a359,
        0x3f5a776a05a82c6e, 0x3f6a74123ed08851, 0x3f7bfd842b7b481c, 0xbfa54a02de8bae37,
        0x3fa2e52bf87a1382, 0x3fc674d6fcf289f4, 0x3fc6ecb4d97b46e5, 0x3fbc85d6ab6e0510,
        0xbfc9b71d34c6afe4, 0xbff29a0b2b3da5a2, 0x3fe749af89ac2ab5, 0xbfa18a168839dbbb,
        0xbffce002d5c71316, 0xbfb940fe34bf88ed, 0x3fe31a7009e2ff41, 0xbfd3e833a4a4cbba,
        0xbfdc70bf4d0cf6bb, 0x3faf73af30ced35d, 0xbfc3552226ca6dc6, 0xbfbd5b033e827633,
        0xbff199b9d06e473c, 0xbfe0b264a4b64e58, 0xbfd9205ab2f95d9a, 0x3ff5ff96da52bb3b,
        0xbfe51b447550ea1b, 0x3fd5a447cfccfff1, 0xbfc5c6c9e42d6a8f, 0xbfcb89cfc312d1a9,
        0xbfc4fd853790200f, 0xbfbbf8283333308d, 0xbfd43b7762385790, 0x3f6d1488325307a6,
        0x3fc906c6fbe47939, 0x3fb0fef0c5049d78, 0xbfbf7338528b75e1, 0xbfa79692cea79f89,
        0x3f283139ff698d79, 0xbf327a39cd0ee649, 0x3fbdd0f2f8c2e506, 0xbfb8942547ecbd0b,
        0xbf7703aee0f1bcfe, 0xbfced14726810d5b, 0x3fb92b82341bb3cf, 0x3fbb92c0f911128a,
        0x3fbc9b765263b270, 0xbfafc47081a20f67, 0x3faa6757d987b970, 0x3f9a13fb2b06a105,
        0x3f944610dcbafca2, 0x3fc0f6c74a31463f, 0xbfc45644f0d4d080, 0x3fdb50c5c187c175,
        0xbfc28180efe8bda9, 0x3fc99e9fb5111493, 0x3fcbf33ebb10487f, 0xbfb24b6c1a2ac134,
        0x3fd32bf6f5569cb3, 0x3fba11a537b7d244, 0x3fde4602dfb3babd, 0x3fe63109a174dafe,
        0xbfd7238b524ea0c4, 0xbfdf1fa660db63d2, 0xbfbc276e12a1c92a, 0x3fc36c7f3870756d,
        0xbfbb1532ed2640b6, 0xbfe1eee2d6fc2ef9, 0xbfc2731592809045, 0x3fdf45af2a1e1c74,
        0xbfc26fa4bb88b2af, 0x3fdc4801f2ce1f04, 0xbfc3c0541a3074ea, 0x3fbf214ff8d61572,
        0x3f5b4b570aab3bbb, 0x3f6a6d9eac2f8825, 0x3f7b0d1475546427, 0xbfa52d791efe71b7,
        0xbf874af46d4875a7, 0xbfc7198dcea76605, 0x3fc6c59997a519d4, 0x3fbca6e90af24f89,
        0x3fca79515b94e8d9, 0xbff283dc0ae342b1, 0x3fe88535c1ad1304, 0x3fe6f84b16ff0a72,
        0x3ffa0e19e3b0ff27, 0xbfbf5882a4dddaab, 0x3fe2ec8ba0ef82a2, 0x3fd2cd4eddb5f7ec,
        0x3fdce0efa5667c25, 0xbfa3ca02b4d3d1ad, 0xbfc1011415d33a89, 0xbfbfc6b85bf0a182,
        0xbff1ceb311f022ab, 0xbfe1882e16ea5a04, 0xbfddc6766ef1e622, 0xbff554232eae26e8,
        0xbfe62f6f4815275f, 0x3fd2c16700b77cb6, 0x3fc555ec5776853c, 0x3fc93892bac0d2dd,
        0xbfc49e80cece7252, 0xbfbd3ddcea212aed, 0xbfd43550e60957b2, 0x3f88b67be8779b96,
        0x3fc8bfc06fa03b86, 0xbfb03930fb507879, 0xbfbf4ce65bdd8ebb, 0xbfa78eaa0bdefe09,
    ];
    /// Its two CI vectors, 2 × 2 each, as bits.
    #[rustfmt::skip]
    const CI: [u64; 8] = [
        0x3fee8975f4d749e8, 0xbfcb04f2ad912e10, 0xbfcb04f54d983206, 0xbf8f4422226315ac,
        0x3fd31721e81ab9af, 0x3fe598218196dae0, 0x3fe59823cd4da3aa, 0xbf906f5707ead03f,
    ];

    #[test]
    fn the_polish_converges_from_the_captured_state() {
        let Some(pyscf) = backend("the_polish_converges_from_the_captured_state") else {
            return;
        };
        let problem = ethylene::problem();
        let settings = settings();
        let floats = |bits: &[u64]| bits.iter().map(|&b| f64::from_bits(b)).collect::<Vec<_>>();
        let (natom, nmo) = (problem.symbols.len(), MO.len().isqrt());
        let polished = Python::attach(|py| -> PyResult<bool> {
            let geometry = PyArray1::from_vec(py, floats(&GEOMETRY)).reshape([natom, 3])?;
            let mo = PyArray1::from_vec(py, floats(&MO)).reshape([nmo, nmo])?;
            let ci = PyList::empty(py);
            for c in floats(&CI).chunks_exact(4) {
                ci.append(PyArray1::from_slice(py, c).reshape([2, 2])?)?;
            }
            let glue = PyModule::from_code(py, POLISH, c"polish.py", c"polish_beside_the_seam")?;
            let args = (
                pyscf.module.bind(py),
                problem.symbols.clone(),
                problem.basis.as_str(),
                problem.ncas,
                problem.nelecas,
                problem.nstates,
                problem.two_s,
                geometry,
                mo,
                ci,
                settings.polish_tol,
                settings.polish_max_cycle,
            );
            glue.getattr("polished")?.call1(args)?.extract()
        })
        .unwrap();
        assert!(polished, "the polish stopped at its cap");
    }
}

/// The overlap of orbitals that follow the nuclei, and the coupling that is
/// its derivative (#6226, README, "Orbitals that follow the nuclei").
mod following_the_nuclei {
    use fb_aims::electronic::{self as aims, Electronic, Overlaps, Persist};

    use super::{backend, settings};
    use crate::electronic::SaCasscf;
    use crate::{Converged, Frame, Settings, ethylene};
    use pyo3::prelude::*;
    use pyo3::types::PyModule;

    fn following(test: &str) -> Option<SaCasscf> {
        let settings = Settings {
            frame: Frame::Follow,
            ..settings()
        };
        Some(SaCasscf::new(backend(test)?, ethylene::problem(), settings))
    }

    fn energies(s: &mut SaCasscf, x: &[f64], from: Option<&Converged>) -> Converged {
        s.evaluate(x, &aims::Want::default(), from).unwrap().1
    }

    fn largest(o: &[Vec<f64>], p: impl Fn(usize, usize) -> f64) -> f64 {
        let at = |i: usize, j: usize| (o[i][j] - p(i, j)).abs();
        (0..4).map(|k| at(k / 2, k % 2)).fold(0.0, f64::max)
    }

    /// Of a point with itself `between` is the identity within 1e-9, and
    /// `between(a, b)` is `between(b, a)` transposed within 1e-12, for two
    /// geometries up to 0.4 bohr apart a coordinate. No sign is aligned:
    /// each point's states are one set of CI vectors. Moving one point
    /// rigidly by 0.7 bohr along x changes the followed overlap by rounding
    /// (1e-10: the AOs keep their own metric) and the raw one by a lot;
    /// `last_between` holds the matrix with its singular values, no larger
    /// than 1; a backend whose couplings are the raw overlap's refuses.
    #[test]
    fn between_two_points() {
        let Some(mut s) = following("between_two_points") else {
            return;
        };
        let a = energies(&mut s, &ethylene::twisted(30.0, 6226, 0.05), None);
        let b = energies(&mut s, &ethylene::twisted(30.0, 6227, 0.2), None);
        for p in [&a, &b] {
            let o = s.between(p, p).unwrap();
            let off = largest(&o, |i, j| f64::from(u8::from(i == j)));
            assert!(
                off <= 1e-9,
                "a point with itself is off the identity by {off:e}"
            );
        }
        let (ab, ba) = (s.between(&a, &b).unwrap(), s.between(&b, &a).unwrap());
        let off = largest(&ab, |i, j| ba[j][i]);
        assert!(off <= 1e-12, "the transpose is off by {off:e}");

        let mut moved = b.clone();
        moved.geometry.iter_mut().step_by(3).for_each(|x| *x += 0.7);
        let shifted = s.between(&a, &moved).unwrap();
        let off = largest(&shifted, |i, j| ab[i][j]);
        assert!(off <= 1e-10, "a rigid shift changed the overlap by {off:e}");
        let kept = s.last_between().unwrap();
        assert_eq!(kept.states.data, shifted.concat());
        assert!(kept.singular.iter().all(|&x| x > 0.0 && x <= 1.0 + 1e-12));
        let raw = |b| {
            let made = s.pyscf().between(s.problem(), Frame::Space, &a, b);
            made.unwrap().singular[0]
        };
        assert!(raw(&moved) < 0.5 * raw(&b));
        let kept_state = s.state_out();

        let mut s = SaCasscf::new(
            backend("between_two_points").unwrap(),
            ethylene::problem(),
            settings(),
        );
        let refused = s.between(&a, &b).unwrap_err();
        assert!(
            matches!(&refused, aims::Error::Backend(why) if why.contains("Frame::Follow")),
            "{refused:?}"
        );

        // A checkpoint's frame: this one's is taken, and one from before the
        // axes turned with the molecule (a byte of 1, #6836) refused.
        let mut state = kept_state;
        s.state_in(&state).unwrap();
        assert_eq!(s.frame(), Frame::Follow);
        *state.last_mut().unwrap() = 1;
        assert!(s.state_in(&state).unwrap_err().contains("#6836"));
    }

    /// The largest element of `o − p` with each point's states in the signs
    /// that make it least: one of `o`'s four is free, the other three not.
    fn apart(o: &[Vec<f64>], p: impl Fn(usize, usize) -> f64 + Copy) -> f64 {
        let sign = |n: usize, bit: usize| if n >> bit & 1 == 0 { 1.0 } else { -1.0 };
        (0..8)
            .map(|n| {
                let (row, col) = ([1.0, sign(n, 0)], [sign(n, 1), sign(n, 2)]);
                let signed = |i: usize, j: usize| row[i] * col[j] * o[i][j];
                let signed = [0, 1].map(|i| [0, 1].map(|j| signed(i, j)).to_vec());
                largest(&signed, p)
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Two points of ethylene (`between_two_points`' two) turned rigidly and
    /// solved again cold (#6836): both turned alike by 137° keep their
    /// overlap within 1e-9, and one beside itself turned by 20° is the
    /// identity within 1e-8, the states' signs aside. The controls: the
    /// turned geometry under the orbitals of the one not turned, whose p and
    /// d axes stay behind, is off the identity by over 1e-3.
    #[test]
    fn a_rotation_leaves_the_overlap_as_it_is() {
        let Some(mut s) = following("a_rotation_leaves_the_overlap_as_it_is") else {
            return;
        };
        let axis = &ethylene::direction(6836)[..3];
        let a = energies(&mut s, &ethylene::twisted(30.0, 6226, 0.05), None);
        let b = energies(&mut s, &ethylene::twisted(30.0, 6227, 0.2), None);
        let mut turned = |p: &Converged, degrees| {
            energies(&mut s, &ethylene::turned(&p.geometry, axis, degrees), None)
        };
        let (ta, tb, near) = (turned(&a, 137.0), turned(&b, 137.0), turned(&a, 20.0));
        let one = |i: usize, j: usize| f64::from(u8::from(i == j));

        let still = s.between(&a, &b).unwrap();
        let both = apart(&s.between(&ta, &tb).unwrap(), |i, j| still[i][j]);
        let itself = apart(&s.between(&a, &near).unwrap(), one);
        let behind = Converged {
            geometry: near.geometry.clone(),
            ..a.clone()
        };
        let behind = apart(&s.between(&a, &behind).unwrap(), one);
        eprintln!("both turned {both:.2e}, beside itself {itself:.2e}, axes behind {behind:.2e}");
        assert!(both <= 1e-9, "both turned: off by {both:e}");
        assert!(
            itself <= 1e-8,
            "beside itself turned: off the identity by {itself:e}"
        );
        assert!(behind > 1e-3, "the axes left behind: {behind:e}");
    }

    /// `_turn` and its derivative where a best fit is not plain: a planar
    /// molecule (its mirror image fits as well), one with no symmetry, a
    /// linear one and an atom (turns that move nothing), a linear one
    /// reversed; and the AOs' turn against the integrals, f shells in.
    #[test]
    fn the_best_fit_rotation() {
        const GLUE: &std::ffi::CStr = c"
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation


def worst(m, symbols, x, linear):
    \"The largest error of the fit, of D S D^T and of the derivative.\"
    x = np.array(x, float)
    rng = np.random.default_rng(6836)
    a = m._molecule(symbols, x, 'cc-pvtz')
    fit, metric = 0.0, 0.0
    for angle in (0.0, 1e-6, 0.1, 2.0, 3.1, np.pi):
        w = rng.normal(size=3)
        w *= angle / np.linalg.norm(w)
        q = Rotation.from_rotvec(w).as_matrix()
        b = m._molecule(symbols, x @ q.T + [1.0, -2.0, 3.0], 'cc-pvtz')
        t = m._turn(a, b)
        # The best fit has no larger angle, and a linear one's no part
        # along the molecule.
        assert np.linalg.norm(t) <= angle + 1e-7
        if linear:
            assert abs(t @ (x[-1] - x[0])) <= 1e-7
        elif angle < 3.14:
            assert np.abs(t - w).max() <= 1e-7
        ca, cb = (m._centred(p, m._masses(p)) for p in (a, b))
        turned = ca @ Rotation.from_rotvec(t).as_matrix().T
        fit = max(fit, np.abs(turned - cb).max())
        d = expm(np.tensordot(t, m._generators(a), 1))
        sa, sb = (p.intor('int1e_ovlp') for p in (a, b))
        metric = max(metric, np.abs(d @ sa @ d.T - sb).max())
    v, h = rng.normal(size=x.shape), 1e-4
    at = [m._turn(a, m._molecule(symbols, x + s * h * v, 'cc-pvtz')) for s in (1, -1)]
    d = np.einsum('ax,axk->k', v, m._turn_derivative(a))
    return [float(fit), float(metric), float(np.abs((at[0] - at[1]) / (2 * h) - d).max())]


def reversed_line(m):
    \"A linear molecule and itself reversed: a half turn across it.\"
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.1]])
    t = m._turn(*(m._molecule(['O', 'C'], p, 'sto-3g') for p in (x, -x)))
    return [float(abs(np.linalg.norm(t) - np.pi)), float(abs(t[2]))]
";
        let Some(pyscf) = backend("the_best_fit_rotation") else {
            return;
        };
        type Atoms = &'static [(&'static str, [f64; 3])];
        let cases: [(&str, bool, Atoms); 4] = [
            (
                "planar",
                false,
                &[
                    ("O", [0.0, 0.0, 0.0]),
                    ("H", [0.0, 1.4, 1.1]),
                    ("H", [0.0, -1.5, 1.1]),
                ],
            ),
            (
                "no symmetry",
                false,
                &[
                    ("O", [0.0, 0.1, 0.0]),
                    ("O", [0.0, 0.0, 2.7]),
                    ("H", [1.7, 0.0, -0.4]),
                    ("H", [0.6, 1.6, 3.2]),
                ],
            ),
            (
                "linear",
                true,
                &[
                    ("O", [0.0, 0.0, -2.2]),
                    ("C", [0.0, 0.0, 0.0]),
                    ("O", [0.0, 0.0, 2.3]),
                ],
            ),
            ("atom", true, &[("O", [0.3, 0.0, 0.0])]),
        ];
        Python::attach(|py| -> PyResult<()> {
            let glue = PyModule::from_code(py, GLUE, c"turn.py", c"turn")?;
            let module = pyscf.module.bind(py);
            for (name, linear, atoms) in cases {
                let (symbols, x): (Vec<_>, Vec<_>) = atoms.iter().copied().unzip();
                let [fit, metric, derivative]: [f64; 3] = glue
                    .getattr("worst")?
                    .call1((module, symbols, x, linear))?
                    .extract()?;
                eprintln!("{name}: {fit:.1e}, {metric:.1e}, {derivative:.1e}");
                assert!(fit <= 1e-12, "{name}: the fit is off by {fit:e} bohr");
                assert!(metric <= 1e-11, "{name}: D S D^T is off by {metric:e}");
                assert!(derivative <= 1e-6, "{name}: dw/dR is off by {derivative:e}");
            }
            let [angle, along]: [f64; 2] =
                glue.getattr("reversed_line")?.call1((module,))?.extract()?;
            assert!(
                angle <= 1e-12 && along <= 1e-12,
                "reversed: {angle:e}, {along:e}"
            );
            Ok(())
        })
        .unwrap();
    }

    /// `d_01·v` in `Frame::Follow` against the central difference of
    /// `between`, `[O_01(R−hv, R+hv) − O_10(R−hv, R+hv)] / (4h)`, h = 1e-3
    /// bohr, at 2 seeded geometries of ethylene twisted 30°: the stencil
    /// and the bar, `1e-4 |d_01·v| + 1e-6`, of
    /// `couplings_against_overlap_difference`. The remainder beside PySCF's
    /// coupling is in `d` (`_frame_term`), not in the bar. The full
    /// coupling, `Frame::Space`'s, is the control: it misses the same
    /// difference by over 100 bars. The followed `d` sums to zero over the
    /// atoms within 1e-9, and so does `R × d` within 1e-7, since neither a
    /// translation nor a rotation changes the overlap.
    #[test]
    fn couplings_against_the_difference_of_between() {
        let Some(mut s) = following("couplings_against_the_difference_of_between") else {
            return;
        };
        const H: f64 = 1e-3;
        for seed in [5182, 5183] {
            let x = ethylene::twisted(30.0, seed, 0.05);
            let v = ethylene::direction(seed + 1000);
            let want = aims::Want {
                couplings: vec![(0, 1)],
                ..aims::Want::default()
            };
            let (centre, carried) = s.evaluate(&x, &want, None).unwrap();
            let mut at = |step: f64| {
                let moved: Vec<f64> = x.iter().zip(&v).map(|(x, v)| x + step * v).collect();
                energies(&mut s, &moved, Some(&carried))
            };
            let (minus, plus) = (at(-H), at(H));
            let mut signs = |p: &Converged| {
                let o = s.between(&carried, p).unwrap();
                [o[0][0].signum(), o[1][1].signum()]
            };
            let (sm, sp) = (signs(&minus), signs(&plus));
            let o = s.between(&minus, &plus).unwrap();
            let estimate = (sm[0] * sp[1] * o[0][1] - sm[1] * sp[0] * o[1][0]) / (4.0 * H);
            let along = |d: &[f64]| d.iter().zip(&v).map(|(d, v)| d * v).sum::<f64>();
            let d = centre.coupling(0, 1).unwrap();
            let analytic = along(d);
            let (error, bar) = ((estimate - analytic).abs(), 1e-4 * analytic.abs() + 1e-6);

            let want = crate::Want {
                couplings: vec![(0, 1)],
                overlap: Some(&carried),
                ..crate::Want::default()
            };
            let full = s
                .pyscf()
                .evaluate(s.problem(), &settings(), &x, &want, Some(&carried))
                .unwrap();
            let same = full.overlap.unwrap().states.data;
            let full = same[0].signum() * same[3].signum() * along(&full.couplings[0].2);
            eprintln!(
                "seed {seed}: d_01·v {analytic:.9e}, difference {estimate:.9e}, error {error:.2e}, \
                 bar {bar:.2e}; the full coupling {full:.9e}"
            );
            assert!(
                error <= bar,
                "seed {seed}: analytic {analytic}, difference {estimate}"
            );
            assert!((full - estimate).abs() > 100.0 * bar);
            for axis in 0..3 {
                let sum: f64 = d.iter().skip(axis).step_by(3).sum();
                assert!(sum.abs() <= 1e-9, "axis {axis}: Σ_A d = {sum:e}");
                let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
                let moment: f64 = (0..x.len())
                    .step_by(3)
                    .map(|a| x[a + i] * d[a + j] - x[a + j] * d[a + i])
                    .sum();
                eprintln!("axis {axis}: Σ_A R × d = {moment:.1e}");
                assert!(moment.abs() <= 1e-7, "axis {axis}: Σ_A R × d = {moment:e}");
            }
        }
    }
}

/// Sample 8's stall (#6214): the call a back-propagation made at t = 290 of
/// `examples/ethylene.toml`'s sample 8, refused warm and cold at the macro
/// iteration cap (its captured geometry, and the carried point's). The
/// least curvature of the averaged energy is 7.5e-3 there, and PySCF's
/// step cap shrank under the step still to take (`_hold_step_cap`, README,
/// "Settings").
mod sample_8 {
    use fb_aims::electronic::{Electronic, Want};

    use super::{backend, settings};
    use crate::electronic::SaCasscf;
    use crate::ethylene;

    /// The carried point's geometry, bohr, `3 · natom`, as bits.
    #[rustfmt::skip]
    const CARRIED: [u64; 18] = [
        0x3fb5b5a1f1cccee6, 0xbf58b2d3c9541c3f, 0x3ff40a5524fe435d, 0x3f959727ec9f8f96,
        0xbf6ce937c315a67a, 0xbff4ea8f30905447, 0xbff45c93e5e50be9, 0x3ffa534c4f664556,
        0x40023a36aa12905a, 0x3fdeddadc751647e, 0xbffb812759081f57, 0x4006f43dcca3164c,
        0x3fe2d81f30a36fec, 0x3ffc521df3e91420, 0xc00159976545b300, 0xbff0ecd5b4cbad87,
        0xbffa3989ae29638d, 0xc002a1ffca38d056,
    ];
    /// The refused call's geometry, likewise.
    #[rustfmt::skip]
    const REFUSED: [u64; 18] = [
        0x3fb500c557a36b9d, 0xbf69fca1b08e1d5e, 0x3ff40079d16b26d4, 0x3f94c81d78087c51,
        0xbf71571181816d50, 0xbff4f071c6063ca8, 0xbff317f36fc5be75, 0x3ffb7c016e4cc41b,
        0x400279f92623ed86, 0x3fdb8997fb0df732, 0xbffbe728e0245e9e, 0x4006be43f3205fbf,
        0x3fe0eb88faf3b939, 0x3ffccc7146894a6f, 0xc0011e39672cfc39, 0xbfef6f4c321063a7,
        0xbffb045465315ad2, 0xc00289fe36ae507e,
    ];

    /// The refused call converges at `Settings::default()`'s tolerances,
    /// warm with no cold retry, and cold; before the fix each stopped at
    /// the 100 iterations. The warm start is the carried geometry's own
    /// cold point: that call has one solution, so it is the captured one up
    /// to the orbitals' free rotations. Both reach one solution, their
    /// energies within 1e-8 hartree (a state's energy is first order in the
    /// orbitals' residual, 1e-10 after the polish, over a curvature of
    /// 7.5e-3).
    #[test]
    fn the_refused_call_converges_warm_and_cold() {
        let Some(pyscf) = backend("the_refused_call_converges_warm_and_cold") else {
            return;
        };
        let geometry = |bits: &[u64]| bits.iter().map(|&b| f64::from_bits(b)).collect::<Vec<_>>();
        let want = Want::default();
        let mut s = SaCasscf::new(pyscf, ethylene::problem(), settings());
        let (_, carried) = s.evaluate(&geometry(&CARRIED), &want, None).unwrap();
        let (cold, _) = s.evaluate(&geometry(&REFUSED), &want, None).unwrap();
        let (warm, _) = s
            .evaluate(&geometry(&REFUSED), &want, Some(&carried))
            .unwrap();
        assert_eq!(s.retries(), 0, "the warm start was refused");
        for (w, c) in warm.energies.iter().zip(&cold.energies) {
            assert!((w - c).abs() < 1e-8, "warm {w}, cold {c}");
        }
    }
}

/// #7128: sample 1 of `examples/ethylene_sa3.toml` at t = 640, where its first
/// child is made. The RHF there does not converge (DIIS goes round some 5e-3
/// hartree over the minimum, in 500 iterations as in 50), and the direction's
/// call started from it.
mod sample_1_of_sa3 {
    use fb_aims::electronic::{self as aims, Electronic, Want};
    use fb_aims::gaussian::Gaussian;
    use fb_aims::initial::Widths;
    use fb_aims::spawn::{Direction, child};
    use fb_aims::trajectory::Tbf;

    use super::{backend, settings};
    use crate::electronic::SaCasscf;
    use crate::trajectory::per_coordinate;
    use crate::{Problem, ethylene, hessian};

    /// The parent's centre a step earlier, t = 630, bohr, as bits.
    #[rustfmt::skip]
    const BEFORE: [u64; 18] = [
        0x3fb699bfad72390f, 0x3faabd3aea380756, 0x3ff6bdb059c7f5ad, 0x3fc79bc8f213f403,
        0xbfb26aa3a601db54, 0xbff71848a57c636e, 0x3fd2e7c8e0ae07e5, 0x3ffcf1f5f9b0c9d1,
        0x400508995cb17479, 0xbffbb8ee32e7e200, 0xbfef44a37523e24a, 0x3ffc044885fdc83f,
        0xbffcb7e322be9fa1, 0x3fed54b0218e2e5f, 0xbff405bccecb9429, 0xbf91fad10d4aeb46,
        0xbff837c6e046b4df, 0xc006ec1f4b9a85c1,
    ];
    /// At t = 640, likewise.
    #[rustfmt::skip]
    const SPAWN: [u64; 18] = [
        0x3fb5af9984ae3480, 0x3fa9979fc56a7dc8, 0x3ff6a51ec0be4b6a, 0x3fc847fb9ece9843,
        0xbfb1c97fbd06b87b, 0xbff7151296bff382, 0x3fd40d0122265255, 0x3ffd045d7c07f804,
        0x400526dc0aeda1ba, 0xbffbfc437e296ebd, 0xbfedd7ebaae025f5, 0x3ffc3509b6c346f9,
        0xbffcec6ae65c61bf, 0x3feb42ddd11b7151, 0xbff363dc6d7a75c9, 0xbf9addbad42570c3,
        0xbff8024e886a7f8e, 0xc006f4740bcaf973,
    ];

    /// The parent goes over the step warm, on the same states: each one's
    /// overlap with itself is 0.99 or more (1 - |d·δ|²/2, δ the step's 0.096
    /// bohr and d the couplings), and its own energy's change is its mean
    /// gradient along the step within 1e-5 hartree (the trapezoid rule's
    /// error, third order in δ: 9.6e-6 here, and -9.2e-6 to 2.3e-6 without a
    /// jump over the run's next six steps). The cold call is `NotConverged`, and the child
    /// is made all the same, at the parent's point: energies within 1e-8
    /// hartree and overlaps of 1 within 1e-8, its classical energy the parent's.
    #[test]
    fn the_first_child_is_made_where_the_rhf_does_not_converge() {
        let Some(pyscf) = backend("the_first_child_is_made_where_the_rhf_does_not_converge") else {
            return;
        };
        let at = |bits: &[u64]| bits.iter().map(|&b| f64::from_bits(b)).collect::<Vec<_>>();
        let problem = Problem {
            nstates: 3,
            ..ethylene::problem()
        };
        let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols).unwrap());
        let widths = Widths::default().per_coordinate(&problem.symbols).unwrap();
        let mut s = SaCasscf::new(pyscf, problem, settings());
        let g = |x: Vec<f64>| Gaussian::new(x, vec![0.0; 18], 0.0, widths.clone());
        let pairs = vec![(1, 0), (1, 2)];
        let before = Tbf::new(&mut s, g(at(&BEFORE)), 1, &masses, pairs.clone()).unwrap();
        let parent = Tbf::continuing(
            &mut s,
            g(at(&SPAWN)),
            1,
            &masses,
            pairs,
            before.carried(),
            before.signs(),
        )
        .unwrap();
        let own = |t: &Tbf<_>| -> Vec<f64> {
            let o = t.point().overlap.as_ref().unwrap();
            (0..3).map(|i| o[i][i]).collect()
        };
        let kept = own(&parent);
        let mean: f64 = (0..18)
            .map(|k| {
                let slope = |t: &Tbf<_>| t.point().gradient(1).unwrap()[k];
                0.5 * (slope(&before) + slope(&parent))
                    * (parent.gaussian().centre[k] - before.gaussian().centre[k])
            })
            .sum();
        let off = parent.potential() - before.potential() - mean;
        eprintln!("over the step: overlaps {kept:?}, energy off the gradient's {off:.1e}");
        assert!(kept.iter().all(|o| *o >= 0.99), "{kept:?}");
        assert!(off.abs() <= 1e-5, "{off:e}");
        assert_eq!(s.retries(), 0);

        let cold = s.evaluate(&at(&SPAWN), &Want::default(), None).map(drop);
        assert_eq!(cold, Err(aims::Error::NotConverged { iterations: 0 }));

        let made = child(&mut s, &parent, 0, Direction::Coupling, vec![(0, 1)], &[])
            .unwrap()
            .unwrap();
        for (i, (c, p)) in (made.point().energies.iter())
            .zip(&parent.point().energies)
            .enumerate()
        {
            assert!((c - p).abs() <= 1e-8, "state {i}: child {c}, parent {p}");
        }
        assert!(
            own(&made).iter().all(|o| (o - 1.0).abs() <= 1e-8),
            "{:?}",
            own(&made)
        );
        let off = made.energy() - parent.energy();
        assert!(off.abs() <= 1e-8, "{off:e}");
    }
}

/// #6834: the N × N dipole matrices ([`Pyscf::dipoles`]), at the three
/// singlets of ethylene's (2, 2) space, twisted by 30° and displaced (seed
/// 6834), so that every element is another number.
mod dipole_matrices {
    use super::*;

    /// Each state's dipole from PySCF's `make_rdm1` and `dip_moment`, and
    /// that of any CI vector.
    const RDM1: &str = r#"
from pyscf import mcscf, scf

def dipole(module, symbols, basis, ncas, nelec, geometry, mo, ci):
    mol = module._molecule(symbols, geometry, basis)
    mc = mcscf.CASCI(scf.RHF(mol), ncas, nelec)
    dm = mc.make_rdm1(mo_coeff=mo, ci=ci)
    return scf.hf.dip_moment(mol, dm, unit="AU", verbose=0).tolist()
"#;

    fn problem() -> Problem {
        Problem {
            nstates: 3,
            ..ethylene::problem()
        }
    }

    fn solved(pyscf: &Pyscf, x: &[f64]) -> Converged {
        pyscf
            .evaluate(&problem(), &settings(), x, &Want::default(), None)
            .unwrap()
            .converged
    }

    /// `point` with `state`'s CI vector negated.
    fn negated(point: &Converged, state: usize) -> Converged {
        let mut out = point.clone();
        out.ci[state].data.iter_mut().for_each(|c| *c = -*c);
        out
    }

    /// The largest difference of two stacks' elements.
    fn apart(a: &[Matrix; 3], b: &[Matrix; 3]) -> f64 {
        let pairs = a
            .iter()
            .zip(b)
            .flat_map(|(a, b)| a.data.iter().zip(&b.data));
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    }

    /// PySCF's `make_rdm1` dipole of the CI vector `ci` at `point`.
    fn of_density(pyscf: &Pyscf, point: &Converged, ci: &Matrix) -> Vec<f64> {
        let problem = problem();
        Python::attach(|py| {
            let code = CString::new(RDM1).unwrap();
            let module = PyModule::from_code(py, &code, c"rdm1.py", c"rdm1").unwrap();
            let args = (
                pyscf.module.bind(py),
                problem.symbols.clone(),
                problem.basis.as_str(),
                problem.ncas,
                (1, 1),
                PyArray1::from_slice(py, &point.geometry)
                    .reshape([6, 3])
                    .unwrap(),
                to_numpy(py, &point.mo).unwrap(),
                to_numpy(py, ci).unwrap(),
            );
            let made = module.getattr("dipole").unwrap().call1(args).unwrap();
            made.extract().unwrap()
        })
    }

    /// On the diagonal, each state's dipole from PySCF's own density of that
    /// state within 1e-10. Off it, `transition_dipoles` within 1e-12 and,
    /// since the two share their code, half the difference of the dipoles
    /// PySCF's density gives `(φ_I ± φ_J)/√2`, within 1e-10. Symmetric to
    /// the bit.
    #[test]
    fn the_matrices_against_pyscf_s_densities() {
        let Some(pyscf) = backend("the_matrices_against_pyscf_s_densities") else {
            return;
        };
        let problem = problem();
        let point = solved(&pyscf, &ethylene::twisted(30.0, 6834, 0.05));
        let stack = pyscf.dipoles(&problem, &point).unwrap();
        let (mut diagonal, mut off, mut listed) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..3 {
            let own = of_density(&pyscf, &point, &point.ci[i]);
            for (m, d) in stack.iter().zip(&own) {
                diagonal = diagonal.max((m.data[4 * i] - d).abs());
            }
            for j in (0..3).filter(|&j| j != i) {
                let mix = |sign: f64| {
                    let mut c = point.ci[i].clone();
                    for (a, b) in c.data.iter_mut().zip(&point.ci[j].data) {
                        *a = (*a + sign * b) * std::f64::consts::FRAC_1_SQRT_2;
                    }
                    of_density(&pyscf, &point, &c)
                };
                let (plus, minus) = (mix(1.0), mix(-1.0));
                let one = pyscf
                    .transition_dipoles(&problem, &point, &[(i, j)])
                    .unwrap()[0];
                for (k, m) in stack.iter().enumerate() {
                    let x = m.data[3 * i + j];
                    assert_eq!(x.to_bits(), m.data[3 * j + i].to_bits());
                    off = off.max((x - 0.5 * (plus[k] - minus[k])).abs());
                    listed = listed.max((x - one[k]).abs());
                }
            }
        }
        eprintln!("{stack:?}");
        eprintln!(
            "from densities: diagonal {diagonal:.1e}, off it {off:.1e}; transition_dipoles {listed:.1e}"
        );
        assert!(diagonal <= 1e-10, "{diagonal}");
        assert!(off <= 1e-10, "{off}");
        assert!(listed <= 1e-12, "{listed}");
        // A diagonal of zeros would not see the core's or the nuclei's term.
        for i in 0..3 {
            assert!(stack.iter().any(|m| m.data[4 * i].abs() > 1e-3));
        }
    }

    /// A point with a state's CI vector negated gives, following the point,
    /// the point's own stack within 1e-12, where the raw one has that
    /// state's row and column reversed. `previous`'s signs are the ones
    /// taken, so past a negated point the signs are multiplied up.
    ///
    /// The molecule moved by (10, −7, 3) bohr and solved again cold, where
    /// the overlap in space is 0: no element changes by more than 1e-9.
    #[test]
    fn a_stack_follows_the_signs_of_the_carried_point() {
        let Some(pyscf) = backend("a_stack_follows_the_signs_of_the_carried_point") else {
            return;
        };
        let problem = problem();
        let x = ethylene::twisted(30.0, 6834, 0.05);
        let point = solved(&pyscf, &x);
        let stack = pyscf.dipoles(&problem, &point).unwrap();
        for state in 0..3 {
            let other = negated(&point, state);
            let raw = pyscf.dipoles(&problem, &other).unwrap();
            assert!(apart(&raw, &stack) > 0.1, "{raw:?}");
            let followed = pyscf.dipoles_following(&problem, &point, &other).unwrap();
            eprintln!(
                "state {state} negated: raw {:.1e}, followed {:.1e}",
                apart(&raw, &stack),
                apart(&followed, &stack)
            );
            assert!(apart(&followed, &stack) <= 1e-12);

            let on = pyscf.dipoles_following(&problem, &other, &point).unwrap();
            assert!(apart(&on, &raw) <= 1e-12);
            let signs = |a: &Converged, b: &Converged| {
                let made = pyscf.between(&problem, Frame::Follow, a, b).unwrap();
                made.signs()
            };
            let (there, back) = (signs(&point, &other), signs(&other, &point));
            assert_eq!(there[state], -1.0);
            assert!(there.iter().zip(&back).all(|(a, b)| a * b == 1.0));
        }

        let shift = [10.0, -7.0, 3.0];
        let away: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, r)| r + shift[i % 3])
            .collect();
        let away = solved(&pyscf, &away);
        let moved = pyscf.dipoles_following(&problem, &point, &away).unwrap();
        eprintln!("moved: {:.1e}", apart(&moved, &stack));
        assert!(apart(&moved, &stack) <= 1e-9);
    }
}

/// `[dynamics]`'s `tested`, `parent_floor` and `flip`, and `[dynamics.prune]`
/// (#6846): no PySCF.
mod where_a_child_is_tested_flips_and_pruning {
    use fb_aims::basis::{CENTROID_SCREEN, Coupling, Elements, Propagator};
    use fb_aims::electronic::{Signs, Surrogate};
    use fb_aims::gaussian::Gaussian;
    use fb_aims::model::{Cone, Diabatic};
    use fb_aims::run::{self, Prune};
    use fb_aims::spawn::{Beside, Direction, Spawning, Tested};
    use fb_aims::trajectory::Flip;

    use super::the_aims_binary::{example, examples, refusal, vector_example};
    use crate::config::{Config, FIELD_THRESHOLD};
    use crate::spawning::CUT;

    fn with(keys: &str) -> String {
        example().replace("dt = 10.0", &format!("dt = 10.0\n{keys}"))
    }

    fn settings(keys: &str) -> run::Settings {
        let c = Config::parse(&with(keys), &examples()).unwrap_or_else(|e| panic!("{keys}: {e}"));
        c.settings()
    }

    /// The example, which has none of the keys, gives the settings it gave
    /// before them, and so do the keys at their defaults; each key reaches its
    /// setting alone, and an empty `[dynamics.prune]` is `Prune::default()`.
    #[test]
    fn each_key_reaches_its_setting_and_none_changes_nothing() {
        let before = run::Settings {
            mode: Coupling::Crude,
            spawning: Spawning::new(Direction::Coupling),
            dt: 10.0,
            time: 400.0,
            elements: Elements::Centroid,
            substeps: 4,
            refine: None,
            selection: None,
            propagator: Propagator::Orthonormal { cut: CUT },
            prune: None,
            field: None,
            flip: Flip::Refuse,
            norm_step: None,
            norm_run: None,
        };
        assert_eq!(before.spawning.tested, Tested::Spawn);
        assert_eq!(before.spawning.parent_floor, None);
        assert_eq!(settings(""), before);
        assert_eq!(settings("tested = \"spawn\"\nflip = \"refuse\""), before);

        let at = |tested, parent_floor| run::Settings {
            spawning: Spawning {
                tested,
                parent_floor,
                ..before.spawning
            },
            ..before
        };
        assert_eq!(settings("tested = \"entry\""), at(Tested::Entry, None));
        assert_eq!(settings("tested = \"path\""), at(Tested::Path, None));
        assert_eq!(settings("parent_floor = 0.4"), at(Tested::Spawn, Some(0.4)));
        let follow = run::Settings {
            flip: Flip::Follow,
            ..before
        };
        assert_eq!(settings("flip = \"follow\""), follow);
        let pruned = |population, time| run::Settings {
            prune: Some(Prune { population, time }),
            ..before
        };
        assert_eq!(settings("prune = {}"), pruned(1e-3, 200.0));
        let table = "\n[dynamics.prune]\npopulation = 1e-4\ntime = 0.0\n\n[sampling]\n";
        let text = example().replace("\n[sampling]\n", table);
        let c = Config::parse(&text, &examples()).unwrap();
        assert_eq!(c.settings(), pruned(1e-4, 0.0));

        // #7077
        let bounds = |norm_step, norm_run| run::Settings {
            norm_step,
            norm_run,
            ..before
        };
        assert_eq!(settings("norm_step = 1e-4"), bounds(Some(1e-4), None));
        assert_eq!(settings("norm_run = 0.01"), bounds(None, Some(0.01)));
    }

    /// The example in mode `"vector"` with `keys` and a pulse (#7077).
    fn lit(keys: &str) -> String {
        let text = vector_example().replace("dt = 10.0", &format!("dt = 10.0\n{keys}"));
        format!(
            "{text}\n[field]\npolarisation = [0.0, 0.0, 1.0]\namplitude = 1e-3\n\
             omega = 0.36\nduration = 160.0\ncentre = 90.0\n"
        )
    }

    /// `[dynamics.siblings]` (#7077) goes with `[field]`'s threshold: with it each
    /// key reaches `Spawning::beside`, three each side at 0.85 by default, and
    /// absent it is none.
    #[test]
    fn siblings_go_with_a_field() {
        let beside = |keys: &str| {
            let s = Config::parse(&lit(keys), &examples()).unwrap().settings();
            assert_eq!(s.spawning.potential_threshold, Some(FIELD_THRESHOLD));
            s.spawning.beside
        };
        let of = |each_side, overlap| Some(Beside { each_side, overlap });
        assert_eq!(beside(""), None);
        assert_eq!(beside("siblings = {}"), of(3, 0.85));
        assert_eq!(beside("siblings = { each_side = 1 }"), of(1, 0.85));
        assert_eq!(beside("siblings = { overlap = 0.7 }"), of(3, 0.7));
        for (keys, refused) in [
            (
                "siblings = { each_side = 0 }",
                "dynamics.siblings.each_side = 0: not at least 1",
            ),
            (
                "siblings = { overlap = 1.0 }",
                "dynamics.siblings.overlap = 1: not between 0 and 1",
            ),
            (
                "siblings = { overlap = nan }",
                "dynamics.siblings.overlap = NaN: not between 0 and 1",
            ),
            ("siblings = { apart = 0.7 }", "unknown field `apart`"),
        ] {
            let m = refusal(&lit(keys));
            assert!(m.contains(refused), "{keys}: {m}");
        }
    }

    /// `[output] wall` and `stop_file` (#7077): none in the example, the file's
    /// path from the configuration's directory, and what is neither refused.
    #[test]
    fn a_wall_limit_and_a_stop_file_are_read_and_checked_by_name() {
        let with = |keys: &str| example().replace("every = 5 ", &format!("{keys}\nevery = 5 "));
        let output = |keys: &str| Config::parse(&with(keys), &examples()).unwrap().output;
        assert_eq!((output("").wall, output("").stop_file), (None, None));
        let o = output("wall = 1500\nstop_file = \"stop\"");
        assert_eq!(o.wall, Some(1500.0));
        assert_eq!(o.stop_file, Some(examples().join("stop")));
        for (keys, refused) in [
            ("wall = 0.0", "output.wall = 0: not a number of seconds"),
            ("wall = -1.0", "output.wall = -1: not a number of seconds"),
            ("wall = nan", "output.wall = NaN: not a number of seconds"),
            ("wall = inf", "output.wall = inf: not a number of seconds"),
            ("wall = 1e30", "output.wall = 1000000000000000000"),
            ("wall = \"25 min\"", "wall"),
            ("stop_file = \"\"", "output.stop_file = \"\": not a file"),
            ("limit = 1.0", "unknown field `limit`"),
        ] {
            let m = refusal(&with(keys));
            assert!(m.contains(refused), "{keys}: {m}");
        }
    }

    /// An unknown name or a value out of range, refused naming its key, by
    /// `Config::parse`; so are the pairs the file refused before, the new keys
    /// beside them.
    #[test]
    fn a_value_of_a_key_is_refused_by_name() {
        for (keys, refused) in [
            (
                "tested = \"maximum\"",
                r#"dynamics.tested = "maximum": not one of "spawn", "entry", "path""#,
            ),
            (
                "flip = \"split\"",
                r#"dynamics.flip = "split": not one of "refuse", "follow""#,
            ),
            (
                "parent_floor = 0.0",
                "dynamics.parent_floor = 0: not between 0 and 1",
            ),
            (
                "parent_floor = 1.0",
                "dynamics.parent_floor = 1: not between 0 and 1",
            ),
            (
                "parent_floor = nan",
                "dynamics.parent_floor = NaN: not between 0 and 1",
            ),
            (
                "prune = { population = 0.0 }",
                "dynamics.prune.population = 0: not between 0 and 1",
            ),
            (
                "prune = { population = 1.0 }",
                "dynamics.prune.population = 1: not between 0 and 1",
            ),
            (
                "prune = { population = nan }",
                "dynamics.prune.population = NaN: not between 0 and 1",
            ),
            (
                "prune = { time = -1.0 }",
                "dynamics.prune.time = -1: not zero or positive",
            ),
            (
                "prune = { time = inf }",
                "dynamics.prune.time = inf: not zero or positive",
            ),
            ("prune = { span = 1.0 }", "unknown field `span`"),
            ("parent_floors = 0.4", "unknown field `parent_floors`"),
            (
                "norm_step = 0.0",
                "dynamics.norm_step = 0: not a positive number",
            ),
            (
                "norm_step = inf",
                "dynamics.norm_step = inf: not a positive",
            ),
            (
                "norm_run = -1.0",
                "dynamics.norm_run = -1: not a positive number",
            ),
            (
                "norm_run = nan",
                "dynamics.norm_run = NaN: not a positive number",
            ),
            (
                "siblings = {}",
                "dynamics.siblings: refused without [field]",
            ),
        ] {
            let m = refusal(&with(keys));
            assert!(m.contains(refused), "{keys}: {m}");
        }
        let new = "tested = \"path\"\nparent_floor = 0.4\nflip = \"follow\"\nprune = {}\n";
        for (keys, refused) in [
            ("elements = \"centres\"", "dynamics.elements"),
            ("frame = \"space\"", "dynamics.frame"),
            (
                "mode = \"vector\"\nrefuse_by = \"state\"",
                "dynamics.refuse_by",
            ),
            ("mode = \"overlap\"\ncurvature = true", "dynamics.curvature"),
        ] {
            let m = refusal(&with(&format!("{new}{keys}")));
            assert!(m.contains(refused), "{keys}: {m}");
        }
    }

    /// The new keys refuse no other's value because the engine refuses none:
    /// every combination of theirs with every mode, elements, selection and
    /// refinement the file takes parses, and starts and runs on the cone, none
    /// panicking on its settings. A run may still stop at a step it cannot take.
    #[test]
    fn the_engine_takes_every_combination_the_file_does() {
        let model = Cone::STANDARD;
        let (mut ran, mut stopped, mut spawned) = (0, 0, 0);
        for first in 0..5 {
            let pick = |all: [&'static str; 5]| all[first];
            let mode = pick(["crude", "vector", "vector", "overlap", "overlap"]);
            let elements = pick(["centroid", "centroid", "centres", "centroid", "centres"]);
            for selection in ["none", "energy", "decoherence"] {
                for refine in ["", "refine = { coupling = 1 }\n"] {
                    for tested in ["spawn", "entry", "path"] {
                        for floor in ["", "parent_floor = 0.4\n"] {
                            for flip in ["refuse", "follow"] {
                                for prune in ["", "prune = { time = 20.0 }\n"] {
                                    let s = settings(&format!(
                                        "mode = {mode:?}\nelements = {elements:?}\n\
                                         selection = {selection:?}\ntested = {tested:?}\n\
                                         flip = {flip:?}\n{refine}{floor}{prune}"
                                    ));
                                    let s = run::Settings { time: 100.0, ..s };
                                    let mut e = Surrogate::new(model, Signs::Seeded(6846));
                                    let g = Gaussian::new(
                                        vec![-0.5, 0.5],
                                        vec![20.0, 0.0],
                                        0.0,
                                        vec![0.5; 2],
                                    );
                                    let b = run::alone(&mut e, g, 1, &[model.mass(); 2], 2, &s);
                                    let b = b.unwrap().with_screen(CENTROID_SCREEN);
                                    match run::run_overlapping(&mut e, b, 2, &s) {
                                        Ok(o) => {
                                            ran += 1;
                                            spawned += usize::from(!o.spawns.is_empty());
                                        }
                                        Err(_) => stopped += 1,
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        println!("{ran} to the readout, {spawned} of them spawning, {stopped} stopped");
        assert_eq!(ran + stopped, 5 * 3 * 2 * 24);
        assert!(spawned > 360, "{spawned}");
    }
}

/// #6844: Boys diabats (`fb_aims::boys`) from [`Pyscf::dipoles`], beside the
/// seam.
mod boys_diabats {
    use fb_aims::boys::{Diabats, maximize};

    use super::*;

    fn rows(m: &Matrix) -> Vec<Vec<f64>> {
        m.data.chunks(m.cols).map(<[f64]>::to_vec).collect()
    }

    fn diabats(pyscf: &Pyscf, problem: &Problem, point: &Converged) -> Diabats {
        let stack = pyscf.dipoles(problem, point).unwrap();
        maximize(&stack.iter().map(rows).collect::<Vec<_>>()).unwrap()
    }

    /// The diabats belong to the molecule, not to its place or its states'
    /// signs: turned in space, moved and solved again cold, one CI vector then
    /// negated, it has the same functional and, up to the diabats' order and
    /// signs, the same `U`, both within 1e-8 (its cold energies agree to
    /// about 1e-12 hartree, "Checked", over a gap of 6e-3).
    #[test]
    fn the_diabats_turn_with_the_molecule() {
        let Some(pyscf) = backend("the_diabats_turn_with_the_molecule") else {
            return;
        };
        let problem = ethylene::problem();
        let solved = |x: &[f64]| {
            let made = pyscf.evaluate(&problem, &settings(), x, &Want::default(), None);
            made.unwrap().converged
        };
        let x = ethylene::pyramidalised(92.0, 118.0);
        let here = diabats(&pyscf, &problem, &solved(&x));

        let (a, b) = (0.7_f64.sin_cos(), (-1.1_f64).sin_cos());
        let turned: Vec<f64> = x
            .chunks(3)
            .flat_map(|r| {
                let (x, y) = (a.1 * r[0] - a.0 * r[1], a.0 * r[0] + a.1 * r[1]);
                let (y, z) = (b.1 * y - b.0 * r[2], b.0 * y + b.1 * r[2]);
                [x + 3.0, y - 2.0, z + 1.0]
            })
            .collect();
        let mut there = solved(&turned);
        there.ci[0].data.iter_mut().for_each(|c| *c = -*c);
        let fresh = diabats(&pyscf, &problem, &there);
        let functional = |d: &Diabats| *d.functional.last().unwrap();
        let (f, g) = (functional(&here), functional(&fresh));
        // Two states: the smaller element of `|U|` is all but signs and order.
        let small = |d: &Diabats| d.u[0][0].abs().min(d.u[0][1].abs());
        let (u, v) = (small(&here), small(&fresh));
        eprintln!("functional {f} and {g}, U {u} and {v}");
        assert!((f - g).abs() < 1e-8 * f, "{f} against {g}");
        assert!((u - v).abs() < 1e-8, "{u} against {v}");
        assert!(u > 0.01, "the diabats are the adiabats: {u}");
    }
}

/// SA-3 of ethylene's (2, 2) space holds its three singlets and not the
/// triplet, which PySCF's default spin penalty let in (#7075).
mod three_singlets {
    use std::ffi::CString;

    use fb_aims::basis::Coupling;
    use fb_aims::run::Prune;
    use pyo3::types::PyModule;

    use super::the_aims_binary::{example, examples};
    use super::*;
    use crate::config::Config;

    fn problem() -> Problem {
        Problem {
            nstates: 3,
            ..ethylene::problem()
        }
    }

    /// The example's sample 9, where the third singlet is 0.40 hartree over
    /// the triplet: each state's CI vector is a singlet's, symmetric under
    /// exchange of its two electrons' orbitals (a triplet's is
    /// antisymmetric). Each state's gradient along a seeded direction against
    /// the central difference of its energy, and each pair's coupling against
    /// that of the overlap, h = 1e-3 bohr, at the bars of
    /// `gradient_against_central_difference` and
    /// `couplings_against_overlap_difference`.
    #[test]
    fn at_a_franck_condon_sample() {
        let Some(pyscf) = backend("at_a_franck_condon_sample") else {
            return;
        };
        const H: f64 = 1e-3;
        const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        let config = Config::parse(&example(), &examples()).unwrap();
        let x = config.start(9).unwrap().gaussian.centre;
        let v = ethylene::direction(7075);
        let evaluate = |step: f64, want: &Want<'_>| {
            let at: Vec<f64> = x.iter().zip(&v).map(|(x, v)| x + step * v).collect();
            pyscf
                .evaluate(&problem(), &settings(), &at, want, None)
                .unwrap()
        };
        let centre = evaluate(
            0.0,
            &Want {
                gradients: vec![0, 1, 2],
                couplings: PAIRS.to_vec(),
                ..Want::default()
            },
        );
        for (i, c) in centre.converged.ci.iter().enumerate() {
            assert_eq!((c.rows, c.cols), (2, 2));
            let off = (c.data[1] - c.data[2]).abs();
            assert!(off <= 1e-6, "state {i} is no singlet: {:?}", c.data);
        }

        let onto = |carried| Want {
            overlap: Some(carried),
            ..Want::default()
        };
        let minus = evaluate(-H, &onto(&centre.converged));
        let plus = evaluate(H, &onto(&minus.converged));
        let along = |g: &[f64]| -> f64 { g.iter().zip(&v).map(|(g, v)| g * v).sum() };
        for (state, g) in &centre.gradients {
            let (analytic, difference) = (
                along(g),
                (plus.energies[*state] - minus.energies[*state]) / (2.0 * H),
            );
            let error = (analytic - difference).abs();
            eprintln!("state {state}: gradient {analytic:.6e}, error {error:.1e}");
            assert!(error <= 1e-5, "state {state}: {analytic}, {difference}");
        }
        let (cm, mp) = (minus.overlap.unwrap().states, plus.overlap.unwrap().states);
        let sign = |o: &Matrix, i: usize| o.data[i * o.cols + i].signum();
        let sm = |i: usize| sign(&cm, i);
        let o = |i: usize, j: usize| sm(i) * sm(j) * sign(&mp, j) * mp.data[i * mp.cols + j];
        for (i, j, d) in &centre.couplings {
            let (analytic, difference) = (along(d), (o(*i, *j) - o(*j, *i)) / (4.0 * H));
            let (error, bar) = ((analytic - difference).abs(), 1e-4 * analytic.abs() + 1e-6);
            eprintln!("states {i}, {j}: d·v {analytic:.6e}, error {error:.1e}, bar {bar:.1e}");
            assert!(error <= bar, "states {i}, {j}: {analytic}, {difference}");
        }
    }

    /// `examples/ethylene_sa3.toml` parses to what the README's section on its
    /// cost says it is, and starts from the same samples as `ethylene.toml`.
    #[test]
    fn the_sa3_example() {
        let text = std::fs::read_to_string(examples().join("ethylene_sa3.toml")).unwrap();
        let c = Config::parse(&text, &examples()).unwrap();
        assert_eq!((c.system.states, c.system.workers), (3, 2));
        assert_eq!((c.dynamics.dt, c.dynamics.time), (10.0, 2070.0));
        let s = c.settings();
        assert_eq!((s.spawning.cap, s.spawning.threshold), (10, 5e-3));
        assert_eq!((s.mode, s.substeps), (Coupling::Crude, 4));
        assert_eq!(s.prune, Some(Prune::default()));
        let sa2 = Config::parse(&example(), &examples()).unwrap();
        assert_eq!(c.start(9).unwrap().gaussian, sa2.start(9).unwrap().gaussian);
    }

    /// A state of another spin is refused by name, whatever let it in.
    #[test]
    fn a_triplet_is_refused_by_name() {
        let Some(pyscf) = backend("a_triplet_is_refused_by_name") else {
            return;
        };
        const CI: &str = r#"
import numpy as np

r = 0.5**0.5
ci = [np.diag([1.0, 0.0]), np.array([[0.0, r], [-r, 0.0]])]
"#;
        Python::attach(|py| {
            let code = CString::new(CI).unwrap();
            let ci = PyModule::from_code(py, &code, c"triplet.py", c"triplet").unwrap();
            let check = pyscf.module.bind(py).getattr("_check_spins").unwrap();
            let args = (ci.getattr("ci").unwrap(), 2, (1, 1), 0);
            let refused = check.call1(args).unwrap_err().to_string();
            assert!(
                refused.contains("state 1 has <S²> = 2.000000, not 0.0"),
                "{refused}"
            );
        });
    }
}
