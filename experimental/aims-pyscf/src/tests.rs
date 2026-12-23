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
                overlap: false,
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

/// One TBF on S1 of ethylene from its S0 minimum (#5189, README, "One
/// TBF"): energy conservation against Verlet's estimate, its `dt²` law, and
/// no root flip.
mod one_tbf {
    use fb_aims::gaussian::Gaussian;
    use fb_aims::initial::Widths;
    use fb_aims::trajectory::Tbf;

    use super::{backend, settings};
    use crate::electronic::SaCasscf;
    use crate::trajectory::{Record, advance, begin, momentum, per_coordinate};
    use crate::{Converged, ethylene, hessian};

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

    /// What a step leaves for the checks: its record, the centre and the
    /// gradient of the TBF's state.
    struct Taken {
        record: Record,
        centre: Vec<f64>,
        gradient: Vec<f64>,
    }

    fn taken(tbf: &Tbf<Converged>, record: Record) -> Taken {
        Taken {
            record,
            centre: tbf.gaussian().centre.clone(),
            gradient: tbf.point().gradient(STATE).unwrap().to_vec(),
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

    /// From the S0 minimum ([`hessian::ethylene_s0`]) with the seeded
    /// momentum of [`KINETIC`] hartree, on S1: at Δt = 10 the total
    /// energy's largest excursion over [`STEPS`] steps is within
    /// [`verlet_estimate`]; at Δt = 5 over the same 120 a.u. it is smaller
    /// by `(10/5)² = 4` to the next order (3 to 5, the issue's band); and
    /// every step's overlap diagonal exceeds [`OVERLAP_BAR`] at both steps.
    #[test]
    fn energy_is_conserved_on_s1_of_ethylene() {
        let Some(pyscf) = backend("energy_is_conserved_on_s1_of_ethylene") else {
            return;
        };
        let problem = ethylene::problem();
        let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols).unwrap());
        let widths = Widths::default().per_coordinate(&problem.symbols).unwrap();
        let p0 = momentum(&masses, KINETIC, SEED);
        let mut backend_ = SaCasscf::new(pyscf, problem, settings());
        let gaussian = Gaussian::new(hessian::ethylene_s0(), p0, 0.0, widths);
        let (tbf, first) = begin(&mut backend_, gaussian, STATE, &masses).unwrap();
        assert!((first.kinetic - KINETIC).abs() <= 1e-12 * KINETIC);

        let coarse = path(&mut backend_, tbf.clone(), &first, DT, STEPS);
        let fine = path(&mut backend_, tbf, &first, DT / 2.0, 2 * STEPS);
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
    }
}

/// Spawning on ethylene from a start beside the twisted-pyramidalised
/// intersection (#5190, README, "Spawning on ethylene").
mod spawning_on_ethylene {
    use std::collections::HashSet;
    use std::time::Instant;

    use fb_aims::basis::{Coupling, Elements};
    use fb_aims::electronic::{self as aims, Electronic, Point};
    use fb_aims::gaussian::Gaussian;
    use fb_aims::initial::Widths;
    use fb_aims::run::{self, Counted, Outcome};
    use fb_aims::spawn::Direction;

    use super::{backend, settings};
    use crate::electronic::SaCasscf;
    use crate::spawning::{self, Error, STATES};
    use crate::trajectory::per_coordinate;
    use crate::{Converged, ethylene, hessian};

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
    /// `fb_aims::run::run` at `spawning::settings(DT, TIME, mode, direction)`
    /// (centroid elements screened at 1e-3, `Spawning::new`, the evaluation
    /// cache on), its acceptance common to both modes checked:
    ///
    /// - a child is spawned and propagated back; every child's classical
    ///   energy is its parent's within [`ENERGY_BAR`] (`β` is solved from
    ///   the direction's energies and the child's energy is its own
    ///   start's: both cold- or warm-converged to the polish's 1e-10, so they
    ///   agree to about 1e-11); every back-propagation's excursion is within
    ///   its Verlet estimate `spawn::Back::verlet_bar`;
    /// - the norm's drift is within the integrator's bound `Outcome::norm_bound`;
    /// - no call is made twice (the same geometry and request from the same
    ///   carried point) across the rebuild, and `Counted` counts the calls;
    /// - the two populations sum to the norm within 1e-12 of it.
    ///
    /// `Elements::Quadrature` is refused by name before any call. Returns
    /// the outcome and the backend, `None` for a skipped run.
    fn beside_the_seam(
        test: &str,
        mode: Coupling,
        direction: Direction,
    ) -> Option<(Outcome<Converged>, Counted<Logged>)> {
        let pyscf = backend(test)?;
        let problem = ethylene::problem();
        let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols).unwrap());
        let widths = Widths::default().per_coordinate(&problem.symbols).unwrap();
        let sa = SaCasscf::new(pyscf, problem, settings());
        let mut counted = Counted::new(Logged {
            inner: sa,
            calls: Vec::new(),
        });
        let (x0, p0) = spawning::beside_seam(&masses);
        let gaussian = Gaussian::new(x0, p0, 0.0, widths);

        let settings = spawning::settings(DT, TIME, mode, direction);
        let quadrature = run::Settings {
            elements: Elements::Quadrature(3),
            ..settings
        };
        let refused = spawning::basis(&mut counted, gaussian.clone(), 1, &masses, &quadrature);
        assert_eq!(refused.unwrap_err(), Error::Quadrature(3));
        assert!(counted.inner.calls.is_empty());

        let began = Instant::now();
        let basis = spawning::basis(&mut counted, gaussian, 1, &masses, &settings).unwrap();
        let o = run::run(&mut counted, basis, STATES, &settings).unwrap();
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
            "{mode:?}, {direction:?}: {} TBFs, {} refusals, {} overlapped, {} screened; norm \
             {norm:.12}, drift {:.3e}, bound {:.3e}; populations {populations:?}; {} evaluations \
             ({} with a coupling), {} retried cold; PySCF {kernels:?}; {wall:.1} s",
            o.basis.tbfs().len(),
            o.refusals.len(),
            o.overlapped,
            o.basis.record().screened,
            o.norm_drift,
            o.norm_bound,
            counted.count.total,
            counted.count.coupling,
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
        assert!(
            o.norm_drift <= o.norm_bound,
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
        ) else {
            return;
        };
        let kernels = counted.inner.inner.pyscf().calls().unwrap();
        assert_eq!(kernels.couplings, 0, "{kernels:?}");
        assert_eq!(counted.count.coupling, 0);
    }
}

/// The `aims` binary's configuration, its average, and a PySCF run stopped
/// and resumed (README, "The `aims` binary").
mod the_aims_binary {
    use std::fs;
    use std::path::{Path, PathBuf};

    use fb_aims::electronic::{Signs, Surrogate};
    use fb_aims::grid::Packet;
    use fb_aims::hessian::Hessian;
    use fb_aims::initial::NormalModes;
    use fb_aims::model::{Cone, Diabatic};
    use fb_aims::run::{self, Ended, Files, POPULATIONS, TBFS};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use fb_aims::basis::Coupling;
    use fb_aims::spawn::Direction;

    use super::{THREADS, backend};
    use crate::Settings;
    use crate::config::{self, Begin, Config, Error};
    use crate::ensemble;

    pub(super) fn examples() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples")
    }

    pub(super) fn example() -> String {
        fs::read_to_string(examples().join("ethylene.toml")).unwrap()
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
    /// value out of range and an unknown mode or direction are refused
    /// naming the key.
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

        // The mode and the direction: `Vector` along `d` by default, the
        // others by name, and an unknown name refused naming the key and
        // the names allowed (#5423).
        let s = c.settings();
        assert_eq!(s.mode, Coupling::Vector);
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
    #[test]
    fn a_resumed_pyscf_run_matches_the_uninterrupted_one() {
        if backend("a_resumed_pyscf_run_matches_the_uninterrupted_one").is_none() {
            return;
        }
        const STOP: usize = 3;
        let root = scratch("resume");
        let text = example()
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
        let began = std::time::Instant::now();
        let ran = config::run(&whole, 0, settings.clone(), Begin::Start, None).unwrap();
        assert!(matches!(ran.ended, Ended::Done(_)));
        let stopped = config::run(&cut, 0, settings.clone(), Begin::Start, Some(STOP)).unwrap();
        assert!(matches!(stopped.ended, Ended::Stopped { point: STOP }));
        let resumed = config::run(&cut, 0, settings, Begin::Resume, None).unwrap();
        assert!(matches!(resumed.ended, Ended::Done(_)));
        assert!(resumed.resumed.unwrap().refused.is_none());
        println!(
            "{} evaluations uninterrupted, {} stopped and resumed; {:.1} s",
            ran.backend.count.total,
            resumed.backend.count.total,
            began.elapsed().as_secs_f64()
        );
        assert_eq!(ran.backend.count, resumed.backend.count);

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
            "after the stop at point {STOP}: worst energy difference {worst_energy:.3e} hartree, \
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

    use super::the_aims_binary::{example, examples, lines, refusal, scratch};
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
        let text = example().replace("time = 400.0", "time = 60.0");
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
            let ran = config::run(c, 0, settings.clone(), Begin::Start, None).unwrap();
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
    use fb_aims::run::{self, Ended, Files, POPULATIONS, TBFS};
    use fb_aims::selection::Selection;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::the_aims_binary::{example, examples, refusal, scratch};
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
        let text = example()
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
        assert!(matches!(ended, Ended::Stopped { point } if point == stop));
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
        for name in [POPULATIONS, TBFS] {
            let read = |dir: &std::path::Path| fs::read(dir.join(name)).unwrap();
            assert_eq!(read(&cut), read(&config.run_dir(k)), "{name}");
        }
        println!("sample {k}: stopped at point {stop}, the selections at points {points:?}");
        fs::remove_dir_all(&root).unwrap();
    }
}
