//! The pair stage's adjoint (#6225) against a finite difference of
//! `frozen::pair_stage`, at the three points of `points`: h2o_dimer at the
//! defaults and at the thresholds that drop pairs, butane at the defaults.
//!
//! One seeded direction in each input alone, as
//! `../mp2_gradient/tests/pairs.rs`' and by its rule, that an orbital stage
//! could make the change: the slabs, by the transformation of a random change
//! of the LMOs; `(i j|K)`, by that change on either side; `(μ̃ ν̃|K)`, by
//! `δP̃ = X P̃` of a random symmetric X, which keeps a domain's near-null
//! combinations cancelling; `S̃` and `F̃`, each `P̃ᵀ X P̃`; a random symmetric
//! `F_ij`; the metric, `(a_K + a_L) (K|L)`.
//!
//! The difference is that file's four-point one, at [`STEP`]
//! ([`METRIC_STEP`] for the metric), both sides' residuals at 1e-12; the bar
//! is [`BAR`] of the derivative.
//!
//! With the PNO response off, every input the PNOs are made from misses the
//! bar on butane; `(μ̃ ν̃|K)` and `(i j|K)`, which they are not made from,
//! change no digit.

mod points;

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::energy::Solver;
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::transform_vv::{LikeMaps, LikePairs, PairIntegrals, transform_like};
use fb_dlpno_ccsd_gradient::frozen::{PairStage, SOLVER, pair_stage};
use fb_dlpno_ccsd_gradient::lambda::{self, Multipliers};
use fb_dlpno_ccsd_gradient::pairs::{
    PairDiagnostics, PairsAdjoint, Response, WeakResponse, pairs_adjoint,
};
use fb_dlpno_ccsd_gradient::pno;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2_gradient::frozen::PairInputs;
use fb_dlpno_mp2_gradient::pairs::{ASYMMETRY, PnoResponse};
use points::Point;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Relative to the derivative.
const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
/// The metric's direction is relative to its elements, and its smallest
/// eigenvalues are far below them.
const METRIC_STEP: f64 = 1e-5;

/// Both spaces' PNO response left out.
const NO_PNO_RESPONSE: Response = Response {
    pno: pno::Response {
        pair: PnoResponse::Unrelaxed,
        single: PnoResponse::Unrelaxed,
    },
    weak: WeakResponse::Relaxed,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Slabs,
    PaoPairs,
    LmoPairs,
    Overlap,
    VirtualFock,
    Fock,
    Metric,
}

const INPUTS: [Input; 7] = [
    Input::Slabs,
    Input::PaoPairs,
    Input::LmoPairs,
    Input::Overlap,
    Input::VirtualFock,
    Input::Fock,
    Input::Metric,
];

impl Input {
    fn step(self) -> f64 {
        match self {
            Input::Metric => METRIC_STEP,
            _ => STEP,
        }
    }

    /// Whether the PNOs are made from it.
    fn makes_the_pnos(self) -> bool {
        !matches!(self, Input::PaoPairs | Input::LmoPairs)
    }

    /// Its arrays among the stage's inputs.
    fn of<'a>(self, x: &'a mut PairInputs, like: &'a mut PairIntegrals) -> Vec<&'a mut Vec<f64>> {
        match self {
            Input::Slabs => x.slabs.iter_mut().map(|s| &mut s.values).collect(),
            Input::PaoPairs => like.pao.shells.iter_mut().map(|s| &mut s.values).collect(),
            Input::LmoPairs => like.lmo.shells.iter_mut().map(|s| &mut s.values).collect(),
            Input::Overlap => vec![&mut x.paos.overlap],
            Input::VirtualFock => vec![&mut x.paos.fock],
            Input::Fock => vec![&mut x.fock],
            Input::Metric => vec![&mut x.metric],
        }
    }

    fn derivative(self, bar: &PairsAdjoint, v: &[Vec<f64>]) -> f64 {
        let shells =
            |x: &LikePairs| -> f64 { x.shells.iter().zip(v).map(|(x, v)| dot(&x.values, v)).sum() };
        let (fit, like) = (&bar.source.fit, &bar.source.like);
        match self {
            Input::Slabs => fit.slabs.iter().zip(v).map(|(x, v)| dot(x, v)).sum(),
            Input::PaoPairs => shells(&like.pao),
            Input::LmoPairs => shells(&like.lmo),
            Input::Overlap => dot(&bar.paos.overlap, &v[0]),
            Input::VirtualFock => dot(&bar.paos.fock, &v[0]),
            Input::Fock => dot(&bar.fock, &v[0]),
            Input::Metric => dot(&fit.metric, &v[0]),
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

/// A random symmetric `n × n` matrix of unit norm.
fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
    unit((0..n * n).map(|k| a[k] + a[k / n + n * (k % n)]).collect())
}

/// `(like(x + v) − like(x − v)) / 2`, the change of either like-index set
/// along v to first order: the sets are quadratic, so exactly.
fn polarized(plus: &LikePairs, minus: &LikePairs) -> Vec<Vec<f64>> {
    let shells = plus.shells.iter().zip(&minus.shells);
    shells
        .map(|(p, m)| {
            let of = p.values.iter().zip(&m.values);
            of.map(|(p, m)| 0.5 * (p - m)).collect()
        })
        .collect()
}

/// A direction in each of [`INPUTS`].
fn directions(point: &Point) -> Vec<Vec<Vec<f64>>> {
    let (frozen, integrals) = (&point.frozen.mp2, &point.at.integrals);
    let inputs = &point.stage.mp2.inputs;
    let (nao, n) = (frozen.nao(), frozen.n_lmo());
    let square = (nao, nao);
    let mut rng = XorShiftRng::seed_from_u64(6225);
    let (eri, basis, aux) = (&integrals.eri, &integrals.basis, &integrals.aux);
    let c = &point.stage.mp2.localized.coefficients;
    let p = &inputs.paos.coefficients;

    let c_v = unit(uniform(&mut rng, nao * n));
    let slabs = transform(eri, basis, aux, &c_v, p, &frozen.transform_maps()).slabs;
    let x = symmetric(&mut rng, nao);
    let p_v = matmul(&x, square, false, p, square, false);
    let maps = LikeMaps::from(&frozen.domains);
    let [plus, minus] = [1.0, -1.0].map(|sign| {
        let along = |x: &[f64], v: &[f64]| -> Vec<f64> {
            x.iter().zip(v).map(|(x, v)| x + sign * v).collect()
        };
        transform_like(eri, basis, aux, &along(c, &c_v), &along(p, &p_v), &maps)
    });
    let mut carried = || {
        let x = symmetric(&mut rng, nao);
        let xp = matmul(&x, square, false, p, square, false);
        vec![matmul(p, square, true, &xp, square, false)]
    };
    let (overlap, virtual_fock) = (carried(), carried());
    let fock = symmetric(&mut rng, n);
    let a = uniform(&mut rng, eri.naux());
    let elements = (0..a.len()).flat_map(|k| (0..=k).map(move |l| (k, l)));
    let metric = elements.zip(&integrals.metric);
    vec![
        slabs.into_iter().map(|s| s.values).collect(),
        polarized(&plus.pao, &minus.pao),
        polarized(&plus.lmo, &minus.lmo),
        overlap,
        virtual_fock,
        vec![fock],
        vec![metric.map(|((k, l), v)| (a[k] + a[l]) * v).collect()],
    ]
}

/// `(4 D(h) − D(2h)) / 3`, D the central difference of the pair stage's
/// energy.
fn difference(point: &Point, input: Input, v: &[Vec<f64>]) -> f64 {
    let energy = |h: f64| {
        let mut inputs = point.stage.mp2.inputs.clone();
        let mut like = point.stage.like.clone();
        let arrays = input.of(&mut inputs, &mut like);
        assert_eq!(arrays.len(), v.len());
        for (x, v) in arrays.into_iter().zip(v) {
            assert_eq!(x.len(), v.len());
            x.iter_mut().zip(v).for_each(|(x, v)| *x += h * v);
        }
        let stage = pair_stage(&point.frozen, &inputs, &like, &SOLVER);
        stage.unwrap().energy()
    };
    let central = |h: f64| (energy(h) - energy(-h)) / (2.0 * h);
    let h = input.step();
    (4.0 * central(h) - central(2.0 * h)) / 3.0
}

fn multipliers(stage: &PairStage, residual: f64) -> Multipliers {
    let t = &stage.solution.amplitudes;
    lambda::solve(&stage.equations, t, residual, lambda::MAX_ITERATIONS).unwrap()
}

fn adjoint(
    point: &Point,
    stage: &PairStage,
    multipliers: &Multipliers,
    response: Response,
) -> Result<PairsAdjoint> {
    let (inputs, like) = (&point.stage.mp2.inputs, &point.stage.like);
    pairs_adjoint(&point.frozen, inputs, like, stage, multipliers, response)
}

/// The largest `|A − Aᵀ|` over the largest element of the `n × n` `a`.
fn asymmetry(a: &[f64], n: usize) -> f64 {
    let largest = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    (0..n * n).fold(0.0_f64, |m, k| m.max((a[k] - a[k / n + k % n * n]).abs())) / largest
}

/// The relative errors, per input, of the whole derivative, held to [`BAR`],
/// and of the one with no PNO response.
fn check(name: &str, point: &Point) -> Vec<(Input, f64, f64)> {
    let stage = point.pairs();
    let at = multipliers(&stage, lambda::RESIDUAL);
    let of = |response| adjoint(point, &stage, &at, response).unwrap();
    let whole = of(Response::default());
    let no_weak = Response {
        weak: WeakResponse::Unrelaxed,
        ..Response::default()
    };
    let (no_pnos, no_weak) = (of(NO_PNO_RESPONSE), of(no_weak));

    let largest =
        |of: fn(&PairDiagnostics) -> f64| whole.diagnostics.iter().map(of).fold(0.0_f64, f64::max);
    let kept = largest(|d| d.pair.kept_asymmetry);
    let single = largest(|d| d.single.map_or(0.0, |s| s.kept_asymmetry));
    let (domain, fit) = (
        largest(|d| d.domain_asymmetry),
        largest(|d| d.fit_asymmetry),
    );
    let gap = |of: fn(&PairDiagnostics) -> f64| {
        let gaps = whole.diagnostics.iter().map(of);
        gaps.fold(f64::INFINITY, f64::min)
    };
    println!(
        "{name}: antisymmetric parts: dᵀ d̄ {kept:.1e}, singles {single:.1e}, domains {domain:.1e}, \
         fits {fit:.1e}; smallest gaps {:.1e}, singles {:.1e}",
        gap(|d| d.pair.occupation_gap),
        gap(|d| d.single.map_or(f64::INFINITY, |s| s.occupation_gap)),
    );
    assert_eq!(whole.diagnostics.len(), point.frozen.mp2.pairs.len());
    assert!([kept, single, domain, fit].iter().all(|&x| x <= ASYMMETRY));
    let (nao, n) = (point.frozen.mp2.nao(), point.frozen.mp2.n_lmo());
    for (a, n) in [
        (&whole.paos.overlap, nao),
        (&whole.paos.fock, nao),
        (&whole.fock, n),
    ] {
        assert!(asymmetry(a, n) < 1e-12, "{name}");
    }

    let mut errors = Vec::new();
    for (input, v) in INPUTS.into_iter().zip(directions(point)) {
        let expected = difference(point, input, &v);
        let [on, off, constant] = [&whole, &no_pnos, &no_weak]
            .map(|bar| ((input.derivative(bar, &v) - expected) / expected).abs());
        println!(
            "  {input:?}: {expected:.9e}, off by {on:.1e}; with no PNO response {off:.1e}, with no \
             weak multipliers {constant:.1e}"
        );
        errors.push((input, on, off));
    }
    for (input, on, _) in &errors {
        assert!(*on < BAR, "{name}, {input:?}: {on:e}, bar {BAR:e}");
    }
    errors
}

#[test]
fn h2o_dimer_at_the_defaults() {
    check("h2o_dimer", &Point::dimer());
}

#[test]
fn h2o_dimer_with_every_class() {
    check("h2o_dimer, t_cut_pairs 1e-3", &Point::dimer_classes());
}

#[test]
fn butane_at_the_defaults() {
    for (input, on, off) in check("butane", &Point::butane()) {
        if input.makes_the_pnos() {
            assert!(off > BAR, "{input:?}: the response is negligible, {off:e}");
        } else {
            assert!((off - on).abs() < 1e-12, "{input:?}: {on:e} and {off:e}");
        }
    }
}

/// Amplitudes or multipliers stopped at 1e-5 are refused, not turned into a
/// wrong number.
#[test]
fn a_loose_solve_is_an_error() {
    let point = Point::dimer();
    let loose = Solver {
        residual: 1e-5,
        energy: f64::INFINITY,
        ..SOLVER
    };
    let (inputs, like) = (&point.stage.mp2.inputs, &point.stage.like);
    let stage = pair_stage(&point.frozen, inputs, like, &loose).unwrap();
    let refused = |stage: &PairStage, at: &Multipliers| {
        let error = adjoint(&point, stage, at, Response::default()).unwrap_err();
        println!("{error}");
        assert!(error.to_string().contains("are not converged"));
    };
    refused(&stage, &multipliers(&stage, lambda::RESIDUAL));
    let stage = point.pairs();
    refused(&stage, &multipliers(&stage, 1e-5));
}
