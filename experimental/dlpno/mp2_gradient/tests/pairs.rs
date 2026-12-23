//! The pair stage's adjoint against a central difference of the pair stage
//! (#5762), at the converged reference points: h2o and h2o_dimer at zero
//! thresholds and at the defaults, butane at the defaults.
//!
//! One seeded direction in each input alone: the slabs, by the
//! transformation of a random change of the LMOs; `S̃` and `F̃`, each
//! `P̃ᵀ X P̃` of a random symmetric X; a random symmetric `F_ij`; the metric,
//! `(a_K + a_L) (K|L)`. These are changes an orbital stage can make: noise
//! element by element in the slabs or `S̃` breaks the cancellation of a
//! domain's near-null combinations (`notes/frozen.md`, "Differencing it").
//!
//! The difference is the four-point one at [`STEP`] ([`METRIC_STEP`] for
//! the metric), the residual converged to [`TOLERANCE`]; the bar is
//! [`BAR`] of the derivative. `notes/pairs.md` has the scan of the step.
//!
//! With the PNO response off, every direction misses the bar on butane, and
//! at zero thresholds, where nothing is dropped, nothing changes.

use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, Integrals, OrbitalInputs, PairInputs, ao_fock, orbital_stage, pair_stage,
};
use fb_dlpno_mp2_gradient::pairs::{
    ASYMMETRY, PairDiagnostics, PairsAdjoint, PnoResponse, pairs_adjoint,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Relative to the derivative.
const BAR: f64 = 1e-6;
/// The residual's largest element, hartree.
const TOLERANCE: f64 = 1e-11;
const STEP: f64 = 1e-4;
/// The metric's direction is relative to its elements, and its smallest
/// eigenvalues are far below them.
const METRIC_STEP: f64 = 1e-5;

struct Case {
    frozen: Frozen,
    inputs: PairInputs,
    integrals: Integrals,
}

fn case(name: &str, thresholds: &Thresholds) -> Case {
    let molecule = molecules::load(name).unwrap();
    let golden = molecule.golden().unwrap();
    let frozen = Frozen::capture(&molecule, thresholds).unwrap();
    let integrals = Integrals::new(
        molecule.basis().unwrap(),
        molecule.aux_basis().unwrap(),
        frozen.origin,
    );
    let orbitals = OrbitalInputs {
        c_core: &golden.c[..golden.nao * golden.n_frozen],
        c_val: golden.valence(),
        f_ao: &ao_fock(&golden),
    };
    let inputs = orbital_stage(&frozen, &integrals, &orbitals)
        .unwrap()
        .inputs;
    Case {
        frozen,
        inputs,
        integrals,
    }
}

/// A direction in one of the inputs.
enum Direction {
    Slabs(Vec<Vec<f64>>),
    Overlap(Vec<f64>),
    VirtualFock(Vec<f64>),
    Fock(Vec<f64>),
    Metric(Vec<f64>),
}

impl Direction {
    fn name(&self) -> &'static str {
        match self {
            Direction::Slabs(_) => "slabs",
            Direction::Overlap(_) => "S̃",
            Direction::VirtualFock(_) => "F̃",
            Direction::Fock(_) => "F_ij",
            Direction::Metric(_) => "metric",
        }
    }

    fn step(&self) -> f64 {
        match self {
            Direction::Metric(_) => METRIC_STEP,
            _ => STEP,
        }
    }

    /// `inputs` moved by `h` along it.
    fn moved(&self, inputs: &PairInputs, h: f64) -> PairInputs {
        let mut out = inputs.clone();
        let along = |x: &mut [f64], v: &[f64]| x.iter_mut().zip(v).for_each(|(x, v)| *x += h * v);
        match self {
            Direction::Slabs(v) => {
                for (slab, v) in out.slabs.iter_mut().zip(v) {
                    along(&mut slab.values, v);
                }
            }
            Direction::Overlap(v) => along(&mut out.paos.overlap, v),
            Direction::VirtualFock(v) => along(&mut out.paos.fock, v),
            Direction::Fock(v) => along(&mut out.fock, v),
            Direction::Metric(v) => along(&mut out.metric, v),
        }
        out
    }

    fn derivative(&self, bar: &PairsAdjoint) -> f64 {
        match self {
            Direction::Slabs(v) => bar.fit.slabs.iter().zip(v).map(|(a, v)| dot(a, v)).sum(),
            Direction::Overlap(v) => dot(&bar.paos.overlap, v),
            Direction::VirtualFock(v) => dot(&bar.paos.fock, v),
            Direction::Fock(v) => dot(&bar.fock, v),
            Direction::Metric(v) => dot(&bar.fit.metric, v),
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn directions(case: &Case) -> Vec<Direction> {
    let Case {
        frozen,
        inputs,
        integrals,
    } = case;
    let (nao, n) = (frozen.nao(), frozen.n_lmo());
    let mut rng = XorShiftRng::seed_from_u64(5762);
    let lmos = unit((0..nao * n).map(|_| rng.random_range(-1.0..1.0)).collect());
    let p = &inputs.paos.coefficients;
    let slabs = transform(
        &integrals.eri,
        &integrals.basis,
        &integrals.aux,
        &lmos,
        p,
        &frozen.transform_maps(),
    )
    .slabs;
    let mut carried = || {
        let x = symmetric(&mut rng, nao);
        let xp = matmul(&x, (nao, nao), false, p, (nao, nao), false);
        matmul(p, (nao, nao), true, &xp, (nao, nao), false)
    };
    let (overlap, virtual_fock) = (carried(), carried());
    let fock = symmetric(&mut rng, n);
    let naux = integrals.eri.naux();
    let a: Vec<f64> = (0..naux).map(|_| rng.random_range(-1.0..1.0)).collect();
    let metric = (0..naux)
        .flat_map(|k| (0..=k).map(move |l| (k, l)))
        .zip(&integrals.metric)
        .map(|((k, l), v)| (a[k] + a[l]) * v)
        .collect();
    vec![
        Direction::Slabs(slabs.into_iter().map(|s| s.values).collect()),
        Direction::Overlap(overlap),
        Direction::VirtualFock(virtual_fock),
        Direction::Fock(fock),
        Direction::Metric(metric),
    ]
}

/// A random symmetric `n × n` matrix of unit norm.
fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let x = rng.random_range(-1.0..1.0);
            out[i + j * n] = x;
            out[j + i * n] = x;
        }
    }
    unit(out)
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// `(4 D(h) − D(2h)) / 3`, D the central difference of the pair stage's
/// energy.
fn difference(case: &Case, direction: &Direction) -> f64 {
    let h = direction.step();
    let energy = |h: f64| {
        let moved = direction.moved(&case.inputs, h);
        pair_stage(&case.frozen, &moved, TOLERANCE)
            .unwrap()
            .energy()
    };
    let central = |h: f64| (energy(h) - energy(-h)) / (2.0 * h);
    (4.0 * central(h) - central(2.0 * h)) / 3.0
}

fn adjoint(case: &Case, tolerance: f64, response: PnoResponse) -> Result<PairsAdjoint> {
    let stage = pair_stage(&case.frozen, &case.inputs, tolerance).unwrap();
    pairs_adjoint(&case.frozen, &case.inputs, &stage, response)
}

/// The largest `|A − Aᵀ|` over the largest element of the `n × n` `a`.
fn asymmetry(a: &[f64], n: usize) -> f64 {
    let largest = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    (0..n * n).fold(0.0_f64, |m, k| m.max((a[k] - a[k / n + k % n * n]).abs())) / largest
}

/// The relative errors of both responses' derivatives, per direction, the
/// relaxed one's held to [`BAR`]; `(name, relaxed, unrelaxed)`.
fn check(name: &str, thresholds: &Thresholds) -> Vec<(&'static str, f64, f64)> {
    let case = case(name, thresholds);
    let relaxed = adjoint(&case, TOLERANCE, PnoResponse::Relaxed).unwrap();
    let unrelaxed = adjoint(&case, TOLERANCE, PnoResponse::Unrelaxed).unwrap();
    let largest = |of: fn(&PairDiagnostics) -> f64| {
        relaxed.diagnostics.iter().map(of).fold(0.0_f64, f64::max)
    };
    let kept = largest(|d| d.kept_asymmetry);
    let domain = largest(|d| d.domain_asymmetry);
    let gap = relaxed
        .diagnostics
        .iter()
        .fold(f64::INFINITY, |m, d| m.min(d.occupation_gap));
    eprintln!(
        "{name}: antisymmetric part of dᵀ d̄ {kept:.1e}, of the domains' {domain:.1e}; smallest \
         occupation gap {gap:.1e}; largest response {:.1e}",
        largest(|d| d.response)
    );
    assert_eq!(relaxed.diagnostics.len(), case.frozen.pairs.len());
    assert!(kept <= ASYMMETRY && domain <= ASYMMETRY);
    let (nao, n) = (case.frozen.nao(), case.frozen.n_lmo());
    for (a, n) in [
        (&relaxed.paos.overlap, nao),
        (&relaxed.paos.fock, nao),
        (&relaxed.fock, n),
    ] {
        assert!(asymmetry(a, n) < 1e-12, "{name}");
    }
    directions(&case)
        .iter()
        .map(|direction| {
            let expected = difference(&case, direction);
            let error =
                |bar: &PairsAdjoint| ((direction.derivative(bar) - expected) / expected).abs();
            let (on, off) = (error(&relaxed), error(&unrelaxed));
            eprintln!(
                "  {}: {expected:.9e}, off by {on:.1e}, with no PNO response by {off:.1e}",
                direction.name()
            );
            assert!(
                on < BAR,
                "{name}, {}: {on:e}, bar {BAR:e}",
                direction.name()
            );
            (direction.name(), on, off)
        })
        .collect()
}

#[test]
fn h2o_at_zero_thresholds() {
    for (input, _, unrelaxed) in check("h2o", &Thresholds::zero()) {
        assert!(unrelaxed < BAR, "{input}: {unrelaxed:e}");
    }
}

#[test]
fn h2o_at_the_defaults() {
    check("h2o", &Thresholds::default());
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    for (input, _, unrelaxed) in check("h2o_dimer", &Thresholds::zero()) {
        assert!(unrelaxed < BAR, "{input}: {unrelaxed:e}");
    }
}

#[test]
fn h2o_dimer_at_the_defaults() {
    check("h2o_dimer", &Thresholds::default());
}

#[test]
fn butane_at_the_defaults() {
    for (input, _, unrelaxed) in check("butane", &Thresholds::default()) {
        assert!(
            unrelaxed > BAR,
            "{input}: the PNO response is negligible, {unrelaxed:e}"
        );
    }
}

/// The kept-kept check is what reports it: amplitudes at 1e-5 leave
/// `dᵀ d̄` antisymmetric by more than [`ASYMMETRY`].
#[test]
fn unconverged_amplitudes_are_an_error() {
    let case = case("h2o_dimer", &Thresholds::default());
    let error = adjoint(&case, 1e-5, PnoResponse::Relaxed).unwrap_err();
    eprintln!("{error}");
    assert!(
        error
            .to_string()
            .contains("the amplitudes are not converged")
    );
}
