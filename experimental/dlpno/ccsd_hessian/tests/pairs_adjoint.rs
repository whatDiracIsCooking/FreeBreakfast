//! The tangent of the pair stage backwards (#6596) at the harness's points:
//! h2o_dimer at the defaults, strong and weak pairs, and at `t_cut_pairs`
//! 1e-3, which drops some besides.
//!
//! **(a) Differences**: the seven adjoints against the four-point difference
//! of `ccsd_gradient::pairs::pairs_adjoint`, t and λ solved again at every
//! displaced point, [`BAR`] of the largest element. Along one seeded direction
//! in each of the stage's seven inputs alone, along all of them, and along a
//! displacement of the nuclei. The outputs are adjoints of frame-free inputs,
//! so they compare element by element.
//!
//! **Left out** of the tangent, the pairs' PNO response, the singles spaces'
//! or the weak pairs' multipliers', each misses that bar.
//!
//! **(b) The antisymmetric parts** of `(dᵀ d̄)^v` over either cut, of the
//! domains' rotation and of the fitted sets', [`ASYMMETRY`]; a `λ^v` that is
//! no solution is refused by them.
//!
//! **(c) Two identities**, [`IDENTITY`] relative, a and b two of the
//! directions: `⟨a, H b⟩ = ⟨b, H a⟩`, and with `H₀ b` the pass at `λ^b = 0`
//!
//! `⟨a, H b⟩ − ⟨a, H₀ b⟩ = Σ ⟨s_i^b, t_i^a⟩ + Σ_{p strong} ⟨s_p^b, t_p^a⟩`,
//!
//! what the interchange adds in the multipliers' place.

mod stage_inputs;

use fb_dlpno_ccsd::energy::Amplitudes;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_ccsd_gradient::adjoint::AmplitudesAdjoint;
use fb_dlpno_ccsd_gradient::frozen::{OrbitalStage, PairStage};
use fb_dlpno_ccsd_gradient::lambda::{MAX_ITERATIONS, Multipliers};
use fb_dlpno_ccsd_gradient::pairs::{PairDiagnostics, PairsAdjoint, Response, WeakResponse};
use fb_dlpno_ccsd_gradient::pno;
use fb_dlpno_ccsd_hessian::harness::{OFFSETS, Point, STEP, capture, difference, load};
use fb_dlpno_ccsd_hessian::pair_stage::{PairInputsTangent, pair_stage_tangent};
use fb_dlpno_ccsd_hessian::pairs_adjoint::{self, MultipliersTangent};
use fb_dlpno_ccsd_hessian::{amplitudes, lambda, residual};
use fb_dlpno_mp2_gradient::frozen::PairInputs;
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use stage_inputs::{directions, displaced, dot, max_abs, moved_by, paired, step};

const BAR: f64 = 1e-7;
/// Of the four antisymmetric parts.
const ASYMMETRY: f64 = 1e-8;
/// Of the two identities, relative.
const IDENTITY: f64 = 1e-8;
/// Every first-order solve's.
const RESIDUAL: f64 = 1e-12;

const OUTPUTS: [&str; 7] = ["(i μ̃|K)", "(μ̃ ν̃|K)", "(i j|K)", "S̃", "F̃", "F_ij", "metric"];

const LEFT_OUT: [&str; 3] = [
    "the pairs' PNO response",
    "the singles spaces'",
    "the weak multipliers'",
];

/// The reference point's pair stage, converged.
struct Reference<'a> {
    point: &'a Point<'a>,
    orbital: OrbitalStage,
    stage: PairStage,
    multipliers: Multipliers,
}

/// Everything along one direction.
struct Along {
    bar: PairsAdjoint,
    /// Without one of [`LEFT_OUT`], if asked for.
    left_out: Vec<PairsAdjoint>,
    /// At `λ^v = 0`.
    still: PairsAdjoint,
    t: Amplitudes,
    source: AmplitudesAdjoint,
}

impl<'a> Reference<'a> {
    fn new(point: &'a Point<'a>) -> Reference<'a> {
        let orbital = point.orbital_stage().unwrap();
        let stage = point.pair_stage(&orbital.mp2.inputs, &orbital.like);
        let stage = stage.unwrap();
        let t = &stage.solution.amplitudes;
        let multipliers = point.multipliers(&stage.equations, t).unwrap();
        Reference {
            point,
            orbital,
            stage,
            multipliers,
        }
    }

    fn along(&self, v: &PairInputsTangent, left_out: bool) -> Along {
        let (kept, stage, at) = (&self.point.choices.kept, &self.stage, &self.multipliers);
        let (inputs, like) = (&self.orbital.mp2.inputs, &self.orbital.like);
        let stage_v = pair_stage_tangent(kept, inputs, like, stage, v).unwrap();
        let point = residual::Point::new(&stage.equations, &stage.solution.amplitudes);
        let (of, weak) = (stage_v.inputs(), &stage_v.weak_exchange);
        let t_v = amplitudes::solve(&point, of, weak, RESIDUAL, MAX_ITERATIONS);
        let t_v = t_v.unwrap().t;
        let along = point.along(&t_v, Some(of));
        let reverse = point.reverse(&at.lambda).unwrap();
        let lambda_v = lambda::solve(&reverse, &along, &at.weak, RESIDUAL, MAX_ITERATIONS);
        let lambda_v = lambda_v.unwrap();
        let source = lambda::source(&reverse, &along).unwrap();
        let weak = lambda::weak_tangent(&reverse, &along, &at.weak, &source.t2).unwrap();

        let backwards = pairs_adjoint::Point::new(kept, inputs, like, stage, at).unwrap();
        let tangent = |multipliers_v: MultipliersTangent<'_>, response| {
            let passes = (&reverse, &along);
            backwards.tangent(v, &stage_v, passes, multipliers_v, response)
        };
        let whole = Response::default();
        let spaces = |pair, single| Response {
            pno: pno::Response { pair, single },
            ..whole
        };
        let (on, off) = (PnoResponse::Relaxed, PnoResponse::Unrelaxed);
        let weak_off = Response {
            weak: WeakResponse::Unrelaxed,
            ..whole
        };
        let without = [spaces(off, on), spaces(on, off), weak_off];
        let without = without.iter().filter(|_| left_out);
        let left_out = without.map(|&response| tangent((&lambda_v).into(), response).unwrap());

        // What is no solution is refused.
        let mut wrong = lambda_v.clone();
        wrong.lambda.t2.iter_mut().flatten().for_each(|x| *x = 0.0);
        let refused = tangent((&wrong).into(), whole).unwrap_err().to_string();
        assert!(refused.contains("are not converged"), "{refused}");

        let still = MultipliersTangent {
            lambda: None,
            weak: &weak,
        };
        Along {
            left_out: left_out.collect(),
            bar: tangent((&lambda_v).into(), whole).unwrap(),
            still: tangent(still, whole).unwrap(),
            t: t_v.clone(),
            source,
        }
    }

    /// `pairs_adjoint` of displaced inputs, t and λ solved again.
    fn again(&self, (inputs, like): &(PairInputs, PairIntegrals)) -> [Vec<f64>; 7] {
        let stage = self.point.pair_stage(inputs, like).unwrap();
        let t = &stage.solution.amplitudes;
        let multipliers = self.point.multipliers(&stage.equations, t).unwrap();
        let bar = self.point.pairs_adjoint(inputs, like, &stage, &multipliers);
        flat(&bar.unwrap())
    }
}

/// Per output, the largest error of `bar` over the largest element of `of`.
fn errors(bar: &PairsAdjoint, of: &[Vec<f64>; 7]) -> [f64; 7] {
    let got = flat(bar);
    std::array::from_fn(|k| {
        assert_eq!(got[k].len(), of[k].len());
        let apart = got[k].iter().zip(&of[k]);
        apart.fold(0.0_f64, |m, (x, y)| m.max((x - y).abs())) / max_abs(&of[k])
    })
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, f64::max)
}

/// The adjoints of [`OUTPUTS`], each end to end.
fn flat(bar: &PairsAdjoint) -> [Vec<f64>; 7] {
    let (fit, like) = (&bar.source.fit, &bar.source.like);
    let lists = |x: &LikePairs| -> Vec<f64> {
        let shells = x.shells.iter();
        shells.flat_map(|s| s.values.iter().copied()).collect()
    };
    [
        fit.slabs.concat(),
        lists(&like.pao),
        lists(&like.lmo),
        bar.paos.overlap.clone(),
        bar.paos.fock.clone(),
        bar.fock.clone(),
        fit.metric.clone(),
    ]
}

/// (c) of directions a and b.
fn identities(
    label: &str,
    at: &Reference<'_>,
    a: (&PairInputsTangent, &Along),
    b: (&PairInputsTangent, &Along),
) {
    let strong = &at.stage.equations.strong;
    let whole = paired(&b.1.bar, a.0);
    let turned = ((paired(&a.1.bar, b.0) - whole) / whole).abs();

    let (s, t) = (&b.1.source, &a.1.t);
    let singles = s.t1.iter().zip(&t.t1).map(|(s, t)| dot(s, t));
    let pairs = s.t2.iter().zip(&t.t2).zip(strong);
    let pairs = pairs.filter(|x| *x.1).map(|((s, t), _)| dot(s, t));
    let added = singles.chain(pairs).sum::<f64>();
    let interchanged = ((paired(&b.1.still, a.0) + added - whole) / whole).abs();
    println!(
        "{label}: ⟨a, H b⟩ {whole:.6e}, symmetric to {turned:.1e}; {added:.2e} of it from the \
         sources, to {interchanged:.1e}"
    );
    assert!(added.abs() > 1e-3 * whole.abs(), "{label}: {added:e}");
    assert!(turned <= IDENTITY, "{label}: {turned:e}");
    assert!(interchanged <= IDENTITY, "{label}: {interchanged:e}");
}

fn check(label: &str, thresholds: &CcsdThresholds) {
    let molecule = load("h2o_dimer").unwrap();
    let choices = capture(&molecule, thresholds).unwrap();
    let point = Point::reference(&molecule, &choices).unwrap();
    let at = Reference::new(&point);

    let mut kept = Vec::new();
    let seeded = directions(&point, &at.orbital, 6596).into_iter();
    let seeded = seeded.map(|(input, v)| {
        let h = step(input);
        let inputs = OFFSETS.map(|offset| moved_by(&at.orbital, &v, f64::from(offset) * h));
        (input, v, h, inputs)
    });
    let (v, inputs) = displaced(&point, &at.orbital, 6596);
    for (input, v, h, inputs) in seeded.chain([("the nuclei", v, STEP, inputs)]) {
        let whole = ["all", "the nuclei"].contains(&input);
        let out = at.along(&v, whole);
        let values = inputs.each_ref().map(|x| at.again(x));
        let of: [Vec<f64>; 7] =
            std::array::from_fn(|k| difference(&values.each_ref().map(|f| f[k].clone()), h));
        let on = errors(&out.bar, &of);
        let line: Vec<_> = OUTPUTS
            .iter()
            .zip(on)
            .map(|(o, e)| format!("{o} {e:.1e}"))
            .collect();
        let part = |of: fn(&PairDiagnostics) -> f64| largest(out.bar.diagnostics.iter().map(of));
        let parts = [
            part(|d| d.pair.kept_asymmetry),
            part(|d| d.single.map_or(0.0, |s| s.kept_asymmetry)),
            part(|d| d.domain_asymmetry),
            part(|d| d.fit_asymmetry),
        ];
        let line = line.join(", ");
        let shown = parts.map(|x| format!("{x:.1e}")).join(", ");
        println!("{label}, {input}: {line}; antisymmetric parts {shown}");
        assert!(on.iter().all(|&e| e <= BAR), "{label}, {input}: {line}");
        assert!(
            parts.iter().all(|&x| x <= ASYMMETRY),
            "{label}, {input}: {parts:?}"
        );
        for (what, bar) in LEFT_OUT.iter().zip(&out.left_out) {
            let off = largest(errors(bar, &of));
            println!("{label}, {input}: without {what} {off:.1e}");
            assert!(off > 1e3 * BAR, "{label}, {input}, {what}: {off:e}");
        }
        if whole {
            kept.push((v, out));
        }
    }
    let [a, b] = [0, 1].map(|k| (&kept[k].0, &kept[k].1));
    identities(&format!("{label}, a all, b the nuclei"), &at, a, b);
    identities(&format!("{label}, a the nuclei, b all"), &at, b, a);
}

#[test]
fn h2o_dimer_at_the_defaults() {
    check("defaults", &CcsdThresholds::default());
}

#[test]
fn h2o_dimer_with_dropped_pairs() {
    check("1e-3", &CcsdThresholds::with_pairs(1e-3));
}
