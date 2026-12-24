//! The pair stage's adjoint's tangent (#6115) at the harness's reference
//! points, whose residual is at 1e-13: h2o and h2o_dimer at zero thresholds
//! and at the defaults, butane at the defaults.
//!
//! **(a)**: the slabs', the PAOs', `F_ij`'s and the metric's adjoints
//! against the four-point difference of `pairs_adjoint` over displaced
//! inputs, one seeded direction in each input alone. The outputs are
//! adjoints of frame-free inputs, so they compare element by element. The
//! bar, by the issue: [`BAR`], 1e-6 of the largest element.
//!
//! The PAOs' indices are compared twice: as they are, and under the
//! reference's `S̃`, `B̄ S̃` of a slab and `S̃ A S̃` of `S̄̃` and `F̄̃`. On
//! butane the bar holds the second alone. `T_D` reaches `s^{-½}`, over a
//! thousand, along a domain's near-null combinations, and these adjoints
//! carry it once and twice, with the displaced points' rounding over an
//! occupation gap of 1e-9; `S̃ T_D` is at most one. What S̃ takes away is what
//! no `P̃ᵀ X P̃` can be paired with; the molecules without such gaps are held
//! to both.
//!
//! **(c)**: `⟨a, H b⟩ = ⟨b, H a⟩` over the inputs, a and b each moving all
//! of them, [`SYMMETRY`] relative.
//!
//! **The guards**, the two antisymmetric parts: a direction of rounding, as a
//! translation gives, passes them, and amplitudes left at 1e-5 do not.
//!
//! With `subspace`'s tangent left out (a) misses its bar on butane, and
//! nothing changes at zero thresholds, where nothing is dropped.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2_gradient::frozen::{Frozen, PairInputs, pair_stage};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_dlpno_mp2_hessian::harness::{OFFSETS, Point, difference, load};
use fb_dlpno_mp2_hessian::pair_stage::{PairInputsTangent, pair_stage_tangent};
use fb_dlpno_mp2_hessian::pairs_adjoint::{
    ASYMMETRY, PairDiagnostics, pairs_adjoint_tangent, without_subspace,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const SYMMETRY: f64 = 1e-7;
/// Of the gradient's adjoints, what a direction of rounding may give: the
/// residual's 1e-13 times the 4e6 a pair density's largest occupation is of
/// the smallest gap, h2o_dimer's at the defaults.
const ROUNDING: f64 = 1e-6;
const STEP: f64 = 1e-4;
const FOCK_STEP: f64 = 1e-3;
const METRIC_STEP: f64 = 1e-5;

/// The step along one of [`directions`].
fn step(input: &str) -> f64 {
    match input {
        "metric" => METRIC_STEP,
        "F_ij" => FOCK_STEP,
        _ => STEP,
    }
}

/// The reference point of one molecule at one set of thresholds, with the
/// pair stage's inputs there.
fn at_reference(
    name: &str,
    thresholds: &Thresholds,
    mut check: impl FnMut(&Point<'_>, &PairInputs),
) {
    let molecule = load(name).unwrap();
    let frozen = Frozen::capture(&molecule, thresholds).unwrap();
    let point = Point::reference(&molecule, &frozen).unwrap();
    let inputs = point.orbital_stage().unwrap().inputs;
    check(&point, &inputs);
}

/// Zero along every input.
fn still(inputs: &PairInputs) -> PairInputsTangent {
    PairInputsTangent {
        slabs: inputs
            .slabs
            .iter()
            .map(|s| vec![0.0; s.values.len()])
            .collect(),
        pao_overlap: vec![0.0; inputs.paos.overlap.len()],
        pao_fock: vec![0.0; inputs.paos.fock.len()],
        fock: vec![0.0; inputs.fock.len()],
        metric: vec![0.0; inputs.metric.len()],
    }
}

/// `inputs` moved by h along `v`.
fn moved(inputs: &PairInputs, v: &PairInputsTangent, h: f64) -> PairInputs {
    let mut out = inputs.clone();
    let along = |x: &mut [f64], v: &[f64]| x.iter_mut().zip(v).for_each(|(x, v)| *x += h * v);
    for (slab, v) in out.slabs.iter_mut().zip(&v.slabs) {
        along(&mut slab.values, v);
    }
    along(&mut out.paos.overlap, &v.pao_overlap);
    along(&mut out.paos.fock, &v.pao_fock);
    along(&mut out.fock, &v.fock);
    along(&mut out.metric, &v.metric);
    out
}

/// One seeded direction in each input alone, of the changes an orbital stage
/// can make: the slabs by the transformation of a random change of the LMOs,
/// `S̃` and `F̃` each `P̃ᵀ X P̃` of a random symmetric X, a random symmetric
/// `F_ij`, and the metric's `(a_K + a_L) (K|L)`.
fn directions(
    point: &Point<'_>,
    inputs: &PairInputs,
    seed: u64,
) -> [(&'static str, PairInputsTangent); 5] {
    let (frozen, integrals) = (point.frozen, &point.integrals);
    let (nao, n) = (frozen.nao(), frozen.n_lmo());
    let mut rng = XorShiftRng::seed_from_u64(seed);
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
        let full = matmul(p, (nao, nao), true, &xp, (nao, nao), false);
        (0..nao * nao)
            .map(|k| 0.5 * (full[k] + full[k / nao + k % nao * nao]))
            .collect()
    };
    let (pao_overlap, pao_fock) = (carried(), carried());
    let fock = symmetric(&mut rng, n);
    let naux = integrals.eri.naux();
    let a: Vec<f64> = (0..naux).map(|_| rng.random_range(-1.0..1.0)).collect();
    let metric = (0..naux)
        .flat_map(|k| (0..=k).map(move |l| (k, l)))
        .zip(&integrals.metric)
        .map(|((k, l), v)| (a[k] + a[l]) * v)
        .collect();
    let slabs = slabs.into_iter().map(|s| s.values).collect();
    let still = || still(inputs);
    [
        ("slabs", PairInputsTangent { slabs, ..still() }),
        (
            "S̃",
            PairInputsTangent {
                pao_overlap,
                ..still()
            },
        ),
        (
            "F̃",
            PairInputsTangent {
                pao_fock,
                ..still()
            },
        ),
        ("F_ij", PairInputsTangent { fock, ..still() }),
        ("metric", PairInputsTangent { metric, ..still() }),
    ]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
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

const OUTPUTS: [&str; 5] = ["slabs", "S̃", "F̃", "F_ij", "metric"];

/// The adjoints of [`OUTPUTS`], the slabs' end to end.
fn flat(fit: &FitAdjoint, paos: &PaosAdjoint, fock: &[f64]) -> [Vec<f64>; 5] {
    [
        fit.slabs.concat(),
        paos.overlap.clone(),
        paos.fock.clone(),
        fock.to_vec(),
        fit.metric.clone(),
    ]
}

/// `bar`, [`flat`]'s, under the reference's `S̃` in every PAO index.
fn covariant(inputs: &PairInputs, bar: &[Vec<f64>; 5]) -> [Vec<f64>; 5] {
    let (nao, s) = (inputs.paos.nao, &inputs.paos.overlap);
    let mut out = bar.clone();
    let mut rest = &mut out[0][..];
    for slab in &inputs.slabs {
        let (list, naux) = (&slab.paos, slab.aux.len());
        let block: Vec<f64> = list
            .iter()
            .flat_map(|&nu| list.iter().map(move |&mu| s[mu + nu * nao]))
            .collect();
        let (own, after) = rest.split_at_mut(list.len() * naux);
        let (np, dims) = (list.len(), (list.len(), naux));
        own.copy_from_slice(&matmul(&block, (np, np), false, own, dims, false));
        rest = after;
    }
    let nn = (nao, nao);
    for paos in &mut out[1..3] {
        let half = matmul(s, nn, false, paos, nn, false);
        *paos = matmul(&half, nn, false, s, nn, false);
    }
    out
}

fn paired(bar: &[Vec<f64>; 5], v: &PairInputsTangent) -> f64 {
    dot(&bar[0], &v.slabs.concat())
        + dot(&bar[1], &v.pao_overlap)
        + dot(&bar[2], &v.pao_fock)
        + dot(&bar[3], &v.fock)
        + dot(&bar[4], &v.metric)
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Per output, the largest `|A − B|` over A's largest element.
fn errors(a: &[Vec<f64>; 5], b: &[Vec<f64>; 5]) -> [f64; 5] {
    std::array::from_fn(|k| {
        let apart = a[k].iter().zip(&b[k]);
        apart.fold(0.0_f64, |m, (x, y)| m.max((x - y).abs())) / max_abs(&a[k])
    })
}

/// (a), and per input's direction the largest error under S̃ with
/// `subspace`'s tangent left out. `as_they_are` holds the bare elements to
/// the bar too.
fn check(name: &str, thresholds: &Thresholds, as_they_are: bool) -> Vec<(&'static str, f64)> {
    let mut left_out = Vec::new();
    at_reference(name, thresholds, |point, inputs| {
        let frozen = point.frozen;
        let stage = point.pair_stage(inputs).unwrap();
        for (input, v) in directions(point, inputs, 6115) {
            let stage_v = pair_stage_tangent(frozen, inputs, &stage, &v).unwrap();
            let out = pairs_adjoint_tangent(frozen, inputs, &stage, &v, &stage_v).unwrap();
            let still = without_subspace(frozen, inputs, &stage, &v, &stage_v).unwrap();
            let h = step(input);
            let values = OFFSETS.map(|offset| {
                let inputs = moved(inputs, &v, f64::from(offset) * h);
                let stage = point.pair_stage(&inputs).unwrap();
                let bar = point.pairs_adjoint(&inputs, &stage).unwrap();
                flat(&bar.fit, &bar.paos, &bar.fock)
            });
            let differenced: [Vec<f64>; 5] =
                std::array::from_fn(|k| difference(&values.each_ref().map(|f| f[k].clone()), h));
            let of_s = covariant(inputs, &differenced);
            let on = flat(&out.fit, &out.paos, &out.fock);
            let bare = errors(&on, &differenced);
            let on = errors(&covariant(inputs, &on), &of_s);
            let off = flat(&still.fit, &still.paos, &still.fock);
            let off = errors(&covariant(inputs, &off), &of_s);
            let off = off.iter().fold(0.0_f64, |m, e| m.max(*e));
            let largest = |of: fn(&PairDiagnostics) -> f64| {
                out.diagnostics.iter().map(of).fold(0.0_f64, f64::max)
            };
            let row = |errors: &[f64; 5]| {
                let each = OUTPUTS.iter().zip(errors);
                let each: Vec<_> = each.map(|(o, e)| format!("{o} {e:.1e}")).collect();
                each.join(", ")
            };
            println!(
                "{name}, {input}: {}; as they are {}; without subspace {off:.1e}; \
                 asymmetry {:.1e}, {:.1e}; response {:.1e}",
                row(&on),
                row(&bare),
                largest(|d| d.kept_asymmetry),
                largest(|d| d.domain_asymmetry),
                largest(|d| d.response),
            );
            assert_eq!(out.diagnostics.len(), frozen.pairs.len());
            assert!(largest(|d| d.kept_asymmetry.max(d.domain_asymmetry)) <= ASYMMETRY);
            assert!(on.iter().all(|&e| e <= BAR), "{name}, {input}: {on:?}");
            if as_they_are {
                assert!(bare.iter().all(|&e| e <= BAR), "{name}, {input}: {bare:?}");
            }
            left_out.push((input, off));
        }
    });
    left_out
}

/// Every input's direction at once.
fn all(point: &Point<'_>, inputs: &PairInputs, seed: u64) -> PairInputsTangent {
    let [slabs, overlap, virtual_fock, fock, metric] =
        directions(point, inputs, seed).map(|(_, v)| v);
    PairInputsTangent {
        slabs: slabs.slabs,
        pao_overlap: overlap.pao_overlap,
        pao_fock: virtual_fock.pao_fock,
        fock: fock.fock,
        metric: metric.metric,
    }
}

fn symmetric_product(name: &str, thresholds: &Thresholds) {
    at_reference(name, thresholds, |point, inputs| {
        let stage = point.pair_stage(inputs).unwrap();
        for seed in [1, 3] {
            let [a, b] = [seed, seed + 1].map(|seed| all(point, inputs, seed));
            let [of_a, of_b] = [&a, &b].map(|v| {
                let stage_v = pair_stage_tangent(point.frozen, inputs, &stage, v).unwrap();
                let out = pairs_adjoint_tangent(point.frozen, inputs, &stage, v, &stage_v).unwrap();
                flat(&out.fit, &out.paos, &out.fock)
            });
            let (ab, ba) = (paired(&of_b, &a), paired(&of_a, &b));
            let error = (ab - ba).abs() / ab.abs();
            println!("{name}: ⟨a, H b⟩ {ab:.6e}, symmetric to {error:.1e}");
            assert!(error <= SYMMETRY, "{name}: {ab:e} against {ba:e}");
        }
    });
}

#[test]
fn h2o_at_zero_thresholds() {
    for (input, without) in check("h2o", &Thresholds::zero(), true) {
        assert!(without <= BAR, "{input}: {without:e}");
    }
}

#[test]
fn h2o_at_the_defaults() {
    check("h2o", &Thresholds::default(), true);
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    for (input, without) in check("h2o_dimer", &Thresholds::zero(), true) {
        assert!(without <= BAR, "{input}: {without:e}");
    }
}

#[test]
fn h2o_dimer_at_the_defaults() {
    check("h2o_dimer", &Thresholds::default(), true);
}

#[test]
fn butane_at_the_defaults() {
    for (input, without) in check("butane", &Thresholds::default(), false) {
        assert!(
            without > BAR,
            "{input}: subspace's tangent is negligible, {without:e}"
        );
    }
}

#[test]
fn the_hessian_vector_product_is_symmetric() {
    for thresholds in [Thresholds::zero(), Thresholds::default()] {
        symmetric_product("h2o", &thresholds);
        symmetric_product("h2o_dimer", &thresholds);
    }
    symmetric_product("butane", &Thresholds::default());
}

/// Along a translation every input stands still, and its computed tangent is
/// rounding: here each element's own, a unit in the last place of a random
/// sign and size. The result is that rounding through the stage, and no
/// error; along zero it is zero.
#[test]
fn a_direction_of_rounding_is_no_error() {
    at_reference("h2o_dimer", &Thresholds::default(), |point, inputs| {
        let stage = point.pair_stage(inputs).unwrap();
        let base = point.pairs_adjoint(inputs, &stage).unwrap();
        let base = covariant(inputs, &flat(&base.fit, &base.paos, &base.fock));
        let along = |v: &PairInputsTangent| {
            let stage_v = pair_stage_tangent(point.frozen, inputs, &stage, v).unwrap();
            let out = pairs_adjoint_tangent(point.frozen, inputs, &stage, v, &stage_v).unwrap();
            covariant(inputs, &flat(&out.fit, &out.paos, &out.fock))
        };
        let zero = along(&still(inputs));
        assert!(zero.iter().all(|x| max_abs(x) == 0.0));

        let mut rng = XorShiftRng::seed_from_u64(61150);
        let mut noise = |x: &[f64]| -> Vec<f64> {
            x.iter()
                .map(|x| x * f64::EPSILON * rng.random_range(-1.0..1.0))
                .collect()
        };
        let mut of_square = |x: &[f64]| {
            let (x, n) = (noise(x), x.len().isqrt());
            (0..n * n)
                .map(|k| 0.5 * (x[k] + x[k / n + k % n * n]))
                .collect()
        };
        let v = PairInputsTangent {
            pao_overlap: of_square(&inputs.paos.overlap),
            pao_fock: of_square(&inputs.paos.fock),
            fock: of_square(&inputs.fock),
            slabs: inputs.slabs.iter().map(|s| noise(&s.values)).collect(),
            metric: noise(&inputs.metric),
        };
        let out = along(&v);
        for ((output, x), base) in OUTPUTS.iter().zip(&out).zip(&base) {
            let size = max_abs(x) / max_abs(base);
            println!("rounding: {output} {size:.1e} of the gradient's");
            assert!(size <= ROUNDING, "{output}: {size:e}");
        }
    });
}

#[test]
fn unconverged_amplitudes_are_an_error() {
    at_reference("h2o_dimer", &Thresholds::default(), |point, inputs| {
        let stage = pair_stage(point.frozen, inputs, 1e-5).unwrap();
        for (input, v) in directions(point, inputs, 6115) {
            let stage_v = pair_stage_tangent(point.frozen, inputs, &stage, &v).unwrap();
            let error = pairs_adjoint_tangent(point.frozen, inputs, &stage, &v, &stage_v)
                .expect_err(input)
                .to_string();
            println!("{input}: {error}");
            assert!(error.contains("the amplitudes are not converged"));
        }
    });
}
