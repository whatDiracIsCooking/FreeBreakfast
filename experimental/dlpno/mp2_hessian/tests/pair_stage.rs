//! The pair stage's tangent (#6112) at the harness's reference points, whose
//! residual is at 1e-13: h2o and h2o_dimer at zero thresholds and at the
//! defaults, butane at the defaults.
//!
//! **(a)**: per pair, what the frames drop out of, `Q T Qᵀ`, `Q f Qᵀ` and
//! `K`, and the energy, against the four-point difference of
//! `frozen::pair_stage`, one seeded direction in each input alone
//! (`../mp2_gradient/notes/frozen.md`, "Differencing it"). The bar, by the
//! issue: [`BAR`], 1e-6 of the largest element over the pairs.
//!
//! `Q T Qᵀ` and `Q f Qᵀ` are taken between the reference's PAO overlaps,
//! `S̃ Q T Qᵀ S̃`. Q's columns reach `s^{-½}`, a thousand and more, along a
//! domain's near-null combinations, and with them the rounding of a
//! displaced stage; `S̃ Q` is the PNOs' overlaps with the PAOs, at most one,
//! and has Q's rank, so nothing of T or f is lost.
//!
//! The steps: rounding goes as 1/h and is largest where a pair's occupation
//! gap, 1e-9 here, divides it, so each input takes the widest step its
//! truncation allows: `F_ij` moves the PNOs least and takes [`FOCK_STEP`],
//! the metric's smallest eigenvalues are far below its elements and it takes
//! [`METRIC_STEP`]. `notes/pair_stage.md` has the scan.
//!
//! **(b)**: `dE` against `pairs_adjoint`'s pairing with the inputs'
//! tangents, [`PAIRING`] relative. Both are first order in the residual.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2_gradient::frozen::{Frozen, PairInputs, PairStage, PairState};
use fb_dlpno_mp2_gradient::pairs::PairsAdjoint;
use fb_dlpno_mp2_hessian::harness::{OFFSETS, Point, difference, load};
use fb_dlpno_mp2_hessian::pair_stage::{PairInputsTangent, PairStageTangent, pair_stage_tangent};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const PAIRING: f64 = 1e-8;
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
fn at_reference(name: &str, thresholds: &Thresholds, check: impl Fn(&Point<'_>, &PairInputs)) {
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

fn paired(bar: &PairsAdjoint, v: &PairInputsTangent) -> f64 {
    let slabs = bar.fit.slabs.iter().zip(&v.slabs);
    slabs.map(|(a, v)| dot(a, v)).sum::<f64>()
        + dot(&bar.paos.overlap, &v.pao_overlap)
        + dot(&bar.paos.fock, &v.pao_fock)
        + dot(&bar.fock, &v.fock)
        + dot(&bar.fit.metric, &v.metric)
}

/// `Q A Qᵀ`, Q `d × n`.
fn congruence(left: &[f64], a: &[f64], right: &[f64], (d, n): (usize, usize)) -> Vec<f64> {
    let half = matmul(left, (d, n), false, a, (n, n), false);
    matmul(&half, (d, n), false, right, (d, n), true)
}

fn diagonal(energies: &[f64]) -> Vec<f64> {
    let n = energies.len();
    let mut f = vec![0.0; n * n];
    (0..n).for_each(|a| f[a + a * n] = energies[a]);
    f
}

/// `S̃ Q` over the pair's PAOs, `overlap` being all of them's.
fn covariant(pair: &PairState, q: &[f64], overlap: &[f64]) -> Vec<f64> {
    let (list, nao) = (&pair.domain.paos, overlap.len().isqrt());
    let d = list.len();
    let block: Vec<f64> = list
        .iter()
        .flat_map(|&nu| list.iter().map(move |&mu| overlap[mu + nu * nao]))
        .collect();
    let n = pair.pno.pnos.len();
    matmul(&block, (d, d), false, q, (d, n), false)
}

/// `S̃ Q T Qᵀ S̃`, `S̃ Q f Qᵀ S̃` and K of every pair, end to end, and the
/// energy; S̃ the reference's `overlap` at every step.
fn frame_free(stage: &PairStage, overlap: &[f64]) -> [Vec<f64>; 4] {
    let mut out = [const { Vec::new() }; 4];
    for (pair, t) in stage.pairs.iter().zip(&stage.solution.amplitudes) {
        let dims = (pair.domain.paos.len(), pair.pno.pnos.len());
        let f = diagonal(&pair.pno.pnos.energies);
        let q = covariant(pair, &pair.q, overlap);
        out[0].extend(congruence(&q, t, &q, dims));
        out[1].extend(congruence(&q, &f, &q, dims));
        out[2].extend(&pair.fitted);
    }
    out[3].push(stage.energy());
    out
}

/// [`frame_free`]'s derivative.
fn frame_free_tangent(stage: &PairStage, v: &PairStageTangent, overlap: &[f64]) -> [Vec<f64>; 4] {
    let mut out = [const { Vec::new() }; 4];
    for (p, (pair, pair_v)) in stage.pairs.iter().zip(&v.pairs).enumerate() {
        let dims = (pair.domain.paos.len(), pair.pno.pnos.len());
        let f = diagonal(&pair.pno.pnos.energies);
        let (t, t_v) = (&stage.solution.amplitudes[p], &v.solution.amplitudes[p]);
        let [q, q_v] = &[&pair.q, &pair_v.q].map(|q| covariant(pair, q, overlap));
        for (kind, a, a_v) in [(0, t, t_v), (1, &f, &pair_v.pnos.fock)] {
            let [x, y, z] = [(q_v, a, q), (q, a_v, q), (q, a, q_v)]
                .map(|(left, a, right)| congruence(left, a, right, dims));
            out[kind].extend(x.iter().zip(&y).zip(&z).map(|((x, y), z)| x + y + z));
        }
        out[2].extend(&pair_v.fitted);
    }
    out[3].push(v.energy());
    out
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn check(name: &str, thresholds: &Thresholds) {
    at_reference(name, thresholds, |point, inputs| {
        let stage = point.pair_stage(inputs).unwrap();
        let overlap = &inputs.paos.overlap;
        let bar = point.pairs_adjoint(inputs, &stage).unwrap();
        for (input, v) in directions(point, inputs, 6112) {
            let tangent = pair_stage_tangent(point.frozen, inputs, &stage, &v).unwrap();
            let pairing = (tangent.energy() / paired(&bar, &v) - 1.0).abs();

            let h = step(input);
            let values = OFFSETS.map(|offset| {
                let inputs = moved(inputs, &v, f64::from(offset) * h);
                frame_free(&point.pair_stage(&inputs).unwrap(), overlap)
            });
            let errors: Vec<f64> = frame_free_tangent(&stage, &tangent, overlap)
                .iter()
                .enumerate()
                .map(|(kind, analytic)| {
                    let differenced = difference(&values.each_ref().map(|f| f[kind].clone()), h);
                    let apart = analytic.iter().zip(&differenced);
                    let apart = apart.fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                    // K sees the slabs and the metric alone.
                    let scale = max_abs(analytic);
                    if scale == 0.0 { apart } else { apart / scale }
                })
                .collect();
            println!(
                "{name}, {input}: Q T Qᵀ {:.1e}, Q f Qᵀ {:.1e}, K {:.1e}, E {:.1e}; pairing \
                 {pairing:.1e}; {} updates",
                errors[0], errors[1], errors[2], errors[3], tangent.solution.iterations
            );
            assert!(pairing <= PAIRING, "{name}, {input}: {pairing:e}");
            assert!(
                errors.iter().all(|&e| e <= BAR),
                "{name}, {input}: {errors:?}"
            );
        }
    });
}

#[test]
fn h2o_at_zero_thresholds() {
    check("h2o", &Thresholds::zero());
}

#[test]
fn h2o_at_the_defaults() {
    check("h2o", &Thresholds::default());
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    check("h2o_dimer", &Thresholds::zero());
}

#[test]
fn h2o_dimer_at_the_defaults() {
    check("h2o_dimer", &Thresholds::default());
}

#[test]
fn butane_at_the_defaults() {
    check("butane", &Thresholds::default());
}
