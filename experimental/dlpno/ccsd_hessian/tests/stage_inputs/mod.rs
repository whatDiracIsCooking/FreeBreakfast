//! What the checks of the pair stage's two tangents share: directions in its
//! inputs, seeded ones in each alone (#6593) and the one a displacement of
//! the nuclei makes, and the inputs along them.

use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::transform_vv::{LikeMaps, LikePairs, PairIntegrals, transform_like};
use fb_dlpno_ccsd_gradient::frozen::OrbitalStage;
use fb_dlpno_ccsd_gradient::pairs::PairsAdjoint;
use fb_dlpno_ccsd_hessian::harness::{OFFSETS, Point, STEP, difference, direction, moved};
use fb_dlpno_ccsd_hessian::pair_stage::PairInputsTangent;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2_gradient::frozen::PairInputs;
use fb_dlpno_mp2_hessian::pair_stage as mp2;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// The step along one of [`directions`]: rounding goes as 1/h, over the
/// smallest occupation gap, so each takes the widest its truncation allows.
pub fn step(input: &str) -> f64 {
    match input {
        "(μ̃ ν̃|K)" | "(i j|K)" => 1e-3,
        "F_ij" => 1e-2,
        "S̃" => 1e-3,
        "F̃" => 2e-3,
        // Its smallest eigenvalues are far below the elements it moves by.
        "metric" => 6e-5,
        _ => 1e-4,
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

pub fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// A random symmetric `n × n` matrix of unit norm.
fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
    unit((0..n * n).map(|k| a[k] + a[k / n + n * (k % n)]).collect())
}

/// The arrays of the inputs, in one order.
fn arrays<'a>(inputs: &'a mut PairInputs, like: &'a mut PairIntegrals) -> Vec<&'a mut Vec<f64>> {
    let mut out: Vec<_> = inputs.slabs.iter_mut().map(|s| &mut s.values).collect();
    out.extend(like.pao.shells.iter_mut().map(|s| &mut s.values));
    out.extend(like.lmo.shells.iter_mut().map(|s| &mut s.values));
    let paos = &mut inputs.paos;
    out.extend([&mut paos.overlap, &mut paos.fock]);
    out.extend([&mut inputs.fock, &mut inputs.metric]);
    out
}

/// The same of a tangent.
fn arrays_v(v: &mut PairInputsTangent) -> Vec<&mut Vec<f64>> {
    let (mp2, like) = (&mut v.mp2, &mut v.like);
    let mut out: Vec<_> = mp2.slabs.iter_mut().collect();
    out.extend(like.pao.shells.iter_mut().map(|s| &mut s.values));
    out.extend(like.lmo.shells.iter_mut().map(|s| &mut s.values));
    out.extend([&mut mp2.pao_overlap, &mut mp2.pao_fock]);
    out.extend([&mut mp2.fock, &mut mp2.metric]);
    out
}

/// Zero along every input.
pub fn still(inputs: &PairInputs, like: &PairIntegrals) -> PairInputsTangent {
    let zeros = |x: &[f64]| vec![0.0; x.len()];
    PairInputsTangent {
        mp2: mp2::PairInputsTangent {
            slabs: inputs.slabs.iter().map(|s| zeros(&s.values)).collect(),
            pao_overlap: zeros(&inputs.paos.overlap),
            pao_fock: zeros(&inputs.paos.fock),
            fock: zeros(&inputs.fock),
            metric: zeros(&inputs.metric),
        },
        like: PairIntegrals {
            pao: like.pao.zeroed(),
            lmo: like.lmo.zeroed(),
        },
    }
}

/// `(like(x + v) − like(x − v)) / 2`: the sets are quadratic, so their
/// derivative exactly.
fn polarized(plus: &LikePairs, minus: &LikePairs) -> LikePairs {
    let mut out = plus.clone();
    for (out, m) in out.shells.iter_mut().zip(&minus.shells) {
        let of = out.values.iter_mut().zip(&m.values);
        of.for_each(|(p, m)| *p = 0.5 * (*p - m));
    }
    out
}

/// One seeded direction in each input alone, of the changes an orbital stage
/// can make, then all of them: the slabs, by the transformation of a random
/// change of the LMOs; `(i j|K)`, by that change on either side; `(μ̃ ν̃|K)`, by
/// `δP̃ = X P̃` of a random symmetric X; `S̃` and `F̃`, each `P̃ᵀ X P̃`; a random
/// symmetric `F_ij`; the metric's `(a_K + a_L) (K|L)`.
pub fn directions(
    point: &Point<'_>,
    stage: &OrbitalStage,
    seed: u64,
) -> Vec<(&'static str, PairInputsTangent)> {
    let (frozen, integrals) = (&point.choices.kept.mp2, &point.integrals);
    let (inputs, like) = (&stage.mp2.inputs, &stage.like);
    let lmos = &stage.mp2.localized.coefficients;
    let (nao, n) = (frozen.nao(), frozen.n_lmo());
    let square = (nao, nao);
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let (eri, basis, aux) = (&integrals.eri, &integrals.basis, &integrals.aux);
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
        transform_like(eri, basis, aux, &along(lmos, &c_v), &along(p, &p_v), &maps)
    });
    let mut carried = || -> Vec<f64> {
        let x = symmetric(&mut rng, nao);
        let xp = matmul(&x, square, false, p, square, false);
        let full = matmul(p, square, true, &xp, square, false);
        let of = |k: usize| 0.5 * (full[k] + full[k / nao + k % nao * nao]);
        (0..nao * nao).map(of).collect()
    };
    let (overlap, virtual_fock) = (carried(), carried());
    let fock = symmetric(&mut rng, n);
    let a = uniform(&mut rng, eri.naux());
    let elements = (0..a.len()).flat_map(|k| (0..=k).map(move |l| (k, l)));
    let metric = elements.zip(&integrals.metric);

    let names = ["(i μ̃|K)", "(μ̃ ν̃|K)", "(i j|K)", "S̃", "F̃", "F_ij", "metric"];
    let mut out = names.map(|name| (name, still(inputs, like)));
    out[0].1.mp2.slabs = slabs.into_iter().map(|s| s.values).collect();
    out[1].1.like.pao = polarized(&plus.pao, &minus.pao);
    out[2].1.like.lmo = polarized(&plus.lmo, &minus.lmo);
    out[3].1.mp2.pao_overlap = overlap;
    out[4].1.mp2.pao_fock = virtual_fock;
    out[5].1.mp2.fock = fock;
    out[6].1.mp2.metric = metric.map(|((k, l), v)| (a[k] + a[l]) * v).collect();

    let mut all = still(inputs, like);
    for (name, v) in &mut out {
        // The metric at the others' step.
        let scale = if *name == "metric" { 0.1 } else { 1.0 };
        for (to, x) in arrays_v(&mut all).into_iter().zip(arrays_v(v)) {
            to.iter_mut().zip(x).for_each(|(to, x)| *to += scale * *x);
        }
    }
    let mut out = Vec::from(out);
    out.push(("all", all));
    out
}

/// `stage`'s inputs moved by h along `v`.
pub fn moved_by(
    stage: &OrbitalStage,
    v: &PairInputsTangent,
    h: f64,
) -> (PairInputs, PairIntegrals) {
    let (mut inputs, mut like) = (stage.mp2.inputs.clone(), stage.like.clone());
    let mut v = v.clone();
    let to = arrays(&mut inputs, &mut like).into_iter();
    for (x, v) in to.zip(arrays_v(&mut v)) {
        x.iter_mut().zip(v).for_each(|(x, v)| *x += h * *v);
    }
    (inputs, like)
}

/// `point`'s inputs along a seeded displacement of its nuclei by difference,
/// with those at [`OFFSETS`] of [`STEP`], each its own SCF and orbital stage.
pub fn displaced(
    point: &Point<'_>,
    stage: &OrbitalStage,
    seed: u64,
) -> (PairInputsTangent, [(PairInputs, PairIntegrals); 4]) {
    let along = direction(&point.molecule, seed);
    let around = OFFSETS.map(|offset| {
        let away = moved(&point.molecule, &along, f64::from(offset) * STEP);
        let stage = Point::new(&away, point.choices).and_then(|p| p.orbital_stage());
        let stage = stage.unwrap();
        (stage.mp2.inputs, stage.like)
    });
    let mut v = still(&stage.mp2.inputs, &stage.like);
    let mut read = around.clone();
    let mut of = read.each_mut().map(|(x, like)| arrays(x, like));
    for (k, v) in arrays_v(&mut v).into_iter().enumerate() {
        let values = of.each_mut().map(|a| std::mem::take(a[k]));
        *v = difference(&values, STEP);
    }
    (v, around)
}

/// `bar` over the inputs along `v`.
pub fn paired(bar: &PairsAdjoint, v: &PairInputsTangent) -> f64 {
    let lists = |x: &LikePairs, v: &LikePairs| -> f64 {
        let shells = x.shells.iter().zip(&v.shells);
        shells.map(|(x, v)| dot(&x.values, &v.values)).sum()
    };
    let (fit, like, v, like_v) = (&bar.source.fit, &bar.source.like, &v.mp2, &v.like);
    let slabs = fit.slabs.iter().zip(&v.slabs);
    slabs.map(|(a, v)| dot(a, v)).sum::<f64>()
        + lists(&like.pao, &like_v.pao)
        + lists(&like.lmo, &like_v.lmo)
        + dot(&bar.paos.overlap, &v.pao_overlap)
        + dot(&bar.paos.fock, &v.pao_fock)
        + dot(&bar.fock, &v.fock)
        + dot(&fit.metric, &v.metric)
}
