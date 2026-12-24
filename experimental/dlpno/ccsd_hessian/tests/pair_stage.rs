//! The pair stage's tangent (#6593) at the harness's points: h2o_dimer at the
//! defaults, strong and weak pairs, and at `t_cut_pairs` 1e-3, which drops
//! some besides.
//!
//! **(a) Differences.** What the frames drop out of ([`frame_free`]), against
//! its four-point difference over [`Point::unsolved`], [`BAR`] of a kind's
//! largest element: along one seeded direction in each of the seven inputs
//! alone, along all of them, and along a displacement of the nuclei, the
//! inputs' own derivative differenced over the same points.
//!
//! The spaces are taken between the reference's PAO overlaps, `S̃ Q A Qᵀ S̃`:
//! Q's columns reach `s^{-½}` along a domain's near-null combinations, and
//! `S̃ Q` is at most one with Q's rank. The blocks are a frame of their K index
//! besides (`crate::blocks`), so of them the products over K are compared,
//! their virtual indices carried by `S̃ Q` onto two seeded vectors.
//!
//! **(b) The pairing**, at the converged t and λ. With t's coefficients held
//! in the moving spaces but a weak pair's, which the stage makes,
//!
//! `E_weak^v + ΔE_PNO^v + ∂E_CCSD + ⟨λ, R^v⟩`
//!
//! is `ccsd_gradient::pairs::pairs_adjoint` along the inputs' tangents,
//! [`PAIRING`] relative.

use std::collections::BTreeMap;

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::dress::fitted_coulomb;
use fb_dlpno_ccsd::energy::Amplitudes;
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Space};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::{LikeMaps, LikePairs, PairIntegrals, transform_like};
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::energy::pair_energy_adjoint;
use fb_dlpno_ccsd_gradient::frozen::PairStage;
use fb_dlpno_ccsd_gradient::pairs::PairsAdjoint;
use fb_dlpno_ccsd_hessian::blocks::fitted_coulomb_tangent;
use fb_dlpno_ccsd_hessian::energy::WeakPoint;
use fb_dlpno_ccsd_hessian::harness::{
    OFFSETS, Point, STEP, TestMolecule, capture, difference, direction, load, moved,
};
use fb_dlpno_ccsd_hessian::pair_stage::{PairInputsTangent, PairStageTangent, pair_stage_tangent};
use fb_dlpno_ccsd_hessian::residual;
use fb_dlpno_ccsd_hessian::spaces::Moving;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2_gradient::frozen::PairInputs;
use fb_dlpno_mp2_hessian::pair_stage as mp2;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-7;
const PAIRING: f64 = 1e-8;

/// The step along one of [`directions`]: rounding goes as 1/h, over the
/// smallest occupation gap, so each takes the widest its truncation allows.
fn step(input: &str) -> f64 {
    match input {
        "F_ij" => 1e-2,
        "S̃" => 1e-3,
        "F̃" => 2e-3,
        // Its smallest eigenvalues are far below the elements it moves by.
        "metric" => 6e-5,
        _ => 1e-4,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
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
fn still(inputs: &PairInputs, like: &PairIntegrals) -> PairInputsTangent {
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
fn directions(
    point: &Point<'_>,
    inputs: &PairInputs,
    like: &PairIntegrals,
    lmos: &[f64],
) -> Vec<(&'static str, PairInputsTangent)> {
    let (frozen, integrals) = (&point.choices.kept.mp2, &point.integrals);
    let (nao, n) = (frozen.nao(), frozen.n_lmo());
    let square = (nao, nao);
    let mut rng = XorShiftRng::seed_from_u64(6593);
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

/// The reference's PAO overlap, and the seed of the vectors that the blocks'
/// virtual indices are carried onto.
struct Probe<'a> {
    overlap: &'a [f64],
    seed: u64,
}

impl Probe<'_> {
    /// `S̃ Q` over the space's PAOs, `d × n`.
    fn covariant(&self, space: &Space, q_v: Option<&[f64]>) -> Moving {
        let (d, nao) = (space.paos.len(), self.overlap.len().isqrt());
        let columns = space.paos.iter();
        let block: Vec<f64> = columns
            .flat_map(|&nu| {
                space
                    .paos
                    .iter()
                    .map(move |&mu| self.overlap[mu + nu * nao])
            })
            .collect();
        let dims = (d, space.len());
        Moving::new(&space.q, q_v).map(|q| matmul(&block, (d, d), false, q, dims, false))
    }

    /// Two seeded vectors over the PAOs carried into the space, `n × 2`.
    fn vectors(&self, z: &Moving, (d, n): (usize, usize)) -> Moving {
        let w = uniform(&mut XorShiftRng::seed_from_u64(self.seed), 2 * d);
        z.map(|z| matmul(z, (d, n), true, &w, (d, 2), false))
    }
}

/// `z_x a z_yᵀ`, `z` `d × n`.
fn congruence(
    z_x: (&Moving, (usize, usize)),
    a: &Moving,
    z_y: (&Moving, (usize, usize)),
) -> Moving {
    let ((z_x, x), (z_y, y)) = (z_x, z_y);
    let half = z_x.times(x, false, a, (x.1, y.1), false);
    half.times((x.0, y.1), false, z_y, y, true)
}

/// What a kind of [`frame_free`]'s results holds, and its derivative.
type Kinds = BTreeMap<&'static str, Moving>;

fn put(out: &mut Kinds, kind: &'static str, x: Moving) {
    let to = out.entry(kind).or_insert(Moving {
        x: Vec::new(),
        v: x.v.as_ref().map(|_| Vec::new()),
    });
    to.x.extend(x.x);
    assert_eq!(to.v.is_some(), x.v.is_some());
    if let (Some(to), Some(v)) = (&mut to.v, x.v) {
        to.extend(v);
    }
}

/// Everything the stage makes before its amplitudes, as the frames leave it,
/// with the derivative if there is a tangent.
fn frame_free(stage: &PairStage, v: Option<&PairStageTangent>, probe: &Probe<'_>) -> Kinds {
    let mut out = Kinds::new();
    let equations = &stage.equations;
    let bases = &equations.bases;
    // One kind: ΔE_PNO is a difference of energies and has their rounding.
    let energies_v = v.map(|v| [v.e_weak, v.delta_e_pno]);
    let energies_v = energies_v.as_ref().map(|v| &v[..]);
    let energies = Moving::new(&[stage.e_weak, stage.delta_e_pno], energies_v);
    put(&mut out, "energies", energies);

    let dims = |s: &Space| (s.paos.len(), s.len());
    let of = |spaces: &[Space], q_v: Option<&Vec<Vec<f64>>>| -> Vec<Moving> {
        let each = spaces.iter().enumerate();
        each.map(|(k, s)| probe.covariant(s, q_v.map(|q| &q[k][..])))
            .collect()
    };
    let pair = of(&bases.pair, v.map(|v| &v.orbitals.pair));
    let single = of(&bases.single, v.map(|v| &v.orbitals.single));
    let overlaps = v.map(|v| &v.overlaps);

    for (p, state) in stage.pairs.iter().enumerate() {
        let (space, z) = (&bases.pair[p], &pair[p]);
        let z = (z, dims(space));
        let of = v.map(|v| &v.pairs[p]);
        put(
            &mut out,
            "K",
            Moving::new(&state.fitted, of.map(|v| &v.fitted[..])),
        );
        let k_v = of.map(|v| &v.spaces.pair.pnos.exchange[..]);
        let k = Moving::new(&state.pno.exchange, k_v);
        put(&mut out, "Q k Qᵀ", congruence(z, &k, z));
        let f = Moving::new(&space.fock, overlaps.map(|v| &v.pair_fock[p][..]));
        put(&mut out, "Q f Qᵀ", congruence(z, &f, z));
        // The PNO stage's own f, whose Q is orthonormal by construction.
        let mut f = vec![0.0; space.len().pow(2)];
        let energies = state.pno.pnos.energies.iter().enumerate();
        energies.for_each(|(a, e)| f[a * (space.len() + 1)] = *e);
        let f = Moving::new(&f, of.map(|v| &v.spaces.pair.pnos.fock[..]));
        put(&mut out, "Q f Qᵀ", congruence(z, &f, z));
    }
    for (i, space) in bases.single.iter().enumerate() {
        let z = (&single[i], dims(space));
        let f = Moving::new(&space.fock, overlaps.map(|v| &v.single_fock[i][..]));
        put(&mut out, "Q_i f_i Q_iᵀ", congruence(z, &f, z));
    }

    for (&(p, q), s) in &bases.pair_pair {
        let s = Moving::new(s, overlaps.map(|v| &v.pair_pair[&(p, q)][..]));
        let ends = [p, q].map(|p| (&pair[p], dims(&bases.pair[p])));
        put(&mut out, "Q S Qᵀ", congruence(ends[0], &s, ends[1]));
    }
    for (&(i, p), s) in &bases.single_pair {
        let s = Moving::new(s, overlaps.map(|v| &v.single_pair[&(i, p)][..]));
        let left = (&single[i], dims(&bases.single[i]));
        let right = (&pair[p], dims(&bases.pair[p]));
        put(&mut out, "Q S Qᵀ", congruence(left, &s, right));
    }
    for (i, (blocks, _)) in equations.singles.iter().enumerate() {
        for (at, &k) in blocks.occ.iter().enumerate().filter(|&(_, &k)| i < k) {
            let s = &equations.between_singles[i][at];
            let s = Moving::new(s, overlaps.map(|v| &v.single_single[&(i, k)][..]));
            let ends = [i, k].map(|i| (&single[i], dims(&bases.single[i])));
            put(&mut out, "Q S Qᵀ", congruence(ends[0], &s, ends[1]));
        }
    }

    let x = uniform(&mut XorShiftRng::seed_from_u64(1), equations.naux);
    for (p, (blocks, _)) in equations.pairs.iter().enumerate() {
        let y = probe.vectors(&pair[p], dims(&bases.pair[p]));
        products(blocks, v.map(|v| &v.blocks[p]), &y, &x, &mut out);
    }
    for (i, (blocks, _)) in equations.singles.iter().enumerate() {
        let y = probe.vectors(&single[i], dims(&bases.single[i]));
        products(blocks, v.map(|v| &v.single_blocks[i]), &y, &x, &mut out);
        let slab = &equations.slabs[i];
        let values = Moving::new(&slab.values, v.map(|v| &v.slabs[i][..]));
        let (n, naux) = (blocks.n, slab.aux.len());
        put(
            &mut out,
            "slabs",
            values.times((n, naux), true, &y, (n, 2), false),
        );
    }
    out
}

/// Each block's product over K with `(k c|K)`, the virtual indices on `y`,
/// `n × 2`, and `j`'s, X being `x`, at rest.
fn products(blocks: &PairBlocks, v: Option<&PairBlocks>, y: &Moving, x: &[f64], out: &mut Kinds) {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let onto = |block: &Moving, others: usize| -> Moving {
        // [K, a, r] to [K, r], a column of y at a time.
        let mut all = Moving {
            x: Vec::new(),
            v: v.map(|_| Vec::new()),
        };
        for r in 0..others {
            let part = block.map(|b| b[naux * n * r..][..naux * n].to_vec());
            let part = part.times((naux, n), false, y, (n, 2), false);
            all.x.extend(part.x);
            if let (Some(all), Some(v)) = (&mut all.v, part.v) {
                all.extend(v);
            }
        }
        all
    };
    let of = |x: &[f64], v: Option<&[f64]>| Moving::new(x, v);
    let ov = onto(&of(&blocks.ov, v.map(|v| &v.ov[..])), no);
    let vo = onto(&of(&blocks.vo, v.map(|v| &v.vo[..])), 2);
    let vv = of(&blocks.vv, v.map(|v| &v.vv[..]));
    let vv = onto(&vv.times((naux * n, n), false, y, (n, 2), false), 2);
    let oo = of(&blocks.oo, v.map(|v| &v.oo[..]));
    let eo = of(&blocks.eo, v.map(|v| &v.eo[..]));
    let j = Moving {
        x: fitted_coulomb(blocks, x),
        v: v.map(|v| fitted_coulomb_tangent(blocks, v, x, &vec![0.0; x.len()])),
    };
    let columns = (naux, 2 * no);
    for (kind, b) in [
        ("ov·ov", &ov),
        ("vo·ov", &vo),
        ("vv·ov", &vv),
        ("oo·ov", &oo),
        ("eo·ov", &eo),
        ("j·ov", &j),
    ] {
        let dims = (naux, b.x.len() / naux);
        put(out, kind, b.times(dims, true, &ov, columns, false));
    }
}

/// Every kind's largest error over its largest element, printed and held to
/// [`BAR`]. `displaced` is [`frame_free`] at [`OFFSETS`].
fn compare(label: &str, analytic: &Kinds, displaced: &[Kinds; 4], h: f64) {
    let mut line = String::new();
    let mut worst = 0.0_f64;
    for (kind, of) in analytic {
        let want = difference(&displaced.each_ref().map(|f| f[kind].x.clone()), h);
        let got = of.v.as_ref().unwrap();
        assert_eq!(got.len(), want.len());
        let apart = got.iter().zip(&want);
        let apart = apart.fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        // What an input does not reach is zero on both sides.
        let scale = max_abs(got);
        let error = if scale == 0.0 { apart } else { apart / scale };
        line += &format!(" {kind} {error:.1e},");
        worst = worst.max(error);
    }
    println!("{label}: worst {worst:.1e};{line}");
    assert!(worst <= BAR, "{label}: {worst:e}, bar {BAR:e}:{line}");
}

fn paired(bar: &PairsAdjoint, v: &PairInputsTangent) -> f64 {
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

/// The Lagrangian's derivative along `v` with the strong pairs' t and λ held.
fn lagrangian(
    point: &residual::Point<'_>,
    stage: &PairStage,
    lambda: &Amplitudes,
    v: &PairStageTangent,
) -> f64 {
    let (equations, t) = (&stage.equations, &stage.solution.amplitudes);
    let bases = &equations.bases;
    let n = bases.n_lmo;
    // The weak pairs' equation is the stage's.
    let mut t_v = Amplitudes {
        t1: t.t1.iter().map(|t| vec![0.0; t.len()]).collect(),
        t2: t.t2.iter().map(|t| vec![0.0; t.len()]).collect(),
    };
    for (p, &[i, j]) in bases.pairs.iter().enumerate() {
        if !equations.strong[p] {
            let sum = |f: &[f64]| f[i + i * n] + f[j + j * n];
            let pnos_v = &v.pairs[p].spaces.pair.pnos;
            let shift = equations.fock_diagonal[i] + equations.fock_diagonal[j];
            let at = WeakPoint {
                energies: &stage.pairs[p].pno.pnos.energies,
                shift,
                fock_v: &pnos_v.fock,
                shift_v: sum(&v.lmo_fock),
            };
            t_v.t2[p] = at.amplitudes_tangent(&t.t2[p], &v.weak_exchange[p]);
        }
    }
    let r_v = point.residual_tangent(&t_v, Some(v.inputs())).unwrap();
    let mut sum = v.e_weak + v.delta_e_pno;
    for i in 0..n {
        sum += dot(&lambda.t1[i], &r_v.t1[i]);
    }
    let mut spaces_bar = SpacesAdjoint::zeros(bases);
    let mut unread = AmplitudesAdjoint::zeros(bases);
    for p in (0..bases.pairs.len()).filter(|&p| equations.strong[p]) {
        assert!(v.weak_exchange[p].is_empty());
        sum += dot(&lambda.t2[p], &r_v.t2[p]);
        let mut bar = BlocksAdjoint::of(&equations.pairs[p].0);
        let to = Some((&mut bar, &mut spaces_bar));
        pair_energy_adjoint(equations, p, t, &mut unread, to);
        sum += dot(&bar.ov, &v.blocks[p].ov);
    }
    let of_singles = spaces_bar.single_pair.iter();
    sum + of_singles
        .map(|(key, bar)| dot(bar, &v.overlaps.single_pair[key]))
        .sum::<f64>()
}

fn dimer(thresholds: &CcsdThresholds, check: impl Fn(&TestMolecule, &Point<'_>)) {
    let molecule = load("h2o_dimer").unwrap();
    let choices = capture(&molecule, thresholds).unwrap();
    check(&molecule, &Point::reference(&molecule, &choices).unwrap());
}

/// (a) and (b) along each seeded direction.
fn check_inputs(label: &str, thresholds: &CcsdThresholds) {
    dimer(thresholds, |_, point| {
        let kept = &point.choices.kept;
        assert!(kept.strong.contains(&true) && kept.strong.contains(&false));
        let orbital = point.orbital_stage().unwrap();
        let (inputs, like) = (&orbital.mp2.inputs, &orbital.like);
        let stage = point.pair_stage(inputs, like).unwrap();
        let t = &stage.solution.amplitudes;
        let multipliers = point.multipliers(&stage.equations, t).unwrap();
        let bar = point.pairs_adjoint(inputs, like, &stage, &multipliers);
        let bar = bar.unwrap();
        let at = residual::Point::new(&stage.equations, t);
        let probe = Probe {
            overlap: &inputs.paos.overlap,
            seed: 7,
        };
        let lmos = &orbital.mp2.localized.coefficients;
        for (input, mut v) in directions(point, inputs, like, lmos) {
            let tangent = pair_stage_tangent(kept, inputs, like, &stage, &v).unwrap();
            let want = paired(&bar, &v);
            let got = lagrangian(&at, &stage, &multipliers.lambda, &tangent);
            let error = ((got - want) / want).abs();
            println!("{label}, {input}: the pairing {want:.6e}, off by {error:.1e}");
            assert!(error <= PAIRING, "{label}, {input}: {error:e}");

            let h = step(input);
            let displaced = OFFSETS.map(|offset| {
                let (mut inputs, mut like) = (inputs.clone(), like.clone());
                let to = arrays(&mut inputs, &mut like).into_iter();
                for (x, v) in to.zip(arrays_v(&mut v)) {
                    let both = x.iter_mut().zip(v);
                    both.for_each(|(x, v)| *x += f64::from(offset) * h * *v);
                }
                frame_free(&point.unsolved(&inputs, &like).unwrap(), None, &probe)
            });
            let analytic = frame_free(&stage, Some(&tangent), &probe);
            compare(&format!("{label}, {input}"), &analytic, &displaced, h);
        }
    });
}

/// (a) along a displacement, each point its own SCF and orbital stage.
fn check_displacement(label: &str, thresholds: &CcsdThresholds) {
    dimer(thresholds, |molecule, point| {
        let kept = &point.choices.kept;
        let orbital = point.orbital_stage().unwrap();
        let (inputs, like) = (&orbital.mp2.inputs, &orbital.like);
        let along = direction(molecule, 6593);
        let probe = Probe {
            overlap: &inputs.paos.overlap,
            seed: 7,
        };
        let mut around = OFFSETS.map(|offset| {
            let away = moved(molecule, &along, f64::from(offset) * STEP);
            let stage = Point::new(&away, point.choices).and_then(|p| p.orbital_stage());
            let stage = stage.unwrap();
            (stage.mp2.inputs, stage.like)
        });
        let displaced = around
            .each_ref()
            .map(|(x, like)| frame_free(&point.unsolved(x, like).unwrap(), None, &probe));

        let mut v = still(inputs, like);
        let mut of = around.each_mut().map(|(x, like)| arrays(x, like));
        for (k, v) in arrays_v(&mut v).into_iter().enumerate() {
            let values = of.each_mut().map(|a| std::mem::take(a[k]));
            *v = difference(&values, STEP);
        }
        let of: Result<_> = point.unsolved(inputs, like).and_then(|stage| {
            let tangent = pair_stage_tangent(kept, inputs, like, &stage, &v)?;
            Ok(frame_free(&stage, Some(&tangent), &probe))
        });
        compare(label, &of.unwrap(), &displaced, STEP);
    });
}

#[test]
fn each_input_at_the_defaults() {
    check_inputs("defaults", &CcsdThresholds::default());
}

#[test]
fn each_input_with_dropped_pairs() {
    check_inputs("1e-3", &CcsdThresholds::with_pairs(1e-3));
}

#[test]
fn a_displacement_at_the_defaults() {
    check_displacement("defaults, moved", &CcsdThresholds::default());
}

#[test]
fn a_displacement_with_dropped_pairs() {
    check_displacement("1e-3, moved", &CcsdThresholds::with_pairs(1e-3));
}
