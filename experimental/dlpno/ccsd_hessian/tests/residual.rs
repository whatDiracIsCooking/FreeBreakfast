//! `residual`'s tangents against four-point differences of
//! `Equations::residual` and of `ccsd_gradient::residual::Point::adjoint`
//! (#6590), at seeded random amplitudes and multipliers: nothing is solved.
//!
//! - **Input by input**, on `common`'s system, h2o and h2o_dimer: t, λ, the
//!   blocks, each set's Cholesky factor, the overlaps of each kind, the Fock
//!   blocks, `F_ij` and the slabs, each an array moved by itself, then all at
//!   once. A factor moved by a lower triangle has no frame, so every array
//!   is compared, the undressed sets' adjoints among them.
//! - **Through the fit**, on `common`'s system: the integral sets, the metric,
//!   the spaces, `S̃`, `F̃` and `F_ij` moved, `InputsTangent` made by `blocks`
//!   and `spaces` in the symmetric K frame, and what the sink is given taken
//!   on by `blocks_adjoint_tangent`. Everything compared there is free of the
//!   frame.
//!
//! **The bar**, [`BAR`], is the issue's, 1e-7 of the largest element of the
//! array, at a step of [`STEP`], 2.5e-3, along directions of the inputs'
//! size. Every input but a factor enters as a polynomial, exact in the
//! stencil up to degree four alone, and of degree twelve at most together:
//! `4 h⁴ C(12, 5) / 12`, 1e-8, if every factor's change adds up. A factor's
//! direction is [`factor_direction`]'s, `4 h⁴` = 2e-10. Rounding is some
//! 1e-14 of the value over the step.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;

use std::time::Instant;

use common::{
    Arrays, Integrals, System, dot, max_abs, overlaps, random, randomized, rng, symmetric,
    with_overlaps,
};
use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source, Space};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::transform_vv;
use fb_dlpno_ccsd_gradient::adjoint::{BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::blocks::{SourceAdjoint, blocks_adjoint};
use fb_dlpno_ccsd_gradient::residual::{Point as Gradient, ResidualAdjoint, Set};
use fb_dlpno_ccsd_gradient::spaces::OrbitalsAdjoint;
use fb_dlpno_ccsd_hessian::blocks::{
    FittedSet, blocks_adjoint_tangent, blocks_tangent, slab_tangent,
};
use fb_dlpno_ccsd_hessian::residual::{InputsTangent, Point};
use fb_dlpno_ccsd_hessian::spaces::overlaps_tangent;
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2::{energy, molecules};
use rand_xorshift::XorShiftRng;

const STEP: f64 = 2.5e-3;
const BAR: f64 = 1e-7;

/// Named arrays, each compared against its own largest element.
type Outputs = Vec<(&'static str, Vec<f64>)>;

/// The four-point central difference of `value` at 0.
fn difference(value: impl Fn(f64) -> Outputs) -> Outputs {
    let mut out: Outputs = Vec::new();
    for (steps, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
        let at = value(steps * STEP);
        if out.is_empty() {
            out = at.iter().map(|(n, x)| (*n, vec![0.0; x.len()])).collect();
        }
        for ((_, out), (_, x)) in out.iter_mut().zip(&at) {
            add(out, weight / (12.0 * STEP), x);
        }
    }
    out
}

/// The largest error of `tangent`, within [`BAR`]. An array whose difference
/// is rounding of its `value` over the step does not move, and neither does
/// its tangent.
fn compare(label: &str, value: &Outputs, tangent: &Outputs, difference: &Outputs) -> f64 {
    let mut worst = 0.0_f64;
    assert_eq!([tangent.len(), difference.len()], [value.len(); 2]);
    for ((name, value), ((_, a), (_, b))) in value.iter().zip(tangent.iter().zip(difference)) {
        let still = 1e-10 * max_abs(value);
        if max_abs(b) <= still {
            assert!(max_abs(a) <= still, "{label}, {name}: moves");
            continue;
        }
        let mut off = a.clone();
        add(&mut off, -1.0, b);
        let error = max_abs(&off) / max_abs(b);
        assert!(error <= BAR, "{label}, {name}: off by {error:e}");
        worst = worst.max(error);
    }
    worst
}

fn residual_outputs(r: &Amplitudes) -> Outputs {
    vec![("R_i", r.t1.concat()), ("R_ij", r.t2.concat())]
}

/// All but the sets'.
fn adjoint_outputs(bar: &ResidualAdjoint) -> Outputs {
    let values =
        |x: &std::collections::BTreeMap<_, Vec<f64>>| x.values().flatten().copied().collect();
    vec![
        ("t̄_i", bar.amplitudes.t1.concat()),
        ("t̄_ij", bar.amplitudes.t2.concat()),
        ("S̄, pair to pair", values(&bar.spaces.pair_pair)),
        ("S̄, single to pair", values(&bar.spaces.single_pair)),
        ("S̄, single to single", values(&bar.spaces.single_single)),
        ("f̄, pairs", bar.spaces.pair_fock.concat()),
        ("f̄, singles", bar.spaces.single_fock.concat()),
        ("F̄_ij", bar.lmo_fock.clone()),
        ("slabs", bar.slabs.concat()),
    ]
}

/// The sets' undressed adjoints, the pairs' and the LMOs', B̄ and j̄ apart.
fn with_sets(mut out: Outputs, states: Vec<Vec<(Set, BlocksAdjoint)>>) -> Outputs {
    let mut sets: Vec<_> = states.into_iter().flatten().collect();
    sets.sort_by_key(|x| x.0);
    let mut all = [(); 4].map(|()| Vec::new());
    for (set, bar) in &sets {
        let at = if matches!(set, Set::Pair(_)) { 0 } else { 2 };
        all[at].extend(bar.arrays().concat());
        all[at + 1].extend_from_slice(&bar.coulomb);
    }
    let names = ["B̄, pairs", "j̄, pairs", "B̄, singles", "j̄, singles"];
    out.extend(names.into_iter().zip(all));
    out
}

/// A point, or a direction from one: the residual's inputs, t and λ.
#[derive(Clone)]
struct Inputs {
    t: Amplitudes,
    lambda: Amplitudes,
    pairs: Vec<PairBlocks>,
    singles: Vec<PairBlocks>,
    spaces: SpacesAdjoint,
    lmo_fock: Vec<f64>,
    slabs: Vec<Vec<f64>>,
}

const KINDS: [&str; 14] = [
    "t_i",
    "t_ij, strong",
    "t_ij, weak",
    "λ",
    "B, pairs",
    "B, singles",
    "L",
    "S, pair to pair",
    "S, single to pair",
    "S, single to single",
    "f",
    "F_ij",
    "slabs",
    "all",
];

impl Inputs {
    /// A direction of the size `scale`.
    fn direction(rng: &mut XorShiftRng, eq: &Equations, scale: f64) -> Inputs {
        let sets = |rng: &mut XorShiftRng, of: &[(_, _)]| -> Vec<PairBlocks> {
            let one = |(blocks, _): &(PairBlocks, _)| {
                let mut v = randomized(rng, blocks, scale);
                v.metric = factor_direction(rng, blocks);
                v
            };
            of.iter().map(one).collect()
        };
        let mut spaces = randomized(rng, &SpacesAdjoint::zeros(&eq.bases), scale);
        for f in spaces.pair_fock.iter_mut().chain(&mut spaces.single_fock) {
            *f = symmetric(rng, f.len().isqrt(), scale);
        }
        let slabs = eq.slabs.iter().map(|s| random(rng, s.values.len(), scale));
        Inputs {
            slabs: slabs.collect(),
            t: amplitudes(rng, eq, scale),
            lambda: multipliers(rng, eq),
            pairs: sets(rng, &eq.pairs),
            singles: sets(rng, &eq.singles),
            spaces,
            lmo_fock: random(rng, eq.bases.n_lmo.pow(2), scale),
        }
    }

    /// The direction with everything but `kind` at rest.
    fn only(&self, eq: &Equations, kind: &str) -> Inputs {
        let mut out = self.clone();
        let on = |of: &str| kind == "all" || kind == of;
        let rest = |on: bool, x: Vec<&mut [f64]>| {
            if !on {
                x.into_iter().for_each(|x| x.fill(0.0));
            }
        };
        rest(on("t_i"), out.t.t1.arrays_mut());
        for (x, &strong) in out.t.t2.iter_mut().zip(&eq.strong) {
            let kind = if strong { "t_ij, strong" } else { "t_ij, weak" };
            rest(on(kind), vec![x]);
        }
        rest(on("λ"), out.lambda.arrays_mut());
        rest(on("B, pairs"), out.pairs.arrays_mut());
        rest(on("B, singles"), out.singles.arrays_mut());
        for blocks in out.pairs.iter_mut().chain(&mut out.singles) {
            rest(on("L"), vec![&mut blocks.metric]);
        }
        let s = &mut out.spaces;
        for (kind, map) in [
            ("S, pair to pair", &mut s.pair_pair),
            ("S, single to pair", &mut s.single_pair),
            ("S, single to single", &mut s.single_single),
        ] {
            rest(on(kind), map.values_mut().map(Vec::as_mut_slice).collect());
        }
        rest(on("f"), s.pair_fock.arrays_mut());
        rest(on("f"), s.single_fock.arrays_mut());
        rest(on("F_ij"), vec![&mut out.lmo_fock]);
        rest(on("slabs"), out.slabs.arrays_mut());
        out
    }

    fn tangent(&self) -> InputsTangent<'_> {
        InputsTangent {
            pairs: &self.pairs,
            singles: &self.singles,
            spaces: &self.spaces,
            lmo_fock: &self.lmo_fock,
            slabs: &self.slabs,
        }
    }

    /// The equations moved by h along the direction.
    fn moved(&self, eq: &Equations, h: f64) -> Equations {
        let mut spaces = overlaps(eq);
        for (x, v) in spaces.arrays_mut().into_iter().zip(self.spaces.arrays()) {
            add(x, h, v);
        }
        let mut out = with_overlaps(eq, &spaces);
        let sets = out.pairs.iter_mut().chain(&mut out.singles);
        for ((blocks, fock), v) in sets.zip(self.pairs.iter().chain(&self.singles)) {
            for (x, v) in blocks.arrays_mut().into_iter().zip(v.arrays()) {
                add(x, h, v);
            }
            add(&mut blocks.metric, h, &v.metric);
            let ends = fock.oo.chunks_exact_mut(blocks.occ.len());
            for (&e, x) in blocks.pair.iter().zip(ends) {
                for (&k, x) in blocks.occ.iter().zip(x) {
                    *x += h * self.lmo_fock[k + eq.bases.n_lmo * e];
                }
            }
        }
        for (slab, v) in out.slabs.iter_mut().zip(&self.slabs) {
            add(&mut slab.values, h, v);
        }
        out
    }
}

fn moved(x: &Amplitudes, h: f64, v: &Amplitudes) -> Amplitudes {
    let mut out = x.clone();
    for (x, v) in out.arrays_mut().into_iter().zip(v.arrays()) {
        add(x, h, v);
    }
    out
}

/// `L N`, N a random lower triangle of norm about 1: `L⁻¹` then moves by
/// `(1 + h N)⁻¹`, whatever the condition of L.
fn factor_direction(rng: &mut XorShiftRng, blocks: &PairBlocks) -> Vec<f64> {
    let nk = blocks.naux();
    let mut n = random(rng, nk * nk, 1.0 / (nk as f64).sqrt());
    for (column, x) in n.chunks_exact_mut(nk).enumerate() {
        x[..column].fill(0.0);
    }
    // The factor is the lower triangle: above it is not read.
    let mut l = blocks.metric.clone();
    for (column, x) in l.chunks_exact_mut(nk).enumerate() {
        x[..column].fill(0.0);
    }
    matmul(&l, (nk, nk), false, &n, (nk, nk), false)
}

/// Seeded amplitudes, a diagonal pair's symmetric.
fn amplitudes(rng: &mut XorShiftRng, eq: &Equations, scale: f64) -> Amplitudes {
    let bases = &eq.bases;
    let singles = bases.single.iter().map(|s| random(rng, s.len(), scale));
    let t1 = singles.collect();
    let doubles = bases.pairs.iter().zip(&bases.pair).map(|([i, j], s)| {
        if i == j {
            symmetric(rng, s.len(), scale)
        } else {
            random(rng, s.len().pow(2), scale)
        }
    });
    Amplitudes {
        t1,
        t2: doubles.collect(),
    }
}

/// Seeded multipliers: the residual's shape, a weak pair's empty.
fn multipliers(rng: &mut XorShiftRng, eq: &Equations) -> Amplitudes {
    let mut out = amplitudes(rng, eq, 1.0);
    for (x, _) in out.t2.iter_mut().zip(&eq.strong).filter(|x| !x.1) {
        x.clear();
    }
    out
}

/// `ccsd_gradient`'s reverse pass, every adjoint of it.
fn whole(eq: &Equations, t: &Amplitudes, lambda: &Amplitudes) -> Outputs {
    let keep = |to: &mut Vec<_>, set, bar, _: &[f64]| to.push((set, bar));
    let (bar, sets) = Gradient::new(eq, t)
        .adjoint(lambda, Vec::new, keep)
        .unwrap();
    with_sets(adjoint_outputs(&bar), sets)
}

/// Every input alone and all together, both ways. The largest error of each
/// way is returned.
fn check(label: &str, eq: &Equations, seed: u64, scale: f64) -> [f64; 2] {
    let rng = &mut rng(seed);
    let (t, lambda) = (amplitudes(rng, eq, scale), multipliers(rng, eq));
    let v = Inputs::direction(rng, eq, scale);
    let r = residual_outputs(&eq.residual(&t));
    let bar = whole(eq, &t, &lambda);

    let mut times = vec![Instant::now()];
    let _ = eq.residual(&t);
    times.push(Instant::now());
    let point = Point::new(eq, &t);
    times.push(Instant::now());
    let reverse = point.reverse(&lambda).unwrap();
    times.push(Instant::now());
    let times: Vec<_> = times.windows(2).map(|t| t[1] - t[0]).collect();
    println!("{label}: the residual, the point, its reverse pass {times:.2?}");
    // The reverse pass that a point keeps is the gradient's.
    let kept = adjoint_outputs(reverse.value());
    for ((name, x), (_, y)) in kept.iter().zip(&bar) {
        let mut off = x.clone();
        add(&mut off, -1.0, y);
        assert!(max_abs(&off) <= 1e-13 * max_abs(y), "{label}, {name}");
    }

    let mut worst = [0.0_f64; 2];
    for kind in KINDS {
        let v = v.only(eq, kind);
        let nothing = v.t.arrays().iter().all(|x| max_abs(x) == 0.0);
        if kind == "t_ij, weak" && nothing {
            continue;
        }
        // Inputs and multipliers at rest are left out: J x, and (Jᵀ)^v λ.
        let inputs_v = (!kind.starts_with('t')).then(|| v.tangent());
        let lambda_v = matches!(kind, "λ" | "all").then_some(&v.lambda);

        let start = Instant::now();
        let r_v = point.residual_tangent(&v.t, inputs_v).unwrap();
        let forward = start.elapsed();
        let start = Instant::now();
        let along = point.along(&v.t, inputs_v);
        let keep = |to: &mut [Vec<_>; 2], set, [bar, bar_v]: [_; 2], _: [&[f64]; 2]| {
            to[0].push((set, bar));
            to[1].push((set, bar_v));
        };
        let state = || [Vec::new(), Vec::new()];
        let (bar_v, sets) = reverse
            .adjoint_tangent(&along, lambda_v, state, keep)
            .unwrap();
        let back = start.elapsed();
        let (at, sets_v) = sets.into_iter().map(|[at, v]| (at, v)).unzip();
        for ((name, x), (_, y)) in with_sets(Vec::new(), at).iter().zip(&bar[9..]) {
            let mut off = x.clone();
            add(&mut off, -1.0, y);
            assert!(max_abs(&off) <= 1e-13 * max_abs(y), "{label}, {name}");
        }
        // The solves' path is the whole one's.
        let alone = reverse.transpose_tangent(&along, lambda_v).unwrap();
        for (x, y) in alone.arrays().iter().zip(bar_v.amplitudes.arrays()) {
            let mut off = x.to_vec();
            add(&mut off, -1.0, y);
            assert!(max_abs(&off) <= 1e-13 * max_abs(y), "{label}, {kind}");
        }

        let of_r = difference(|h| {
            let t = moved(&t, h, &v.t);
            residual_outputs(&v.moved(eq, h).residual(&t))
        });
        let of_bar = difference(|h| {
            let (t, lambda) = (moved(&t, h, &v.t), moved(&lambda, h, &v.lambda));
            whole(&v.moved(eq, h), &t, &lambda)
        });
        let label = format!("{label}, {kind}");
        let bar_v = with_sets(adjoint_outputs(&bar_v), sets_v);
        let errors = [
            compare(&label, &r, &residual_outputs(&r_v), &of_r),
            compare(&label, &bar, &bar_v, &of_bar),
        ];
        println!(
            "{label}: R^v {:.1e}, reverse {:.1e} ({forward:.2?}, {back:.2?})",
            errors[0], errors[1]
        );
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
    }
    println!("all: {label} {:.1e}, reverse {:.1e}", worst[0], worst[1]);
    worst
}

/// A molecule's own equations at `thresholds`, no coupling skipped.
fn equations(molecule: &str, mut thresholds: CcsdThresholds) -> Equations {
    thresholds.mp2.f_cut = 0.0;
    let orbitals = energy::orbitals(&molecules::load(molecule).unwrap()).unwrap();
    let pairs = classify(&orbitals, &thresholds).unwrap();
    let like = transform_vv(&orbitals, &pairs.domains);
    Equations::new(&orbitals, &pairs, &like, &thresholds).unwrap()
}

/// `common`'s system: a pair missing, a weak pair of no orbital.
#[test]
fn a_seeded_system() {
    check("seeded", &System::new(6590).equations, 65900, 0.5);
}

/// Every pair strong, every space complete.
#[test]
fn water_at_zero_thresholds() {
    let eq = equations("h2o", CcsdThresholds::zero());
    assert!(eq.strong.iter().all(|&s| s));
    check("h2o", &eq, 65901, 0.05);
}

/// Strong and weak pairs mixed, truncated spaces.
#[test]
fn the_water_dimer_with_weak_pairs() {
    let eq = equations("h2o_dimer", CcsdThresholds::with_pairs(1e-3));
    let weak = eq.strong.iter().filter(|&&s| !s).count();
    assert!(weak > 0 && weak < eq.strong.len());
    check("h2o_dimer", &eq, 65902, 0.05);
}

/// Everything the seeded system's equations are made from.
#[derive(Clone)]
struct Raw {
    integrals: Integrals,
    paos: Paos,
    pair: Vec<Space>,
    single: Vec<Space>,
    t: Amplitudes,
    lambda: Amplitudes,
}

impl Raw {
    fn fields(&mut self) -> Vec<&mut [f64]> {
        let of = &mut self.integrals;
        let mut out: Vec<&mut [f64]> = vec![
            &mut of.metric,
            &mut of.lmo_fock,
            &mut self.paos.overlap,
            &mut self.paos.fock,
        ];
        out.extend(of.slabs.iter_mut().map(|s| &mut s.values[..]));
        for set in [&mut of.like.pao, &mut of.like.lmo] {
            out.extend(set.shells.iter_mut().map(|s| &mut s.values[..]));
        }
        let spaces = self.pair.iter_mut().chain(&mut self.single);
        out.extend(spaces.map(|s| &mut s.q[..]));
        out.extend(self.t.arrays_mut());
        out.extend(self.lambda.arrays_mut());
        out
    }

    fn moved(&self, h: f64, v: &Raw) -> Raw {
        let (mut out, mut v) = (self.clone(), v.clone());
        for (x, v) in out.fields().into_iter().zip(v.fields()) {
            add(x, h, v);
        }
        out
    }

    fn equations(&self) -> Equations {
        self.integrals
            .equations(&self.paos, &self.pair, &self.single)
    }
}

/// The unfitted sums of one task.
type Unfitted = (SourceAdjoint, OrbitalsAdjoint);

fn unfitted_outputs(mut out: Outputs, states: Vec<Unfitted>) -> Outputs {
    let mut all = [(); 5].map(|()| Vec::new());
    for (source, q) in states {
        let shells = |x: &fb_dlpno_ccsd::transform_vv::LikePairs| -> Vec<f64> {
            x.shells.iter().flat_map(|s| s.values.clone()).collect()
        };
        let of = [
            source.fit.metric.clone(),
            source.fit.slabs.concat(),
            shells(&source.like.pao),
            shells(&source.like.lmo),
            [q.pair.concat(), q.single.concat()].concat(),
        ];
        for (all, of) in all.iter_mut().zip(of) {
            all.resize(of.len(), 0.0);
            add(all, 1.0, &of);
        }
    }
    let names = ["V̄", "(iμ̃|K)‾", "(μ̃ν̃|K)‾", "(ij|K)‾", "Q̄"];
    out.extend(names.into_iter().zip(all));
    out
}

/// The residual's inputs from the integrals and the orbitals: `R^v`, and the
/// reverse to the integrals, whatever turn the K frames take.
#[test]
fn through_the_fit() {
    let system = System::new(65903);
    let rng = &mut rng(65904);
    let eq = &system.equations;
    let bases = &eq.bases;
    let at = Raw {
        integrals: system.integrals.clone(),
        paos: system.paos.clone(),
        pair: bases.pair.clone(),
        single: bases.single.clone(),
        t: system.amplitudes.clone(),
        lambda: multipliers(rng, eq),
    };
    let mut v = at.clone();
    for x in v.fields() {
        x.fill_with(|| random(rng, 1, 0.3)[0]);
    }
    let nao = at.paos.nao;
    v.paos.overlap = symmetric(rng, nao, 0.1);
    v.paos.fock = symmetric(rng, nao, 0.1);
    v.t = amplitudes(rng, eq, 0.3);
    v.lambda = multipliers(rng, eq);

    let (source, source_v) = (at.integrals.source(), v.integrals.source());
    let orbitals = |of: &[Space]| of.iter().map(|s| s.q.clone()).collect::<Vec<_>>();
    let q_v = OrbitalsAdjoint {
        pair: orbitals(&v.pair),
        single: orbitals(&v.single),
    };
    let fitted = |sets: &[(PairBlocks, _)], spaces: &[Space], q_v: &[Vec<f64>]| {
        let sets = sets.iter().zip(spaces).zip(q_v);
        sets.map(|((set, space), q_v)| blocks_tangent(&source, &source_v, space, q_v, &set.0))
            .collect::<Vec<_>>()
    };
    let pairs = fitted(&eq.pairs, &bases.pair, &q_v.pair);
    let singles = fitted(&eq.singles, &bases.single, &q_v.single);
    let spaces = overlaps_tangent(bases, &at.paos, &q_v, [&v.paos.overlap, &v.paos.fock]);
    let slab = |i: usize| slab_tangent(&source, &source_v, i, &bases.single[i], &q_v.single[i]);
    let slabs: Vec<Vec<f64>> = (0..bases.n_lmo).map(slab).collect();
    let inputs_v = InputsTangent {
        pairs: &pairs,
        singles: &singles,
        spaces: &spaces,
        lmo_fock: &v.integrals.lmo_fock,
        slabs: &slabs,
    };

    // Everything backwards, the sets through the fit.
    let back = |raw: &Raw| {
        let eq = raw.equations();
        let source: Source<'_> = raw.integrals.source();
        let state = || {
            (
                SourceAdjoint::zeros(&source),
                OrbitalsAdjoint::zeros(&eq.bases),
            )
        };
        let sink = |out: &mut Unfitted, set, bar: BlocksAdjoint, x: &[f64]| {
            let (space, blocks, q_bar) = match set {
                Set::Pair(p) => (&eq.bases.pair[p], &eq.pairs[p].0, &mut out.1.pair[p]),
                Set::Single(i) => (&eq.bases.single[i], &eq.singles[i].0, &mut out.1.single[i]),
            };
            let _ = blocks_adjoint(&source, space, blocks, x, &bar, &mut out.0, q_bar);
        };
        let point = Gradient::new(&eq, &raw.t);
        let (bar, states) = point.adjoint(&raw.lambda, state, sink).unwrap();
        unfitted_outputs(adjoint_outputs(&bar), states)
    };
    let forward = |raw: &Raw| residual_outputs(&raw.equations().residual(&raw.t));

    let point = Point::new(eq, &at.t);
    let r_v = point.residual_tangent(&v.t, Some(inputs_v)).unwrap();
    let of_r = difference(|h| forward(&at.moved(h, &v)));
    let error = compare("R", &forward(&at), &residual_outputs(&r_v), &of_r);

    let state = || (SourceAdjoint::zeros(&source), OrbitalsAdjoint::zeros(bases));
    let sink = |out: &mut Unfitted, set, bars: [BlocksAdjoint; 2], x: [&[f64]; 2]| {
        let (space, blocks, blocks_v, q_v, q_bar) = match set {
            Set::Pair(p) => {
                let blocks = (&eq.pairs[p].0, &pairs[p]);
                (
                    &bases.pair[p],
                    blocks.0,
                    blocks.1,
                    &q_v.pair[p],
                    &mut out.1.pair[p],
                )
            }
            Set::Single(i) => {
                let blocks = (&eq.singles[i].0, &singles[i]);
                (
                    &bases.single[i],
                    blocks.0,
                    blocks.1,
                    &q_v.single[i],
                    &mut out.1.single[i],
                )
            }
        };
        let (source, q, x_v) = (source, &space.q[..], x[1]);
        let at = FittedSet {
            source,
            q,
            blocks,
            x: x[0],
        };
        let at_v = FittedSet {
            source: source_v,
            q: q_v,
            blocks: blocks_v,
            x: x_v,
        };
        let bars = bars.each_ref();
        let _ = blocks_adjoint_tangent(space, &at, &at_v, bars, &mut out.0, q_bar);
    };
    let along = point.along(&v.t, Some(inputs_v));
    let reverse = point.reverse(&at.lambda).unwrap();
    let (bar_v, states) = reverse
        .adjoint_tangent(&along, Some(&v.lambda), state, sink)
        .unwrap();
    let tangent = unfitted_outputs(adjoint_outputs(&bar_v), states);
    let of_bar = difference(|h| back(&at.moved(h, &v)));
    let error_back = compare("reverse", &back(&at), &tangent, &of_bar);
    println!("all: through the fit {error:.1e}, back {error_back:.1e}");
}

/// The two ways at one point: `⟨λ, J x⟩ = ⟨Jᵀ λ, x⟩`, and a rerun is the same
/// to the bit.
#[test]
fn the_two_ways_agree() {
    let system = System::new(65905);
    let (eq, rng) = (&system.equations, &mut rng(65906));
    let (x, lambda) = (amplitudes(rng, eq, 0.5), multipliers(rng, eq));
    let point = Point::new(eq, &system.amplitudes);
    let jx = point.residual_tangent(&x, None).unwrap();
    let reverse = point.reverse(&lambda).unwrap();
    let pairing = |x: &Amplitudes, y: &[&[f64]]| -> f64 {
        x.arrays().iter().zip(y).map(|(x, y)| dot(x, y)).sum()
    };
    let there = pairing(&jx, &lambda.arrays());
    let back = pairing(&x, &reverse.value().amplitudes.arrays());
    println!(
        "all: ⟨λ, J x⟩ {there:e}, off by {:.1e}",
        (there - back).abs()
    );
    assert!((there - back).abs() <= 1e-12 * there.abs());

    let again = point.residual_tangent(&x, None).unwrap();
    assert_eq!(again.arrays(), jx.arrays());
    let along = point.along(&x, None);
    let run = || reverse.transpose_tangent(&along, None).unwrap();
    assert_eq!(run(), run());
}

/// A skipped coupling has no tangent here.
#[test]
fn a_coupling_cutoff_is_refused() {
    let mut system = System::new(65907);
    system.equations.f_cut = 1e-5;
    let point = Point::new(&system.equations, &system.amplitudes);
    assert!(point.residual_tangent(&system.amplitudes, None).is_err());
    assert!(point.reverse(&system.amplitudes).is_err());
}
