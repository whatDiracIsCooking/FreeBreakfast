//! `blocks`' tangents against four-point differences of `Source::blocks` and
//! of `ccsd_gradient::blocks`' reverse (#6578), on `common`'s seeded
//! integral sets, slabs and spaces with a metric of condition number 1e4:
//! every kept pair with an orbital and every LMO's singles space, each input
//! alone and all at once.
//!
//! What is compared has every K summed over: `Cᵀ C`, C the columns of the five
//! blocks and of j side by side, and the reverse's results, from the partials
//! of the seeded `½ ⟨G, Cᵀ C⟩` whose G is one of the inputs.
//!
//! **The bar**, [`DIFFERENCE_BAR`], 1e-7 of the largest element, at a step
//! of [`STEP`], 2.5e-3. In every input but the metric the functions are
//! polynomials, of degree seven at most when all move (`V̄`: two blocks and
//! G), along directions about twice the inputs' size: `4 h⁴ C(7, 5) 2⁵` over
//! the derivative's `7 · 2`, 8e-9 if every factor's change adds up. The
//! metric's direction has the norm of its smallest eigenvalue, so `V⁻¹`
//! changes by h of itself a step and errs by `4 h⁴` = 2e-10. Rounding is
//! `ε κ` = 2e-12 over the step, 1e-9.
//! M's derivative is symmetric to [`SYMMETRY_BAR`], 1e-10.

#[path = "../../ccsd_gradient/tests/common/mod.rs"]
mod common;

use common::{Arrays, BAR, PAIR_SIZES, System, max_abs, random, randomized, rng, symmetric};
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::dress::fitted_coulomb;
use fb_dlpno_ccsd::linalg::{add, eigh, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source, Space};
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_ccsd_gradient::adjoint::BlocksAdjoint;
use fb_dlpno_ccsd_gradient::blocks::{SourceAdjoint, blocks_adjoint, slab_adjoint};
use fb_dlpno_ccsd_hessian::blocks::{
    FittedSet, blocks_adjoint_tangent, blocks_tangent, fitted_coulomb_tangent,
    slab_adjoint_tangent, slab_tangent,
};
use fb_dlpno_mp2::local_fit::metric_block;
use fb_dlpno_mp2::transform::Slab;
use rand_xorshift::XorShiftRng;

const CONDITION: f64 = 1e4;
const STEP: f64 = 2.5e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SYMMETRY_BAR: f64 = 1e-10;
/// What a block left out must exceed.
const LEFT_OUT: f64 = 1e-3;

/// `U diag(λ) Uᵀ`, packed, U random orthogonal and λ log-spaced over [1/κ, 1].
fn metric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let (_, u) = eigh(&symmetric(rng, n, 1.0), n).unwrap();
    let mut scaled = u.clone();
    for (k, column) in scaled.chunks_exact_mut(n).enumerate() {
        let lambda = CONDITION.powf(-(k as f64) / (n - 1) as f64);
        column.iter_mut().for_each(|x| *x *= lambda);
    }
    let v = matmul(&scaled, (n, n), false, &u, (n, n), true);
    let lower = (0..n).flat_map(|k| (0..=k).map(move |l| k + n * l));
    lower.map(|at| v[at]).collect()
}

/// The four-point central difference of `value` at 0 in steps of `h`.
fn difference(h: f64, value: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let mut out = vec![0.0; value(0.0).len()];
    for (steps, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
        add(&mut out, weight / (12.0 * h), &value(steps * h));
    }
    out
}

/// The largest error of `tangent` over the largest element of `of`, within
/// `bar`.
fn held(label: &str, bar: f64, tangent: &[f64], of: &[f64]) -> f64 {
    let mut error = of.to_vec();
    add(&mut error, -1.0, tangent);
    assert!(max_abs(of) > 0.0, "{label}: nothing moves");
    let error = max_abs(&error) / max_abs(of);
    assert!(error <= bar, "{label}: off by {error:e}");
    error
}

/// What a set and its adjoint read, and a direction in it.
#[derive(Clone)]
struct Inputs {
    metric: Vec<f64>,
    slabs: Vec<Vec<f64>>,
    pao: Vec<Vec<f64>>,
    lmo: Vec<Vec<f64>>,
    q: Vec<f64>,
    /// The singles' Coulomb vector.
    x: Vec<f64>,
    /// G, symmetric, over the blocks' columns and j's.
    g: Vec<f64>,
}

const INPUTS: [&str; 7] = ["V", "(iμ̃|K)", "(μ̃ν̃|K)", "(ij|K)", "Q", "X", "B̄"];

impl Inputs {
    fn fields(&mut self) -> [Vec<&mut [f64]>; 7] {
        [
            self.metric.arrays_mut(),
            self.slabs.arrays_mut(),
            self.pao.arrays_mut(),
            self.lmo.arrays_mut(),
            self.q.arrays_mut(),
            self.x.arrays_mut(),
            self.g.arrays_mut(),
        ]
    }

    /// `self + h v`.
    fn moved(&self, h: f64, v: &Inputs) -> Inputs {
        let (mut out, mut v) = (self.clone(), v.clone());
        for (x, v) in out.fields().into_iter().zip(v.fields()) {
            for (x, v) in x.into_iter().zip(v) {
                add(x, h, v);
            }
        }
        out
    }

    /// The direction with the inputs not in `on` left still.
    fn only(&self, on: [bool; 7]) -> Inputs {
        let mut out = self.clone();
        for (field, on) in out.fields().into_iter().zip(on) {
            for x in field {
                if !on {
                    x.fill(0.0);
                }
            }
        }
        out
    }
}

fn shells(set: &LikePairs) -> Vec<Vec<f64>> {
    set.shells.iter().map(|s| s.values.clone()).collect()
}

fn with_shells(set: &LikePairs, values: &[Vec<f64>]) -> LikePairs {
    let mut out = set.clone();
    for (shell, values) in out.shells.iter_mut().zip(values) {
        shell.values.clone_from(values);
    }
    out
}

/// `run` with a source of `at`'s values over the system's lists.
fn with_source<T>(system: &System, at: &Inputs, run: impl FnOnce(&Source<'_>) -> T) -> T {
    let integrals = &system.integrals;
    let slab = |(s, values): (&Slab, &Vec<f64>)| Slab {
        values: values.clone(),
        ..s.clone()
    };
    let slabs: Vec<Slab> = integrals.slabs.iter().zip(&at.slabs).map(slab).collect();
    let like = PairIntegrals {
        pao: with_shells(&integrals.like.pao, &at.pao),
        lmo: with_shells(&integrals.like.lmo, &at.lmo),
    };
    run(&Source {
        metric: &at.metric,
        slabs: &slabs,
        like: &like,
    })
}

fn space_at(space: &Space, q: &[f64]) -> Space {
    Space {
        q: q.to_vec(),
        ..space.clone()
    }
}

/// C: the columns of the five blocks and j.
fn columns(blocks: &PairBlocks, j: &[f64]) -> Vec<f64> {
    [&blocks.arrays().concat()[..], j].concat()
}

/// `a` of C's columns, as the blocks' adjoint.
fn as_adjoint(blocks: &PairBlocks, a: &[f64]) -> BlocksAdjoint {
    let mut out = BlocksAdjoint::of(blocks);
    let mut rest = a;
    let mut take = |to: &mut [f64]| {
        let (first, after) = rest.split_at(to.len());
        to.copy_from_slice(first);
        rest = after;
    };
    out.arrays_mut().into_iter().for_each(&mut take);
    take(&mut out.coulomb);
    out
}

const OUTPUTS: [&str; 5] = ["V̄", "slabs", "(μ̃ν̃|K)", "(ij|K)", "Q̄"];

fn outputs(out: &SourceAdjoint, q_bar: &[f64]) -> [Vec<f64>; 5] {
    [
        out.fit.metric.clone(),
        out.fit.slabs.concat(),
        shells(&out.like.pao).concat(),
        shells(&out.like.lmo).concat(),
        q_bar.to_vec(),
    ]
}

/// The set of `lists` in `space` at `at`: its blocks and j's columns, and the
/// reverse's outputs.
fn point(
    system: &System,
    lists: &PairBlocks,
    space: &Space,
    at: &Inputs,
) -> (Vec<f64>, [Vec<f64>; 5]) {
    let space = space_at(space, &at.q);
    with_source(system, at, |source| {
        let PairBlocks { pair, occ, aux, .. } = lists;
        let blocks = source.blocks(*pair, &space, occ, aux).unwrap();
        let c = columns(&blocks, &fitted_coulomb(&blocks, &at.x));
        let (nk, n) = (blocks.naux(), c.len() / blocks.naux());
        let b_bar = matmul(&c, (nk, n), false, &at.g, (n, n), false);
        let b_bar = as_adjoint(&blocks, &b_bar);
        let mut out = SourceAdjoint::zeros(source);
        let mut q_bar = vec![0.0; at.q.len()];
        let _ = blocks_adjoint(source, &space, &blocks, &at.x, &b_bar, &mut out, &mut q_bar);
        let gram = matmul(&c, (nk, n), true, &c, (nk, n), false);
        (gram, outputs(&out, &q_bar))
    })
}

/// Both tangents along `v`: `(Cᵀ C)^v`, the reverse's outputs, and M's
/// asymmetry with nothing and with each of the six adjoints left out.
fn tangents(
    system: &System,
    lists: &PairBlocks,
    space: &Space,
    at: &Inputs,
    v: &Inputs,
) -> (Vec<f64>, [Vec<f64>; 5], Vec<f64>) {
    with_source(system, at, |source| {
        with_source(system, v, |source_v| {
            let PairBlocks { pair, occ, aux, .. } = lists;
            let blocks = source.blocks(*pair, space, occ, aux).unwrap();
            let blocks_v = blocks_tangent(source, source_v, space, &v.q, &blocks);
            let nk = blocks.naux();

            // L^v is a derivative of the factor: L^v Lᵀ + L L^vᵀ = V^v.
            let k2 = (nk, nk);
            let mut v_v = matmul(&blocks_v.metric, k2, false, &blocks.metric, k2, true);
            let half = v_v.clone();
            add(&mut v_v, 1.0, &transposed(&half, k2));
            let of = metric_block(&v.metric, aux);
            add(&mut v_v, -1.0, &of);
            assert!(max_abs(&v_v) <= 1e-12 * max_abs(&of));

            let j = fitted_coulomb(&blocks, &at.x);
            let j_v = fitted_coulomb_tangent(&blocks, &blocks_v, &at.x, &v.x);
            let (c, c_v) = (columns(&blocks, &j), columns(&blocks_v, &j_v));
            let n = c.len() / nk;
            let (d, square) = ((nk, n), (n, n));
            let mut gram_v = matmul(&c_v, d, true, &c, d, false);
            let half = gram_v.clone();
            add(&mut gram_v, 1.0, &transposed(&half, square));

            let bar = matmul(&c, d, false, &at.g, square, false);
            let mut bar_v = matmul(&c_v, d, false, &at.g, square, false);
            add(&mut bar_v, 1.0, &matmul(&c, d, false, &v.g, square, false));
            let set = |source, q, blocks, x| FittedSet {
                source,
                q,
                blocks,
                x,
            };
            let mut results = (0..7).map(|left_out| {
                let bars = [&bar, &bar_v].map(|bar| {
                    let mut bar = as_adjoint(&blocks, bar);
                    match left_out {
                        0 => {}
                        6 => bar.coulomb.fill(0.0),
                        of => bar.arrays_mut()[of - 1].fill(0.0),
                    }
                    bar
                });
                let mut out_v = SourceAdjoint::zeros(source);
                let mut q_bar_v = vec![0.0; at.q.len()];
                let skew = blocks_adjoint_tangent(
                    space,
                    &set(*source, &at.q, &blocks, &at.x),
                    &set(*source_v, &v.q, &blocks_v, &v.x),
                    [&bars[0], &bars[1]],
                    &mut out_v,
                    &mut q_bar_v,
                );
                (outputs(&out_v, &q_bar_v), skew)
            });
            let (out_v, skew) = results.next().unwrap();
            let skews = [skew].into_iter().chain(results.map(|r| r.1)).collect();
            (gram_v, out_v, skews)
        })
    })
}

#[test]
fn every_input_of_a_set() {
    let system = System::new(6578);
    let (equations, integrals) = (&system.equations, &system.integrals);
    let rng = &mut rng(65780);
    let naux = integrals.aux.n_cols();
    let bases = &equations.bases;
    let pairs = (0..PAIR_SIZES.len()).filter(|&p| PAIR_SIZES[p] > 0);
    let sets = pairs
        .map(|p| (format!("pair {p}"), &equations.pairs[p].0, &bases.pair[p]))
        .chain((0..bases.n_lmo).map(|i| {
            let blocks = &equations.singles[i].0;
            (format!("LMO {i}"), blocks, &bases.single[i])
        }));
    let (mut worst, mut worst_back) = ([0.0_f64; 8], [0.0_f64; 8]);
    let (mut most, mut least) = (0.0_f64, f64::INFINITY);
    let metric = metric(rng, naux);
    for (label, lists, space) in sets {
        let columns = lists.arrays().iter().map(|b| b.len()).sum::<usize>() / lists.naux() + 1;
        let at = Inputs {
            metric: metric.clone(),
            slabs: integrals.slabs.iter().map(|s| s.values.clone()).collect(),
            pao: shells(&integrals.like.pao),
            lmo: shells(&integrals.like.lmo),
            q: space.q.clone(),
            x: random(rng, naux, 0.5),
            g: symmetric(rng, columns, 1.0),
        };
        let mut v = Inputs {
            metric: random(rng, metric.len(), 1.0),
            slabs: randomized(rng, &at.slabs, 1.0),
            pao: randomized(rng, &at.pao, 1.0),
            lmo: randomized(rng, &at.lmo, 1.0),
            q: randomized(rng, &at.q, 1.0),
            x: randomized(rng, &at.x, 1.0),
            g: symmetric(rng, columns, 1.0),
        };
        let squares = v.metric.iter().map(|x| 2.0 * x * x).sum::<f64>();
        let diagonal = (0..naux).map(|k| v.metric[lower_index(k, k)].powi(2));
        let size = (squares - diagonal.sum::<f64>()).sqrt();
        v.metric.iter_mut().for_each(|x| *x /= CONDITION * size);

        for input in 0..8 {
            let on = std::array::from_fn(|x| input == 7 || x == input);
            let v = v.only(on);
            let label = format!("{label}, {}", INPUTS.get(input).unwrap_or(&"all"));
            let (gram_v, out_v, skews) = tangents(&system, lists, space, &at, &v);
            let along = |h: f64| point(&system, lists, space, &at.moved(h, &v));
            if input < 6 || input == 7 {
                let of = difference(STEP, |h| along(h).0);
                worst[input] = worst[input].max(held(&label, DIFFERENCE_BAR, &gram_v, &of));
            } else {
                assert!(max_abs(&gram_v) == 0.0);
            }
            for (output, out_v) in out_v.iter().enumerate() {
                let label = format!("{label}, {}", OUTPUTS[output]);
                let of = difference(STEP, |h| along(h).1[output].clone());
                let error = held(&label, DIFFERENCE_BAR, out_v, &of);
                worst_back[input] = worst_back[input].max(error);
            }
            assert!(skews[0] <= SYMMETRY_BAR, "{label}: {:e}", skews[0]);
            most = most.max(skews[0]);
            if input == 7 {
                for (at, &skew) in skews.iter().enumerate().skip(1) {
                    assert!(skew > LEFT_OUT, "{label}, {at} left out: {skew:e}");
                    least = least.min(skew);
                }
            }
        }
    }
    println!("all: {INPUTS:?} and together, Cᵀ C {worst:?}");
    println!("all: the reverse {worst_back:?}");
    println!("all: M^v's asymmetry {most:.1e}, a block left out {least:.1e}");
}

/// An LMO's slab in a space, a polynomial of degree two both ways.
#[test]
fn an_lmos_slab_in_a_space() {
    let system = System::new(65781);
    let rng = &mut rng(65782);
    let (integrals, bases) = (&system.integrals, &system.equations.bases);
    let mut worst = [0.0_f64; 3];
    for i in 0..bases.n_lmo {
        for space in bases.pair.iter().chain(&bases.single) {
            if space.is_empty() {
                continue;
            }
            let slab = &integrals.slabs[i];
            let len = space.len() * slab.aux.len();
            let bar = [0.5, 1.0].map(|scale| random(rng, len, scale));
            let slab_v = random(rng, slab.values.len(), 1.0);
            let q_v = random(rng, space.q.len(), 1.0);
            for input in 0..4 {
                let [s, q, b] = [0, 1, 2].map(|x| f64::from(input == 3 || input == x));
                let label = format!("LMO {i}, input {input}");
                let scaled = |x: &[f64], by: f64| x.iter().map(|x| by * x).collect::<Vec<_>>();
                let moved = |x: &[f64], h: f64, v: &[f64]| {
                    let mut out = x.to_vec();
                    add(&mut out, h, v);
                    out
                };
                let slabs = |values: Vec<f64>| {
                    let mut out = integrals.slabs.clone();
                    out[i].values = values;
                    out
                };
                let source = integrals.source();
                let slabs_v = slabs(scaled(&slab_v, s));
                let source_v = Source {
                    slabs: &slabs_v,
                    ..source
                };
                let (q_v, bar_v) = (scaled(&q_v, q), scaled(&bar[1], b));
                let along = |h: f64| {
                    let slabs = slabs(moved(&slab.values, s * h, &slab_v));
                    let source = Source {
                        slabs: &slabs,
                        ..source
                    };
                    let space = space_at(space, &moved(&space.q, h, &q_v));
                    let bar = moved(&bar[0], h, &bar_v);
                    let mut out = vec![0.0; slab.values.len()];
                    let mut q_bar = vec![0.0; space.q.len()];
                    slab_adjoint(&source, i, &space, &bar, &mut out, &mut q_bar);
                    [source.slab(i, &space).1, out, q_bar]
                };
                let mut out_v = vec![0.0; slab.values.len()];
                let mut q_bar_v = vec![0.0; space.q.len()];
                let bars = [&bar[0][..], &bar_v];
                slab_adjoint_tangent(
                    &source,
                    &source_v,
                    i,
                    space,
                    &q_v,
                    bars,
                    &mut out_v,
                    &mut q_bar_v,
                );
                let values_v = slab_tangent(&source, &source_v, i, space, &q_v);
                for (at, tangent) in [values_v, out_v, q_bar_v].iter().enumerate() {
                    let of = difference(common::STEP, |h| along(h)[at].clone());
                    // The values do not read v̄, nor the slab's adjoint the
                    // slab, nor Q̄ the orbitals.
                    if input == [2, 0, 1][at] {
                        assert!(max_abs(tangent) == 0.0 && max_abs(&of) <= 1e-13, "{label}");
                        continue;
                    }
                    worst[at] = worst[at].max(held(&label, BAR, tangent, &of));
                }
            }
        }
    }
    println!("all: the values, the slab, Q̄ {worst:?}");
}
