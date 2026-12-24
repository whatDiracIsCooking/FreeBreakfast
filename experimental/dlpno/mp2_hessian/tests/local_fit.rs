//! A pair's exchange block and its adjoint to first order (#6101), on
//! `../mp2_gradient/tests/local_fit.rs`'s seeded draws: random slabs over
//! unsorted supersets of the pair's lists, a random metric of condition
//! number 1e6, one pair in four diagonal.
//!
//! Both functions against the central difference of the function each
//! differentiates, elementwise, the slabs moving alone, the metric alone,
//! `K̄` alone, and all at once. The bar, by the issue: [`BAR`], 1e-6 of the
//! tangent's largest element. In the slabs and `K̄` both functions are of
//! degree three at most, so the five-point difference is exact and is taken
//! at [`SLAB_STEP`] = 1. The metric moves by a hundredth of its smallest
//! eigenvalue, [`METRIC_STEP`], as that file has it; in the joint direction
//! the slabs and `K̄` move by a hundredth of themselves beside it, and the
//! difference truncates at 1e-8 (a two-point one at 1e-4).
//!
//! The pairing with the gradient's adjoint, [`PAIRING`], 1e-11 relative, is an
//! identity between two solves with the same factor.

use fb_core::primitives::lower_index;
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::local_fit::{Slab, exchange_block};
use fb_dlpno_mp2_gradient::local_fit::{FitAdjoint, exchange_block_adjoint};
use fb_dlpno_mp2_hessian::local_fit::PairFit;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const PAIRING: f64 = 1e-11;
const SLAB_STEP: f64 = 1.0;
const METRIC_STEP: f64 = 1e-2;
const CONDITION: f64 = 1e6;
const CASES: u64 = 40;
/// The global index sets: PAOs and aux functions.
const N_PAO: usize = 30;
const N_AUX: usize = 60;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// `Q diag(λ) Qᵀ`, Q random orthogonal and λ log-spaced over [1/κ, 1], as
/// its packed lower triangle.
fn metric(rng: &mut XorShiftRng) -> Vec<f64> {
    let n = N_AUX;
    let mut a = uniform(rng, n * n);
    for j in 0..n {
        for i in 0..j {
            a[i + j * n] = a[j + i * n];
        }
    }
    let (_, q) = eigh(&a, n).unwrap();
    let mut scaled = q.clone();
    for (k, column) in scaled.chunks_exact_mut(n).enumerate() {
        let lambda = CONDITION.powf(-(k as f64) / (n - 1) as f64);
        column.iter_mut().for_each(|x| *x *= lambda);
    }
    let v = matmul(&scaled, (n, n), false, &q, (n, n), true);
    let mut packed = vec![0.0; lower_index(n, 0)];
    for mu in 0..n {
        for nu in 0..=mu {
            packed[lower_index(mu, nu)] = v[mu + nu * n];
        }
    }
    packed
}

fn shuffle(rng: &mut XorShiftRng, list: &mut [usize]) {
    for k in (1..list.len()).rev() {
        list.swap(k, rng.random_range(0..=k));
    }
}

/// A random sorted subset of `0..n` of `count` members.
fn subset(rng: &mut XorShiftRng, n: usize, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..n).collect();
    shuffle(rng, &mut all);
    all.truncate(count);
    all.sort_unstable();
    all
}

/// A random unsorted superset of `inner` within `0..n`.
fn superset(rng: &mut XorShiftRng, n: usize, inner: &[usize]) -> Vec<usize> {
    let mut list = inner.to_vec();
    list.extend((0..n).filter(|k| !inner.contains(k) && rng.random_bool(0.5)));
    shuffle(rng, &mut list);
    list
}

/// Three LMOs' slabs over a pair's lists, and the pair: `[0, 2]`, or
/// `[1, 1]` one case in four.
struct Case {
    pair: [usize; 2],
    paos: Vec<usize>,
    aux: Vec<usize>,
    lists: Vec<(Vec<usize>, Vec<usize>)>,
    values: Vec<Vec<f64>>,
    metric: Vec<f64>,
    k_bar: Vec<f64>,
}

impl Case {
    fn new(rng: &mut XorShiftRng, seed: u64) -> Case {
        let metric = metric(rng);
        let np = rng.random_range(1..=N_PAO);
        let paos = subset(rng, N_PAO, np);
        let nk = rng.random_range(1..=N_AUX);
        let aux = subset(rng, N_AUX, nk);
        let lists: Vec<_> = (0..3)
            .map(|_| (superset(rng, N_PAO, &paos), superset(rng, N_AUX, &aux)))
            .collect();
        let values = lists
            .iter()
            .map(|(p, k)| uniform(rng, p.len() * k.len()))
            .collect();
        Case {
            pair: if seed.is_multiple_of(4) {
                [1, 1]
            } else {
                [0, 2]
            },
            k_bar: uniform(rng, np * np),
            paos,
            aux,
            lists,
            values,
            metric,
        }
    }

    fn slabs<'a>(&'a self, values: &'a [Vec<f64>]) -> Vec<Slab<'a>> {
        self.lists
            .iter()
            .zip(values)
            .map(|((paos, aux), values)| Slab { values, paos, aux })
            .collect()
    }
}

/// A direction in every argument: the slabs, the metric and `K̄`.
#[derive(Clone)]
struct Direction {
    values: Vec<Vec<f64>>,
    metric: Vec<f64>,
    k_bar: Vec<f64>,
}

/// Which arguments move.
#[derive(Clone, Copy, Debug)]
struct Moving {
    slabs: bool,
    metric: bool,
    k_bar: bool,
}

const EACH: [Moving; 4] = [
    Moving {
        slabs: true,
        metric: false,
        k_bar: false,
    },
    Moving {
        slabs: false,
        metric: true,
        k_bar: false,
    },
    Moving {
        slabs: false,
        metric: false,
        k_bar: true,
    },
    Moving {
        slabs: true,
        metric: true,
        k_bar: true,
    },
];

impl Direction {
    /// Elements of the arguments' own sizes, but the metric's of unit norm
    /// as the full symmetric matrix over the condition number, so a step h
    /// moves it by h of its smallest eigenvalue.
    fn new(rng: &mut XorShiftRng, case: &Case, moving: Moving) -> Direction {
        let mut metric = uniform(rng, case.metric.len());
        let mut norm2 = 2.0 * dot(&metric, &metric);
        for k in 0..N_AUX {
            norm2 -= metric[lower_index(k, k)].powi(2);
        }
        metric
            .iter_mut()
            .for_each(|x| *x /= norm2.sqrt() * CONDITION);
        let mut v = Direction {
            values: case.values.iter().map(|b| uniform(rng, b.len())).collect(),
            metric,
            k_bar: uniform(rng, case.k_bar.len()),
        };
        if !moving.slabs {
            v.values.iter_mut().flatten().for_each(|x| *x = 0.0);
        }
        if !moving.metric {
            v.metric.fill(0.0);
        }
        if !moving.k_bar {
            v.k_bar.fill(0.0);
        }
        v
    }
}

impl Case {
    /// The fit at the reference.
    fn fit(&self) -> PairFit {
        let slabs = self.slabs(&self.values);
        PairFit::new(self.pair, &slabs, &self.paos, &self.aux, &self.metric).expect("a metric")
    }

    /// K, then `B̄` of every slab and `V̄`, at step h along `v`.
    fn at(&self, h: f64, v: &Direction) -> [Vec<f64>; 3] {
        let values: Vec<Vec<f64>> = self
            .values
            .iter()
            .zip(&v.values)
            .map(|(b, v)| moved(b, h, v))
            .collect();
        let metric = moved(&self.metric, h, &v.metric);
        let k_bar = moved(&self.k_bar, h, &v.k_bar);
        let slabs = self.slabs(&values);
        let ([i, j], paos, aux) = (self.pair, &self.paos, &self.aux);
        let k = exchange_block(self.pair, &slabs[i], &slabs[j], paos, aux, &metric).expect("K");
        let mut out = FitAdjoint::zeros(&slabs, metric.len());
        exchange_block_adjoint(self.pair, &slabs, paos, aux, &metric, &k_bar, &mut out)
            .expect("the adjoint");
        [k, out.slabs.concat(), out.metric]
    }

    /// [`Case::at`]'s derivative.
    fn tangent(&self, fit: &PairFit, v: &Direction) -> [Vec<f64>; 3] {
        let k_v = fit.exchange_block_tangent(&v.values, &v.metric);
        let mut out_v = FitAdjoint::zeros(&self.slabs(&self.values), self.metric.len());
        let k_bar = [&self.k_bar[..], &v.k_bar[..]];
        fit.exchange_block_adjoint_tangent(&v.values, &v.metric, k_bar, &mut out_v);
        [k_v, out_v.slabs.concat(), out_v.metric]
    }
}

#[test]
fn both_tangents_are_the_differences() {
    for moving in EACH {
        let step = if moving.metric {
            METRIC_STEP
        } else {
            SLAB_STEP
        };
        let mut worst = [0.0_f64; 3];
        for seed in 0..CASES {
            let mut rng = XorShiftRng::seed_from_u64(6101 + seed);
            let case = Case::new(&mut rng, seed);
            let v = Direction::new(&mut rng, &case, moving);
            let tangent = case.tangent(&case.fit(), &v);
            let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|k| case.at(k * step, &v));
            for (k, tangent) in tangent.iter().enumerate() {
                let central: Vec<f64> = (0..tangent.len())
                    .map(|x| {
                        let (near, far) = (c[k][x] - b[k][x], d[k][x] - a[k][x]);
                        (8.0 * near - far) / (12.0 * step)
                    })
                    .collect();
                let apart = max_abs(&moved(tangent, -1.0, &central));
                // K does not see K̄, and the slabs outside the pair nothing.
                let error = if max_abs(tangent) == 0.0 {
                    apart
                } else {
                    apart / max_abs(tangent)
                };
                worst[k] = worst[k].max(error);
                assert!(
                    error <= BAR,
                    "case {seed}, {moving:?}, output {k}: {error:e}"
                );
            }
        }
        println!(
            "{moving:?}: worst K^v {:.1e}, B̄^v {:.1e}, V̄^v {:.1e}",
            worst[0], worst[1], worst[2]
        );
    }
}

/// `⟨K̄, K^v⟩ = ⟨B̄, B^v⟩ + ⟨V̄, V^v⟩`, the adjoint the gradient's; one fit
/// serves two directions, and a second call adds to the first.
#[test]
fn the_forward_tangent_pairs_with_the_adjoint() {
    let mut worst = 0.0_f64;
    for seed in 0..CASES {
        let mut rng = XorShiftRng::seed_from_u64(61010 + seed);
        let case = Case::new(&mut rng, seed);
        let fit = case.fit();
        let still = Direction::new(&mut rng, &case, EACH[2]);
        let [_, b_bar, v_bar] = case.at(0.0, &still);
        for _ in 0..2 {
            let v = Direction::new(&mut rng, &case, EACH[3]);
            let forward = dot(
                &case.k_bar,
                &fit.exchange_block_tangent(&v.values, &v.metric),
            );
            let slabs = dot(&b_bar, &v.values.concat());
            let metric = dot(&v_bar, &v.metric);
            let scale = forward.abs().max(slabs.abs()).max(metric.abs());
            let error = (forward - slabs - metric).abs() / scale;
            worst = worst.max(error);
            assert!(error <= PAIRING, "case {seed}: {error:e}");
        }

        let v = Direction::new(&mut rng, &case, EACH[3]);
        let k_bar = [&case.k_bar[..], &v.k_bar[..]];
        let mut out = FitAdjoint::zeros(&case.slabs(&case.values), case.metric.len());
        fit.exchange_block_adjoint_tangent(&v.values, &v.metric, k_bar, &mut out);
        let once = out.clone();
        fit.exchange_block_adjoint_tangent(&v.values, &v.metric, k_bar, &mut out);
        for (two, one) in [
            (out.slabs.concat(), once.slabs.concat()),
            (out.metric, once.metric),
        ] {
            assert!(max_abs(&moved(&two, -2.0, &one)) <= 1e-14 * max_abs(&one));
        }
    }
    println!("pairing: worst {worst:.1e}");
}

#[test]
fn an_indefinite_block_is_an_error_naming_the_pair() {
    let mut case = Case::new(&mut XorShiftRng::seed_from_u64(6101), 1);
    case.metric.iter_mut().for_each(|x| *x = -*x);
    let slabs = case.slabs(&case.values);
    let error = PairFit::new([0, 2], &slabs, &case.paos, &case.aux, &case.metric)
        .expect_err("the block is negative");
    assert!(error.to_string().contains("pair (0, 2)"), "{error}");
}
