//! `local_fit`'s adjoint against central differences of `exchange_block`
//! (#5757), on `../mp2/tests/local_fit.rs`'s seeded draws: random slabs over
//! unsorted supersets of the pair's lists, a random metric of condition
//! number 1e6. `⟨K̄, dK⟩` along a unit direction, `K̄` uniform in [-1, 1],
//! against the adjoint's product with it, the difference relative to the
//! largest element of that argument's adjoint.
//!
//! The bars, by the issue. In the slabs [`SLAB_BAR`], 1e-10: the block is
//! bilinear in them (quadratic in a diagonal pair's one), so the central
//! difference is exact at any step and is taken at [`SLAB_STEP`] = 1. In
//! the metric [`METRIC_BAR`], 1e-5. The metric's step is not the issue's
//! 1e-6 of the smallest eigenvalue, a change of K too near its own rounding,
//! ε κ. [`METRIC_STEP`] is a hundredth of the smallest eigenvalue;
//! `notes/local_fit.md` has the scan.

use fb_core::primitives::lower_index;
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::local_fit::{Slab, exchange_block};
use fb_dlpno_mp2_gradient::local_fit::{FitAdjoint, exchange_block_adjoint};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const SLAB_BAR: f64 = 1e-10;
const SLAB_STEP: f64 = 1.0;
const METRIC_BAR: f64 = 1e-5;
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

    /// `⟨K̄, K^ij⟩` of the slabs `values` and `metric`.
    fn value(&self, values: &[Vec<f64>], metric: &[f64]) -> f64 {
        let slabs = self.slabs(values);
        let [i, j] = self.pair;
        let (paos, aux) = (&self.paos, &self.aux);
        let k = exchange_block(self.pair, &slabs[i], &slabs[j], paos, aux, metric).unwrap();
        dot(&self.k_bar, &k)
    }

    fn accumulate(&self, out: &mut FitAdjoint) {
        let slabs = self.slabs(&self.values);
        let (paos, aux) = (&self.paos, &self.aux);
        exchange_block_adjoint(self.pair, &slabs, paos, aux, &self.metric, &self.k_bar, out)
            .unwrap();
    }

    fn adjoint(&self) -> FitAdjoint {
        let mut out = FitAdjoint::zeros(&self.slabs(&self.values), self.metric.len());
        self.accumulate(&mut out);
        out
    }
}

fn each_case(mut check: impl FnMut(&mut XorShiftRng, &Case)) {
    for seed in 0..CASES {
        let mut rng = XorShiftRng::seed_from_u64(5757 + seed);
        let case = Case::new(&mut rng, seed);
        check(&mut rng, &case);
    }
}

#[test]
fn the_slabs_adjoints_are_the_differences() {
    let mut worst = [0.0_f64; 2];
    each_case(|rng, case| {
        let out = case.adjoint();
        for i in 0..case.values.len() {
            if !case.pair.contains(&i) {
                assert!(out.slabs[i].iter().all(|&x| x == 0.0), "slab {i}");
                continue;
            }
            let mut v = uniform(rng, case.values[i].len());
            let norm = dot(&v, &v).sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            let at = |h: f64| {
                let mut values = case.values.clone();
                values[i] = moved(&values[i], h, &v);
                case.value(&values, &case.metric)
            };
            let difference = (at(SLAB_STEP) - at(-SLAB_STEP)) / (2.0 * SLAB_STEP);
            let error = (difference - dot(&out.slabs[i], &v)).abs() / max_abs(&out.slabs[i]);
            let diagonal = usize::from(case.pair[0] == case.pair[1]);
            worst[diagonal] = worst[diagonal].max(error);
        }
    });
    println!(
        "slabs: {:.1e}, a diagonal pair's: {:.1e}",
        worst[0], worst[1]
    );
    assert!(worst[0] <= SLAB_BAR, "slabs: {:e}", worst[0]);
    assert!(worst[1] <= SLAB_BAR, "a diagonal pair's: {:e}", worst[1]);
}

/// The worst error in the metric, `step` relative to its smallest
/// eigenvalue. The direction is over the packed triangle, of unit norm as
/// the full symmetric matrix.
fn metric_error(step: f64) -> f64 {
    let mut worst = 0.0_f64;
    each_case(|rng, case| {
        let out = case.adjoint();
        let mut v = uniform(rng, case.metric.len());
        let mut norm2 = 2.0 * dot(&v, &v);
        for k in 0..N_AUX {
            norm2 -= v[lower_index(k, k)].powi(2);
        }
        v.iter_mut().for_each(|x| *x /= norm2.sqrt());
        let h = step / CONDITION;
        let at = |h: f64| case.value(&case.values, &moved(&case.metric, h, &v));
        let difference = (at(h) - at(-h)) / (2.0 * h);
        worst = worst.max((difference - dot(&out.metric, &v)).abs() / max_abs(&out.metric));
    });
    worst
}

#[test]
fn the_metrics_adjoint_is_the_difference() {
    let worst = metric_error(METRIC_STEP);
    println!("metric: {worst:.1e}");
    assert!(worst <= METRIC_BAR, "metric: {worst:e}");
}

/// A diagonal pair's one slab takes what the two slabs of a pair of equal
/// slabs take apart, and a second call adds to the first.
#[test]
fn a_diagonal_pairs_slab_takes_both_sides() {
    let mut worst = 0.0_f64;
    each_case(|_, case| {
        if case.pair != [1, 1] {
            return;
        }
        let mut out = case.adjoint();
        let mut apart = Case::new(&mut XorShiftRng::seed_from_u64(0), 1);
        apart.lists = case.lists.clone();
        apart.lists[0] = case.lists[1].clone();
        apart.values = case.values.clone();
        apart.values[0] = case.values[1].clone();
        apart.pair = [0, 1];
        apart.paos.clone_from(&case.paos);
        apart.aux.clone_from(&case.aux);
        apart.metric.clone_from(&case.metric);
        apart.k_bar.clone_from(&case.k_bar);
        let two = apart.adjoint();
        let sum = moved(&two.slabs[0], 1.0, &two.slabs[1]);
        let one = &out.slabs[1];
        worst = worst.max(max_abs(&moved(one, -1.0, &sum)) / max_abs(&sum));
        worst = worst.max(max_abs(&moved(&out.metric, -1.0, &two.metric)) / max_abs(&two.metric));

        let once = out.clone();
        case.accumulate(&mut out);
        for (two, one) in [(&out.slabs[1], &once.slabs[1]), (&out.metric, &once.metric)] {
            worst = worst.max(max_abs(&moved(two, -2.0, one)) / max_abs(one));
        }
    });
    println!("one slab against two: {worst:.1e}");
    assert!(worst <= SLAB_BAR, "one slab against two: {worst:e}");
}

#[test]
fn an_indefinite_block_is_an_error_naming_the_pair() {
    let mut case = Case::new(&mut XorShiftRng::seed_from_u64(5757), 1);
    case.metric.iter_mut().for_each(|x| *x = -*x);
    let slabs = case.slabs(&case.values);
    let mut out = FitAdjoint::zeros(&slabs, case.metric.len());
    let (paos, aux) = (&case.paos, &case.aux);
    let error = exchange_block_adjoint(
        [0, 2],
        &slabs,
        paos,
        aux,
        &case.metric,
        &case.k_bar,
        &mut out,
    )
    .unwrap_err();
    assert!(error.to_string().contains("pair (0, 2)"), "{error}");
    assert!(out.slabs.iter().flatten().all(|&x| x == 0.0));
}
