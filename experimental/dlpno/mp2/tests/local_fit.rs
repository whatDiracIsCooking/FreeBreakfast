//! `local_fit` against the dense fit (#5533): seeded random slabs over a
//! seeded random symmetric positive-definite metric of condition number
//! 1e6, and the real cc-pVDZ-JKFIT metric of H2O.
//!
//! The bar, by the issue: [`FIT_BAR`], 1e-9 relative (`max |ΔK| / max |K|`).
//! The local fit and the reference reach `B V⁻¹ Bᵀ` by different roads
//! (a Cholesky solve against an eigendecomposition), each backward stable,
//! so they differ by about `ε κ(V) ‖K‖`: 2.2e-16 × 1e6 = 2.2e-10, with a
//! few-fold margin for the sums' lengths (n ≤ 60). The gather is checked
//! exactly too: at the identity metric the fit is `B^i (B^j)ᵀ`, and the
//! factorization of 1 is exact, so only the product's rounding is left
//! ([`GATHER_BAR`]). H2O's solve residual is held at [`RESIDUAL_BAR`].

use fb_core::primitives::lower_index;
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::local_fit::{Slab, exchange_block, metric_block};
use fb_dlpno_mp2::molecules;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const FIT_BAR: f64 = 1e-9;
const GATHER_BAR: f64 = 1e-13;
const RESIDUAL_BAR: f64 = 1e-10;
const CONDITION: f64 = 1e6;
const CASES: u64 = 40;
/// The global index sets: PAOs and aux functions.
const N_PAO: usize = 30;
const N_AUX: usize = 60;

fn uniform(rng: &mut XorShiftRng, count: usize) -> Vec<f64> {
    (0..count).map(|_| rng.random_range(-1.0..1.0)).collect()
}

/// The packed lower triangle of the symmetric column-major `n × n` `a`.
fn pack(a: &[f64], n: usize) -> Vec<f64> {
    let mut packed = vec![0.0; lower_index(n, 0)];
    for mu in 0..n {
        for nu in 0..=mu {
            packed[lower_index(mu, nu)] = a[mu + nu * n];
        }
    }
    packed
}

/// A random orthogonal `n × n` Q (the eigenvectors of a random symmetric
/// matrix) and `Q diag(λ) Qᵀ` with λ log-spaced over [1/κ, 1].
fn spd(rng: &mut XorShiftRng, n: usize, condition: f64) -> Vec<f64> {
    let mut a = uniform(rng, n * n);
    for j in 0..n {
        for i in 0..j {
            a[i + j * n] = a[j + i * n];
        }
    }
    let (_, q) = eigh(&a, n).unwrap();
    let mut scaled = q.clone();
    for k in 0..n {
        let lambda = condition.powf(-(k as f64) / (n - 1) as f64);
        scaled[k * n..(k + 1) * n]
            .iter_mut()
            .for_each(|x| *x *= lambda);
    }
    let mut v = matmul(&scaled, (n, n), false, &q, (n, n), true);
    // Exactly symmetric, as a packed metric is.
    for j in 0..n {
        for i in 0..j {
            v[i + j * n] = v[j + i * n];
        }
    }
    v
}

/// `V⁻¹` of the symmetric positive-definite `v` by its eigendecomposition:
/// the reference road, not the Cholesky one.
fn inverse(v: &[f64], n: usize) -> Vec<f64> {
    let (values, u) = eigh(v, n).unwrap();
    let mut scaled = u.clone();
    for (k, lambda) in values.iter().enumerate() {
        scaled[k * n..(k + 1) * n]
            .iter_mut()
            .for_each(|x| *x /= lambda);
    }
    matmul(&scaled, (n, n), false, &u, (n, n), true)
}

/// A random sorted subset of `0..n` of `count` members.
fn subset(rng: &mut XorShiftRng, n: usize, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..n).collect();
    shuffle(rng, &mut all);
    all.truncate(count);
    all.sort_unstable();
    all
}

fn shuffle(rng: &mut XorShiftRng, list: &mut [usize]) {
    for k in (1..list.len()).rev() {
        list.swap(k, rng.random_range(0..=k));
    }
}

/// A random unsorted superset of `inner` within `0..n`.
fn superset(rng: &mut XorShiftRng, n: usize, inner: &[usize]) -> Vec<usize> {
    let mut list = inner.to_vec();
    list.extend((0..n).filter(|k| !inner.contains(k) && rng.random_bool(0.5)));
    shuffle(rng, &mut list);
    list
}

/// One orbital's global dense `(i μ̃|K)`, `N_PAO × N_AUX`, and its slab
/// over unsorted supersets of the pair's lists.
struct Orbital {
    dense: Vec<f64>,
    paos: Vec<usize>,
    aux: Vec<usize>,
    values: Vec<f64>,
}

impl Orbital {
    fn new(rng: &mut XorShiftRng, paos: &[usize], aux: &[usize]) -> Self {
        let dense = uniform(rng, N_PAO * N_AUX);
        let slab_paos = superset(rng, N_PAO, paos);
        let slab_aux = superset(rng, N_AUX, aux);
        let values = dense_block(&dense, N_PAO, &slab_paos, &slab_aux);
        Orbital {
            dense,
            paos: slab_paos,
            aux: slab_aux,
            values,
        }
    }

    fn slab(&self) -> Slab<'_> {
        Slab {
            values: &self.values,
            paos: &self.paos,
            aux: &self.aux,
        }
    }
}

/// The rows `rows` and columns `cols` of the column-major `a`, `ld` rows.
fn dense_block(a: &[f64], ld: usize, rows: &[usize], cols: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    for &c in cols {
        out.extend(rows.iter().map(|&r| a[r + c * ld]));
    }
    out
}

/// `B^i V⁻¹ (B^j)ᵀ` over the pair's lists, densely: the metric's block
/// over `aux` inverted by its eigendecomposition.
fn dense_fit(bi: &[f64], bj: &[f64], v: &[f64], paos: &[usize], aux: &[usize]) -> Vec<f64> {
    let (np, nk) = (paos.len(), aux.len());
    let bi = dense_block(bi, N_PAO, paos, aux);
    let bj = dense_block(bj, N_PAO, paos, aux);
    let v_block = dense_block(v, N_AUX, aux, aux);
    let w = matmul(
        &bi,
        (np, nk),
        false,
        &inverse(&v_block, nk),
        (nk, nk),
        false,
    );
    matmul(&w, (np, nk), false, &bj, (np, nk), true)
}

/// `max |a − b| / max |b|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let error = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    error / scale
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| a[k / n + (k % n) * n]).collect()
}

/// For each seeded case: the metric, the pair's lists (the aux list all of
/// `0..N_AUX` when `full`), the two orbitals, and the local fit.
fn each_case(full: bool, mut check: impl FnMut(&[f64], &[usize], &[usize], &Orbital, &Orbital)) {
    for seed in 0..CASES {
        let mut rng = XorShiftRng::seed_from_u64(5533 + seed);
        let v = spd(&mut rng, N_AUX, CONDITION);
        let np = rng.random_range(1..=N_PAO);
        let paos = subset(&mut rng, N_PAO, np);
        let aux = if full {
            (0..N_AUX).collect()
        } else {
            let nk = rng.random_range(1..N_AUX);
            subset(&mut rng, N_AUX, nk)
        };
        let i = Orbital::new(&mut rng, &paos, &aux);
        let j = Orbital::new(&mut rng, &paos, &aux);
        check(&v, &paos, &aux, &i, &j);
    }
}

fn fit_error(v: &[f64], paos: &[usize], aux: &[usize], i: &Orbital, j: &Orbital) -> f64 {
    let k = exchange_block([0, 1], &i.slab(), &j.slab(), paos, aux, &pack(v, N_AUX)).unwrap();
    relative(&k, &dense_fit(&i.dense, &j.dense, v, paos, aux))
}

#[test]
fn full_fitting_domain_is_the_global_fit() {
    let mut worst = 0.0_f64;
    each_case(true, |v, paos, aux, i, j| {
        worst = worst.max(fit_error(v, paos, aux, i, j));
    });
    eprintln!("full domain: {worst:e}");
    assert!(worst < FIT_BAR, "full domain: {worst:e}");
}

#[test]
fn sub_domain_is_the_fit_in_its_block() {
    let mut worst = 0.0_f64;
    each_case(false, |v, paos, aux, i, j| {
        worst = worst.max(fit_error(v, paos, aux, i, j));
    });
    eprintln!("sub-domain: {worst:e}");
    assert!(worst < FIT_BAR, "sub-domain: {worst:e}");
}

#[test]
fn swapping_the_pair_transposes_the_block() {
    let mut worst = 0.0_f64;
    each_case(false, |v, paos, aux, i, j| {
        let metric = pack(v, N_AUX);
        let kij = exchange_block([0, 1], &i.slab(), &j.slab(), paos, aux, &metric).unwrap();
        let kji = exchange_block([1, 0], &j.slab(), &i.slab(), paos, aux, &metric).unwrap();
        worst = worst.max(relative(&kji, &transpose(&kij, paos.len())));
    });
    eprintln!("K^ji against K^ijᵀ: {worst:e}");
    assert!(worst < FIT_BAR, "K^ji against K^ijᵀ: {worst:e}");
}

#[test]
fn the_gather_picks_the_pairs_rows() {
    let mut identity = vec![0.0; N_AUX * N_AUX];
    (0..N_AUX).for_each(|k| identity[k * (N_AUX + 1)] = 1.0);
    let metric = pack(&identity, N_AUX);
    let mut worst = 0.0_f64;
    each_case(false, |_, paos, aux, i, j| {
        let k = exchange_block([0, 1], &i.slab(), &j.slab(), paos, aux, &metric).unwrap();
        let (np, nk) = (paos.len(), aux.len());
        let bi = dense_block(&i.dense, N_PAO, paos, aux);
        let bj = dense_block(&j.dense, N_PAO, paos, aux);
        let reference = matmul(&bi, (np, nk), false, &bj, (np, nk), true);
        worst = worst.max(relative(&k, &reference));
    });
    eprintln!("identity metric: {worst:e}");
    assert!(worst < GATHER_BAR, "identity metric: {worst:e}");
}

#[test]
fn metric_block_reads_the_packed_triangle() {
    let mut rng = XorShiftRng::seed_from_u64(5533);
    let v = spd(&mut rng, N_AUX, CONDITION);
    let aux = superset(&mut rng, N_AUX, &[]);
    assert_eq!(
        metric_block(&pack(&v, N_AUX), &aux),
        dense_block(&v, N_AUX, &aux, &aux)
    );
}

#[test]
fn an_indefinite_block_is_an_error_naming_the_pair() {
    let mut rng = XorShiftRng::seed_from_u64(5533);
    let mut v = spd(&mut rng, N_AUX, CONDITION);
    // K = 3 and 4 the same function, less a little: a negative eigenvalue.
    for k in 0..N_AUX {
        v[3 + k * N_AUX] = v[4 + k * N_AUX];
        v[k + 3 * N_AUX] = v[k + 4 * N_AUX];
    }
    v[3 + 3 * N_AUX] -= 1e-3;
    let paos = [0, 2];
    let aux: Vec<usize> = (0..N_AUX).collect();
    let i = Orbital::new(&mut rng, &paos, &aux);
    let j = Orbital::new(&mut rng, &paos, &aux);
    let error =
        exchange_block([3, 7], &i.slab(), &j.slab(), &paos, &aux, &pack(&v, N_AUX)).unwrap_err();
    assert!(error.to_string().contains("pair (3, 7)"), "{error}");
}

/// The real cc-pVDZ-JKFIT metric of H2O: the full fitting domain's block
/// factors, and `V X = B` is solved to [`RESIDUAL_BAR`] relative,
/// `‖V X − B‖ / ‖B‖`, and so is the solve's backward error
/// `‖V X − B‖ / (‖V‖ ‖X‖)` (about n ε for a stable Cholesky, n = 116).
#[test]
fn h2o_jkfit_metric_factors_and_solves() {
    let aux_basis = molecules::load("h2o").unwrap().aux_basis().unwrap();
    let naux = aux_basis.nao_sphe() as usize;
    let metric = fb_integrals_host::df_metric::metric(&aux_basis);
    let aux: Vec<usize> = (0..naux).collect();
    let v = metric_block(&metric, &aux);

    let mut rng = XorShiftRng::seed_from_u64(5533);
    let nrhs = 8;
    let b = uniform(&mut rng, naux * nrhs);
    let x = fb_dlpno_mp2::linalg::cholesky_solve(&v, naux, &b, nrhs).unwrap();
    let vx = matmul(&v, (naux, naux), false, &x, (naux, nrhs), false);
    let norm = |a: &[f64]| a.iter().map(|y| y * y).sum::<f64>().sqrt();
    let residual: Vec<f64> = vx.iter().zip(&b).map(|(p, q)| p - q).collect();
    let backward = norm(&residual) / (norm(&v) * norm(&x));
    let against_b = norm(&residual) / norm(&b);
    eprintln!("H2O JKFIT: ‖VX − B‖/(‖V‖‖X‖) = {backward:e}, ‖VX − B‖/‖B‖ = {against_b:e}");
    assert!(against_b < RESIDUAL_BAR, "residual {against_b:e}");
    assert!(backward < RESIDUAL_BAR, "backward error {backward:e}");

    // And the fit itself runs over it: a pair with every PAO and aux function.
    let paos: Vec<usize> = (0..N_PAO).collect();
    let values = uniform(&mut rng, N_PAO * naux);
    let slab = Slab {
        values: &values,
        paos: &paos,
        aux: &aux,
    };
    let k = exchange_block([0, 0], &slab, &slab, &paos, &aux, &metric).unwrap();
    assert!(k.iter().all(|x| x.is_finite()));
}
