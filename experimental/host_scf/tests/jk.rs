//! `fb_host_scf::jk` (#5659): the fitted J and K of every molecule of
//! `molecules.json` in cc-pVDZ fitted in cc-pVDZ-JKFIT, at
//! `reference/jk.py`'s seeded random symmetric densities (not positive),
//! against PySCF's `df.DF.get_jk`.
//!
//! The bar is 1e-8 of each matrix's largest element: the metric's
//! conditioning times the working precision, `κ(P|Q) ε`, which at
//! cc-pVDZ-JKFIT's `κ ≈ 1e8` is 1e-8 (#5659); each molecule's κ is printed.
//! Exact symmetry of both matrices is held too: it is the module's
//! promise, which the goldens imply only to their bar.
//!
//! `exchange` (#6049), at seeded random densities that are not symmetric:
//! against the explicit fitted four-index sum on water, and its transpose
//! and symmetric identities on every molecule.

use std::time::Instant;

use fb_core::primitives::lower_index;
use fb_host_scf::jk::{Fit, exchange, jk};
use fb_host_scf::linalg::{eigh, unpack_lower};
use fb_host_scf::molecules;
use fb_integrals_host::df_metric::metric;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const BAR: f64 = 1e-8;

/// The bar on `exchange`'s identities, of the largest element: two sums of
/// the same terms in different orders.
const IDENTITY_BAR: f64 = 1e-12;

const SEED: u64 = 6049;

/// The densities per molecule `jk.py` writes.
const DENSITIES: usize = 2;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

fn is_symmetric(a: &[f64], n: usize) -> bool {
    (0..n).all(|j| (0..n).all(|i| a[i + n * j] == a[j + n * i]))
}

#[test]
fn j_and_k_match_pyscf() {
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let (values, _) = eigh(&unpack_lower(naux, &metric(&aux)), naux).unwrap();
        let kappa = values[naux - 1] / values[0];

        let start = Instant::now();
        let fit = Fit::new(&basis, &aux).unwrap();
        let fit_seconds = start.elapsed().as_secs_f64();
        assert_eq!((fit.nao(), fit.naux()), (n, naux));
        println!(
            "{:13} nao {n:3} naux {naux:4}  κ(P|Q) {kappa:.2e}  fit {fit_seconds:.3} s",
            test.name
        );

        for i in 0..DENSITIES {
            let read = |what: &str| {
                let file = format!("jk/{}_{what}{i}", test.name);
                let array = molecules::read_reference(&file).unwrap();
                assert_eq!(array.shape, [n, n], "{file}");
                array.data
            };
            let (d, j_want, k_want) = (read("d"), read("j"), read("k"));
            let start = Instant::now();
            let (j, k) = jk(&fit, &d);
            let seconds = start.elapsed().as_secs_f64();
            assert!(is_symmetric(&j, n) && is_symmetric(&k, n), "{}", test.name);
            for (label, got, want) in [("j", &j, &j_want), ("k", &k, &k_want)] {
                let error = relative_error(got, want);
                let file = format!("jk/{}_{label}{i}", test.name);
                println!("  {file:22} {error:.2e}  ({seconds:.3} s for both)");
                assert!(error <= BAR, "{file}: {error:e} of the largest element");
                if error > worst.0 {
                    worst = (error, file);
                }
            }
        }
    }
    println!("largest: {:.2e} ({})", worst.0, worst.1);
}

/// Only the lower triangle is read: a density whose upper triangle is
/// garbage gives the symmetric density's J and K exactly.
#[test]
fn only_the_lower_triangle_is_read() {
    let test = molecules::load("water").unwrap();
    let fit = Fit::new(&test.basis().unwrap(), &test.aux().unwrap()).unwrap();
    let n = fit.nao();
    let d = molecules::read_reference("jk/water_d0").unwrap().data;
    let mut lower = d.clone();
    for j in 0..n {
        for i in 0..j {
            lower[i + n * j] = f64::NAN;
        }
    }
    assert_eq!(jk(&fit, &d), jk(&fit, &lower));
}

/// `n × n`, uniform in [-1, 1), not symmetric.
fn random(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| a[k / n + n * (k % n)]).collect()
}

/// `exchange` against `K_μν = Σ_λσ (μλ|σν) D_λσ`, with
/// `(μλ|σν) = Σ_R B_R,μλ B_R,σν` summed out of `Fit::coefficients`, on
/// water at three nonsymmetric densities.
///
/// The bar is the two sums' rounding, element by element. Both evaluate
/// `Σ_R Σ_λσ B_R,μλ D_λσ B_R,σν`, and a sum of products in which each term
/// passes through at most `m` roundings is within `m u S` of the exact one
/// to first order in `u = ε / 2`, whatever the order of its additions, `S`
/// the same sum of absolute values. The explicit one is `naux` products and
/// additions, then `nao²`: `m = naux + nao² + 1`. The module's is two matrix
/// products of `nao` terms, then the `naux` slices: `m = 2 nao + naux`. The
/// bar takes `ε` for `u`, which covers the second order and the rounding of
/// `S` itself.
#[test]
fn a_nonsymmetric_densitys_exchange_is_the_four_index_sum() {
    let test = molecules::load("water").unwrap();
    let fit = Fit::new(&test.basis().unwrap(), &test.aux().unwrap()).unwrap();
    let (n, naux) = (fit.nao(), fit.naux());
    let b = fit.coefficients();
    let row = |i: usize, j: usize| &b[lower_index(i.max(j), i.min(j)) * naux..][..naux];
    let roundings = (naux + n * n + 1) + (2 * n + naux);
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let densities: Vec<Vec<f64>> = (0..3).map(|_| random(&mut rng, n)).collect();
    // Per density, the explicit K and its S.
    let mut want = vec![vec![(0.0_f64, 0.0_f64); n * n]; densities.len()];
    for nu in 0..n {
        for mu in 0..n {
            for sigma in 0..n {
                for lambda in 0..n {
                    let (mut value, mut size) = (0.0, 0.0);
                    for (x, y) in row(mu, lambda).iter().zip(row(sigma, nu)) {
                        value += x * y;
                        size += (x * y).abs();
                    }
                    for (want, d) in want.iter_mut().zip(&densities) {
                        let d = d[lambda + n * sigma];
                        want[mu + n * nu].0 += value * d;
                        want[mu + n * nu].1 += size * d.abs();
                    }
                }
            }
        }
    }
    for (i, (d, want)) in densities.iter().zip(&want).enumerate() {
        let k = exchange(&fit, d);
        let (mut worst, mut largest_bar) = (0.0_f64, 0.0_f64);
        for (got, (want, size)) in k.iter().zip(want) {
            let bar = roundings as f64 * f64::EPSILON * size;
            let error = (got - want).abs();
            assert!(error <= bar, "density {i}: {error:e} over a bar of {bar:e}");
            worst = worst.max(error / bar);
            largest_bar = largest_bar.max(bar);
        }
        // K is not symmetrised: its two halves are far apart.
        let asymmetry = relative_error(&k, &transpose(&k, n));
        println!(
            "density {i}: worst error / bar {worst:.1e}, largest bar {largest_bar:.1e}, \
             error {:.1e} and asymmetry {asymmetry:.1e} of the largest element",
            relative_error(&k, &want.iter().map(|w| w.0).collect::<Vec<_>>())
        );
        assert!(asymmetry > 1e-2, "density {i}: K is all but symmetric");
    }
}

/// `K[Dᵀ] = K[D]ᵀ`, and `jk`'s K at a symmetric D.
#[test]
fn the_exchange_transposes_and_reduces_to_jks() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED + 1);
    for test in molecules::all().unwrap() {
        let fit = Fit::new(&test.basis().unwrap(), &test.aux().unwrap()).unwrap();
        let n = fit.nao();
        let d = random(&mut rng, n);
        let dt = transpose(&d, n);
        let transposed = relative_error(&exchange(&fit, &dt), &transpose(&exchange(&fit, &d), n));
        let symmetric: Vec<f64> = d.iter().zip(&dt).map(|(a, b)| 0.5 * (a + b)).collect();
        let reduced = relative_error(&exchange(&fit, &symmetric), &jk(&fit, &symmetric).1);
        println!(
            "{:13} K[Dᵀ] − K[D]ᵀ {transposed:.1e}  against jk's K {reduced:.1e}",
            test.name
        );
        assert!(transposed <= IDENTITY_BAR, "{}: {transposed:e}", test.name);
        assert!(reduced <= IDENTITY_BAR, "{}: {reduced:e}", test.name);
    }
}
