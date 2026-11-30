//! The split solve against the vendor's `dsyevd`, on small matrices. The
//! device cases need two GPUs and are ignored by default:
//! `cargo test --release -- --include-ignored --test-threads=1`.

use fb_multi_gpu_dsyevd::check::quality;
use fb_multi_gpu_dsyevd::host::{Spectrum, fill_upper, symmetric};
use fb_multi_gpu_dsyevd::solver::{
    Options, halley_step, halley_weights, syevd, syevd_single, syevd_split,
};

#[test]
fn halley_weights_end_at_halleys_own() {
    let (a, b, c) = halley_weights(1.0);
    assert!((a - 3.0).abs() < 1e-14 && (b - 1.0).abs() < 1e-14 && (c - 3.0).abs() < 1e-14);
}

#[test]
fn weighted_steps_take_a_small_bound_to_one() {
    // The count the solver's timing rests on: a bound of 1e-6 is at 1 to
    // rounding after five steps, each a monotone map of [0, 1] onto itself.
    let mut bound = 1e-6;
    for _ in 0..5 {
        let (a, b, c) = halley_weights(bound);
        let next = halley_step(bound, a, b, c);
        assert!(next > bound && next <= 1.0);
        assert!(halley_step(0.5 * bound, a, b, c) < next);
        bound = next;
    }
    assert!(1.0 - bound < 1e-15, "bound {bound}");
}

#[test]
fn test_matrices_are_symmetric_and_fill_upper_restores_them() {
    for spectrum in [Spectrum::Random, Spectrum::Clustered, Spectrum::Skewed] {
        let n = 67;
        let a = symmetric(n, spectrum, 3);
        for j in 0..n {
            for i in 0..j {
                assert!(
                    (a[j * n + i] - a[i * n + j]).abs() < 1e-14,
                    "{spectrum:?} ({i}, {j})"
                );
            }
        }
        let mut lower = a.clone();
        for j in 0..n {
            for i in 0..j {
                lower[j * n + i] = f64::NAN;
            }
        }
        fill_upper(n, &mut lower);
        for j in 0..n {
            for i in 0..n {
                let (lo, hi) = if i >= j { (i, j) } else { (j, i) };
                assert_eq!(lower[j * n + i], a[hi * n + lo]);
            }
        }
    }
}

/// The split's result must be an eigendecomposition in its own right, and
/// its eigenvalues the vendor's.
fn split_matches_vendor(n: usize, spectrum: Spectrum, options: Options, residual_bar: f64) {
    let a = symmetric(n, spectrum, 5);
    let (mut z, mut w) = (a.clone(), vec![0.0; n]);
    let t = syevd_split(n, &mut z, &mut w, options).unwrap();
    assert_eq!(t.split.0 + t.split.1, n);
    assert!(t.split.0 > 0 && t.split.1 > 0);
    let q = quality(n, &a, &w, &z).unwrap();
    assert!(
        q.residual < residual_bar,
        "{spectrum:?}: residual {:e}",
        q.residual
    );
    assert!(
        q.orthogonality < 1e-13,
        "{spectrum:?}: orthogonality {:e}",
        q.orthogonality
    );
    assert!(q.ascending, "{spectrum:?}: not ascending");

    let (mut z1, mut w1) = (a.clone(), vec![0.0; n]);
    syevd_single(n, &mut z1, &mut w1).unwrap();
    let scale = w1.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let apart = w
        .iter()
        .zip(&w1)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        apart < 1e-12 * scale,
        "{spectrum:?}: eigenvalues apart by {:e}",
        apart / scale
    );
}

#[test]
#[ignore = "needs two GPUs"]
fn split_matches_vendor_on_every_spectrum() {
    // 1e-11: the fastest weights' first factorization costs a few digits
    // (README, "Accuracy"); measured 1e-14 to 2e-13 at these orders.
    for spectrum in [Spectrum::Random, Spectrum::Clustered, Spectrum::Skewed] {
        split_matches_vendor(1501, spectrum, Options::default(), 1e-11);
    }
}

#[test]
#[ignore = "needs two GPUs"]
fn weight_floor_brings_the_residual_to_the_vendors_level() {
    split_matches_vendor(
        2048,
        Spectrum::Random,
        Options { weight_floor: 1e-3 },
        1e-13,
    );
}

#[test]
#[ignore = "needs two GPUs"]
fn only_the_lower_triangle_is_read() {
    let n = 1024;
    let a = symmetric(n, Spectrum::Random, 9);
    let mut lower = a.clone();
    for j in 0..n {
        for i in 0..j {
            lower[j * n + i] = f64::NAN;
        }
    }
    let mut w = vec![0.0; n];
    syevd_split(n, &mut lower, &mut w, Options::default()).unwrap();
    let q = quality(n, &a, &w, &lower).unwrap();
    assert!(q.residual < 1e-11 && q.orthogonality < 1e-13);
}

#[test]
#[ignore = "needs two GPUs"]
fn a_multiple_of_the_identity_falls_back_to_the_vendor() {
    // No shift splits a single eigenvalue: the split refuses, and `syevd`
    // answers through the vendor's solver all the same.
    let n = 512;
    let mut a = vec![0.0; n * n];
    (0..n).for_each(|i| a[i * n + i] = 2.5);
    let mut w = vec![0.0; n];
    assert!(syevd_split(n, &mut a.clone(), &mut w, Options::default()).is_err());
    let taken = syevd(n, &mut a, &mut w, Options::default()).unwrap();
    assert!(taken.is_none());
    assert!(w.iter().all(|x| (x - 2.5).abs() < 1e-14));
}
