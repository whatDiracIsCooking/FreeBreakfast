//! `fb_ci::singlets::Singlets` with no device: its pivots and
//! configurations counted, the mean of a diagonal over each configuration,
//! and the sets it has no tables for.

use std::collections::BTreeMap;

use fb_ci::strings::StringSet;
use fb_core::testing::Seeded;

/// C(n, k).
fn binomial(n: usize, k: usize) -> usize {
    (1..=k).fold(1, |c, j| c * (n - k + j) / j)
}

/// The spatial configuration of each packed determinant: its doubly and
/// its singly occupied orbitals.
fn configurations(set: &StringSet) -> Vec<(u64, u64)> {
    let strings = set.strings();
    (strings.iter().enumerate())
        .flat_map(|(at, a)| strings[..=at].iter().map(move |b| (a & b, a ^ b)))
        .collect()
}

/// The pivots number the singlet CSFs, Weyl's
/// `C(n + 1, N) C(n + 1, N + 1) / (n + 1)` at N electrons of each spin, and
/// the configurations the distinct ones.
#[test]
fn the_pivots_number_the_singlet_csfs() {
    for (n, e) in [
        (4, 2),
        (5, 0),
        (5, 5),
        (6, 3),
        (7, 2),
        (8, 4),
        (10, 5),
        (12, 6),
    ] {
        let set = StringSet::new(n, e).unwrap();
        let singlets = set.singlets().unwrap();
        let weyl = binomial(n + 1, e) * binomial(n + 1, e + 1) / (n + 1);
        assert_eq!(singlets.dim(), weyl, "n {n}, N {e}");
        if let Some(count) = match n {
            10 => Some(19_404),
            12 => Some(226_512),
            _ => None,
        } {
            assert_eq!(weyl, count, "n {n}, N {e}");
        }
        let mut distinct = configurations(&set);
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(singlets.configurations(), distinct.len(), "n {n}, N {e}");
    }
}

/// The mean over each configuration, found by sorting the determinants by
/// it, to the rounding of a sum of at most C(8, 4) / 2 terms; and the whole
/// sum kept, to that of 2485 terms of order one.
#[test]
fn a_diagonal_is_averaged_over_each_configuration() {
    let set = StringSet::new(8, 4).unwrap();
    let of = configurations(&set);
    let diagonal = Seeded::splitmix64(7429).uniform(of.len());
    let mut sums: BTreeMap<(u64, u64), (f64, usize)> = BTreeMap::new();
    for (key, d) in of.iter().zip(&diagonal) {
        let (sum, count) = sums.entry(*key).or_default();
        (*sum, *count) = (*sum + d, *count + 1);
    }
    let plain: f64 = diagonal.iter().sum();
    let mut averaged = diagonal;
    set.singlets().unwrap().average(&mut averaged);
    let sum: f64 = averaged.iter().sum();
    assert!((sum - plain).abs() <= 1e-11, "{sum} for {plain}");
    for (key, got) in of.iter().zip(&averaged) {
        let (sum, count) = sums[key];
        let want = sum / count as f64;
        assert!((got - want).abs() <= 1e-14, "{key:?}: {got} for {want}");
    }
}

/// A restricted set has none, and neither has one whose determinants open
/// 16 orbitals.
#[test]
fn a_restricted_or_a_wide_open_set_has_no_tables() {
    let restricted = StringSet::restricted(6, 3, 2, 2, 2, 2).unwrap();
    assert!(restricted.singlets().is_none());
    assert!(StringSet::new(16, 8).unwrap().singlets().is_none());
}
