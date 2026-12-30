#![expect(clippy::float_cmp, reason = "a test module")]

use super::{binomial, double_factorial_odd, factorial};

// `core_vocabulary_host.cpp`'s static_asserts, still checked at compile
// time: the functions are `const fn`.
const _: () = {
    assert!(double_factorial_odd(-1) == 1.0);
    assert!(double_factorial_odd(1) == 1.0);
    assert!(double_factorial_odd(7) == 105.0);
    assert!(factorial(0) == 1.0);
    assert!(factorial(5) == 120.0);
    assert!(binomial(5, 2) == 10.0);
    assert!(binomial(4, 0) == 1.0);
    assert!(binomial(4, 5) == 0.0);
    assert!(binomial(4, -1) == 0.0);
};

/// `CorePrimitives.CombinatoricsAgree`: `(2n - 1)!! = (2n)! / (2^n n!)`,
/// and the binomial row sums to `2^n`, exactly.
#[test]
fn combinatorics_agree() {
    for n in 0..=10 {
        let two_n = f64::from(1u32 << n);
        assert_eq!(
            double_factorial_odd(2 * n - 1),
            factorial(2 * n) / (two_n * factorial(n)),
            "n = {n}"
        );
        let row: f64 = (0..=n).map(|k| binomial(n, k)).sum();
        assert_eq!(row, two_n, "n = {n}");
    }
}

/// Catches a binomial that is not zero just outside its row: one of 1
/// at `k = -1` (the empty product) breaks Pascal's rule at the row's
/// first entry, and a non-zero `C(n, n + 1)` at its last.
#[test]
fn pascals_rule_holds_through_the_rows_ends() {
    for n in 1..=30 {
        for k in -1..=n + 1 {
            assert_eq!(
                binomial(n, k),
                binomial(n - 1, k - 1) + binomial(n - 1, k),
                "C({n}, {k})"
            );
        }
    }
}
