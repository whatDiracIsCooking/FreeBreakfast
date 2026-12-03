//! `cpp-final:src/core/primitives` (module `free_breakfast.core.primitives`):
//! the small exact-in-double combinatorics a Gaussian basis is normalized
//! with.
//!
//! Only what `atom`, `molecule`, `basis`, `io/xyz` and `io/basis` name is
//! ported; the rest waits for the module that first needs it.
//!
//! | C++ (`free_breakfast::math`) | Here |
//! |---|---|
//! | `double_factorial_odd` | [`double_factorial_odd`] |
//! | `factorial` | [`factorial`] |
//! | `binomial` | [`binomial`] |
//! | `align_up` | nothing: `usize::next_multiple_of` |
//! | `idivup` | nothing: `usize::div_ceil` |
//! | `sqrt`, `exp`, `log`, `pow`, ..., `isnan`, `fma`, the element-wise rest | nothing: `f64` / `f32` methods |
//! | `rsqrt` | not ported yet: nothing above calls it |
//! | nothing: the C++ host modules pack no triangle | [`lower_index`] and [`split_rows`], `fb-integrals-host`'s packed lower triangle |
//!
//! There is no `math` module: the C++ namespace exists only because
//! `free_breakfast::log` is the logging facade's and a function cannot share
//! its name. Here the crate is the namespace.
//!
//! **The element-wise functions have no counterpart.** They exist so one
//! body compiles for host and device, and to refuse an `int` argument the
//! C library would promote. The host half is `f64::sqrt` and its siblings,
//! which take exactly their own type; the device half stays in the kernels.
//!
//! **`idivup` and `align_up` have no counterpart.** The standard library has
//! both, on every unsigned integer type, keeping the argument's type as the
//! C++ templates do: `a.div_ceil(b)` and `a.next_multiple_of(b)`. They panic
//! on `b == 0`, where the C++ is undefined.
//!
//! The three combinatorics here are `const fn`, as the C++ ones are
//! `constexpr`, and run the same loops, so each result is the same double.

#![forbid(unsafe_code)]

/// `n!!` over odd `n`: `n * (n - 2) * ... * 1`; the empty product, 1.0, for
/// `n <= 1`: `double_factorial_odd`.
///
/// The `(2l - 1)!!` of a Gaussian primitive's normalization and of the
/// per-shell spherical scale `sqrt((2l - 1)!!)`. Exact while the product
/// fits a double's 53-bit significand, far beyond the angular momenta a
/// basis set reaches.
#[must_use]
pub const fn double_factorial_odd(n: i32) -> f64 {
    let mut result = 1.0;
    let mut k = n;
    while k > 1 {
        result *= k as f64;
        k -= 2;
    }
    result
}

/// `n!` as a double; 1.0 for `n <= 1`: `factorial`.
#[must_use]
pub const fn factorial(n: i32) -> f64 {
    let mut result = 1.0;
    let mut k = 2;
    while k <= n {
        result *= k as f64;
        k += 1;
    }
    result
}

/// The binomial coefficient `C(n, k)` as a double; zero outside
/// `0 <= k <= n`: `binomial`.
///
/// Multiplies then divides at each step, in the C++ order, so every
/// intermediate is an exact integer and the result is bitwise the C++ one.
#[must_use]
pub const fn binomial(n: i32, k: i32) -> f64 {
    if k < 0 || k > n {
        return 0.0;
    }
    let mut result = 1.0;
    let mut i = 0;
    while i < k {
        result = result * (n - i) as f64 / (i + 1) as f64;
        i += 1;
    }
    result
}

/// Where `(p, q)`, `q <= p`, sits in the packed lower triangle: rows one
/// after another, row `p` holding its `p + 1` entries. A triangle of side
/// `n` holds `lower_index(n, 0)` entries.
///
/// ```
/// use fb_core::primitives::lower_index;
///
/// assert_eq!([lower_index(0, 0), lower_index(1, 0), lower_index(1, 1)], [0, 1, 2]);
/// assert_eq!(lower_index(2, 0), 3);
/// ```
#[must_use]
pub const fn lower_index(p: usize, q: usize) -> usize {
    p * (p + 1) / 2 + q
}

/// The packed lower triangle `triangle` cut into the rows each of `bounds`
/// owns, the bounds consecutive from row 0: disjoint `&mut` slices, one per
/// task, each holding its rows' entries as [`lower_index`] lays them out.
/// What is past the last bound is left out.
///
/// ```
/// use fb_core::primitives::{lower_index, split_rows};
///
/// // Side 4, ten entries: rows 0 and 1 to one task, rows 2 and 3 to another.
/// let mut triangle: Vec<usize> = (0..lower_index(4, 0)).collect();
/// let rows = split_rows(&mut triangle, [0..2, 2..4].into_iter());
/// assert_eq!(rows[0], [0, 1, 2]);
/// assert_eq!(rows[1], [3, 4, 5, 6, 7, 8, 9]);
/// ```
///
/// # Panics
///
/// If the bounds reach past the rows `triangle` holds.
pub fn split_rows<T>(
    triangle: &mut [T],
    bounds: impl Iterator<Item = std::ops::Range<usize>>,
) -> Vec<&mut [T]> {
    let mut rows = Vec::new();
    let mut rest = triangle;
    for bound in bounds {
        let (mine, later) =
            rest.split_at_mut(lower_index(bound.end, 0) - lower_index(bound.start, 0));
        rows.push(mine);
        rest = later;
    }
    rows
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{binomial, double_factorial_odd, factorial, lower_index, split_rows};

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

    /// `CorePrimitives.IntegerRoundingCoversEveryRemainder`, over what
    /// replaces `idivup` and `align_up`: `div_ceil` is the smallest count of
    /// `b`-chunks covering `a`, and `next_multiple_of` is that many `b`s. The
    /// C++ static_asserts' cases are the first four.
    #[test]
    fn integer_rounding_covers_every_remainder() {
        assert_eq!(0usize.div_ceil(4), 0);
        assert_eq!(1usize.div_ceil(4), 1);
        assert_eq!(8usize.div_ceil(4), 2);
        assert_eq!(9usize.div_ceil(4), 3);
        assert_eq!(0usize.next_multiple_of(4), 0);
        assert_eq!(9usize.next_multiple_of(4), 12);
        assert_eq!(12usize.next_multiple_of(4), 12);
        for a in 0u32..=100 {
            for b in 1u32..=9 {
                let q = a.div_ceil(b);
                let r = a.next_multiple_of(b);
                assert!(q * b >= a, "{a} / {b}");
                assert!(q * b - a < b, "{a} / {b}");
                assert_eq!(r, q * b, "{a} / {b}");
            }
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

    proptest! {
        /// Catches a task handed rows other than its own: each task's
        /// slice is exactly its rows' entries of the packed triangle, in
        /// order, and what is past the last bound is in no slice.
        #[test]
        fn split_rows_hands_each_task_its_own_rows(
            cuts in proptest::collection::vec(0usize..6, 0..6),
            past in 0usize..3,
        ) {
            let mut bounds = Vec::new();
            let mut start = 0;
            for rows in cuts {
                bounds.push(start..start + rows);
                start += rows;
            }
            let mut triangle: Vec<usize> = (0..lower_index(start + past, 0)).collect();
            let split = split_rows(&mut triangle, bounds.clone().into_iter());
            prop_assert_eq!(split.len(), bounds.len());
            for (rows, bound) in split.iter().zip(&bounds) {
                let want: Vec<usize> =
                    (lower_index(bound.start, 0)..lower_index(bound.end, 0)).collect();
                prop_assert_eq!(&rows[..], &want[..]);
            }
        }
    }
}
