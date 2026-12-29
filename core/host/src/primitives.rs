//! `cpp-final:src/core/primitives` (module `free_breakfast.core.primitives`):
//! the small exact-in-double combinatorics a Gaussian basis is normalized
//! with.
//!
//! Only what `atom`, `molecule`, `basis`, `io/xyz` and `io/basis` name is
//! ported; the rest waits for the module that first needs it.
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
//!
//! The packed lower triangle, its index, length, pack and unpack, the
//! index of a strict pair `r < s`, a slice's largest magnitude, a square's
//! symmetrize and the translational sum rule, the axis permutation of a
//! row-major array and the ranges of a width have no counterpart.

#![forbid(unsafe_code)]

use std::ops::Range;

use contracts::debug_requires;

use crate::{eq, le, lt};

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

/// The entries of the packed lower triangle of side `n`, `n (n + 1) / 2`.
///
/// ```
/// use fb_core::primitives::{lower_index, triangle_len};
///
/// assert_eq!(triangle_len(4), 10);
/// assert_eq!(triangle_len(4), lower_index(4, 0));
/// ```
#[must_use]
pub const fn triangle_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// [`triangle_len`], or `None` where `n (n + 1)` passes a `usize`: the
/// length a size check takes before it trusts the product.
///
/// ```
/// use fb_core::primitives::checked_triangle_len;
///
/// assert_eq!(checked_triangle_len(4), Some(10));
/// assert_eq!(checked_triangle_len(usize::MAX), None);
/// ```
#[must_use]
pub const fn checked_triangle_len(n: usize) -> Option<usize> {
    match n.checked_add(1) {
        Some(m) => match n.checked_mul(m) {
            Some(t) => Some(t / 2),
            None => None,
        },
        None => None,
    }
}

/// The lower triangle of the row-major `n × n` matrix `full` packed in
/// place at its front, as [`lower_index`] lays it out; the rest of `full`
/// is left unspecified. [`unpack_lower`] is its inverse on a symmetric
/// matrix.
///
/// ```
/// use fb_core::primitives::{pack_lower, triangle_len};
///
/// let mut full = [1, 2, 3, 2, 4, 5, 3, 5, 6];
/// pack_lower(3, &mut full);
/// assert_eq!(full[..triangle_len(3)], [1, 2, 4, 3, 5, 6]);
/// ```
#[debug_requires(le!(n * n, full.len()), "full holds the n × n matrix")]
pub fn pack_lower<T: Copy>(n: usize, full: &mut [T]) {
    // Row p's first p + 1 entries move from n p to p (p + 1) / 2, the
    // first row first: its new place is at or before its old one and past
    // every earlier row's new place, so each row moves before it is
    // overwritten.
    for p in 0..n {
        full.copy_within(n * p..=n * p + p, lower_index(p, 0));
    }
}

/// The packed lower triangle at the front of `full` (`(p, q)`, `q <= p`,
/// at [`lower_index`]`(p, q)`) written out over it as the full symmetric
/// row-major `n × n` matrix, in place; what is past `n²` is left alone.
///
/// ```
/// use fb_core::primitives::unpack_lower;
///
/// let mut full = [1, 2, 4, 3, 5, 6, 0, 0, 0];
/// unpack_lower(3, &mut full);
/// assert_eq!(full, [1, 2, 3, 2, 4, 5, 3, 5, 6]);
/// ```
#[debug_requires(le!(n * n, full.len()), "full holds the n × n matrix")]
pub fn unpack_lower<T: Copy>(n: usize, full: &mut [T]) {
    // Row p of the triangle moves from p (p + 1) / 2 to n p, the last row
    // first: its new place is at or past its old one and past every
    // earlier row's old place, so each row moves before it is overwritten.
    for p in (0..n).rev() {
        let from = lower_index(p, 0);
        full.copy_within(from..=from + p, n * p);
    }
    for p in 0..n {
        for q in 0..p {
            full[q * n + p] = full[p * n + q];
        }
    }
}

/// Where the strict pair `(r, s)`, `r < s`, of `n` sits among the
/// `n (n - 1) / 2` such pairs, numbered by `r`, then by `s`: the order of
/// `(0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)))`.
///
/// ```
/// use fb_core::primitives::strict_index;
///
/// assert_eq!(
///     [strict_index(3, 0, 1), strict_index(3, 0, 2), strict_index(3, 1, 2)],
///     [0, 1, 2],
/// );
/// ```
#[debug_requires(lt!(r, s) && lt!(s, n), "r < s < n")]
#[must_use]
pub fn strict_index(n: usize, r: usize, s: usize) -> usize {
    r * (2 * n - r - 1) / 2 + (s - r - 1)
}

/// The packed lower triangle `triangle` cut into the rows each of `bounds`
/// owns, the bounds consecutive from row 0.
///
/// The pieces are disjoint `&mut` slices, one per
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

/// The largest `|x|` of `v`, 0 for none; a NaN is passed over, as by
/// [`f64::max`].
///
/// ```
/// use fb_core::primitives::max_abs;
///
/// assert_eq!(max_abs(&[1.0, -3.0, f64::NAN, 2.0]), 3.0);
/// assert_eq!(max_abs(&[]), 0.0);
/// ```
#[must_use]
pub fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `h`, `x × x`, symmetrized in place, each pair replaced by its mean, the
/// same sum on both sides, so exactly symmetric; returns the largest
/// `|h − hᵀ|` before. Row- and column-major alike.
///
/// ```
/// use fb_core::primitives::symmetrize;
///
/// let mut h = [1.0, 2.0, 4.0, 3.0];
/// assert_eq!(symmetrize(&mut h, 2), 2.0);
/// assert_eq!(h, [1.0, 3.0, 3.0, 3.0]);
/// ```
#[debug_requires(eq!(Some(h.len()), x.checked_mul(x)), "h is x × x")]
pub fn symmetrize(h: &mut [f64], x: usize) -> f64 {
    let mut asymmetry = 0.0_f64;
    for r in 0..x {
        for c in r + 1..x {
            let (a, b) = (h[r * x + c], h[c * x + r]);
            asymmetry = asymmetry.max((a - b).abs());
            let mean = 0.5 * (a + b);
            h[r * x + c] = mean;
            h[c * x + r] = mean;
        }
    }
    asymmetry
}

/// The translational sum rule's residual of `a`, `x = 3 n_atom` rows of
/// `a.len() / x` each, zero in exact arithmetic.
///
/// It is the largest
/// `|Σ_A a[3 A + k][y]|` over the axis k and the trailing index y. A
/// gradient is one column, a Hessian `x` and a cubic `x²`.
///
/// ```
/// use fb_core::primitives::sum_rule;
///
/// // Two atoms' gradient: the x components cancel, the z ones do not.
/// assert_eq!(sum_rule(&[1.0, 0.0, 2.0, -1.0, 0.0, 0.5], 6), 2.5);
/// ```
#[debug_requires(lt!(0, x) && eq!(a.len() % x, 0), "a is x rows")]
#[must_use]
pub fn sum_rule(a: &[f64], x: usize) -> f64 {
    let columns = a.len() / x;
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for y in 0..columns {
            let sum: f64 = (k..x).step_by(3).map(|r| a[r * columns + y]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// `data`, row-major of extents `dims`, with its out axis `k` its axis
/// `axes[k]`, row-major: `numpy.transpose(data, axes)`.
///
/// ```
/// use fb_core::primitives::permuted;
///
/// // A 2 × 3 matrix transposed.
/// assert_eq!(permuted(&[1, 2, 3, 4, 5, 6], &[2, 3], &[1, 0]), [1, 4, 2, 5, 3, 6]);
/// ```
#[debug_requires(eq!(axes.len(), dims.len()), "one axis of dims each")]
#[debug_requires((0..axes.len()).all(|k| axes.contains(&k)), "axes order dims' axes")]
#[debug_requires(
    eq!(Some(data.len()), dims.iter().try_fold(1_usize, |p, &d| p.checked_mul(d))),
    "data is dims' elements"
)]
#[must_use]
pub fn permuted<T: Copy>(data: &[T], dims: &[usize], axes: &[usize]) -> Vec<T> {
    let rank = dims.len();
    let mut strides = vec![1; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    let out_dims: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
    let mut out = Vec::with_capacity(data.len());
    let mut index = vec![0; rank];
    for _ in 0..data.len() {
        let at: usize = (0..rank).map(|k| index[k] * strides[axes[k]]).sum();
        out.push(data[at]);
        for k in (0..rank).rev() {
            index[k] += 1;
            if index[k] < out_dims[k] {
                break;
            }
            index[k] = 0;
        }
    }
    out
}

/// `range` cut into consecutive ranges of `width`, the last shorter.
///
/// ```
/// use fb_core::primitives::chunk_ranges;
///
/// let ranges: Vec<_> = chunk_ranges(2..9, 3).collect();
/// assert_eq!(ranges, [2..5, 5..8, 8..9]);
/// ```
#[debug_requires(lt!(0, width), "width is positive")]
pub fn chunk_ranges(
    range: Range<usize>,
    width: usize,
) -> impl Iterator<Item = Range<usize>> + Clone {
    let end = range.end;
    range
        .step_by(width)
        .map(move |a| a..a.saturating_add(width).min(end))
}

#[cfg(test)]
mod tests;
