//! What the four host integrals share around their block maths: a shell
//! as the direct routes read it ([`ShellData`]), the shells grouped by
//! center ([`centers`]), the rayon driver over a packed lower triangle one
//! task per center ([`per_center`]) and the textbook route's one task per
//! shell ([`via_cartesian`]), the harmonic contraction of a top-order sum
//! ([`harmonic_sum`]) and the one-axis Obara-Saika overlaps S and T's
//! textbook routes start from ([`obara_saika`]); and the Gaussian
//! factors S and T's direct routes share: Hobson's weight ([`hobson`]),
//! the primitive pair's s overlap ([`ss_overlap`]) and its derivatives per
//! axis ([`gaussian_derivatives`]), with the bound past which a Gaussian
//! tail is dropped, every integral's ([`tail_bound`]), and the one screen
//! S, T, V and the plane waves test a primitive pair and a pair of shells
//! with ([`is_negligible`], [`pair_is_negligible`]).
//!
//! Each integral keeps its own block, its screen's order and scale, and
//! its own scratch; the drivers take the block as a closure and build one
//! scratch per rayon job (`for_each_init`), never per pair.

use std::f64::consts::PI;

use fb_basis::{BasisSet, Shell, SolidHarmonics, to_spherical};
use fb_core::primitives::{lower_index, split_rows};
use rayon::prelude::*;

/// `shell`'s momentum as an index.
pub(crate) fn momentum(shell: &Shell) -> usize {
    #[expect(
        clippy::cast_sign_loss,
        reason = "Shell::new refuses a negative momentum in every build"
    )]
    let l = shell.angular_momentum() as usize;
    l
}

/// The first spherical function of `basis`'s shell `index`.
pub(crate) fn first_function(basis: &BasisSet, index: usize) -> usize {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "BasisSet's constructors refuse a basis past i32::MAX functions, a shell at least one"
    )]
    let shell = index as u32;
    basis.ao_offset_sphe(shell) as usize
}

/// `n`, a momentum or a power, as the `i32` `powi`, `binomial` and the
/// harmonics take; one past `i32` saturates.
pub(crate) fn small(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

/// The squared length of `r`.
pub(crate) fn norm2(r: [f64; 3]) -> f64 {
    r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
}

/// `a - b`.
pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `40 + 4 order`: the `x` past which a Gaussian tail `exp(-x)`, times
/// the polynomial of degree `order` the momenta put in front of it, is
/// dropped. S, T and V's negligible pairs and the Boys function's far field
/// ([`crate::hermite::is_far`]) are each this bound at their own `order`
/// (V's raised by its Coulomb factor); each module says why it holds there.
pub(crate) fn tail_bound(order: usize) -> f64 {
    40.0 + 4.0 * order as f64
}

/// Whether a primitive pair, `r2` apart squared, is negligible: `mu r²` at
/// least [`tail_bound`]`(order) + ln(max(scale, 1))`. `order` is the degree
/// of the polynomial in `sqrt(mu) R` the integral puts in front of
/// `exp(-mu R²)` (`la + lb` for S, V and the plane waves, `la + lb + 2` for
/// T), and `scale` the most anything else can raise the pair above that
/// product, 1 where nothing does (V's Coulomb factor and coefficients).
/// Each caller's module says why the bound holds there.
///
/// At `scale` 1 the bound is `tail_bound(order)` exactly: `ln(1)` is `+0`,
/// and adding it changes no double (`scale_one_is_the_tail_bound`).
pub(crate) fn is_negligible(mu: f64, r2: f64, order: usize, scale: f64) -> bool {
    mu * r2 >= tail_bound(order) + scale.max(1.0).ln()
}

/// Whether every primitive pair of two shells `r2` apart squared is
/// negligible: [`is_negligible`] at their smallest `mu` ([`mu_min`]), which
/// holds for every pair of their primitives, since a larger exponent
/// raises `mu`. `order` and `scale` are as there; a `scale` that falls as an
/// exponent rises (V's `1 / p`) is taken at the shells' smallest exponents
/// and largest weights.
pub(crate) fn pair_is_negligible(
    a: &ShellData,
    b: &ShellData,
    r2: f64,
    order: usize,
    scale: f64,
) -> bool {
    is_negligible(mu_min(a, b), r2, order, scale)
}

/// A primitive's weight `c / (2a)^l`: its coefficient with Hobson's
/// `1 / (2a)^l` folded in, S and T's [`ShellData::all`] weight.
pub(crate) fn hobson(a: f64, c: f64, l: i32) -> f64 {
    c / (2.0 * a).powi(l)
}

/// `w (pi / p)^(3/2) exp(-mu r²)`: the overlap of two s primitives of
/// exponent sum `p`, `r2` apart squared, under the weight `w`.
pub(crate) fn ss_overlap(w: f64, p: f64, mu: f64, r2: f64) -> f64 {
    w * (PI / p) * (PI / p).sqrt() * (-mu * r2).exp()
}

/// The derivatives of a Gaussian per axis,
/// `∂^t_X exp(-mu X²) = h_t(X) exp(-mu X²)`, `h_0 = 1`,
/// `h_(t+1) = -2 mu (X h_t + t h_(t-1))`, for each axis of `r` and
/// `t <= top`, into `h` at `axis * (top + 1) + t`. `top` is at least 1.
pub(crate) fn gaussian_derivatives(mu: f64, r: [f64; 3], top: usize, h: &mut [f64]) {
    let d = top + 1;
    for (axis, &x) in r.iter().enumerate() {
        let h = &mut h[axis * d..(axis + 1) * d];
        h[0] = 1.0;
        h[1] = -2.0 * mu * x;
        for t in 1..top {
            h[t + 1] = -2.0 * mu * (t as f64).mul_add(h[t - 1], x * h[t]);
        }
    }
}

/// The highest momentum `basis` holds, 0 for a basis with no shells: the
/// last index of [`SolidHarmonics::through`].
pub(crate) fn l_max(basis: &BasisSet) -> usize {
    basis.shells().iter().map(momentum).max().unwrap_or(0)
}

/// One shell as the direct routes read it, the pair-independent factors
/// computed once.
pub(crate) struct ShellData {
    /// The angular momentum.
    pub(crate) l: usize,
    /// The center, in bohr.
    pub(crate) center: [f64; 3],
    /// The shell's first spherical function.
    pub(crate) row0: usize,
    /// Each primitive's exponent `a` and weight `w`: its coefficient with
    /// whatever the integral folds in (the `weight` of [`ShellData::all`]).
    pub(crate) primitives: Vec<(f64, f64)>,
    /// The smallest exponent.
    pub(crate) min_exponent: f64,
    /// The largest `|w|`, V's bound on a pair.
    pub(crate) max_weight: f64,
    /// `sum w / sqrt(a)`, the metric's far-field strength: with its
    /// weights, the shell's multipole moment up to the harmonic's own
    /// factor.
    pub(crate) strength: f64,
    /// Each primitive's exponent's place in its center's distinct
    /// exponents: V's, empty until V sets it.
    pub(crate) places: Vec<usize>,
}

impl ShellData {
    /// Every shell of `basis`, in order, each primitive's weight
    /// `weight(a, c, l)` of its exponent `a`, coefficient `c` and the
    /// shell's momentum `l`.
    pub(crate) fn all(basis: &BasisSet, weight: impl Fn(f64, f64, i32) -> f64) -> Vec<Self> {
        basis
            .shells()
            .iter()
            .enumerate()
            .map(|(index, shell)| {
                let l = shell.angular_momentum();
                let c = shell.center();
                let primitives: Vec<(f64, f64)> = shell
                    .primitives()
                    .iter()
                    .map(|p| (p.exponent, weight(p.exponent, p.coefficient, l)))
                    .collect();
                Self {
                    l: momentum(shell),
                    center: [c.x, c.y, c.z],
                    row0: first_function(basis, index),
                    min_exponent: primitives.iter().fold(f64::INFINITY, |m, p| m.min(p.0)),
                    max_weight: primitives.iter().fold(0.0, |m, p| m.max(p.1.abs())),
                    strength: primitives.iter().map(|(a, w)| w / a.sqrt()).sum(),
                    places: Vec::new(),
                    primitives,
                }
            })
            .collect()
    }

    /// The spherical function count.
    pub(crate) fn nsph(&self) -> usize {
        2 * self.l + 1
    }
}

/// The smallest `mu = a b / (a + b)` of a pair of shells.
pub(crate) fn mu_min(a: &ShellData, b: &ShellData) -> f64 {
    a.min_exponent * b.min_exponent / (a.min_exponent + b.min_exponent)
}

/// A run of consecutive shells on one center, an atom's.
pub(crate) struct Center {
    /// The shells.
    pub(crate) shells: std::ops::Range<usize>,
    /// The spherical functions, the rows of the triangle the center owns.
    pub(crate) rows: std::ops::Range<usize>,
    /// The largest momentum among its shells.
    pub(crate) l_max: usize,
    /// The position, in bohr.
    pub(crate) at: [f64; 3],
}

/// The shells of `data` grouped into [`Center`]s, in order, of a basis of
/// `n` spherical functions.
#[expect(
    clippy::float_cmp,
    reason = "one atom's shells carry the same stored center, bit for bit"
)]
pub(crate) fn centers(data: &[ShellData], n: usize) -> Vec<Center> {
    let mut out: Vec<Center> = Vec::new();
    for (index, shell) in data.iter().enumerate() {
        match out.last_mut() {
            Some(last) if last.at == shell.center => {
                last.shells.end = index + 1;
                last.l_max = last.l_max.max(shell.l);
            }
            _ => out.push(Center {
                shells: index..index + 1,
                rows: shell.row0..n,
                l_max: shell.l,
                at: shell.center,
            }),
        }
    }
    for i in 1..out.len() {
        out[i - 1].rows.end = out[i].rows.start;
    }
    out
}

/// The packed lower triangle `out` of the shells `data` grouped as
/// `centers`, every value of it, one rayon task per center.
///
/// A center's functions' rows are one contiguous slice of the triangle, so
/// the tasks write disjoint `&mut` slices and share only what they read;
/// each zeroes its rows first, so a fresh buffer's pages are touched first
/// by the thread that writes them. A task walks the centers `cb <= ca` and
/// their shell pairs `A >= B`, of a center with itself only `b <= a`, and
/// asks `block(scratch, (ca, cb), a, b, r)` for each, `r = A - B` between
/// the two centers: `None` leaves the pair zero, and `Some((block, scale))`
/// writes `scale` times the `nsph_a × nsph_b` block at `ia * nsph_b + ib`.
/// `scratch` is one `init()` per rayon job.
pub(crate) fn per_center<S, F>(
    data: &[ShellData],
    centers: &[Center],
    out: &mut [f64],
    init: impl Fn() -> S + Sync + Send,
    block: F,
) where
    S: Send,
    F: for<'s> Fn(
            &'s mut S,
            (usize, usize),
            &ShellData,
            &ShellData,
            [f64; 3],
        ) -> Option<(&'s [f64], f64)>
        + Sync
        + Send,
{
    let rows = split_rows(out, centers.iter().map(|c| c.rows.clone()));
    rows.into_par_iter()
        .enumerate()
        .for_each_init(init, |scratch, (ca, rows)| {
            rows.fill(0.0);
            let center_a = &centers[ca];
            let start = lower_index(center_a.rows.start, 0);
            for (cb, center_b) in centers[..=ca].iter().enumerate() {
                let r = sub(center_a.at, center_b.at);
                for sa in center_a.shells.clone() {
                    let a = &data[sa];
                    // A center with itself: the shell pairs `b <= a`.
                    let last = if cb == ca {
                        sa + 1
                    } else {
                        center_b.shells.end
                    };
                    for (sb, b) in data[..last].iter().enumerate().skip(center_b.shells.start) {
                        let Some((values, scale)) = block(scratch, (ca, cb), a, b, r) else {
                            continue;
                        };
                        let nsb = b.nsph();
                        for ia in 0..a.nsph() {
                            // Shells are laid out in order, so an earlier
                            // shell's columns are all below the diagonal.
                            let cols = if sa == sb { ia + 1 } else { nsb };
                            let at = lower_index(a.row0 + ia, b.row0) - start;
                            for (to, from) in
                                rows[at..at + cols].iter_mut().zip(&values[ia * nsb..])
                            {
                                *to = scale * from;
                            }
                        }
                    }
                }
            }
        });
}

/// An integral's packed lower triangle by its textbook route, kept to
/// check and time against: `block(scratch, a, va, b, vb)` the contracted
/// Cartesian block of each shell pair `A >= B`, `ncart_a × ncart_b` at
/// `ia * ncart_b + ib`, then `Uaᵀ block Ub`. One rayon task per shell, one
/// `init()` per rayon job; `views` the harmonics of every momentum by `l`.
pub(crate) fn via_cartesian<S: Send>(
    basis: &BasisSet,
    views: &[SolidHarmonics],
    init: impl Fn() -> S + Sync + Send,
    block: impl Fn(&mut S, &Shell, &SolidHarmonics, &Shell, &SolidHarmonics) -> Vec<f64> + Sync + Send,
) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let shells = basis.shells();
    let row0 = |shell: usize| {
        if shell == shells.len() {
            n
        } else {
            first_function(basis, shell)
        }
    };
    let mut out = vec![0.0; lower_index(n, 0)];
    let rows = split_rows(&mut out, (0..shells.len()).map(|i| row0(i)..row0(i + 1)));

    rows.into_par_iter()
        .enumerate()
        .for_each_init(init, |scratch, (sa, rows)| {
            let a = &shells[sa];
            let va = &views[momentum(a)];
            let start = lower_index(row0(sa), 0);
            for (sb, b) in shells[..=sa].iter().enumerate() {
                let vb = &views[momentum(b)];
                let block = to_spherical(&block(scratch, a, va, b, vb), va, vb);
                let nsb = vb.nsph();
                for ia in 0..va.nsph() {
                    let cols = if sa == sb { ia + 1 } else { nsb };
                    let at = lower_index(row0(sa) + ia, row0(sb)) - start;
                    rows[at..at + cols].copy_from_slice(&block[ia * nsb..ia * nsb + cols]);
                }
            }
        });
    out
}

/// `scale` times the sum over the two columns' nonzero terms of
/// `c_a c_b get(t_a + t_b, u_a + u_b)`, for every pair of spherical
/// functions of the two momenta, into `out`, `nsph_a` rows by `nsph_b`
/// columns at `ia * nsph_b + ib`: what turns a top-order sum (Hobson's
/// theorem: `H(r) exp(-a r²) = H(∇) exp(-a r²) / (2a)^l`) into the
/// spherical block.
pub(crate) fn harmonic_sum(
    va: &SolidHarmonics,
    vb: &SolidHarmonics,
    scale: f64,
    get: impl Fn(usize, usize) -> f64,
    out: &mut [f64],
) {
    let nsb = vb.nsph();
    for (ia, row) in out[..va.nsph() * nsb].chunks_exact_mut(nsb).enumerate() {
        let column_a = va.column(ia);
        for (jb, value) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for ta in column_a {
                let mut inner = 0.0;
                for tb in vb.column(jb) {
                    inner = tb.c.mul_add(get(ta.t + tb.t, ta.u + tb.u), inner);
                }
                sum += ta.c * inner;
            }
            *value = scale * sum;
        }
    }
}

/// The one-axis Obara-Saika overlaps `s_ij`, `i <= la`, `j <= lb`, of
/// `x_A^i x_B^j exp(-a x_A² - b x_B²)`, at `i * (lb + 1) + j`:
/// `s_00 = sqrt(pi / p) exp(-mu X²)`,
/// `s_(i+1)j = X_PA s_ij + (i s_(i-1)j + j s_i(j-1)) / (2p)` and its `j`
/// twin.
pub(crate) fn obara_saika(la: usize, lb: usize, a: f64, b: f64, xa: f64, xb: f64) -> Vec<f64> {
    let p = a + b;
    let xp = (a * xa + b * xb) / p;
    let (pa, pb) = (xp - xa, xp - xb);
    let half = 0.5 / p;
    let d = lb + 1;
    let mut s = vec![0.0; (la + 1) * d];
    s[0] = (PI / p).sqrt() * (-a * b / p * (xa - xb).powi(2)).exp();
    for j in 0..lb {
        let below = if j > 0 { s[j - 1] } else { 0.0 };
        s[j + 1] = pb * s[j] + half * j as f64 * below;
    }
    for i in 0..la {
        for j in 0..=lb {
            let down_i = if i > 0 { s[(i - 1) * d + j] } else { 0.0 };
            let down_j = if j > 0 { s[i * d + j - 1] } else { 0.0 };
            s[(i + 1) * d + j] = pa * s[i * d + j] + half * (i as f64 * down_i + j as f64 * down_j);
        }
    }
    s
}

/// A primitive-normalized shell placed at `at`.
#[cfg(test)]
pub(crate) fn place(l: i32, exponents: &[f64], coefficients: &[f64], at: [f64; 3]) -> Shell {
    let mut center = Shell::zipped(0, &[1.0], &[1.0], Default::default()).center();
    center.x = at[0];
    center.y = at[1];
    center.z = at[2];
    fb_basis::ShellStamp::zipped(l, exponents, coefficients)
        .primitive_normalized()
        .place(center)
}

/// How many of the shell pairs `A > B` of `data` pass `test(a, b, r²)`,
/// `r = A - B`, and how many pairs `A >= B` there are.
#[cfg(test)]
pub(crate) fn count_pairs(
    data: &[ShellData],
    test: impl Fn(&ShellData, &ShellData, f64) -> bool + Sync,
) -> (usize, usize) {
    let count: usize = data
        .par_iter()
        .enumerate()
        .map(|(sa, a)| {
            data[..sa]
                .iter()
                .filter(|b| test(a, b, norm2(sub(a.center, b.center))))
                .count()
        })
        .sum();
    (count, fb_core::primitives::triangle_len(data.len()))
}

/// Every pair of momenta `(la, lb)` through i.
#[cfg(test)]
pub(crate) fn through_i() -> impl Iterator<Item = (i32, i32)> {
    (0..=6).flat_map(|la| (0..=6).map(move |lb| (la, lb)))
}

/// A basis of two shells, each `(l, exponents, coefficients)`: `b` at the
/// origin, then `a` at `r`, both primitive-normalized.
#[cfg(test)]
pub(crate) fn two_shells(
    b: (i32, &[f64], &[f64]),
    a: (i32, &[f64], &[f64]),
    r: [f64; 3],
) -> BasisSet {
    BasisSet::new(vec![
        place(b.0, b.1, b.2, [0.0; 3]),
        place(a.0, a.1, a.2, r),
    ])
}

/// The `a`-by-`b` block of a [`two_shells`] triangle, the pair between the
/// two centers, row by row.
#[cfg(test)]
#[expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
pub(crate) fn cross_block(v: &[f64], la: i32, lb: i32) -> Vec<f64> {
    let (na, nb) = ((2 * la + 1) as usize, (2 * lb + 1) as usize);
    (nb..nb + na)
        .flat_map(|row| {
            v[lower_index(row, 0)..lower_index(row, 0) + nb]
                .iter()
                .copied()
        })
        .collect()
}

/// `got` against `want`, element by element, within `bar`.
#[cfg(test)]
pub(crate) fn assert_within(got: &[f64], want: &[f64], bar: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: the length");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= bar, "{label} [{k}]: {g:e} vs {w:e}");
    }
}

#[cfg(test)]
mod tests {
    use fb_basis::BasisSet;

    use super::{is_negligible, l_max, tail_bound, two_shells};

    /// At `scale` 1, or below it, the screen is `mu r² >= tail_bound(order)`
    /// to the last bit, the test S, T and the plane waves made before they
    /// shared V's: `ln(1)` is `+0`, the bound plus it is the bound, and at
    /// the bound and one double either side the answer is the same.
    #[test]
    fn scale_one_is_the_tail_bound() {
        assert_eq!(1.0_f64.ln().to_bits(), 0.0_f64.to_bits());
        for order in 0..=14 {
            let bound = tail_bound(order);
            assert_eq!((bound + 1.0_f64.ln()).to_bits(), bound.to_bits());
            for x in [bound.next_down(), bound, bound.next_up()] {
                for scale in [1.0, 0.5, 0.0] {
                    assert_eq!(is_negligible(x, 1.0, order, scale), x >= bound);
                }
            }
        }
    }

    /// Catches an `l_max` that is not the highest momentum, which only the
    /// Boys-order contracts read: no other case kills its mutants.
    #[test]
    fn l_max_is_the_highest_momentum_and_zero_for_none() {
        assert_eq!(l_max(&BasisSet::default()), 0);
        assert_eq!(
            l_max(&two_shells(
                (3, &[1.0], &[1.0]),
                (2, &[1.0], &[1.0]),
                [1.0, 0.0, 0.0]
            )),
            3
        );
    }
}
