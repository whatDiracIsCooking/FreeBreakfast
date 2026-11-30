//! The spherical AO overlap `S[μ][ν] = <μ|ν>` of a basis, computed on the
//! host: plain Rust on rayon's threads, no device and no kernel library.
//!
//! **The integral.** Two primitive s Gaussians of exponents `a` and `b` on
//! centers `A` and `B` overlap as
//!
//! ```text
//! <a|b> = (pi / p)^(3/2) exp(-mu |A - B|²),   p = a + b,  mu = a b / p
//! ```
//!
//! **The layout.** `S` is over the `2l+1` real solid harmonics of each
//! shell, through the basis's own Cartesian-to-spherical block
//! ([`fb_basis::solid_harmonic_block`], scaled by `sqrt((2l-1)!!)` as
//! [`fb_basis::spherical_transform_matrix`] scales it). Coefficients are
//! taken as given: place the basis `primitive_normalized()`, as the
//! pipeline does, and the result is the tree's S, contractions never
//! renormalized, so `diag(S)` is 1 only to the published coefficients'
//! rounding.
//!
//! **The lower triangle alone.** `S` is symmetric, and [`overlap`] returns
//! it packed: `(μ, ν)`, `ν <= μ`, at [`lower_index`], `n (n + 1) / 2`
//! values. Only the shell pairs `A >= B` are computed, one rayon task per
//! center, whose rows are one contiguous slice of the triangle
//! (the pool it is called in sets the thread count: a step's
//! [`HostPool`](crate::pool::HostPool), or rayon's global one by `RAYON_NUM_THREADS`).
//!
//! **Directly spherical.** [`overlap`] never forms a Cartesian integral. A
//! column of a shell's harmonic block is a harmonic polynomial `H` of
//! degree `l`, and Hobson's theorem gives
//! `H(r - A) exp(-a |r - A|²) = H(∇_A) exp(-a |r - A|²) / (2a)^l`. Both
//! derivatives pass outside the integral, and with `R = A - B`,
//! `∇_B = -∇_R`, so
//!
//! ```text
//! <a|b> = (-1)^lb / ((2a)^la (2b)^lb) * H_a(∇_R) H_b(∇_R) (pi / p)^(3/2) exp(-mu R²)
//! ```
//!
//! Only derivatives of the one total order `la + lb` enter, and those of a
//! Gaussian factor over the axes: `∂^t_X exp(-mu X²) = h_t(X) exp(-mu X²)`,
//! `h_0 = 1`, `h_(t+1) = -2 mu (X h_t + t h_(t-1))`. So a contracted shell
//! pair sums `h_t(X) h_u(Y) h_v(Z)`, `t + u + v = la + lb`, under a scalar
//! weight over its primitive pairs, and an element of the block is a sum
//! over the two harmonics' nonzero Cartesian terms of a lookup into that
//! sum. [`overlap_via_cartesian`] is the textbook route, Obara-Saika per
//! axis and a dense transform, kept to check and time against.
//!
//! **Negligible pairs.** The overlap of a primitive pair falls as
//! `exp(-mu R²)`, so a primitive pair with
//! `mu |A - B|² >= 40 + 4 (la + lb)` is skipped, and a pair of shells past
//! it for its smallest `mu` is left zero (see `is_negligible`). The test
//! is per pair, since a tight pair is negligible at a distance a diffuse
//! one is not; the primitive test is the one that pays, since between
//! atoms the tight primitives of a shell pair that is kept are mostly past
//! it.

use std::f64::consts::PI;

use crate::shells::{
    ShellData, centers, harmonic_sum, mu_min, norm2, obara_saika, per_center, via_cartesian,
};
use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics};
use fb_core::primitives::lower_index;

/// Whether a primitive pair of total momentum `order`, `r2` apart squared,
/// is negligible: `mu r²` at least `40 + 4 order`. Given a pair of shells'
/// smallest `mu`, whether every pair of its primitives is.
///
/// A primitive pair of the block is at most a polynomial of degree
/// `order` in `sqrt(mu) R` times `exp(-mu R²)`, with primitive-normalized
/// factors below one; at this bound `exp(-x)` is 4e-18 at order 0 and
/// outruns the polynomial at every higher one, and past it the term falls
/// with `mu` (`negligible_pairs_are_below_1e_15` checks through i, diffuse
/// and tight; `skipped_primitive_pairs_change_nothing` checks a kept pair
/// whose tight primitives are skipped).
fn is_negligible(mu: f64, r2: f64, order: usize) -> bool {
    mu * r2 >= 40.0 + 4.0 * order as f64
}

/// Whether every primitive pair of two shells `r2` apart squared is
/// negligible: [`is_negligible`] at their smallest `mu`.
fn pair_is_negligible(a: &ShellData, b: &ShellData, r2: f64) -> bool {
    is_negligible(mu_min(a, b), r2, a.l + b.l)
}

/// A primitive's weight `c / (2a)^l`: its coefficient with Hobson's
/// `1 / (2a)^l` folded in.
fn hobson(a: f64, c: f64, l: i32) -> f64 {
    c / (2.0 * a).powi(l)
}

/// What a block is built in: a few hundred doubles at i, one per rayon job.
struct Scratch {
    /// `h_t` of the three axes, `t <= la + lb`, at `axis * d + t`.
    h: Vec<f64>,
    /// The sum over primitive pairs of `weight h_t(X) h_u(Y) h_v(Z)`,
    /// `t + u + v = la + lb`, at `t * (la + lb + 1) + u`.
    top: Vec<f64>,
    /// The spherical block, `nsph_a` rows by `nsph_b` columns at
    /// `ia * nsph_b + ib`.
    out: Vec<f64>,
}

impl Scratch {
    /// Scratch for shells up to momentum `l_max`.
    fn new(l_max: usize) -> Scratch {
        let d = 2 * l_max + 1;
        Scratch {
            h: vec![0.0; 3 * d],
            top: vec![0.0; d * d],
            out: vec![0.0; d * d],
        }
    }
}

/// The spherical block `<a|b>` of two shells `r = A - B` apart with no
/// Cartesian integral formed, into `scratch.out`: the module's "Directly
/// spherical". Negligible primitive pairs are skipped; the shell pair is
/// not screened here.
fn block(
    a: &ShellData,
    va: &SolidHarmonics,
    b: &ShellData,
    vb: &SolidHarmonics,
    r: [f64; 3],
    scratch: &mut Scratch,
) {
    let Scratch { h, top, out } = scratch;
    let order = a.l + b.l;
    let d = order + 1;
    let r2 = norm2(r);
    if order == 0 {
        let mut sum = 0.0;
        for &(ax, wa) in &a.primitives {
            for &(bx, wb) in &b.primitives {
                let p = ax + bx;
                let mu = ax * bx / p;
                if is_negligible(mu, r2, 0) {
                    continue;
                }
                sum += wa * wb * (PI / p) * (PI / p).sqrt() * (-mu * r2).exp();
            }
        }
        out[0] = sum;
        return;
    }
    let top = &mut top[..d * d];
    top.fill(0.0);
    for &(ax, wa) in &a.primitives {
        for &(bx, wb) in &b.primitives {
            let p = ax + bx;
            let mu = ax * bx / p;
            if is_negligible(mu, r2, order) {
                continue;
            }
            for (axis, &x) in r.iter().enumerate() {
                let h = &mut h[axis * d..(axis + 1) * d];
                h[0] = 1.0;
                h[1] = -2.0 * mu * x;
                for t in 1..order {
                    h[t + 1] = -2.0 * mu * (t as f64).mul_add(h[t - 1], x * h[t]);
                }
            }
            let weight = wa * wb * (PI / p) * (PI / p).sqrt() * (-mu * r2).exp();
            let (hx, rest) = h.split_at(d);
            let (hy, hz) = rest.split_at(d);
            for t in 0..=order {
                let wx = weight * hx[t];
                for u in 0..=order - t {
                    top[t * d + u] = (wx * hy[u]).mul_add(hz[order - t - u], top[t * d + u]);
                }
            }
        }
    }
    let sign = if b.l.is_multiple_of(2) { 1.0 } else { -1.0 };
    harmonic_sum(va, vb, sign, |t, u| top[t * d + u], out);
}

/// The lower triangle of the overlap `S[μ][ν] = <μ|ν>` of `basis` over its
/// spherical layout, packed: `n (n + 1) / 2` values for `n = nao_sphe`,
/// `(μ, ν)`, `ν <= μ`, at [`lower_index`]`(μ, ν)`. `S` is symmetric, so the
/// upper triangle is never computed and never stored.
///
/// Each shell block is formed directly in the solid harmonics (the
/// module's "Directly spherical"); a negligible pair is left zero. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`.
///
/// A fresh triangle: [`overlap_into`] into a `Vec` of its own, for a caller
/// with no buffer to hand, a test or a reference.
#[must_use]
pub fn overlap(basis: &BasisSet) -> Vec<f64> {
    let mut s = vec![0.0; lower_index(basis.nao_sphe() as usize, 0)];
    overlap_into(basis, &mut s);
    s
}

/// [`overlap`] written into the caller's `s`, every value of it, so a step
/// builds the triangle in its staging and allocates nothing of its size.
///
/// One rayon task per center. Its functions' rows are one contiguous slice
/// of the packed triangle, so the tasks write disjoint `&mut` slices and
/// share only what they read; each zeroes its rows first.
#[debug_requires(
    s.len() == lower_index(basis.nao_sphe() as usize, 0),
    "s is the n (n + 1) / 2 lower triangle"
)]
pub fn overlap_into(basis: &BasisSet, s: &mut [f64]) {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let data = ShellData::all(basis, hobson);
    let centers = centers(&data, n);
    let l_max = views.len() - 1;
    per_center(
        &data,
        &centers,
        s,
        || Scratch::new(l_max),
        |scratch, _, a, b, r| {
            if pair_is_negligible(a, b, norm2(r)) {
                return None;
            }
            block(a, &views[a.l], b, &views[b.l], r, scratch);
            Some((&scratch.out[..], 1.0))
        },
    );
}

/// The contracted Cartesian block `<a|b>` of two shells, `ncart_a` rows by
/// `ncart_b` columns at `ia * ncart_b + ib`, the coefficients as given.
fn cartesian_block(a: &Shell, va: &SolidHarmonics, b: &Shell, vb: &SolidHarmonics) -> Vec<f64> {
    let (ca, cb) = (a.center(), b.center());
    let (ca, cb) = ([ca.x, ca.y, ca.z], [cb.x, cb.y, cb.z]);
    let d = vb.l() + 1;
    let mut block = vec![0.0; va.ncart() * vb.ncart()];
    for pa in a.primitives() {
        for pb in b.primitives() {
            let axes: Vec<Vec<f64>> = (0..3)
                .map(|k| obara_saika(va.l(), vb.l(), pa.exponent, pb.exponent, ca[k], cb[k]))
                .collect();
            let c = pa.coefficient * pb.coefficient;
            for (ia, &[i, j, k]) in va.powers().iter().enumerate() {
                for (ib, &[l, m, n]) in vb.powers().iter().enumerate() {
                    block[ia * vb.ncart() + ib] +=
                        c * axes[0][i * d + l] * axes[1][j * d + m] * axes[2][k * d + n];
                }
            }
        }
    }
    block
}

/// [`overlap`] by the textbook route, kept to check and time it against:
/// every Cartesian `<a|b>` of a shell pair by Obara-Saika per axis, then
/// `Uaᵀ <a|b> Ub`, with no pair screened. The same packed triangle to
/// rounding. One rayon task per shell.
#[must_use]
pub fn overlap_via_cartesian(basis: &BasisSet) -> Vec<f64> {
    let views = SolidHarmonics::through(basis);
    via_cartesian(
        basis,
        &views,
        || (),
        |(), a, va, b, vb| cartesian_block(a, va, b, vb),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shells::{count_pairs, place};

    /// How many of `basis`'s shell pairs `A >= B` [`overlap`] leaves zero as
    /// negligible, and how many pairs there are.
    fn negligible_pairs(basis: &BasisSet) -> (usize, usize) {
        count_pairs(&ShellData::all(basis, hobson), pair_is_negligible)
    }

    /// Two normalized s primitives: `<a|b> = (4 a b / p²)^(3/4)
    /// exp(-mu R²)`, on one center and apart, by both routes.
    #[test]
    fn two_s_primitives_have_the_closed_form() {
        let (a, b) = (0.9, 2.3);
        for z in [0.0, 1.4] {
            let basis = BasisSet::new(vec![
                place(0, &[a], &[1.0], [0.0; 3]),
                place(0, &[b], &[1.0], [0.0, 0.0, z]),
            ]);
            let s = overlap(&basis);
            let via = overlap_via_cartesian(&basis);
            let p = a + b;
            let want = (4.0 * a * b / (p * p)).powf(0.75) * (-a * b / p * z * z).exp();
            assert_eq!(s.len(), 3);
            assert!((s[0] - 1.0).abs() <= 1e-15 && (s[2] - 1.0).abs() <= 1e-15);
            assert!((s[1] - want).abs() <= 1e-15 * want, "{} vs {want}", s[1]);
            assert!(
                (via[1] - want).abs() <= 1e-15 * want,
                "{} vs {want}",
                via[1]
            );
        }
    }

    /// A primitive of every momentum through i, alone on its center, is a
    /// unit-norm function in every spherical component: the harmonic scale
    /// and the primitive normalization agree, by both routes.
    #[test]
    fn a_primitive_of_every_momentum_is_normalized() {
        for l in 0..=6 {
            let basis = BasisSet::new(vec![place(l, &[1.7], &[1.0], [0.3, -0.2, 0.5])]);
            for (route, s) in [
                ("spherical", overlap(&basis)),
                ("via cartesian", overlap_via_cartesian(&basis)),
            ] {
                for m in 0..(2 * l + 1) as usize {
                    for k in 0..m {
                        assert!(s[lower_index(m, k)].abs() <= 1e-14, "{route}, l {l}");
                    }
                    let diag = s[lower_index(m, m)];
                    assert!((diag - 1.0).abs() <= 1e-14, "{route}, l {l}, m {m}: {diag}");
                }
            }
        }
    }

    /// The two routes agree on contracted shells of every pair of momenta
    /// through i, off every axis, at a distance where the overlap is
    /// large, to 1e-14.
    #[test]
    fn the_routes_agree_through_i() {
        for la in 0..=6 {
            for lb in 0..=6 {
                let basis = BasisSet::new(vec![
                    place(lb, &[1.3, 0.5], &[0.7, 0.4], [0.0; 3]),
                    place(la, &[0.8, 2.1], &[0.3, 0.9], [0.48, -0.6, 0.64]),
                ]);
                let (s, via) = (overlap(&basis), overlap_via_cartesian(&basis));
                for (k, (got, want)) in s.iter().zip(&via).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-14,
                        "<{la}|{lb}> [{k}]: {got:e} vs {want:e}"
                    );
                }
            }
        }
    }

    /// A shell pair that is kept, whose tight primitives are past
    /// `is_negligible`'s bound and skipped (`mu r²` about 1800 for the
    /// tight pair, about 0.6 for the diffuse): the direct route agrees
    /// with the unscreened Cartesian one through i, to 1e-14.
    #[test]
    fn skipped_primitive_pairs_change_nothing() {
        let r = [0.96, -1.2, 1.28];
        let r2: f64 = r.iter().map(|x| x * x).sum();
        assert!(is_negligible(450.0, r2, 12) && !is_negligible(0.15, r2, 0));
        for la in 0..=6 {
            for lb in 0..=6 {
                let basis = BasisSet::new(vec![
                    place(lb, &[900.0, 0.3], &[0.2, 0.8], [0.0; 3]),
                    place(la, &[0.3, 900.0], &[0.8, 0.2], r),
                ]);
                assert_eq!(negligible_pairs(&basis), (0, 3), "<{la}|{lb}>");
                let (s, via) = (overlap(&basis), overlap_via_cartesian(&basis));
                for (k, (got, want)) in s.iter().zip(&via).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-14,
                        "<{la}|{lb}> [{k}]: {got:e} vs {want:e}"
                    );
                }
            }
        }
    }

    /// Just past `is_negligible`'s bound, where what it drops is
    /// largest, the full block of every pair of momenta through i is under
    /// 1e-15, by the Cartesian route, which screens nothing: contracted
    /// shells, off every axis; diffuse exponents, and tight ones.
    #[test]
    fn negligible_pairs_are_below_1e_15() {
        for (ea, eb) in [([0.8, 2.1], [1.3, 0.5]), ([800.0, 2100.0], [1300.0, 500.0])] {
            let (a_min, b_min) = (ea[0], eb[1]);
            let mu = a_min * b_min / (a_min + b_min);
            for la in 0..=6 {
                for lb in 0..=6 {
                    let order = (la + lb) as usize;
                    let distance = ((40.0 + 4.0 * order as f64) / mu).sqrt() * 1.0001;
                    let r = [0.48, -0.6, 0.64].map(|c| c * distance);
                    let basis = BasisSet::new(vec![
                        place(lb, &eb, &[0.7, 0.4], [0.0; 3]),
                        place(la, &ea, &[0.3, 0.9], r),
                    ]);
                    assert_eq!(negligible_pairs(&basis), (1, 3), "<{la}|{lb}>");
                    let (s, via) = (overlap(&basis), overlap_via_cartesian(&basis));
                    let (na, nb) = ((2 * la + 1) as usize, (2 * lb + 1) as usize);
                    let mut largest = 0.0_f64;
                    for row in nb..nb + na {
                        let cols = lower_index(row, 0)..lower_index(row, 0) + nb;
                        assert!(s[cols.clone()].iter().all(|&v| v == 0.0));
                        largest = via[cols].iter().fold(largest, |m, v| m.max(v.abs()));
                    }
                    assert!(largest <= 1e-15, "<{la}|{lb}>, mu {mu}: {largest:e}");
                }
            }
        }
    }
}
