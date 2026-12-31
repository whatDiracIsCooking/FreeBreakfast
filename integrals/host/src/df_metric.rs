//! The density-fitting Coulomb metric `M[P][Q] = (P|Q)`, the two-center
//! two-electron integral over an aux basis, computed on the host: plain
//! Rust on rayon's threads, no device and no kernel library.
//!
//! **The integral.** For two primitive Cartesian Gaussians of exponents `a`
//! and `b` on centers `A` and `B`, McMurchie-Davidson with one function per
//! electron (Helgaker, "Molecular Electronic-Structure Theory", 9.9):
//!
//! ```text
//! (a|b) = 2 pi^(5/2) / (a b sqrt(a + b))
//!         * (-1)^lb * sum_{tuv} sum_{t'u'v'} E^a_tuv E^b_t'u'v' R_{t+t',u+u',v+v'}
//! ```
//!
//! - `E` is the one-center Hermite expansion of a monomial,
//!   `x^i exp(-a x²) = sum_t E^i_t Λ_t` (`one_center`). It is zero
//!   unless `i - t` is even, which is why the sign of the second function's
//!   Hermite derivatives is `(-1)^lb` for the whole shell.
//! - `R_tuv` are the Hermite Coulomb integrals at `alpha = a b / (a + b)`
//!   over `A - B`, from the Boys function `F_n(alpha |A - B|²)`
//!   (`crate::boys`) by the usual recurrence.
//!
//! **The layout.** `M` is over the `2l+1` real solid harmonics of each
//! shell, through the basis's own Cartesian-to-spherical block
//! ([`fb_basis::solid_harmonic_block`], scaled by `sqrt((2l-1)!!)` as
//! [`fb_basis::spherical_transform_matrix`] scales it). Coefficients are
//! taken as given: place the set `primitive_normalized()`, as the DF steps
//! do, and the result is the C++ tree's Cartesian metric (`metric_class`)
//! carried to the solid harmonics.
//!
//! **The lower triangle alone.** `M` is symmetric, and [`metric`] returns
//! it packed: `(P, Q)`, `Q <= P`, at [`lower_index`], `n (n + 1) / 2`
//! values. Only the shell pairs `A >= B` are computed, one rayon task per
//! center, whose rows are one contiguous slice of the triangle
//! (the pool it is called in sets the thread count: a step's
//! [`HostPool`](crate::pool::HostPool), or rayon's global one by `RAYON_NUM_THREADS`).
//!
//! **Directly spherical.** [`metric`] never forms a Cartesian integral. A
//! column of that block is a harmonic polynomial `H` of degree `l`, and
//! Hobson's theorem gives `H(r) exp(-a r²) = H(∇_A) exp(-a r²) / (2a)^l`:
//! a spherical Gaussian is the Hermite Gaussians of the top order alone,
//! under `H`'s coefficients. So `E` above drops out, the exponents enter
//! only through a scalar weight, a contracted shell pair sums
//! `R_tuv`, `t + u + v = la + lb`, over its primitive pairs, and an
//! element of the block is a sum over the two harmonics' nonzero Cartesian
//! terms of a lookup into that sum.
//! [`metric_via_cartesian`] is the route through `E` and the Cartesian
//! integrals, kept to check and time against.
//!
//! **The far field.** Once `x = alpha |A - B|²` is large, `exp(-x)` is
//! nothing beside the Boys values, `F_n(x) = (2n-1)!! / (2x)^n *
//! sqrt(pi / x) / 2`, and `R_tuv` is `sqrt(pi / alpha) / 2` times the
//! `tuv` derivative of `1 / |A - B|`: the exponents are left in a scalar
//! alone, and that scalar factors over the two shells. So for a pair of
//! centers the block of each `(la, lb)` is built once, from one table of
//! those derivatives, and every far pair of shells on them is that block
//! times the product of two per-shell strengths: no Boys function, no
//! recurrence and no harmonic sum of its own. A pair is far when
//! `alpha |A - B|² >= 40 + 4 (la + lb)` for its smallest `alpha`, where
//! what is dropped is under 1e-17 of what is kept; the test is per pair
//! of shells, since a tight pair is far at a distance a diffuse one is
//! not.
//!
//! The Boys tables reach order 20, so shells through `l = 10`; the
//! carried sets reach i.

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics};
use fb_core::le;
use fb_core::primitives::{double_factorial_odd, lower_index};

use crate::boys::{MAX_ORDER, boys};
use crate::hermite::{HermiteCoulomb, hermite_expansion, is_far};
use crate::shells::{
    ShellData, centers, harmonic_sum, l_max, mu_min, norm2, per_center, small, via_cartesian,
};

/// The one-center Hermite expansion `E^i_t` of
/// `x^i exp(-a x²) = sum_t E^i_t Λ_t`, `Λ_t` the `t`-th derivative of the
/// Gaussian in its center, `i, t <= l`, at `i * (l + 1) + t`:
/// [`hermite_expansion`] with no second center.
fn one_center(l: usize, a: f64) -> Vec<f64> {
    let mut e = vec![0.0; (l + 1) * (l + 1)];
    hermite_expansion(l, 0, a, 0.0, 0.0, &mut e);
    e
}

/// The contracted Cartesian block `(a|b)` of two shells, `ncart_a` rows by
/// `ncart_b` columns at `ia * ncart_b + ib`, the coefficients as given.
fn cartesian_block(
    a: &Shell,
    va: &SolidHarmonics,
    b: &Shell,
    vb: &SolidHarmonics,
    table: &mut HermiteCoulomb,
) -> Vec<f64> {
    let (ca, cb) = (a.center(), b.center());
    let r = [ca.x - cb.x, ca.y - cb.y, ca.z - cb.z];
    let (da, db) = (va.l() + 1, vb.l() + 1);
    let sign = if vb.l().is_multiple_of(2) { 1.0 } else { -1.0 };
    let mut block = vec![0.0; va.ncart() * vb.ncart()];
    for pa in a.primitives() {
        let ea = one_center(va.l(), pa.exponent);
        for pb in b.primitives() {
            let eb = one_center(vb.l(), pb.exponent);
            let (ax, bx) = (pa.exponent, pb.exponent);
            table.fill(va.l() + vb.l(), ax * bx / (ax + bx), r);
            let scale = sign * TWO_PI_POW_5_2 / (ax * bx * (ax + bx).sqrt())
                * pa.coefficient
                * pb.coefficient;
            for (ia, &[i, j, k]) in va.powers().iter().enumerate() {
                for (ib, &[l, m, n]) in vb.powers().iter().enumerate() {
                    // E^i_t is zero unless i - t is even: step by two.
                    let mut sum = 0.0;
                    for t in (i % 2..=i).step_by(2) {
                        for u in (j % 2..=j).step_by(2) {
                            for v in (k % 2..=k).step_by(2) {
                                let e_a = ea[i * da + t] * ea[j * da + u] * ea[k * da + v];
                                for tt in (l % 2..=l).step_by(2) {
                                    for uu in (m % 2..=m).step_by(2) {
                                        for vv in (n % 2..=n).step_by(2) {
                                            sum += e_a
                                                * eb[l * db + tt]
                                                * eb[m * db + uu]
                                                * eb[n * db + vv]
                                                * table.get(t + tt, u + uu, v + vv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    block[ia * vb.ncart() + ib] += scale * sum;
                }
            }
        }
    }
    block
}

/// `2 pi^(5/2)`, the two-center Coulomb integral's constant.
const TWO_PI_POW_5_2: f64 = 2.0 * 17.493_418_327_624_862;

/// `pi³`, the far field's: `2 pi^(5/2)` times `sqrt(pi) / 2`.
const PI_CUBED: f64 = PI * PI * PI;

/// A primitive's weight `c / (a (2a)^l)`: its coefficient with Hobson's
/// `1 / (2a)^l` and the integral's `1 / a` folded in, so that
/// [`ShellData::strength`] is the shell's far-field strength.
fn weight(a: f64, c: f64, l: i32) -> f64 {
    c / (a * (2.0 * a).powi(l))
}

/// What a near pair's block is built in.
struct NearScratch {
    /// The Hermite Coulomb integrals of one primitive pair.
    table: HermiteCoulomb,
    /// The sum over primitive pairs of `weight * R_tuv`,
    /// `t + u + v = la + lb`, at `t * (la + lb + 1) + u`.
    top: Vec<f64>,
    /// The spherical block, `nsph_a` rows by `nsph_b` columns at
    /// `ia * nsph_b + ib`.
    out: Vec<f64>,
}

/// What one rayon job builds blocks in: one per job, not per task and
/// never per pair. The tables are a few hundred KiB at i.
struct Scratch {
    /// A near pair's.
    near: NearScratch,
    /// The derivatives of `1 / |r|` of one pair of centers.
    far_table: HermiteCoulomb,
    /// The far-field blocks of one pair of centers, one per `(la, lb)` at
    /// `la * side + lb`, laid out as a near pair's.
    far_blocks: Vec<Vec<f64>>,
    /// Which of `far_blocks` are this pair of centers'.
    far_ready: Vec<bool>,
    /// The pair of centers `far_table` and `far_blocks` were built for.
    far_for: Option<(usize, usize)>,
    /// `far_blocks`' side, the largest momentum plus one.
    side: usize,
}

impl Scratch {
    /// Scratch for shells up to momentum `l_max`.
    fn new(l_max: usize) -> Self {
        let nsph = 2 * l_max + 1;
        let d = 2 * l_max + 1;
        let side = l_max + 1;
        Self {
            near: NearScratch {
                table: HermiteCoulomb::new(2 * l_max),
                top: vec![0.0; d * d],
                out: vec![0.0; nsph * nsph],
            },
            far_table: HermiteCoulomb::new(2 * l_max),
            far_blocks: vec![vec![0.0; nsph * nsph]; side * side],
            far_ready: vec![false; side * side],
            far_for: None,
            side,
        }
    }
}

/// The spherical block `(a|b)` of two shells `r` apart with no Cartesian
/// integral formed, into `scratch.out`.
///
/// A column of a shell's Cartesian-to-spherical block is a harmonic
/// polynomial `H`, and for one of degree `l` (Hobson's theorem)
/// `H(r) exp(-a r²) = H(∇) exp(-a r²) / (2a)^l`: only the Hermite
/// Gaussians of the top order `t + u + v = l` enter, with `H`'s own
/// coefficients. So the Hermite expansion drops out, a primitive pair
/// contributes `R_tuv` of the one order `la + lb` under a scalar weight,
/// and an element of the block is a sum over the two columns' nonzero
/// terms of a lookup into that sum: no Cartesian-indexed matrix is formed
/// and no dense transform runs.
///
/// Two s shells are one Boys value per primitive pair, with no table.
fn near_block(
    a: &ShellData,
    va: &SolidHarmonics,
    b: &ShellData,
    vb: &SolidHarmonics,
    r: [f64; 3],
    scratch: &mut NearScratch,
) {
    let NearScratch { table, top, out } = scratch;
    let order = a.l + b.l;
    if order == 0 {
        let r2 = norm2(r);
        let mut sum = 0.0;
        let mut f = [0.0];
        for &(ax, wa) in &a.primitives {
            for &(bx, wb) in &b.primitives {
                boys(ax * bx / (ax + bx) * r2, &mut f);
                sum += wa * wb / (ax + bx).sqrt() * f[0];
            }
        }
        out[0] = TWO_PI_POW_5_2 * sum;
        return;
    }
    let d = order + 1;
    let top = &mut top[..d * d];
    top.fill(0.0);
    for &(ax, wa) in &a.primitives {
        for &(bx, wb) in &b.primitives {
            table.fill(order, ax * bx / (ax + bx), r);
            let weight = wa * wb / (ax + bx).sqrt();
            for t in 0..=order {
                for u in 0..=order - t {
                    top[t * d + u] = weight.mul_add(table.get(t, u, order - t - u), top[t * d + u]);
                }
            }
        }
    }
    let sign = if b.l.is_multiple_of(2) { 1.0 } else { -1.0 };
    harmonic_sum(va, vb, sign * TWO_PI_POW_5_2, |t, u| top[t * d + u], out);
}

/// The spherical block of two shells of one momentum `l` on one center,
/// into `out` as [`near_block`] lays it out, but for the scalar it hands
/// back, the sum over primitive pairs. `R_tuv` at the origin is
/// `(-2 alpha)^l / (2l+1) (t-1)!! (u-1)!! (v-1)!!` for even `t`, `u`, `v`
/// and zero otherwise, so the exponents enter that sum alone and no
/// primitive pair fills a table. Two harmonics of different momenta are
/// orthogonal there, their block zero.
fn one_center_block(
    a: &ShellData,
    va: &SolidHarmonics,
    b: &ShellData,
    vb: &SolidHarmonics,
    out: &mut [f64],
) -> f64 {
    let l = a.l;
    let sign = if l.is_multiple_of(2) { 1.0 } else { -1.0 };
    // (n - 1)!! for an even n, 0 for an odd one.
    let moment = |n: usize| {
        if n.is_multiple_of(2) {
            double_factorial_odd(small(n) - 1)
        } else {
            0.0
        }
    };
    harmonic_sum(
        va,
        vb,
        sign * TWO_PI_POW_5_2 / (2 * l + 1) as f64,
        |t, u| moment(t) * moment(u) * moment(2 * l - t - u),
        out,
    );
    let mut sum = 0.0;
    for &(ax, wa) in &a.primitives {
        for &(bx, wb) in &b.primitives {
            let alpha = ax * bx / (ax + bx);
            sum += wa * wb / (ax + bx).sqrt() * (-2.0 * alpha).powi(small(l));
        }
    }
    sum
}

/// Returns the lower triangle of the Coulomb metric `M[P][Q] = (P|Q)` of the
/// aux basis `aux` over its spherical layout, packed.
///
/// It holds `n (n + 1) / 2` values for `n = nao_sphe`, `(P, Q)`, `Q <= P`,
/// at [`lower_index`]`(P, Q)`. `M` is symmetric, so the upper triangle is
/// never computed and never stored.
///
/// Each shell block is formed directly in the solid harmonics (the
/// module's "Directly spherical"), and a pair of shells far enough apart
/// from one block per pair of centers and momenta (its "The far field").
/// The coefficients are used as `aux` holds them; place the set
/// `primitive_normalized()`.
///
/// A fresh triangle: [`metric_into`] into a `Vec` of its own, for a caller
/// with no buffer to hand, a test or a reference.
#[debug_requires(le!(l_max(aux), MAX_ORDER / 2), "no shell is past the Boys tables' l")]
#[must_use]
pub fn metric(aux: &BasisSet) -> Vec<f64> {
    let mut m = vec![0.0; lower_index(aux.nao_sphe() as usize, 0)];
    metric_into(aux, &mut m);
    m
}

/// [`metric`] written into the caller's `m`, every value of it, so a step
/// builds the triangle in its staging and allocates nothing of its size.
///
/// One rayon task per center. Its functions' rows are one contiguous
/// slice of the packed triangle, so the tasks write disjoint `&mut`
/// slices and share only what they read; each rayon job has its own
/// scratch.
#[debug_requires(le!(l_max(aux), MAX_ORDER / 2), "no shell is past the Boys tables' l")]
#[debug_requires(
    m.len() == lower_index(aux.nao_sphe() as usize, 0),
    "m is the n (n + 1) / 2 lower triangle"
)]
pub fn metric_into(aux: &BasisSet, m: &mut [f64]) {
    let n = aux.nao_sphe() as usize;
    let views = SolidHarmonics::through(aux);
    let data = ShellData::all(aux, weight);
    let centers = centers(&data, n);
    let l_max = views.len() - 1;
    per_center(
        &data,
        &centers,
        m,
        || Scratch::new(l_max),
        |scratch, (ca, cb), a, b, r| {
            let Scratch {
                near,
                far_table,
                far_blocks,
                far_ready,
                far_for,
                side,
            } = scratch;
            let (va, vb) = (&views[a.l], &views[b.l]);
            if ca == cb {
                return (a.l == b.l).then(|| {
                    let scale = one_center_block(a, va, b, vb, &mut near.out);
                    (&near.out[..], scale)
                });
            }
            // At the pair's smallest `alpha`, so for every pair of its primitives.
            if !is_far(mu_min(a, b) * norm2(r), a.l + b.l) {
                near_block(a, va, b, vb, r, near);
                return Some((&near.out[..], 1.0));
            }
            // The first far pair of a pair of centers fills its table and
            // forgets the blocks of the last.
            if *far_for != Some((ca, cb)) {
                far_table.fill_far(centers[ca].l_max + centers[cb].l_max, 1.0, r);
                far_ready.fill(false);
                *far_for = Some((ca, cb));
            }
            let pair = a.l * *side + b.l;
            if !far_ready[pair] {
                let order = a.l + b.l;
                let sign = if b.l.is_multiple_of(2) { 1.0 } else { -1.0 };
                harmonic_sum(
                    va,
                    vb,
                    sign * PI_CUBED,
                    |t, u| far_table.get(t, u, order - t - u),
                    &mut far_blocks[pair],
                );
                far_ready[pair] = true;
            }
            Some((&far_blocks[pair][..], a.strength * b.strength))
        },
    );
}

/// Returns [`metric`] by the textbook route, kept to check and time it
/// against.
///
/// The route is every Cartesian integral `(a|b)` of a shell pair through the
/// full Hermite expansion, then `Uaᵀ (a|b) Ub`, with no far field. The same
/// packed triangle to rounding. One rayon task per shell.
#[must_use]
pub fn metric_via_cartesian(aux: &BasisSet) -> Vec<f64> {
    let views = SolidHarmonics::through(aux);
    let l_max = views.len() - 1;
    via_cartesian(
        aux,
        &views,
        || HermiteCoulomb::new(2 * l_max),
        |table, a, va, b, vb| cartesian_block(a, va, b, vb, table),
    )
}

#[cfg(test)]
#[expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
mod tests {
    use super::*;
    use crate::shells::{count_pairs, place, tail_bound};

    /// How many of `aux`'s shell pairs `A >= B` [`metric`] takes from the far
    /// field, and how many pairs there are.
    fn far_pairs(aux: &BasisSet) -> (usize, usize) {
        count_pairs(&ShellData::all(aux, weight), |a, b, r2| {
            is_far(mu_min(a, b) * r2, a.l + b.l)
        })
    }

    /// Two normalized s primitives: `(a|b) = N_a N_b 2 pi^(5/2) /
    /// (a b sqrt(a + b)) F_0(alpha R²)`, on one center and apart.
    #[test]
    fn two_s_primitives_have_the_closed_form() {
        let (a, b) = (0.9, 2.3);
        let norm = |x: f64| (2.0 * x / PI).powf(0.75);
        for z in [0.0, 1.4] {
            let aux = BasisSet::new(vec![
                place(0, &[a], &[1.0], [0.0; 3]),
                place(0, &[b], &[1.0], [0.0, 0.0, z]),
            ]);
            let m = metric(&aux);
            let via = metric_via_cartesian(&aux);
            assert!((m[1] - via[1]).abs() <= 1e-15 * via[1]);
            let mut f = [0.0];
            boys(a * b / (a + b) * z * z, &mut f);
            let want = norm(a) * norm(b) * 2.0 * PI.powf(2.5) / (a * b * (a + b).sqrt()) * f[0];
            assert!((TWO_PI_POW_5_2 - 2.0 * PI.powf(2.5)).abs() <= 1e-14);
            assert!((m[1] - want).abs() <= 1e-15 * want, "{} vs {want}", m[1]);
            assert_eq!(m.len(), 3);
        }
    }

    /// Two contracted shells on one center against [`near_block`], the same
    /// pair through the tables, for every pair of momenta through l = 8:
    /// within 1e-13 of the pair's Schwarz bound, the square root of the two
    /// shells' largest diagonal elements, under which the elements of a pair
    /// of different momenta are zero.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted: every pair of momenta through l = 8 by the tables"
    )]
    fn one_center_is_the_full_integral_at_the_origin() {
        let (ea, eb) = ([0.8, 21.0], [1.3, 0.5]);
        for la in 0..=8 {
            for lb in 0..=8 {
                let aux = BasisSet::new(vec![
                    place(lb, &eb, &[0.7, 0.4], [0.3, -1.0, 2.0]),
                    place(la, &ea, &[0.3, 0.9], [0.3, -1.0, 2.0]),
                ]);
                let m = metric(&aux);
                let views = SolidHarmonics::through(&aux);
                let data = ShellData::all(&aux, weight);
                let (b, a) = (&data[0], &data[1]);
                let mut scratch = Scratch::new(views.len() - 1);
                near_block(a, &views[a.l], b, &views[b.l], [0.0; 3], &mut scratch.near);
                let diagonal = |s: &ShellData| {
                    (s.row0..s.row0 + s.nsph())
                        .map(|p| m[lower_index(p, p)])
                        .fold(0.0, f64::max)
                };
                let scale = (diagonal(a) * diagonal(b)).sqrt();
                assert!(scale > 0.0);
                for ia in 0..a.nsph() {
                    for jb in 0..b.nsph() {
                        let got = m[lower_index(a.row0 + ia, b.row0 + jb)];
                        let want = scratch.near.out[ia * b.nsph() + jb];
                        assert!(
                            (got - want).abs() <= 1e-13 * scale,
                            "({la}|{lb}) [{ia}][{jb}]: {got:e} vs {want:e}, bound {scale:e}"
                        );
                    }
                }
            }
        }
    }

    /// The far field against the full integral just past its bound, where
    /// what it drops is largest: two contracted shells of every pair of
    /// momenta through i, off every axis. The reference is `near_block`,
    /// the same pair with the Boys function and no far field; the bar is
    /// 1e-13 of the block's largest element.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted: every pair of momenta through i against the full integral"
    )]
    fn far_field_matches_the_full_integral_at_its_bound() {
        let (ea, eb) = ([0.8, 2.1], [1.3, 0.5]);
        let alpha_min = 0.8 * 0.5 / 1.3;
        for la in 0..=6 {
            for lb in 0..=6 {
                let order = (la + lb) as usize;
                let distance = (tail_bound(order) / alpha_min).sqrt() * 1.0001;
                let r = [0.48, -0.6, 0.64].map(|x| distance * x);
                let aux = BasisSet::new(vec![
                    place(lb, &eb, &[0.7, 0.4], [0.0; 3]),
                    place(la, &ea, &[0.3, 0.9], r),
                ]);
                assert_eq!(far_pairs(&aux), (1, 3), "({la}|{lb}) is a far pair");
                let m = metric(&aux);

                let views = SolidHarmonics::through(&aux);
                let data = ShellData::all(&aux, weight);
                let (b, a) = (&data[0], &data[1]);
                let mut scratch = Scratch::new(views.len() - 1);
                near_block(a, &views[a.l], b, &views[b.l], r, &mut scratch.near);
                let (nsa, nsb) = (a.nsph(), b.nsph());
                let want = &scratch.near.out[..nsa * nsb];
                let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                assert!(scale > 0.0);
                for ia in 0..nsa {
                    for jb in 0..nsb {
                        let got = m[lower_index(a.row0 + ia, b.row0 + jb)];
                        let error = (got - want[ia * nsb + jb]).abs();
                        assert!(
                            error <= 1e-13 * scale,
                            "({la}|{lb}) [{ia}][{jb}]: {got:e} vs {:e}, block max {scale:e}",
                            want[ia * nsb + jb]
                        );
                    }
                }
            }
        }
    }
}
