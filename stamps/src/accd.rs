//! `tools/atomic_cd`'s integral-free half: acCD's selection of an element's
//! auxiliary (density-fitting) shells from its orbital shells alone, the
//! uncontracted set (Lehtola, J. Chem. Theory Comput. 17, 6886 (2021),
//! Sec. 3). Host code that links nothing and reads no integral.
//!
//! **Candidates.** The orbital shells are uncontracted to their distinct
//! `(l, exponent)` primitives; contraction coefficients play no role. Every
//! unordered pair of them, a primitive with itself included, is a product
//! `r^(la+lb) exp(-(a+b) r²)` times two real spherical harmonics, which
//! couples to every target l with `|la − lb| ≤ l ≤ la + lb` and `la + lb + l`
//! even (the Gaunt rule). Each such l gets one candidate from the pair, the
//! pure spherical Gaussian `r^l exp(−ζ r²)` of the product's `⟨r⟩`
//! (Lehtola's Eq. 16): `ζ = s² (a + b)` with
//! `s = Γ(l+2) Γ(L+3/2) / (Γ(L+2) Γ(l+3/2)) = Π_{k=l}^{L−1} (k + 3/2)/(k + 2)`,
//! `L = la + lb`, so `ζ = a + b` exactly at `l = L`. Candidates are sorted
//! ascending and one within `1e-12` relative of the previous kept is dropped.
//!
//! **The metric.** Two same-center unit-normalized pure-l Gaussians have the
//! Coulomb integral `sech(ln(a/b)/2)^(l+1/2)`, the same for every m: a
//! function of the log-exponent spacing alone, with a diagonal of exactly 1.
//!
//! **The selection.** A pivoted Cholesky of each l's metric, the largest
//! diagonal residual (the first, on a tie) the next pivot, stops once every
//! residual is below `primitive_candidate_threshold`, a relative residual
//! since the diagonal is 1; the pivots are that l's shells. Every target l
//! from 0 to `2 l_obs` is decomposed (`l_obs` the element's highest orbital
//! l), unless `max_l` or Lehtola 2023's Eq. 9 cap `prune_l` lowers it.
//!
//! | Python (`tools/atomic_cd`) | Here |
//! |---|---|
//! | `cli.build_aux_shells(element, basis, threshold, max_l, prune_l)`, no contraction, unscreened (`--no-contract`) | [`uncontracted_shells`], `--threshold` named `primitive_candidate_threshold` |
//! | `eri_quartet.primitives`, `all_pairs` | `primitives`, and the pair loop of `candidates` |
//! | `compact.effective_exponent` | `effective_exponent`, the Γ ratio as its finite product, not through `lgamma` |
//! | `compact.build_candidates`, `coulomb_metric`, `pruned_max_l` | the private functions `candidates`, `metric`, `pruned_max_l` |
//! | `cholesky.pivoted_cholesky` | `pivots` |
//! | `compact.to_aux_shells` | each l's pivots as one-primitive [`ShellStamp`]s, tightest first |
//! | `--screen` (`eri_quartet.screen_pairs`, aCD) | not ported: it never shrank the contracted set and cost accuracy (`tools/atomic_cd/README.md`) |
//! | `compact.reconstruction_error`, `AccdResult.vectors` | nothing: a diagnostic no caller reads |

use contracts::debug_requires;
use fb_basis::{Primitive, ShellStamp};

/// Two candidate exponents closer than this, relative, are one candidate.
const DUPLICATE_RTOL: f64 = 1e-12;

/// The uncontracted acCD auxiliary shells of element `z` with orbital
/// `shells` (one element's, as [`fb_basis::BasisStamp::shells_for`] gives
/// them): per target l ascending, the pivots of that l's candidate metric at
/// `primitive_candidate_threshold`, each a one-primitive shell of coefficient
/// 1 over the raw (unnormalized) Gaussian, as a basis file's coefficients
/// are, tightest first.
///
/// The target l run from 0 to `max_l`, default `2 l_obs` with `l_obs` the
/// highest l of `shells`; `prune_l = Some(l_inc)` caps them further at
/// Lehtola 2023's Eq. 9, `max(2 l_occ, l_occ + l_obs + l_inc)`, `l_occ` the
/// neutral atom's highest occupied l. A target l with no candidate gives no
/// shell.
#[debug_requires(!shells.is_empty(), "the element has orbital shells")]
#[debug_requires(primitive_candidate_threshold > 0.0, "the threshold is positive")]
#[debug_requires(max_l.is_none_or(|l| l >= 0), "max_l is not negative")]
#[debug_requires(prune_l.is_none_or(|l| l >= 0), "prune_l is not negative")]
pub fn uncontracted_shells(
    z: i32,
    shells: &[ShellStamp],
    primitive_candidate_threshold: f64,
    max_l: Option<i32>,
    prune_l: Option<i32>,
) -> Vec<ShellStamp> {
    let primitives = primitives(shells);
    let l_obs = primitives.iter().map(|&(l, _)| l).max().unwrap_or(0);
    let mut top = max_l.unwrap_or(2 * l_obs);
    if let Some(l_inc) = prune_l {
        top = top.min(pruned_max_l(z, l_obs, l_inc));
    }
    let mut out = Vec::new();
    for l in 0..=top {
        let exponents = candidates(&primitives, l);
        let mut kept: Vec<f64> = pivots(&metric(l, &exponents), primitive_candidate_threshold)
            .into_iter()
            .map(|p| exponents[p])
            .collect();
        kept.sort_by(|a, b| b.total_cmp(a));
        out.extend(kept.into_iter().map(|exponent| {
            ShellStamp::new(
                l,
                vec![Primitive {
                    exponent,
                    coefficient: 1.0,
                }],
            )
        }));
    }
    out
}

/// `shells` uncontracted: their distinct `(l, exponent)`, sorted.
fn primitives(shells: &[ShellStamp]) -> Vec<(i32, f64)> {
    let mut out: Vec<(i32, f64)> = shells
        .iter()
        .flat_map(|s| {
            s.primitives()
                .iter()
                .map(move |p| (s.angular_momentum(), p.exponent))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    out.dedup();
    out
}

/// Lehtola's Eq. 16 exponent at target `l` for a pair product of combined
/// momentum `combined` and exponent sum `zeta` (module doc).
fn effective_exponent(l: i32, combined: i32, zeta: f64) -> f64 {
    let scale: f64 = (l..combined)
        .map(|k| (f64::from(k) + 1.5) / (f64::from(k) + 2.0))
        .product();
    scale * scale * zeta
}

/// Every distinct candidate exponent at target `l`, ascending: one per pair
/// of `primitives` the Gaunt rule couples to `l` (module doc).
fn candidates(primitives: &[(i32, f64)], l: i32) -> Vec<f64> {
    let mut exponents = Vec::new();
    for (i, &(la, a)) in primitives.iter().enumerate() {
        for &(lb, b) in &primitives[i..] {
            if (la - lb).abs() <= l && l <= la + lb && (la + lb - l) % 2 == 0 {
                exponents.push(effective_exponent(l, la + lb, a + b));
            }
        }
    }
    exponents.sort_by(f64::total_cmp);
    let mut distinct: Vec<f64> = Vec::with_capacity(exponents.len());
    for e in exponents {
        if distinct
            .last()
            .is_none_or(|&last| e - last > DUPLICATE_RTOL * e)
        {
            distinct.push(e);
        }
    }
    distinct
}

/// The unit-diagonal Coulomb metric of same-center pure-`l` Gaussians, one
/// per exponent, `n × n` row-major: `sech(ln(a/b)/2)^(l+1/2)`, through the
/// log-exponents so nothing overflows.
fn metric(l: i32, exponents: &[f64]) -> Vec<f64> {
    let logs: Vec<f64> = exponents.iter().map(|e| e.ln()).collect();
    let power = -(f64::from(l) + 0.5);
    logs.iter()
        .flat_map(|&ti| {
            logs.iter()
                .map(move |&tj| (0.5 * (ti - tj)).cosh().powf(power))
        })
        .collect()
}

/// The pivots, in pivot order, of a pivoted Cholesky of the symmetric
/// positive semidefinite `n × n` row-major `m`, stopping once every diagonal
/// residual is below `threshold`. A pivot's own residual is set to zero, so
/// rounding never picks it twice.
fn pivots(m: &[f64], threshold: f64) -> Vec<usize> {
    let n = m.len().isqrt();
    let mut d: Vec<f64> = (0..n).map(|k| m[k * n + k]).collect();
    let mut vectors: Vec<Vec<f64>> = Vec::new();
    let mut pivots = Vec::new();
    while pivots.len() < n {
        let mut p = 0;
        for k in 1..n {
            if d[k] > d[p] {
                p = k;
            }
        }
        if d[p] < threshold {
            break;
        }
        let mut col = m[p * n..(p + 1) * n].to_vec();
        for v in &vectors {
            let vp = v[p];
            for (c, x) in col.iter_mut().zip(v) {
                *c -= vp * x;
            }
        }
        let scale = 1.0 / d[p].sqrt();
        for (c, dk) in col.iter_mut().zip(&mut d) {
            *c *= scale;
            *dk -= *c * *c;
        }
        d[p] = 0.0;
        vectors.push(col);
        pivots.push(p);
    }
    pivots
}

/// Lehtola 2023's Eq. 9 cap on the target l, `max(2 l_occ, l_occ + l_obs +
/// l_inc)`, `l_occ` the neutral atom's highest occupied l by Z (Yang et
/// al.'s ranges).
fn pruned_max_l(z: i32, l_obs: i32, l_inc: i32) -> i32 {
    let l_occ = match z {
        ..=2 => 0,
        3..=18 => 1,
        19..=54 => 2,
        _ => 3,
    };
    (2 * l_occ).max(l_occ + l_obs + l_inc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At `l = L` the exponent is the sum, exactly; g × g → s is the
    /// Python docstring's ≈ 0.1375.
    #[test]
    fn effective_exponent_is_the_sum_at_the_top_and_shrinks_below() {
        assert_eq!(effective_exponent(3, 3, 2.5), 2.5);
        let s = effective_exponent(0, 8, 1.0);
        assert!((s - 0.1375).abs() < 1e-3, "{s}");
    }

    /// Eq. 9's l_occ ranges, at their edges.
    #[test]
    fn pruning_takes_l_occ_from_z() {
        assert_eq!(pruned_max_l(2, 1, 1), 2);
        assert_eq!(pruned_max_l(18, 2, 1), 4);
        assert_eq!(pruned_max_l(26, 3, 0), 5);
        assert_eq!(pruned_max_l(55, 0, 0), 6);
    }

    /// Two far-apart exponents are nearly orthogonal and both kept; two
    /// equal ones are one pivot.
    #[test]
    fn the_cholesky_keeps_what_is_independent() {
        assert_eq!(pivots(&metric(0, &[1e-3, 1e3]), 1e-4).len(), 2);
        assert_eq!(pivots(&[1.0, 1.0, 1.0, 1.0], 1e-4), [0]);
    }
}
