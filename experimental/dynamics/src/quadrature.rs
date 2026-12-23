//! Gauss–Hermite nodes over a pair's product Gaussian (`note.md` §5, #5009).
//!
//! Per coordinate, `χ_i* χ_j = s · √(c/π) · exp(−c (r − z)²)` with
//! `z = R̄ + i q`, `q = ΔP / 2c` (`note.md` §2). With `u = r − R̄` this is
//! `s √(c/π) e^{c q²} e^{−c u²} e^{i ΔP u}`, so with `t = √c u` and the
//! n-point rule `(t_k, w_k)` for `e^{−t²}`,
//!
//! ```text
//! ⟨χ_i| f |χ_j⟩ ≈ Σ_k W_k f(R̄ + t_k/√c),   W_k = s e^{c q²} (w_k/√π) e^{i ΔP t_k/√c}
//! ```
//!
//! taken as a tensor product over the coordinates and multiplied by the
//! pair's phase. The nodes are real, where a backend can evaluate; the rule
//! integrates `e^{i ω t} f` with `ω = |ΔP|/√c`, so a coordinate's node count
//! grows with its `ω` until the rule holds `e^{iωt}` ([`rule_size`]).

use num_complex::Complex64;

use crate::gaussian::{Gaussian, Pair};

/// The largest node count a coordinate takes.
pub const MAX_NODES: usize = 31;

/// The relative error the rule may leave in `∫ e^{−t²} e^{iωt} dt = √π e^{−ω²/4}`.
pub const OSCILLATION: f64 = 1e-3;

/// A bound on the n-point rule's error in `E[t^j e^{iωt}]` (the
/// expectation under `e^{−t²}/√π`): the rule is exact through `t^{2n−1}`,
/// and for an even power past it `0 ≤ E[t^{2k}] − Q[t^{2k}] ≤ E[t^{2k}]`
/// (Gauss–Hermite's error term is a positive multiple of the even
/// derivative), the odd powers vanishing in both by symmetry. So the error is
/// at most `Σ_{m + j = 2k ≥ 2n} ω^m/m! E[t^{2k}]`, `E[t^{2k}] = (2k−1)!!/2^k`;
/// for `j = 0` this is the Poisson tail `Σ_{k ≥ n} (ω²/4)^k/k!`.
pub fn truncation(omega: f64, n: usize, j: usize) -> f64 {
    let x = 0.25 * omega * omega;
    let mut total = 0.0;
    // Term k: ω^{2k−j}/(2k−j)! (2k−1)!!/2^k, built from scratch for each k
    // until it is below 1e-20 of the running total past the series' peak.
    for k in n.max(j.div_ceil(2))..n + 400 {
        let m = 2 * k - j;
        let mut term = 1.0_f64;
        for i in 1..=m {
            term *= omega / i as f64;
        }
        for i in 1..=k {
            term *= (2 * i - 1) as f64 / 2.0;
        }
        total += term;
        if (k as f64) > x + 1.0 && term <= 1e-20 * total {
            break;
        }
    }
    total
}

/// The smallest odd node count, at least `base`, whose rule integrates
/// `e^{iωt}` within [`OSCILLATION`] of its exact `e^{−ω²/4}`, by
/// [`truncation`]. `None` past [`MAX_NODES`] (ω above about 5.4, where
/// `|S^χ| ≤ e^{−ω²/4} ≈ 7e-4`).
pub fn rule_size(omega: f64, base: usize) -> Option<usize> {
    let target = OSCILLATION * (-0.25 * omega * omega).exp();
    (base..=MAX_NODES)
        .step_by(2)
        .find(|&n| truncation(omega, n, 0) <= target)
}

/// The rules for every odd n up to [`MAX_NODES`], computed once.
fn rule(n: usize) -> &'static (Vec<f64>, Vec<f64>) {
    static RULES: std::sync::OnceLock<Vec<(Vec<f64>, Vec<f64>)>> = std::sync::OnceLock::new();
    &RULES.get_or_init(|| {
        (0..=MAX_NODES)
            .map(|n| {
                if n % 2 == 1 {
                    gauss_hermite(n)
                } else {
                    (vec![], vec![])
                }
            })
            .collect()
    })[n]
}

/// The n-point Gauss–Hermite rule for the weight `e^{−t²}`: nodes ascending
/// and weights divided by `√π` (they sum to 1). Newton's method on the
/// orthonormal Hermite recurrence, from the asymptotic first guesses
/// (Press et al., *Numerical Recipes*, §4.6).
///
/// # Panics
///
/// If `n` is zero.
pub fn gauss_hermite(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n > 0, "a rule needs a node");
    let pim4 = std::f64::consts::PI.powf(-0.25);
    let nf = n as f64;
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut z = 0.0_f64;
    for i in 0..n.div_ceil(2) {
        z = match i {
            0 => (2.0 * nf + 1.0).sqrt() - 1.85575 * (2.0 * nf + 1.0).powf(-1.0 / 6.0),
            1 => z - 1.14 * nf.powf(0.426) / z,
            2 => 1.86 * z - 0.86 * x[0],
            3 => 1.91 * z - 0.91 * x[1],
            _ => 2.0 * z - x[i - 2],
        };
        let mut pp = 1.0;
        for _ in 0..100 {
            let (mut p1, mut p2) = (pim4, 0.0);
            for j in 0..n {
                let jf = j as f64;
                let p3 = p2;
                p2 = p1;
                p1 = z * (2.0 / (jf + 1.0)).sqrt() * p2 - (jf / (jf + 1.0)).sqrt() * p3;
            }
            pp = (2.0 * nf).sqrt() * p2;
            let step = p1 / pp;
            z -= step;
            if step.abs() <= 1e-15 * z.abs().max(1.0) {
                break;
            }
        }
        x[i] = z;
        x[n - 1 - i] = -z;
        w[i] = 2.0 / (pp * pp) / std::f64::consts::PI.sqrt();
        w[n - 1 - i] = w[i];
    }
    x.reverse();
    w.reverse();
    if n % 2 == 1 {
        x[n / 2] = 0.0;
    }
    (x, w)
}

/// The nodes of one pair: `Σ_k weights[k] f(points[k]) ≈ ⟨χ_bra| f |χ_ket⟩`.
#[derive(Clone, Debug, PartialEq)]
pub struct Nodes {
    /// The real nodes, node 0 the centroid.
    pub points: Vec<Vec<f64>>,
    /// The complex weights, the pair's `S^χ` included.
    pub weights: Vec<Complex64>,
    /// `parent[k]`: the node one rule step nearer the centroid, for sign
    /// fixing by continuity (`parent[0] = 0`); every parent precedes its child.
    pub parent: Vec<usize>,
    /// The node count of each coordinate.
    pub counts: Vec<usize>,
}

/// The nodes of `⟨bra|…|ket⟩`: per coordinate [`rule_size`]`(ω_k, base)`
/// nodes, a tensor product. `None` when a coordinate's `ω_k` is past every rule.
///
/// # Panics
///
/// If `base` is even (the centroid must be a node) or the two dimensions differ.
pub fn nodes(bra: &Gaussian, ket: &Gaussian, base: usize) -> Option<Nodes> {
    assert!(base % 2 == 1, "an odd rule, so that the centroid is a node");
    let pair = Pair::new(bra, ket);
    let d = bra.dim();
    let centroid = pair.centroid();
    let mut factors: Vec<Vec<(f64, Complex64)>> = Vec::with_capacity(d);
    let mut counts = Vec::with_capacity(d);
    for (k, &centre) in centroid.iter().enumerate() {
        let c = bra.width[k] + ket.width[k];
        let dp = ket.momentum[k] - bra.momentum[k];
        let q = dp / (2.0 * c);
        let n = rule_size(dp.abs() / c.sqrt(), base)?;
        counts.push(n);
        let (t, w) = rule(n);
        factors.push(
            t.iter()
                .zip(w)
                .map(|(tk, wk)| {
                    let u = tk / c.sqrt();
                    let weight = (c * q * q).exp() * wk * Complex64::new(0.0, dp * u).exp();
                    (centre + u, weight)
                })
                .collect(),
        );
    }
    // Multi-indices ordered by their distance from the centre, so that each
    // node's parent (its first off-centre index moved one step in) precedes it.
    let mut indices: Vec<Vec<usize>> = vec![vec![]];
    for &n in &counts {
        indices = indices
            .into_iter()
            .flat_map(|i| {
                (0..n).map(move |k| {
                    let mut j = i.clone();
                    j.push(k);
                    j
                })
            })
            .collect();
    }
    let mids: Vec<usize> = counts.iter().map(|n| n / 2).collect();
    let distance = |i: &[usize]| {
        i.iter()
            .zip(&mids)
            .map(|(&k, &m)| k.abs_diff(m))
            .sum::<usize>()
    };
    indices.sort_by_key(|i| distance(i));
    let position = |i: &[usize]| indices.iter().position(|j| j == i).expect("an index");
    let mut out = Nodes {
        points: vec![],
        weights: vec![],
        parent: vec![],
        counts: counts.clone(),
    };
    for i in &indices {
        out.points.push(
            i.iter()
                .enumerate()
                .map(|(k, &m)| factors[k][m].0)
                .collect(),
        );
        out.weights.push(
            i.iter()
                .enumerate()
                .map(|(k, &m)| factors[k][m].1)
                .product::<Complex64>()
                * pair.overlap(),
        );
        let parent = match (0..d).find(|&k| i[k] != mids[k]) {
            None => 0,
            Some(k) => {
                let mut j = i.clone();
                j[k] = if j[k] > mids[k] { j[k] - 1 } else { j[k] + 1 };
                position(&j)
            }
        };
        out.parent.push(parent);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// The rule integrates `t^m e^{−t²}` exactly for m ≤ 2n − 1: the moments
    /// `E[t^m] = (m−1)!!/2^{m/2}` (even m), to rounding: 1e-13 of `Σ w |t|^m`.
    #[test]
    fn the_rule_is_exact_for_low_polynomials() {
        for n in [1, 3, 5, 7, 9, 15] {
            let (t, w) = gauss_hermite(n);
            for m in 0..2 * n {
                let q: f64 = t.iter().zip(&w).map(|(t, w)| w * t.powi(m as i32)).sum();
                let exact = if m % 2 == 1 {
                    0.0
                } else {
                    (1..m).step_by(2).map(|k| k as f64 / 2.0).product::<f64>()
                };
                let size: f64 = t
                    .iter()
                    .zip(&w)
                    .map(|(t, w)| w * t.abs().powi(m as i32))
                    .sum();
                assert!(
                    (q - exact).abs() <= 1e-13 * size,
                    "n {n} m {m}: {q} {exact}"
                );
            }
        }
    }

    /// The bound holds, at every rule and a range of ω, on `E[e^{iωt}] =
    /// e^{−ω²/4}` and `E[t e^{iωt}] = (iω/2) e^{−ω²/4}`, with 1e-13 of rounding
    /// (the weights' own, `the_rule_is_exact_for_low_polynomials`).
    #[test]
    fn truncation_bounds_the_oscillation() {
        for n in (1..=MAX_NODES).step_by(2) {
            let (t, w) = rule(n);
            for step in 0..=60 {
                let omega = 0.1 * step as f64;
                let exact = (-0.25 * omega * omega).exp();
                let q0: Complex64 = t
                    .iter()
                    .zip(w)
                    .map(|(t, w)| w * Complex64::new(0.0, omega * t).exp())
                    .sum();
                let q1: Complex64 = t
                    .iter()
                    .zip(w)
                    .map(|(t, w)| w * t * Complex64::new(0.0, omega * t).exp())
                    .sum();
                let e1 = Complex64::new(0.0, 0.5 * omega * exact);
                assert!(
                    (q0 - exact).norm() <= truncation(omega, n, 0) + 1e-13,
                    "n {n} ω {omega}"
                );
                assert!(
                    (q1 - e1).norm() <= truncation(omega, n, 1) + 1e-13,
                    "n {n} ω {omega}"
                );
            }
        }
    }

    /// The pair's moments `⟨χ_i|1|χ_j⟩ = S^χ` and `⟨χ_i|r_k|χ_j⟩` (`Pair`'s
    /// closed forms) at 200 seeded pairs in 1D and 2D, up to a momentum
    /// difference of 12. The nodes are a tensor product, and coordinate l's
    /// factor is `s_l (E_l + ε_l)`, with `s_l = e^{ω_l²/4}`, `E_l` the exact
    /// expectation and `|ε_l|` at most [`truncation`] at its node count; so
    /// the overlap's error is at most `|S^χ| (Π (|E_l| + ε_l) s_l − Π |E_l| s_l)`,
    /// and the position's the same with coordinate k's factor `R̄_k E_k + E[t]_k/√c_k`.
    /// Plus 1e-14 of rounding. Pairs past every rule must have an ω past 5.
    #[test]
    fn pair_moments_match_the_closed_forms() {
        let mut rng = ChaCha8Rng::seed_from_u64(61);
        let mut checked = 0;
        while checked < 200 {
            let d = 1 + checked % 2;
            let g = |rng: &mut ChaCha8Rng| {
                Gaussian::new(
                    (0..d).map(|_| rng.random_range(-1.0..1.0)).collect(),
                    (0..d).map(|_| rng.random_range(-6.0..6.0)).collect(),
                    rng.random_range(-3.0..3.0),
                    (0..d).map(|_| rng.random_range(0.3..0.7)).collect(),
                )
            };
            let (a, b) = (g(&mut rng), g(&mut rng));
            let pair = Pair::new(&a, &b);
            let c: Vec<f64> = (0..d).map(|k| a.width[k] + b.width[k]).collect();
            let omega: Vec<f64> = (0..d)
                .map(|k| (b.momentum[k] - a.momentum[k]).abs() / c[k].sqrt())
                .collect();
            let Some(nodes) = nodes(&a, &b, 7) else {
                assert!(omega.iter().any(|&o| o > 5.0), "{omega:?}");
                continue;
            };
            checked += 1;
            let size =
                pair.overlap().norm() * omega.iter().map(|o| (0.25 * o * o).exp()).product::<f64>();
            let exact: Vec<f64> = omega.iter().map(|o| (-0.25 * o * o).exp()).collect();
            let err: Vec<f64> = (0..d)
                .map(|l| truncation(omega[l], nodes.counts[l], 0))
                .collect();
            let product = |f: &dyn Fn(usize) -> f64| (0..d).map(f).product::<f64>();
            let bar0 = size * (product(&|l| exact[l] + err[l]) - product(&|l| exact[l])) + 1e-14;
            let s: Complex64 = nodes.weights.iter().sum();
            assert!(
                (s - pair.overlap()).norm() <= bar0,
                "{s} {} {bar0:e}",
                pair.overlap()
            );
            let centroid = pair.centroid();
            for k in 0..d {
                let r: Complex64 = nodes
                    .weights
                    .iter()
                    .zip(&nodes.points)
                    .map(|(w, p)| w * p[k])
                    .sum();
                let factor = |l: usize, e: f64| {
                    if l == k {
                        centroid[k].abs() * (exact[k] + e * err[k])
                            + (0.5 * omega[k] * exact[k]
                                + e * truncation(omega[k], nodes.counts[k], 1))
                                / c[k].sqrt()
                    } else {
                        exact[l] + e * err[l]
                    }
                };
                let bar =
                    size * (product(&|l| factor(l, 1.0)) - product(&|l| factor(l, 0.0))) + 1e-14;
                let exact = pair.position()[k];
                assert!((r - exact).norm() <= bar, "{r} {exact} {bar:e}");
            }
            for (k, &p) in nodes.parent.iter().enumerate().skip(1) {
                assert!(p < k);
            }
        }
    }
}
