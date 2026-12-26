//! A Schwarz bound on a cell's three-centre derivative integrals.
//!
//! The Coulomb metric is positive definite, so for any two densities
//! `|(f|g)| ≤ ‖f‖ ‖g‖`, `‖f‖ = (f|f)^{1/2}`. A derivative of `(mn|P)` by
//! one centre moves one side alone, so
//!
//! ```text
//! |∂_A (mn|P)| ≤ ‖∂_A(m) n‖ ‖P‖    |∂_B (mn|P)| ≤ ‖m ∂_B(n)‖ ‖P‖    |∂_C (mn|P)| ≤ ‖mn‖ ‖∂_C P‖
//! ```
//!
//! and a contracted density's norm is at most the sum of its primitives'.
//! A primitive product is a Hermite expansion on one centre, whose
//! self-repulsion is a finite sum with no Boys function: at zero distance
//! `R_{2i,2j,2k} = (2i−1)!! (2j−1)!! (2k−1)!! (−2ω)^{i+j+k} / (2(i+j+k) + 1)`.

use fb_basis::{Shell, SolidHarmonics};

/// The Hermite orders a dimension takes: a d shell raised, against a d
/// (5), or an i aux shell raised (7).
const T: usize = 9;

type Row = [f64; T];

/// `E^{ij}_t` of one dimension for `i ≤ la`, `j ≤ lb`, at `(i, j)`.
fn hermite((la, lb): (usize, usize), (a, b): (f64, f64), ab: f64) -> Vec<Vec<Row>> {
    let p = a + b;
    let (pa, pb, half) = (-b / p * ab, a / p * ab, 0.5 / p);
    let mut e = vec![vec![[0.0; T]; lb + 1]; la + 1];
    e[0][0][0] = (-a * b / p * ab * ab).exp();
    let step = |from: &Row, x: f64| {
        let mut to = [0.0; T];
        for t in 0..T {
            to[t] = x * from[t];
            if t > 0 {
                to[t] += half * from[t - 1];
            }
            if t + 1 < T {
                to[t] += (t + 1) as f64 * from[t + 1];
            }
        }
        to
    };
    for i in 0..la {
        e[i + 1][0] = step(&e[i][0], pa);
    }
    for row in &mut e {
        for j in 0..lb {
            row[j + 1] = step(&row[j], pb);
        }
    }
    e
}

/// `(n − 1)!!` for even n.
fn odd(n: usize) -> f64 {
    (1..n).step_by(2).map(|k| k as f64).product()
}

/// `⟨tuv|t'u'v'⟩` of the self-repulsion at exponent p, by total order,
/// every order up to `l`, and the orders themselves.
struct Metric {
    orders: Vec<[usize; 3]>,
    /// For each order, the `(other, value)` it does not vanish against.
    rows: Vec<Vec<(usize, f64)>>,
}

impl Metric {
    fn new(l: usize, p: f64) -> Metric {
        let mut orders = Vec::new();
        for t in 0..=l {
            for u in 0..=l - t {
                for v in 0..=l - t - u {
                    orders.push([t, u, v]);
                }
            }
        }
        let front = 2.0 * std::f64::consts::PI.powf(2.5) / (p * p * (2.0 * p).sqrt());
        let rows = (orders.iter())
            .map(|a| {
                (orders.iter().enumerate())
                    .filter(|(_, b)| (0..3).all(|k| (a[k] + b[k]) % 2 == 0))
                    .map(|(i, b)| {
                        let n = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
                        let half = (n[0] + n[1] + n[2]) / 2;
                        // −2ω at ω = p/2, and the ket's sign (−1)^{t'+u'+v'}.
                        let r = odd(n[0]) * odd(n[1]) * odd(n[2]) * (-p).powi(half as i32)
                            / (2 * half + 1) as f64;
                        let sign = if (b[0] + b[1] + b[2]) % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        (i, front * sign * r)
                    })
                    .collect()
            })
            .collect();
        Metric { orders, rows }
    }

    /// `‖Σ h_tuv Λ_tuv‖`.
    fn norm(&self, h: &[f64]) -> f64 {
        let square: f64 = (self.rows.iter().zip(h))
            .map(|(row, a)| a * row.iter().map(|&(i, g)| g * h[i]).sum::<f64>())
            .sum();
        square.max(0.0).sqrt()
    }
}

/// One shell pair's norms, each summed over its spherical functions.
#[derive(Clone, Copy, Default, Debug)]
pub struct Norms {
    /// `Σ_mn ‖mn‖`.
    pub plain: f64,
    /// `max_k Σ_mn ‖∂_{A,k}(m) n‖`.
    pub bra: f64,
    /// `max_k Σ_mn ‖m ∂_{B,k}(n)‖`.
    pub ket: f64,
}

/// The norms of shell `a`'s products with `b`, or of `a`'s functions alone
/// (an aux shell's).
pub fn norms(a: &Shell, b: Option<&Shell>) -> Norms {
    let la = a.angular_momentum() as usize;
    let lb = b.map_or(0, |b| b.angular_momentum() as usize);
    let (ha, hb) = (
        SolidHarmonics::new(la as i32),
        SolidHarmonics::new(lb as i32),
    );
    let (ca, cb) = (a.center(), b.map_or(a.center(), Shell::center));
    let ab = [ca.x - cb.x, ca.y - cb.y, ca.z - cb.z];
    let ones = [(0.0, 1.0)];
    let kets: Vec<(f64, f64)> = match b {
        Some(b) => (b.primitives().iter())
            .map(|p| (p.exponent, p.coefficient))
            .collect(),
        None => ones.to_vec(),
    };
    // plain, then ∂_A by axis, then ∂_B by axis.
    let mut sums = [0.0; 7];
    for pa in a.primitives() {
        for &(beta, weight) in &kets {
            let alpha = pa.exponent;
            let c = (pa.coefficient * weight).abs();
            let e: [Vec<Vec<Row>>; 3] =
                std::array::from_fn(|k| hermite((la + 1, lb + 1), (alpha, beta), ab[k]));
            let metric = Metric::new(la + lb + 1, alpha + beta);
            // A dimension's row, plain or differentiated: d/dA of a power i
            // is 2α (i + 1) − i (i − 1).
            let row = |k: usize, i: usize, j: usize, by: usize| -> Row {
                let mut r = [0.0; T];
                let (up, down, x, n) = match by {
                    0 => return e[k][i][j],
                    1 => (&e[k][i + 1][j], (i > 0).then(|| &e[k][i - 1][j]), alpha, i),
                    _ => (&e[k][i][j + 1], (j > 0).then(|| &e[k][i][j - 1]), beta, j),
                };
                for t in 0..T {
                    r[t] = 2.0 * x * up[t] - down.map_or(0.0, |d| n as f64 * d[t]);
                }
                r
            };
            for ma in 0..ha.nsph() {
                for mb in 0..hb.nsph() {
                    for (which, sum) in sums.iter_mut().enumerate() {
                        let (by, axis) = match which {
                            0 => (0, 0),
                            w if w < 4 => (1, w - 1),
                            w => (2, w - 4),
                        };
                        if by == 2 && b.is_none() {
                            continue;
                        }
                        let mut h = vec![0.0; metric.orders.len()];
                        for x in ha.column(ma) {
                            for y in hb.column(mb) {
                                let (i, j) = (ha.powers()[x.index], hb.powers()[y.index]);
                                let r: [Row; 3] = std::array::from_fn(|k| {
                                    row(k, i[k], j[k], if k == axis { by } else { 0 })
                                });
                                for (o, h) in metric.orders.iter().zip(&mut h) {
                                    *h += x.c * y.c * r[0][o[0]] * r[1][o[1]] * r[2][o[2]];
                                }
                            }
                        }
                        *sum += c * metric.norm(&h);
                    }
                }
            }
        }
    }
    let most = |s: &[f64]| s.iter().fold(0.0_f64, |m, x| m.max(*x));
    Norms {
        plain: sums[0],
        bra: most(&sums[1..4]),
        ket: most(&sums[4..7]),
    }
}
