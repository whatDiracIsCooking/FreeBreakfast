//! The functional `f(U) = Σ_k w_k Σ_A (O^k_AA)²`, `O^k = Uᵀ Ō^k U`, its
//! gradient along `U → U exp(κ)`, the closed-form pair angle and the Jacobi
//! sweeps that maximize it (`note.md` §1 to §5).
//!
//! Every N×N matrix is a row-major `[f64]` of length `N²`: entry `(r, c)` at
//! `r·N + c`. `U`'s column `A` is diabat `A`'s coefficients on the adiabats.

use std::fmt;

/// Why a stack, a start or a maximization was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// `N` is zero.
    Empty,
    /// The numbers of matrices and of weights differ, or there are none.
    Count { matrices: usize, weights: usize },
    /// Matrix `k` (or the start, `k = usize::MAX`) is not `N²` long.
    Shape { k: usize, len: usize, n: usize },
    /// Matrix `k` is not symmetric to 1e-12 relative to its largest entry.
    Asymmetric { k: usize, deviation: f64 },
    /// Weight `k` is negative or not finite.
    Weight { k: usize, w: f64 },
    /// The start is not orthogonal: `max |UᵀU − 1|` is over 1e-10.
    NotOrthogonal { deviation: f64 },
    /// The sweep cap was hit; the last sweep's largest `|θ|`.
    NotConverged { sweeps: usize, largest_angle: f64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Empty => write!(f, "the state space is empty (N = 0)"),
            Error::Count { matrices, weights } => {
                write!(
                    f,
                    "{matrices} matrices against {weights} weights (need equal, at least one)"
                )
            }
            Error::Shape { k, len, n } => write!(f, "matrix {k} has {len} entries, not {n}²"),
            Error::Asymmetric { k, deviation } => {
                write!(
                    f,
                    "matrix {k} is not symmetric (|O − Oᵀ| up to {deviation:e})"
                )
            }
            Error::Weight { k, w } => write!(f, "weight {k} is {w}, not a finite w ≥ 0"),
            Error::NotOrthogonal { deviation } => {
                write!(
                    f,
                    "the start is not orthogonal (|UᵀU − 1| up to {deviation:e})"
                )
            }
            Error::NotConverged {
                sweeps,
                largest_angle,
            } => write!(
                f,
                "no convergence in {sweeps} sweeps (last largest pair angle {largest_angle:e})"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// The property matrices `Ō^k` of one geometry in the adiabatic basis, and
/// their weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    n: usize,
    matrices: Vec<Vec<f64>>,
    weights: Vec<f64>,
}

/// When the sweeps stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Stop after a sweep whose largest pair `|θ|` is under this.
    pub tolerance: f64,
    /// The most sweeps; hitting it is [`Error::NotConverged`].
    pub max_sweeps: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            tolerance: 1e-12,
            max_sweeps: 200,
        }
    }
}

/// A maximum: `U`, `f(U)`, the sweeps taken (the last one included) and the
/// norm of the gradient at `U`.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    pub u: Vec<f64>,
    pub f: f64,
    pub sweeps: usize,
    pub gradient_norm: f64,
}

/// The identity, N×N, row-major.
pub fn identity(n: usize) -> Vec<f64> {
    let mut u = vec![0.0; n * n];
    for a in 0..n {
        u[a * n + a] = 1.0;
    }
    u
}

impl Stack {
    /// A stack of `N×N` real symmetric matrices with weights `w_k ≥ 0`.
    pub fn new(n: usize, matrices: Vec<Vec<f64>>, weights: Vec<f64>) -> Result<Stack, Error> {
        if n == 0 {
            return Err(Error::Empty);
        }
        if matrices.is_empty() || matrices.len() != weights.len() {
            return Err(Error::Count {
                matrices: matrices.len(),
                weights: weights.len(),
            });
        }
        for (k, m) in matrices.iter().enumerate() {
            if m.len() != n * n {
                return Err(Error::Shape { k, len: m.len(), n });
            }
            let scale = m.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
            let mut deviation = 0.0_f64;
            for r in 0..n {
                for c in 0..r {
                    deviation = deviation.max((m[r * n + c] - m[c * n + r]).abs());
                }
            }
            if deviation.is_nan() || deviation > 1e-12 * scale {
                return Err(Error::Asymmetric { k, deviation });
            }
        }
        for (k, &w) in weights.iter().enumerate() {
            if !(w.is_finite() && w >= 0.0) {
                return Err(Error::Weight { k, w });
            }
        }
        Ok(Stack {
            n,
            matrices,
            weights,
        })
    }

    /// The number of states, `N`.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The matrices `Ō^k`.
    pub fn matrices(&self) -> &[Vec<f64>] {
        &self.matrices
    }

    /// The weights `w_k`.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// `f(U)`. `U` is taken as given; it is not checked to be orthogonal.
    ///
    /// # Panics
    ///
    /// If `u` is not `N²` long.
    pub fn f(&self, u: &[f64]) -> f64 {
        assert_eq!(u.len(), self.n * self.n, "U is N×N");
        f_of(&self.weights, &self.transformed(u), self.n)
    }

    /// The gradient of `f` along `U → U exp(κ)`: the skew N×N matrix `G`
    /// with `G_AB = ∂f/∂κ_AB = 4 Σ_k w_k O^k_AB (O^k_BB − O^k_AA)` (`note.md`
    /// §4), so the derivative along a skew direction `K` is `Σ_{A<B} G_AB K_AB`.
    ///
    /// # Panics
    ///
    /// If `u` is not `N²` long.
    pub fn gradient(&self, u: &[f64]) -> Vec<f64> {
        assert_eq!(u.len(), self.n * self.n, "U is N×N");
        gradient_of(&self.weights, &self.transformed(u), self.n)
    }

    /// The closed-form angle of the pair `(a, b)` at `U`: the `θ` of the
    /// smallest `|θ|` among the four that maximize `f(U R_ab(θ))`, where
    /// `R_ab(θ)` turns column `a` to `cos θ u_a + sin θ u_b` and column `b`
    /// to `−sin θ u_a + cos θ u_b` (`note.md` §3).
    ///
    /// # Panics
    ///
    /// If `u` is not `N²` long, or `a == b`, or either is not below `N`.
    pub fn pair_angle(&self, u: &[f64], a: usize, b: usize) -> f64 {
        assert_eq!(u.len(), self.n * self.n, "U is N×N");
        assert!(
            a != b && a < self.n && b < self.n,
            "a pair of distinct states below N"
        );
        let o = self.transformed(u);
        angle(&self.weights, &o, self.n, a, b, self.floor())
    }

    /// Maximize `f` by Jacobi sweeps over every pair from `start` (the
    /// identity when `None`), each pair rotated by its closed-form angle in
    /// turn, until a sweep's largest `|θ|` is under `options.tolerance`.
    pub fn maximize(&self, start: Option<&[f64]>, options: Options) -> Result<Solution, Error> {
        let n = self.n;
        let mut u = match start {
            None => identity(n),
            Some(s) => {
                if s.len() != n * n {
                    return Err(Error::Shape {
                        k: usize::MAX,
                        len: s.len(),
                        n,
                    });
                }
                let deviation = orthogonality(s, n);
                if deviation.is_nan() || deviation > 1e-10 {
                    return Err(Error::NotOrthogonal { deviation });
                }
                s.to_vec()
            }
        };
        let mut o = self.transformed(&u);
        let floor = self.floor();
        let mut largest = f64::INFINITY;
        for sweep in 1..=options.max_sweeps {
            largest = 0.0;
            for a in 0..n {
                for b in a + 1..n {
                    let theta = angle(&self.weights, &o, n, a, b, floor);
                    if theta == 0.0 {
                        continue;
                    }
                    largest = largest.max(theta.abs());
                    let (s, c) = theta.sin_cos();
                    for m in o.iter_mut() {
                        rotate_congruence(m, n, a, b, c, s);
                    }
                    rotate_columns(&mut u, n, a, b, c, s);
                }
            }
            if largest < options.tolerance {
                let o = self.transformed(&u);
                let g = gradient_of(&self.weights, &o, n);
                return Ok(Solution {
                    f: f_of(&self.weights, &o, n),
                    gradient_norm: skew_norm(&g, n),
                    u,
                    sweeps: sweep,
                });
            }
        }
        Err(Error::NotConverged {
            sweeps: options.max_sweeps,
            largest_angle: largest,
        })
    }

    /// `O^k = Uᵀ Ō^k U` for every k.
    fn transformed(&self, u: &[f64]) -> Vec<Vec<f64>> {
        let n = self.n;
        self.matrices
            .iter()
            .map(|m| {
                // t = Ō U, then Uᵀ t.
                let mut t = vec![0.0; n * n];
                for r in 0..n {
                    for c in 0..n {
                        t[r * n + c] = (0..n).map(|q| m[r * n + q] * u[q * n + c]).sum();
                    }
                }
                let mut o = vec![0.0; n * n];
                for r in 0..n {
                    for c in 0..n {
                        o[r * n + c] = (0..n).map(|q| u[q * n + r] * t[q * n + c]).sum();
                    }
                }
                o
            })
            .collect()
    }

    /// The scale under which a pair's `(P, Q)` counts as zero, so a pair the
    /// properties do not distinguish is left unrotated (`note.md` §3): 64 ε
    /// times `Σ_k w_k ‖Ō^k − (tr Ō^k / N)·1‖²_F`, which neither `U` nor a
    /// shift `c·1` changes.
    fn floor(&self) -> f64 {
        let n = self.n;
        let s: f64 = self
            .matrices
            .iter()
            .zip(&self.weights)
            .map(|(m, w)| {
                let mean = (0..n).map(|a| m[a * n + a]).sum::<f64>() / n as f64;
                let sq: f64 = (0..n * n)
                    .map(|i| {
                        let x = if i % (n + 1) == 0 { m[i] - mean } else { m[i] };
                        x * x
                    })
                    .sum();
                w * sq
            })
            .sum();
        64.0 * f64::EPSILON * s
    }
}

fn f_of(weights: &[f64], o: &[Vec<f64>], n: usize) -> f64 {
    weights
        .iter()
        .zip(o)
        .map(|(w, m)| w * (0..n).map(|a| m[a * n + a] * m[a * n + a]).sum::<f64>())
        .sum()
}

fn gradient_of(weights: &[f64], o: &[Vec<f64>], n: usize) -> Vec<f64> {
    let mut g = vec![0.0; n * n];
    for a in 0..n {
        for b in a + 1..n {
            let v: f64 = weights
                .iter()
                .zip(o)
                .map(|(w, m)| 4.0 * w * m[a * n + b] * (m[b * n + b] - m[a * n + a]))
                .sum();
            g[a * n + b] = v;
            g[b * n + a] = -v;
        }
    }
    g
}

/// `(Σ_{A<B} G_AB²)^½`.
fn skew_norm(g: &[f64], n: usize) -> f64 {
    let mut s = 0.0;
    for a in 0..n {
        for b in a + 1..n {
            s += g[a * n + b] * g[a * n + b];
        }
    }
    s.sqrt()
}

/// `θ = atan2(Q, P) / 4` with `P = Σ w (α² − β²)`, `Q = 2 Σ w α β`,
/// `α = (O_aa − O_bb)/2`, `β = O_ab`; zero when `(P, Q)` is under the floor.
fn angle(weights: &[f64], o: &[Vec<f64>], n: usize, a: usize, b: usize, floor: f64) -> f64 {
    let (mut p, mut q) = (0.0, 0.0);
    for (w, m) in weights.iter().zip(o) {
        let alpha = 0.5 * (m[a * n + a] - m[b * n + b]);
        let beta = m[a * n + b];
        p += w * (alpha * alpha - beta * beta);
        q += 2.0 * w * alpha * beta;
    }
    if p.hypot(q) <= floor {
        return 0.0;
    }
    0.25 * q.atan2(p)
}

/// `O ← Rᵀ O R` for the pair rotation `R` of [`Stack::pair_angle`].
fn rotate_congruence(m: &mut [f64], n: usize, a: usize, b: usize, c: f64, s: f64) {
    // Columns: O R.
    rotate_columns(m, n, a, b, c, s);
    // Rows: Rᵀ (O R).
    for col in 0..n {
        let (x, y) = (m[a * n + col], m[b * n + col]);
        m[a * n + col] = c * x + s * y;
        m[b * n + col] = -s * x + c * y;
    }
}

/// `U ← U R`: column a to `c u_a + s u_b`, column b to `−s u_a + c u_b`.
fn rotate_columns(u: &mut [f64], n: usize, a: usize, b: usize, c: f64, s: f64) {
    for row in 0..n {
        let (x, y) = (u[row * n + a], u[row * n + b]);
        u[row * n + a] = c * x + s * y;
        u[row * n + b] = -s * x + c * y;
    }
}

/// `max |UᵀU − 1|`.
fn orthogonality(u: &[f64], n: usize) -> f64 {
    let mut d = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            let dot: f64 = (0..n).map(|r| u[r * n + a] * u[r * n + b]).sum();
            let target = if a == b { 1.0 } else { 0.0 };
            d = d.max((dot - target).abs());
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// A seeded stack: N in 2..=6, 1 to 12 symmetric operators in [−1, 1],
    /// weights in [0.1, 2].
    fn random_stack(rng: &mut ChaCha8Rng) -> Stack {
        let n = rng.random_range(2..=6);
        let count = rng.random_range(1..=12);
        let matrices = (0..count).map(|_| random_symmetric(rng, n)).collect();
        let weights = (0..count).map(|_| rng.random_range(0.1..2.0)).collect();
        Stack::new(n, matrices, weights).unwrap()
    }

    fn random_symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
        let mut m = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..=r {
                let x = rng.random_range(-1.0..1.0);
                m[r * n + c] = x;
                m[c * n + r] = x;
            }
        }
        m
    }

    fn random_skew(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
        let mut k = vec![0.0; n * n];
        for a in 0..n {
            for b in a + 1..n {
                let x = rng.random_range(-1.0..1.0);
                k[a * n + b] = x;
                k[b * n + a] = -x;
            }
        }
        k
    }

    /// A seeded orthogonal matrix: modified Gram-Schmidt, twice, on the
    /// columns of a random matrix.
    fn random_orthogonal(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
        let mut q: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
        for _ in 0..2 {
            for c in 0..n {
                for p in 0..c {
                    let dot: f64 = (0..n).map(|r| q[r * n + c] * q[r * n + p]).sum();
                    for r in 0..n {
                        q[r * n + c] -= dot * q[r * n + p];
                    }
                }
                let norm = (0..n).map(|r| q[r * n + c].powi(2)).sum::<f64>().sqrt();
                for r in 0..n {
                    q[r * n + c] /= norm;
                }
            }
        }
        q
    }

    fn matmul(x: &[f64], y: &[f64], n: usize) -> Vec<f64> {
        let mut z = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                z[r * n + c] = (0..n).map(|q| x[r * n + q] * y[q * n + c]).sum();
            }
        }
        z
    }

    /// `exp(K)` by Taylor series; the tests take it at `‖K‖ ≤ 1e-4`, where 12
    /// terms are exact to rounding.
    fn expm_small(k: &[f64], n: usize) -> Vec<f64> {
        let mut sum = identity(n);
        let mut term = identity(n);
        for j in 1..=12 {
            term = matmul(&term, k, n);
            for t in term.iter_mut() {
                *t /= j as f64;
            }
            for (s, t) in sum.iter_mut().zip(&term) {
                *s += t;
            }
        }
        sum
    }

    /// Acceptance (a): the gradient against a central difference of `f`
    /// along seeded skew directions, h = 1e-5, within 1e-8 relative.
    #[test]
    fn gradient_matches_central_difference() {
        let mut rng = ChaCha8Rng::seed_from_u64(4996);
        let h = 1e-5;
        let mut worst = 0.0_f64;
        for _ in 0..200 {
            let stack = random_stack(&mut rng);
            let n = stack.n();
            let u = random_orthogonal(&mut rng, n);
            let k = random_skew(&mut rng, n);
            let g = stack.gradient(&u);
            let analytic: f64 = (0..n)
                .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
                .map(|(a, b)| g[a * n + b] * k[a * n + b])
                .sum();
            let step = |sign: f64| {
                let hk: Vec<f64> = k.iter().map(|x| sign * h * x).collect();
                stack.f(&matmul(&u, &expm_small(&hk, n), n))
            };
            let numeric = (step(1.0) - step(-1.0)) / (2.0 * h);
            // Relative to the derivative's own scale, the Cauchy-Schwarz bound
            // ‖G‖ ‖K‖ over the pairs: a single direction's derivative can sit
            // near zero, where any relative bar is the rounding of `f` / 2h.
            let scale = skew_norm(&g, n) * skew_norm(&k, n);
            let rel = (numeric - analytic).abs() / scale;
            assert!(
                rel < 1e-8,
                "n {n}: analytic {analytic:e} numeric {numeric:e} rel {rel:e}"
            );
            worst = worst.max(rel);
        }
        println!("gradient against central difference: worst relative error {worst:e}");
    }

    /// The closed-form angle is the maximum of the pair's `f` on a scan of
    /// 3600 angles over [−π/4, π/4), within the scan's resolution.
    #[test]
    fn pair_angle_is_the_scan_maximum() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let scans = 3600;
        let step = std::f64::consts::FRAC_PI_2 / scans as f64;
        for _ in 0..100 {
            let stack = random_stack(&mut rng);
            let n = stack.n();
            let u = random_orthogonal(&mut rng, n);
            let a = rng.random_range(0..n);
            let b = (a + rng.random_range(1..n)) % n;
            let theta = stack.pair_angle(&u, a, b);
            assert!(theta.abs() <= std::f64::consts::FRAC_PI_4 + 1e-15);
            let at = |t: f64| {
                let mut v = u.clone();
                let (s, c) = t.sin_cos();
                rotate_columns(&mut v, n, a, b, c, s);
                stack.f(&v)
            };
            let (best, best_f) = (0..scans)
                .map(|i| -std::f64::consts::FRAC_PI_4 + i as f64 * step)
                .map(|t| (t, at(t)))
                .fold(
                    (0.0, f64::NEG_INFINITY),
                    |acc, x| if x.1 > acc.1 { x } else { acc },
                );
            let f_theta = at(theta);
            assert!(
                f_theta >= best_f - 1e-12,
                "closed form below the scan: {f_theta} < {best_f}"
            );
            // The scan's best is within one step of θ, modulo the period π/2.
            let period = std::f64::consts::FRAC_PI_2;
            let d = (best - theta).rem_euclid(period);
            let d = d.min(period - d);
            assert!(d <= step, "scan best {best} against θ {theta}");
        }
    }

    /// A planted rotation is recovered: `Ō^k = V D^k Vᵀ` gives `V` up to a
    /// signed permutation of columns within 1e-10, with a gradient norm under
    /// 1e-10.
    #[test]
    fn planted_rotation_is_recovered() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        for _ in 0..200 {
            let n = rng.random_range(2..=6);
            let count = rng.random_range(1..=12);
            let v = random_orthogonal(&mut rng, n);
            let matrices: Vec<Vec<f64>> = (0..count)
                .map(|_| {
                    let d: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
                    let mut m = vec![0.0; n * n];
                    for r in 0..n {
                        for c in 0..n {
                            m[r * n + c] = (0..n).map(|q| v[r * n + q] * d[q] * v[c * n + q]).sum();
                        }
                    }
                    // Symmetric to the last bit.
                    for r in 0..n {
                        for c in 0..r {
                            m[r * n + c] = m[c * n + r];
                        }
                    }
                    m
                })
                .collect();
            let weights = (0..count).map(|_| rng.random_range(0.1..2.0)).collect();
            let stack = Stack::new(n, matrices, weights).unwrap();
            let sol = stack.maximize(None, Options::default()).unwrap();
            assert!(
                sol.gradient_norm < 1e-10,
                "gradient norm {:e}",
                sol.gradient_norm
            );
            // Each column of U is ± one column of V, each V column used once.
            let mut used = vec![false; n];
            for a in 0..n {
                let dots: Vec<f64> = (0..n)
                    .map(|q| (0..n).map(|r| sol.u[r * n + a] * v[r * n + q]).sum())
                    .collect();
                let q = (0..n)
                    .max_by(|&x, &y| dots[x].abs().total_cmp(&dots[y].abs()))
                    .unwrap();
                assert!(!used[q], "column {q} of V taken twice");
                used[q] = true;
                let sign = dots[q].signum();
                for r in 0..n {
                    let e = (sol.u[r * n + a] - sign * v[r * n + q]).abs();
                    assert!(
                        e < 1e-10,
                        "n {n} k {count}: U column {a} off V column {q} by {e:e}"
                    );
                }
            }
        }
    }

    /// `Ō^k → Ō^k + c_k·1` moves `U` by under 1e-12 and `f` by
    /// `Σ_k w_k (2 c_k tr Ō^k + N c_k²)` (`note.md` §2).
    #[test]
    fn shift_by_identity() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for _ in 0..100 {
            let stack = random_stack(&mut rng);
            let n = stack.n();
            let shifts: Vec<f64> = stack
                .weights()
                .iter()
                .map(|_| rng.random_range(-3.0..3.0))
                .collect();
            let shifted: Vec<Vec<f64>> = stack
                .matrices()
                .iter()
                .zip(&shifts)
                .map(|(m, c)| {
                    let mut m = m.clone();
                    for a in 0..n {
                        m[a * n + a] += c;
                    }
                    m
                })
                .collect();
            let other = Stack::new(n, shifted, stack.weights().to_vec()).unwrap();
            let x = stack.maximize(None, Options::default()).unwrap();
            let y = other.maximize(None, Options::default()).unwrap();
            let du =
                x.u.iter()
                    .zip(&y.u)
                    .fold(0.0_f64, |d, (p, q)| d.max((p - q).abs()));
            assert!(du < 1e-12, "U moved by {du:e}");
            let offset: f64 = stack
                .matrices()
                .iter()
                .zip(stack.weights())
                .zip(&shifts)
                .map(|((m, w), c)| {
                    let tr: f64 = (0..n).map(|a| m[a * n + a]).sum();
                    w * (2.0 * c * tr + n as f64 * c * c)
                })
                .sum();
            let df = (y.f - x.f - offset).abs();
            assert!(df < 1e-12 * y.f.abs().max(1.0), "f offset off by {df:e}");
            // The offset holds at any U, not only the maximum.
            let u = random_orthogonal(&mut rng, n);
            let df = (other.f(&u) - stack.f(&u) - offset).abs();
            assert!(
                df < 1e-12 * other.f(&u).abs().max(1.0),
                "f offset at a random U off by {df:e}"
            );
        }
    }

    #[test]
    fn refusals() {
        assert_eq!(Stack::new(0, vec![vec![]], vec![1.0]), Err(Error::Empty));
        assert!(matches!(
            Stack::new(2, vec![], vec![]),
            Err(Error::Count { .. })
        ));
        assert!(matches!(
            Stack::new(2, vec![vec![0.0; 3]], vec![1.0]),
            Err(Error::Shape { .. })
        ));
        assert!(matches!(
            Stack::new(2, vec![vec![0.0, 1.0, 0.0, 0.0]], vec![1.0]),
            Err(Error::Asymmetric { .. })
        ));
        assert!(matches!(
            Stack::new(2, vec![identity(2)], vec![-1.0]),
            Err(Error::Weight { .. })
        ));
        let stack = Stack::new(2, vec![vec![1.0, 0.5, 0.5, -1.0]], vec![1.0]).unwrap();
        assert!(matches!(
            stack.maximize(Some(&[1.0, 0.1, 0.0, 1.0]), Options::default()),
            Err(Error::NotOrthogonal { .. })
        ));
        assert!(matches!(
            stack.maximize(
                None,
                Options {
                    tolerance: 1e-12,
                    max_sweeps: 0
                }
            ),
            Err(Error::NotConverged { .. })
        ));
    }

    /// States the properties cannot tell apart are left alone: the identity
    /// operator gives `U = 1` in one sweep.
    #[test]
    fn indistinguishable_states_stay_put() {
        let stack = Stack::new(3, vec![identity(3)], vec![1.0]).unwrap();
        let sol = stack.maximize(None, Options::default()).unwrap();
        assert_eq!(sol.u, identity(3));
        assert_eq!(sol.sweeps, 1);
    }
}
