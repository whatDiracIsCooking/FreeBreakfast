//! `fb_mcscf::nevpt2::cubic::koo::koo_rows` (`docs/nevpt2_cubic.md`, "The
//! κ_oo rows at third order", "The bars") on the page's model, the port of
//! `tests/pytest/test_nevpt2_cubic_formula.py`'s `KooModel`: Ψ(R, K) =
//! E(R, e^K) + ⟨Z, 𝒢(R, e^K)⟩ over six orbitals (core 0, 1, active 2, 3,
//! virtual 4, 5), E invariant under a block-diagonal rotation of the core
//! and the virtuals, 𝒢 the nonredundant block of a covariant gradient, each
//! coordinate's κ_nr^A solving the CP condition and its κ_oo^A and λ^A
//! seeded. Along seeded lines α of three coordinates, Ψ's third difference
//! plus 3 λ·𝒢's second along (α, κ_nr + κ_oo) is the same along κ_nr
//! alone at λ̂ = λ + [κ_oo, Z] plus the rows' α³; without the rows a
//! thousand bars off. G, Ψ̇^A, Γ̂^A and κ_nr^A are sixth-order first
//! differences of the model.
//!
//! **The bar** is the difference's own (the page's row for eqs. cubic …
//! koo3, the pytest's): twice the ladders' spreads |R(h) − R(2h)| plus the
//! rounding bounds of the third and second differences at ε of
//! |Ψ(0)| + 10, plus the inputs' rounding and their truncation, the line at
//! the first differences' h against 2h. The issue's 1e-7 of the largest
//! term is under the third difference's rounding at h = 5e-3, about
//! 4 ε 11 / h³ = 8e-8, so the misses, 2e-9 to 2e-7 of terms up to 1.2,
//! reach 6e-7 of it on a line whose terms are 0.1. No device.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own small host arrays"
)]

use fb_core::testing::fd::extrapolated;
use fb_core::{dense, testing};
use fb_mcscf::nevpt2::cubic::koo::koo_rows;

/// Orbitals and coordinates.
const M: usize = 6;
const N: usize = 3;
/// The third difference's step, the first differences' and the second's.
const STEP: f64 = 5e-3;
const FIRST: f64 = 1e-3;
const SECOND: f64 = 1e-2;
/// Directions a seed.
const LINES: usize = 10;

type Mat = Vec<f64>;

/// splitmix64's stream, each number in ±√3 (unit variance).
struct Seeded(testing::Seeded);

impl Seeded {
    fn next(&mut self) -> f64 {
        3f64.sqrt() * self.0.next_f64()
    }

    fn many(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| scale * self.next()).collect()
    }

    fn sym(&mut self, scale: f64) -> Mat {
        let a = self.many(M * M, scale);
        (0..M * M).map(|e| 0.5 * (a[e] + a[t(e)])).collect()
    }

    /// Antisymmetric on the pairs `mask` keeps.
    fn antisym(&mut self, mask: fn(usize, usize) -> bool, scale: f64) -> Mat {
        let a = self.many(M * M, scale);
        (0..M * M)
            .map(|e| {
                let keep = mask(e % M, e / M);
                if keep { 0.5 * (a[e] - a[t(e)]) } else { 0.0 }
            })
            .collect()
    }

    /// `order` axes of 5, symmetric in all of them (2 or 3).
    fn sym_tensor(&mut self, order: u32, scale: f64) -> Vec<f64> {
        let len = 5_usize.pow(order);
        let a = self.many(len, scale);
        (0..len)
            .map(|e| {
                let i = [e % 5, (e / 5) % 5, e / 25];
                let at = |p: [usize; 3]| p[0] + 5 * p[1] + 25 * p[2];
                if order == 2 {
                    0.5 * (a[e] + a[at([i[1], i[0], 0])])
                } else {
                    let p = [
                        [0, 1, 2],
                        [0, 2, 1],
                        [1, 0, 2],
                        [1, 2, 0],
                        [2, 0, 1],
                        [2, 1, 0],
                    ];
                    p.iter()
                        .map(|q| a[at([i[q[0]], i[q[1]], i[q[2]]])])
                        .sum::<f64>()
                        / 6.0
                }
            })
            .collect()
    }
}

/// The transpose's index of column-major `e`.
fn t(e: usize) -> usize {
    e / M + M * (e % M)
}

/// Core 0, active 1, virtual 2.
fn space(p: usize) -> usize {
    p / 2
}

fn nr(p: usize, q: usize) -> bool {
    space(p) != space(q)
}

fn oo(p: usize, q: usize) -> bool {
    p != q && space(p) == space(q) && space(p) != 1
}

fn mul(a: &[f64], b: &[f64]) -> Mat {
    let mut out = vec![0.0; M * M];
    for j in 0..M {
        for l in 0..M {
            for i in 0..M {
                out[i + M * j] += a[i + M * l] * b[l + M * j];
            }
        }
    }
    out
}

fn tr(a: &[f64]) -> Mat {
    (0..M * M).map(|e| a[t(e)]).collect()
}

fn lin(terms: &[(f64, &[f64])]) -> Mat {
    (0..M * M)
        .map(|e| terms.iter().map(|(s, x)| s * x[e]).sum())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn comm(a: &[f64], b: &[f64]) -> Mat {
    lin(&[(1.0, &mul(a, b)), (-1.0, &mul(b, a))])
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn expm(a: &[f64]) -> Mat {
    let mut out: Mat = (0..M * M)
        .map(|e| f64::from(u8::from(e % (M + 1) == 0)))
        .collect();
    let mut term = out.clone();
    for k in 1..40 {
        term = lin(&[(1.0 / f64::from(k), &mul(&term, a))]);
        out = lin(&[(1.0, &out), (1.0, &term)]);
    }
    out
}

/// x's columns `cols` times their transpose, the blocks' projector.
fn projector(x: &[f64], cols: [usize; 2]) -> Mat {
    (0..M * M)
        .map(|e| {
            cols.iter()
                .map(|&c| x[e % M + M * c] * x[e / M + M * c])
                .sum()
        })
        .collect()
}

/// `a v` for the column `col` of `x`.
fn on_column(a: &[f64], x: &[f64], col: usize) -> Vec<f64> {
    (0..M)
        .map(|i| (0..M).map(|l| a[i + M * l] * x[l + M * col]).sum())
        .collect()
}

/// The page's invariant function of orthogonal X: tr(H₁ D_c), tr(H₂ D_v),
/// a₂ᵀH₃a₃, a₂ᵀH₄a₂ and tr(H₅ D_c H₆ D_v), each H linear in R; then a
/// cubic in those.
struct Invariant {
    h0: Vec<Mat>,
    h1: Vec<Vec<Mat>>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    c3: Vec<f64>,
}

impl Invariant {
    fn new(rng: &mut Seeded, block_diagonal: bool) -> Self {
        let h0 = (0..6)
            .map(|_| {
                let h = rng.sym(1.0);
                (0..M * M)
                    .map(|e| {
                        let keep = !block_diagonal || space(e % M) == space(e / M);
                        if keep { h[e] } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let h1 = (0..6)
            .map(|_| (0..N).map(|_| rng.sym(0.4)).collect())
            .collect();
        Self {
            h0,
            h1,
            c1: rng.many(5, 0.5),
            c2: rng.sym_tensor(2, 0.2),
            c3: rng.sym_tensor(3, 0.05),
        }
    }

    fn mats(&self, r: &[f64]) -> Vec<Mat> {
        (0..6)
            .map(|i| {
                let mut h = self.h0[i].clone();
                for (ra, ha) in r.iter().zip(&self.h1[i]) {
                    h = lin(&[(1.0, &h), (*ra, ha)]);
                }
                h
            })
            .collect()
    }

    fn invariants(&self, r: &[f64], x: &[f64]) -> (Vec<f64>, Vec<Mat>, Mat, Mat) {
        let h = self.mats(r);
        let (dc, dv) = (projector(x, [0, 1]), projector(x, [4, 5]));
        let col = |c: usize| &x[M * c..M * (c + 1)];
        let s = vec![
            dot(&h[0], &dc),
            dot(&h[1], &dv),
            dot(col(2), &on_column(&h[2], x, 3)),
            dot(col(2), &on_column(&h[3], x, 2)),
            dot(&tr(&mul(&mul(&h[4], &dc), &h[5])), &dv),
        ];
        (s, h, dc, dv)
    }

    fn value(&self, r: &[f64], x: &[f64]) -> f64 {
        let (s, ..) = self.invariants(r, x);
        let mut v = dot(&self.c1, &s);
        for i in 0..5 {
            for j in 0..5 {
                v += 0.5 * self.c2[i + 5 * j] * s[i] * s[j];
                for k in 0..5 {
                    v += self.c3[i + 5 * j + 25 * k] * s[i] * s[j] * s[k] / 6.0;
                }
            }
        }
        v
    }

    /// ∇_K F(X e^K) at K = 0: antisym(Xᵀ F_X).
    fn grad_k(&self, r: &[f64], x: &[f64]) -> Mat {
        let (s, h, dc, dv) = self.invariants(r, x);
        let ds: Vec<f64> = (0..5)
            .map(|i| {
                let mut d = self.c1[i];
                for j in 0..5 {
                    d += self.c2[i + 5 * j] * s[j];
                    for k in 0..5 {
                        d += 0.5 * self.c3[i + 5 * j + 25 * k] * s[j] * s[k];
                    }
                }
                d
            })
            .collect();
        let m_c = mul(&mul(&h[5], &dv), &h[4]);
        let m_v = mul(&mul(&h[4], &dc), &h[5]);
        let (m_c, m_v) = (
            lin(&[(1.0, &m_c), (1.0, &tr(&m_c))]),
            lin(&[(1.0, &m_v), (1.0, &tr(&m_v))]),
        );
        let mut fx = vec![0.0; M * M];
        let mut add = |col: usize, s: f64, a: &[f64], from: usize| {
            for (i, v) in on_column(a, x, from).iter().enumerate() {
                fx[i + M * col] += s * v;
            }
        };
        for c in [0, 1] {
            add(c, 2.0 * ds[0], &h[0], c);
            add(c, ds[4], &m_c, c);
        }
        for c in [4, 5] {
            add(c, 2.0 * ds[1], &h[1], c);
            add(c, ds[4], &m_v, c);
        }
        add(2, ds[2], &h[2], 3);
        add(2, 2.0 * ds[3], &h[3], 2);
        add(3, ds[2], &h[2], 2);
        let g = mul(&tr(x), &fx);
        lin(&[(0.5, &g), (-0.5, &tr(&g))])
    }
}

/// The derivative of `f` at 0 of `order` 1, 2 or 3, Richardson over h and
/// 2h, and the ladder's spread.
// Kept: the spread apart from the rounding, which the bar doubles, and the
// three- and four-point differences' rounding weights, not fd::Ladder's.
fn richardson(f: &dyn Fn(f64) -> f64, h: f64, order: u8) -> (f64, f64) {
    let d = |s: f64| match order {
        1 => (f(s) - f(-s)) / (2.0 * s),
        2 => (f(s) - 2.0 * f(0.0) + f(-s)) / (s * s),
        _ => (f(2.0 * s) - 2.0 * f(s) + 2.0 * f(-s) - f(-2.0 * s)) / (2.0 * s.powi(3)),
    };
    let r = |s: f64| extrapolated(d(s), d(2.0 * s));
    let value = r(h);
    (value, (value - r(2.0 * h)).abs())
}

/// The first derivative of a vector `f` at 0, Richardson twice over h,
/// 2h and 4h: sixth order, so the rows' inputs and κ_nr carry no
/// truncation of the third difference's size.
fn first_of(f: &dyn Fn(f64) -> Vec<f64>, h: f64) -> Vec<f64> {
    let at: Vec<(Vec<f64>, Vec<f64>)> = [h, 2.0 * h, 4.0 * h].map(|s| (f(s), f(-s))).into();
    let d = |i: usize, e: usize| (at[i].0[e] - at[i].1[e]) / (2.0 * h * f64::from(1_u8 << i));
    (0..at[0].0.len())
        .map(|e| {
            let r = |i: usize| extrapolated(d(i, e), d(i + 1, e));
            (16.0 * r(0) - r(1)) / 15.0
        })
        .collect()
}

/// [`first_of`] of a scalar.
fn first(f: &dyn Fn(f64) -> f64, h: f64) -> f64 {
    first_of(&|s| vec![f(s)], h)[0]
}

/// [`first_of`]'s rounding weight, Σ |coefficient| h.
const FIRST_WEIGHT: f64 = (16.0 * 1.5 + 0.75) / 15.0;

/// e_pq − e_qp.
fn basis(p: usize, q: usize) -> Mat {
    let mut e = vec![0.0; M * M];
    e[p + M * q] = 1.0;
    e[q + M * p] = -1.0;
    e
}

/// The pairs p > q `mask` keeps.
fn pairs(mask: fn(usize, usize) -> bool) -> Vec<(usize, usize)> {
    (0..M)
        .flat_map(|p| (0..p).map(move |q| (p, q)))
        .filter(|&(p, q)| mask(p, q))
        .collect()
}

/// ∇_K's matrix of `f` at K = 0 over `mask`'s pairs, ½ ∂_t f(t (e_pq − e_qp)).
fn gradient(f: &dyn Fn(&[f64]) -> f64, mask: fn(usize, usize) -> bool, h: f64) -> Mat {
    let mut g = vec![0.0; M * M];
    for (p, q) in pairs(mask) {
        let e = basis(p, q);
        let v = 0.5 * first(&|s| f(&lin(&[(s, &e)])), h);
        g[p + M * q] = v;
        g[q + M * p] = -v;
    }
    g
}

/// `a x = b` by Gaussian elimination with partial pivoting, `a` row-major.
fn solve(a: Vec<Vec<f64>>, b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    let columns: Vec<f64> = (0..n * n).map(|e| a[e % n][e / n]).collect();
    dense::solve(&columns, &b, n, 1).expect("the model's matrix is regular")
}

/// The page's model, with each coordinate's κ_nr^A, κ_oo^A and λ^A.
struct Model {
    energy: Invariant,
    f: Invariant,
    z: Mat,
    lam: Vec<Mat>,
    q: Vec<Mat>,
    p: Vec<Mat>,
    /// The first differences' step.
    h: f64,
}

impl Model {
    fn new(seed: u64, h: f64) -> Self {
        let mut rng = Seeded(testing::Seeded::splitmix64(seed));
        let energy = Invariant::new(&mut rng, false);
        let mut f = Invariant::new(&mut rng, true);
        // Orbital levels, so the CP condition is well posed on every nr pair.
        for i in [0, 1] {
            for e in 0..M * M {
                let level = if e % (M + 1) == 0 {
                    [-2.0, 0.0, 2.0][space(e % M)]
                } else {
                    0.0
                };
                f.h0[i][e] = 0.2 * f.h0[i][e] + level;
            }
            f.c1[i] = 1.0;
        }
        let z = rng.antisym(nr, 0.4);
        let lam = (0..N).map(|_| rng.antisym(nr, 0.4)).collect();
        let q = (0..N).map(|_| rng.antisym(oo, 0.6)).collect();
        let mut model = Self {
            energy,
            f,
            z,
            lam,
            q,
            p: Vec::new(),
            h,
        };
        model.p = (0..N)
            .map(|a| {
                let mut d = vec![0.0; N];
                d[a] = 1.0;
                model.nr_direction(&d)
            })
            .collect();
        model
    }

    /// 𝒢(R, e^K), the covariant gradient's nonredundant block.
    fn constraint(&self, r: &[f64], k: &[f64]) -> Mat {
        let g = self.f.grad_k(r, &expm(k));
        (0..M * M)
            .map(|e| if nr(e % M, e / M) { g[e] } else { 0.0 })
            .collect()
    }

    fn psi(&self, r: &[f64], k: &[f64]) -> f64 {
        self.energy.value(r, &expm(k)) + dot(&self.z, &self.constraint(r, k))
    }

    /// κ_nr with ∂_R 𝒢·d + ∂_K 𝒢·κ_nr = 0 on the nr block.
    fn nr_direction(&self, d: &[f64]) -> Mat {
        let idx = pairs(nr);
        let d1 = |f: &dyn Fn(f64) -> Vec<f64>| first_of(f, self.h);
        let flat = |m: &[f64]| -> Vec<f64> { idx.iter().map(|&(p, q)| m[p + M * q]).collect() };
        let zero_r = vec![0.0; N];
        let zero_k = vec![0.0; M * M];
        let cols: Vec<Vec<f64>> = (idx.iter())
            .map(|&(p, q)| {
                let e = basis(p, q);
                d1(&|s| flat(&self.constraint(&zero_r, &lin(&[(s, &e)]))))
            })
            .collect();
        let rhs = d1(&|s| {
            let r: Vec<f64> = d.iter().map(|x| s * x).collect();
            flat(&self.constraint(&r, &zero_k))
        });
        let a = (0..idx.len())
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect();
        let sol = solve(a, rhs.iter().map(|v| -v).collect());
        let mut out = vec![0.0; M * M];
        for (&(p, q), v) in idx.iter().zip(sol) {
            out[p + M * q] = v;
            out[q + M * p] = -v;
        }
        out
    }

    /// The rows' inputs: X_N = −G, G = ∇_K Ψ at the point over every pair,
    /// and each coordinate's W^A = Ψ̇^A + Γ̂^A on the nr block.
    fn inputs(&self) -> (Mat, Vec<f64>) {
        let zero_r = vec![0.0; N];
        let g = gradient(&|k| self.psi(&zero_r, k), |p, q| p != q, self.h);
        let mut w = Vec::new();
        for a in 0..N {
            let along =
                |s: f64| -> Vec<f64> { (0..N).map(|b| if a == b { s } else { 0.0 }).collect() };
            let psi_dot = gradient(
                &|k| {
                    first(
                        &|s| self.psi(&along(s), &lin(&[(s, &self.p[a]), (1.0, k)])),
                        self.h,
                    )
                },
                nr,
                self.h,
            );
            let lam_hat = lin(&[(1.0, &self.lam[a]), (1.0, &comm(&self.q[a], &self.z))]);
            let gamma = gradient(&|k| dot(&lam_hat, &self.constraint(&zero_r, k)), nr, self.h);
            w.extend(lin(&[(1.0, &psi_dot), (1.0, &gamma)]));
        }
        (lin(&[(-1.0, &g)]), w)
    }
}

/// R(h)'s rounding bound for evaluations off by ε at `scale`, a derivative
/// of `order` 1, 2 or 3: the pytest's.
fn rounding(scale: f64, h: f64, order: u8) -> f64 {
    let weight = [
        (4.0 + 0.5) / 3.0,
        (16.0 + 1.0) / 3.0,
        (12.0 + 3.0 / 8.0) / 3.0,
    ][usize::from(order) - 1];
    weight * f64::EPSILON * scale / h.powi(i32::from(order))
}

/// One line's signed miss with the rows, the miss without them, the
/// largest term, and its bar but for the inputs' truncation.
struct Line {
    off: f64,
    without: f64,
    largest: f64,
    bar: f64,
}

/// `model` along the unit `alpha`, scaled with its κ_nr and κ_oo to unit
/// size: the identity is homogeneous of degree three in the line's whole
/// direction, the difference's error not.
fn line(model: &Model, rows: &[f64], alpha: &[f64]) -> Line {
    let combine = |alpha: &[f64], m: &[Mat]| -> Mat {
        let terms: Vec<(f64, &[f64])> = (alpha.iter().zip(m))
            .map(|(s, x)| (*s, x.as_slice()))
            .collect();
        lin(&terms)
    };
    let size = 1.0 + norm(&combine(alpha, &model.p)) + norm(&combine(alpha, &model.q));
    let alpha: Vec<f64> = alpha.iter().map(|x| x / size).collect();
    let combine = |m: &[Mat]| combine(&alpha, m);
    let (p, q, lam) = (combine(&model.p), combine(&model.q), combine(&model.lam));
    let lam_hat = lin(&[(1.0, &lam), (1.0, &comm(&q, &model.z))]);
    let pq = lin(&[(1.0, &p), (1.0, &q)]);
    let r = |s: f64| -> Vec<f64> { alpha.iter().map(|x| s * x).collect() };
    let third = |k: &Mat| richardson(&|s| model.psi(&r(s), &lin(&[(s, k)])), STEP, 3);
    let second = |k: &Mat, z: &Mat| {
        let f = |s: f64| dot(z, &model.constraint(&r(s), &lin(&[(s, k)])));
        richardson(&f, SECOND, 2)
    };
    let ((full3, e1), (nr3, e2)) = (third(&pq), third(&p));
    let ((full2, e3), (nr2, e4)) = (second(&pq, &lam), second(&p, &lam_hat));
    let (full2, nr2) = (3.0 * full2, 3.0 * nr2);
    let mut koo3 = 0.0;
    for a in 0..N {
        for b in 0..N {
            for c in 0..N {
                koo3 += rows[(a * N + b) * N + c] * alpha[a] * alpha[b] * alpha[c];
            }
        }
    }
    // The pytest's bar, the ladders' spreads and the differences' rounding,
    // plus the rows' inputs' rounding by Cauchy–Schwarz against what each
    // meets: G's (every pair, a first difference) ½ [κ_nr, [κ_nr, κ_oo]] +
    // [κ_oo, [κ_nr, κ_oo]], W^A's (the nr pairs, a mixed second) 3 [κ_nr,
    // κ_oo].
    let scale = model.psi(&[0.0; N], &[0.0; M * M]).abs() + 10.0;
    let c = comm(&p, &q);
    let on_g = 0.5 * norm(&comm(&p, &c)) + norm(&comm(&q, &c));
    let unit = f64::EPSILON * scale;
    let inputs = on_g * 30f64.sqrt() * FIRST_WEIGHT * unit / model.h
        + 3.0 * norm(&c) * 24f64.sqrt() * FIRST_WEIGHT.powi(2) * unit / model.h.powi(2);
    let spread = e1 + e2 + 3.0 * (e3 + e4);
    let (lhs, without) = (full3 + full2, nr3 + nr2);
    Line {
        off: lhs - without - koo3,
        without: (lhs - without).abs(),
        largest: [full3, nr3, full2, nr2, koo3]
            .iter()
            .fold(0.0_f64, |l, v| l.max(v.abs())),
        bar: 2.0
            * (spread + 2.0 * rounding(scale, STEP, 3) + 6.0 * rounding(scale, SECOND, 2) + inputs),
    }
}

/// The lines' closure with the rows, and the miss without, at each seed.
fn the_rows_close(seeds: &[u64]) {
    for &seed in seeds {
        // The inputs' and κ_nr's truncation, the line at h against 2h.
        let models = [FIRST, 2.0 * FIRST].map(|h| {
            let model = Model::new(seed, h);
            let (x_n, w) = model.inputs();
            let rows = koo_rows(M, &x_n, (&model.p.concat(), &model.q.concat()), &w);
            (model, rows)
        });
        let mut rng = Seeded(testing::Seeded::splitmix64(seed ^ 0x5214));
        let (mut bars, mut without) = (0.0_f64, 0.0_f64);
        for i in 0..LINES {
            let alpha = rng.many(N, 1.0);
            let alpha: Vec<f64> = alpha.iter().map(|x| x / norm(&alpha)).collect();
            let [at, coarse] = [0, 1].map(|m| line(&models[m].0, &models[m].1, &alpha));
            let (off, largest) = (at.off.abs(), at.largest);
            let bar = at.bar + 2.0 * (at.off - coarse.off).abs();
            println!(
                "seed {seed} line {i}: off {off:.2e} ({:.1e} of the largest term, {largest:.2e}), \
                 bar {bar:.2e}; without the rows {:.2e}",
                off / largest,
                at.without
            );
            assert!(
                off <= bar,
                "seed {seed} line {i}: off {off:.2e} past {bar:.2e}"
            );
            bars = bars.max(bar);
            without = without.max(at.without);
        }
        assert!(
            without >= 1e3 * bars,
            "seed {seed}: without the rows only {without:.2e}, under 1e3 × {bars:.2e}"
        );
    }
}

/// The gate's: one seed.
#[test]
fn the_rows_close_the_third_difference_at_one_seed() {
    the_rows_close(&[13]);
}

/// Slow (`docs/testing.md`, "Slow cases"): the model's third differences on
/// every line; `the_rows_close_the_third_difference_at_one_seed` is its family's
/// representative.
#[test]
fn the_rows_close_the_third_difference_of_the_invariant_model() {
    if fb_core::testing::fast_tests() {
        return;
    }
    the_rows_close(&[13, 43]);
}

#[test]
fn the_rows_are_symmetric_in_the_coordinates() {
    let model = Model::new(13, FIRST);
    let (x_n, w) = model.inputs();
    let rows = koo_rows(M, &x_n, (&model.p.concat(), &model.q.concat()), &w);
    for a in 0..N {
        for b in 0..N {
            for c in 0..N {
                let v = rows[(a * N + b) * N + c];
                for (x, y, z) in [(b, a, c), (a, c, b), (c, b, a)] {
                    assert!((v - rows[(x * N + y) * N + z]).abs() <= 1e-14 * v.abs().max(1.0));
                }
            }
        }
    }
}
