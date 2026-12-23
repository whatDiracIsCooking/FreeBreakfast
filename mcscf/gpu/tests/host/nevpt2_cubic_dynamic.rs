//! `fb_mcscf::nevpt2::cubic::dynamic::dynamic_third` (`docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The bars") on the page's model, the port of
//! `tests/pytest/test_nevpt2_cubic_formula.py`'s `check_dw3`: three roots'
//! energies and an energy reading the weights, quartic in three coordinates,
//! four parameters and the weights, the parameters converged under
//! Σ_r w_r ∇_x E_r = 0 with ω = w(E). The pytest's weights
//! `exp(β q_r·E) / 3` are the tree's own sech² ones here, so the function
//! reads W′, W″ and W‴ from `DynamicWeights`. The fixed-weight pieces, the
//! W′ term at the mix and the Hessian's `dynamic_first` at each z^C,
//! computed from the model, plus the function's products, are held along
//! seeded unit directions against the Richardson third difference of the
//! converged energy at twice the ladder's spread plus its rounding bound;
//! without W‴ ten bars off. No device.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own small host arrays"
)]

use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::nevpt2::cubic::dynamic::{Roots, dynamic_third};
use fb_mcscf::nevpt2::hessian::dynamic_first;

/// Coordinates, CASSCF parameters and roots.
const N: usize = 3;
const M: usize = 4;
const R: usize = 3;
/// The roots' variables (R, x) and Ẽ's (R, x, ω − w0).
const DV: usize = N + M;
const DU: usize = N + M + R;
/// The third difference's step.
const STEP: f64 = 5e-3;
/// Directions a case.
const DIRECTIONS: usize = 8;
/// Newton steps of the converged parameters.
const NEWTON: usize = 12;
/// The cases, seed and β, the pytest's.
const CASES: [(u64, f64); 2] = [(19, 0.5), (23, 1.0)];

/// splitmix64's stream, each number in ±√3 (unit variance).
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        3f64.sqrt() * (2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0)
    }
}

/// Every ordering of `0..k`.
fn orderings(k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    for p in orderings(k - 1) {
        for at in 0..k {
            let mut q = p.clone();
            q.insert(at, k - 1);
            out.push(q);
        }
    }
    out
}

/// `t` (`dim^lead × tail`, axis 0 fastest) with its last lead axis
/// contracted against `u` (`dim × cols`), `dim^(lead−1) × (cols × tail)`,
/// the new axis fastest in the tail.
fn contract(t: &[f64], dim: usize, lead: u32, u: &[f64], cols: usize) -> Vec<f64> {
    let inner = dim.pow(lead - 1);
    let tail = t.len() / (inner * dim);
    let mut out = vec![0.0; inner * cols * tail];
    for m in 0..tail {
        for a in 0..cols {
            for j in 0..dim {
                let x = u[j + dim * a];
                if x == 0.0 {
                    continue;
                }
                for i in 0..inner {
                    out[i + inner * (a + cols * m)] += t[i + inner * (j + dim * m)] * x;
                }
            }
        }
    }
    out
}

/// `c0 + c1 u + ½ C2 uu + ⅙ C3 uuu + 1/24 C4 uuuu` over `dim` variables,
/// each tensor symmetric, axis 0 fastest.
struct Poly {
    dim: usize,
    c: Vec<Vec<f64>>,
}

impl Poly {
    fn new(rng: &mut Seeded, dim: usize, c0: f64, scale: f64) -> Self {
        let mut c = vec![vec![c0]];
        for order in 1..=4_u32 {
            let len = dim.pow(order);
            let raw: Vec<f64> = (0..len).map(|_| scale * rng.next()).collect();
            let perms = orderings(order as usize);
            let digit = |e: usize, i: usize| (e / dim.pow(i as u32)) % dim;
            let sym = (0..len)
                .map(|e| {
                    let total: f64 = (perms.iter())
                        .map(|p| {
                            let at: usize = (0..order as usize)
                                .map(|i| digit(e, p[i]) * dim.pow(i as u32))
                                .sum();
                            raw[at]
                        })
                        .sum();
                    total / perms.len() as f64
                })
                .collect();
            c.push(sym);
        }
        Self { dim, c }
    }

    /// C_k contracted `times` times against `u` (`dim × cols`).
    fn contracted(&self, k: usize, times: usize, u: &[f64], cols: usize) -> Vec<f64> {
        let mut t = self.c[k].clone();
        for done in 0..times {
            t = contract(&t, self.dim, (k - done) as u32, u, cols);
        }
        t
    }

    fn value(&self, u: &[f64]) -> f64 {
        let mut fact = 1.0;
        (0..=4)
            .map(|k| {
                if k > 0 {
                    fact *= k as f64;
                }
                self.contracted(k, k, u, 1)[0] / fact
            })
            .sum()
    }

    /// The gradient at `u` over the variables `sub`.
    fn grad(&self, u: &[f64], sub: &[usize]) -> Vec<f64> {
        let mut out = vec![0.0; sub.len()];
        let mut fact = 1.0;
        for k in 0..4 {
            if k > 0 {
                fact *= k as f64;
            }
            let g = self.contracted(k + 1, k, u, 1);
            for (o, &i) in out.iter_mut().zip(sub) {
                *o += g[i] / fact;
            }
        }
        out
    }

    /// The Hessian at `u` over `sub`, column-major.
    fn hess(&self, u: &[f64], sub: &[usize]) -> Vec<f64> {
        let s = sub.len();
        let mut out = vec![0.0; s * s];
        let mut fact = 1.0;
        for k in 0..3 {
            if k > 0 {
                fact *= k as f64;
            }
            let h = self.contracted(k + 2, k, u, 1);
            for (e, o) in out.iter_mut().enumerate() {
                *o += h[sub[e % s] + self.dim * sub[e / s]] / fact;
            }
        }
        out
    }

    /// The k-th derivative of the value along u = U δ (`dim × N`) at 0,
    /// `N^k`.
    fn jet(&self, u: &[f64], k: usize) -> Vec<f64> {
        self.contracted(k, k, u, N)
    }

    /// The k-th derivative of the gradient over `sub` along u = U δ at 0,
    /// `sub × N^k`.
    fn grad_jet(&self, u: &[f64], k: usize, sub: &[usize]) -> Vec<f64> {
        let t = self.contracted(k + 1, k, u, N);
        let tail = N.pow(k as u32);
        (0..sub.len() * tail)
            .map(|e| t[sub[e % sub.len()] + self.dim * (e / sub.len())])
            .collect()
    }
}

/// `a` (`n × n`, column-major) solved against `b` (`n × cols`), by
/// Gaussian elimination with partial pivoting.
fn solve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().isqrt();
    let cols = b.len() / n;
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i + n * k].abs().total_cmp(&a[j + n * k].abs()))
            .unwrap();
        for j in 0..n {
            a.swap(k + n * j, p + n * j);
        }
        for j in 0..cols {
            b.swap(k + n * j, p + n * j);
        }
        for i in k + 1..n {
            let f = a[i + n * k] / a[k + n * k];
            for j in k..n {
                a[i + n * j] -= f * a[k + n * j];
            }
            for j in 0..cols {
                b[i + n * j] -= f * b[k + n * j];
            }
        }
    }
    for j in 0..cols {
        for k in (0..n).rev() {
            let s: f64 = (k + 1..n).map(|i| a[k + n * i] * b[i + n * j]).sum();
            b[k + n * j] = (b[k + n * j] - s) / a[k + n * k];
        }
    }
    b
}

fn transposed(a: &[f64]) -> Vec<f64> {
    let n = a.len().isqrt();
    (0..n * n).map(|e| a[e / n + n * (e % n)]).collect()
}

/// The parameters' indices among the roots' variables, and the weights'
/// among Ẽ's.
fn xv() -> Vec<usize> {
    (N..DV).collect()
}

fn wu() -> Vec<usize> {
    (DV..DU).collect()
}

/// The seeded model at β.
struct Model {
    roots: Vec<Poly>,
    etilde: Poly,
    weights: DynamicWeights,
    w0: Vec<f64>,
}

impl Model {
    fn new(seed: u64, beta: f64) -> Self {
        let mut rng = Seeded(seed);
        let weights = DynamicWeights::new(beta).unwrap();
        let mut roots: Vec<Poly> = (0..R)
            .map(|r| Poly::new(&mut rng, DV, 0.4 * r as f64, 0.3))
            .collect();
        for (r, p) in roots.iter_mut().enumerate() {
            for m in N..DV {
                p.c[2][m + DV * m] += 3.0 + 0.5 * r as f64;
            }
        }
        let e0: Vec<f64> = roots.iter().map(|p| p.c[0][0]).collect();
        let w0 = weights.weights(&e0);
        // Converged at R = 0, x = 0: Σ_r w_r ∇_x E_r = 0.
        for m in N..DV {
            let s: f64 = (0..R - 1).map(|r| w0[r] * roots[r].c[1][m]).sum();
            roots[R - 1].c[1][m] = -s / w0[R - 1];
        }
        let etilde = Poly::new(&mut rng, DU, 0.5, 0.3);
        Self {
            roots,
            etilde,
            weights,
            w0,
        }
    }

    /// The converged energy at coordinates `r`.
    fn exact(&self, r: &[f64]) -> f64 {
        let sub = xv();
        let mut x = vec![0.0; M];
        let point = |x: &[f64]| -> Vec<f64> { r.iter().chain(x).copied().collect() };
        for _ in 0..NEWTON {
            let v = point(&x);
            let e: Vec<f64> = self.roots.iter().map(|p| p.value(&v)).collect();
            let (w, w1) = (self.weights.weights(&e), self.weights.jacobian(&e));
            let g: Vec<f64> = self.roots.iter().flat_map(|p| p.grad(&v, &sub)).collect();
            let mut j = vec![0.0; M * M];
            for (wr, p) in w.iter().zip(&self.roots) {
                for (o, h) in j.iter_mut().zip(p.hess(&v, &sub)) {
                    *o += wr * h;
                }
            }
            add_gwg(&mut j, &g, &w1);
            let rhs: Vec<f64> = (0..M)
                .map(|m| (0..R).map(|q| g[m + M * q] * w[q]).sum())
                .collect();
            for (xi, d) in x.iter_mut().zip(solve(&j, &rhs)) {
                *xi -= d;
            }
        }
        let v = point(&x);
        let e: Vec<f64> = self.roots.iter().map(|p| p.value(&v)).collect();
        let w = self.weights.weights(&e);
        let u: Vec<f64> = (v.iter().copied())
            .chain(w.iter().zip(&self.w0).map(|(a, b)| a - b))
            .collect();
        self.etilde.value(&u)
    }
}

/// `j += G W′ Gᵀ`, G `M × R`.
fn add_gwg(j: &mut [f64], g: &[f64], w1: &[f64]) {
    for n in 0..M {
        for m in 0..M {
            for q in 0..R {
                for s in 0..R {
                    j[m + M * n] += g[m + M * q] * w1[q + R * s] * g[n + M * s];
                }
            }
        }
    }
}

/// Σ_(AB|C) of `f(A, B, C)`, symmetric in (A, B), as an `N³`.
fn splits(f: &dyn Fn(usize, usize, usize) -> f64) -> Vec<f64> {
    (0..N * N * N)
        .map(|i| {
            let (a, b, c) = (i / (N * N), (i / N) % N, i % N);
            f(a, b, c) + f(a, c, b) + f(b, c, a)
        })
        .collect()
}

/// The assembled cubic, its W‴ term alone, and the rounding bound's scale.
struct Assembled {
    cubic: Vec<f64>,
    w_third: Vec<f64>,
    scale: f64,
}

/// Each root's scalars of the function, flattened as `Roots` reads them.
struct Scalars {
    energies: Vec<f64>,
    total: Vec<f64>,
    second: Vec<f64>,
    b: Vec<f64>,
    a_second: Vec<f64>,
    p_dot: Vec<f64>,
    a_dot: Vec<f64>,
}

impl Scalars {
    fn roots(&self) -> Roots<'_> {
        Roots {
            energies: &self.energies,
            total: &self.total,
            second: &self.second,
            b: &self.b,
            a_second: &self.a_second,
            p_dot: &self.p_dot,
            a_dot: &self.a_dot,
        }
    }
}

/// The model's analytic pieces at R = 0: the fixed-weight cubic with the
/// W′ term at the mix, `dynamic_first` at each z^C and the function's
/// products, and the function's inputs.
#[allow(clippy::too_many_lines, reason = "the pytest's check_dw3, in order")]
fn assemble(model: &Model) -> (Assembled, Scalars) {
    let sub = xv();
    let roots = &model.roots;
    let e0: Vec<f64> = roots.iter().map(|p| p.c[0][0]).collect();
    let w0 = &model.w0;
    let (w1, w2, w3) = (
        model.weights.jacobian(&e0),
        model.weights.hessian(&e0),
        model.weights.third(&e0),
    );
    // G (M × R), A, J = A + G W′ Gᵀ.
    let g: Vec<f64> = (0..M * R).map(|e| roots[e / M].c[1][N + e % M]).collect();
    let mut j: Vec<f64> = (0..M * M)
        .map(|e| {
            (0..R)
                .map(|q| w0[q] * roots[q].c[2][N + e % M + DV * (N + e / M)])
                .sum()
        })
        .collect();
    add_gwg(&mut j, &g, &w1);
    let jt = transposed(&j);
    // x^A, the dynamic CP columns.
    let drf: Vec<f64> = (0..M * N)
        .map(|e| {
            let (m, a) = (e % M, e / M);
            let direct: f64 = (0..R).map(|q| w0[q] * roots[q].c[2][N + m + DV * a]).sum();
            let moved: f64 = (0..R * R)
                .map(|qs| g[m + M * (qs % R)] * w1[qs] * roots[qs / R].c[1][a])
                .sum();
            direct + moved
        })
        .collect();
    let xc: Vec<f64> = solve(&j, &drf).into_iter().map(|x| -x).collect();
    let v: Vec<f64> = (0..DV * N)
        .map(|e| {
            let (i, a) = (e % DV, e / DV);
            if i < N {
                f64::from(u8::from(i == a))
            } else {
                xc[i - N + M * a]
            }
        })
        .collect();
    let de: Vec<Vec<Vec<f64>>> = (1..=3)
        .map(|k| roots.iter().map(|p| p.jet(&v, k)).collect())
        .collect();
    let om: Vec<f64> = (0..R * N)
        .map(|e| (0..R).map(|s| w1[e % R + R * s] * de[0][s][e / R]).sum())
        .collect();
    let uu: Vec<f64> = (0..DU * N)
        .map(|e| {
            let (i, a) = (e % DU, e / DU);
            if i < DV {
                v[i + DV * a]
            } else {
                om[i - DV + R * a]
            }
        })
        .collect();
    // The multipliers: Jᵀ z = −(Ẽ_x + G W′ᵀ p), b_r = a_r + p_r.
    let p: Vec<f64> = (0..R).map(|q| model.etilde.c[1][DV + q]).collect();
    let gwt = |m: usize, y: &dyn Fn(usize) -> f64| -> f64 {
        (0..R * R)
            .map(|qs| g[m + M * (qs % R)] * w1[qs / R + R * (qs % R)] * y(qs / R))
            .sum()
    };
    let rhs: Vec<f64> = (0..M)
        .map(|m| model.etilde.c[1][N + m] + gwt(m, &|s| p[s]))
        .collect();
    let z: Vec<f64> = solve(&jt, &rhs).into_iter().map(|x| -x).collect();
    let bw: Vec<f64> = (0..R)
        .map(|q| p[q] + (0..M).map(|m| g[m + M * q] * z[m]).sum::<f64>())
        .collect();
    let dg: Vec<Vec<Vec<f64>>> = (1..=3)
        .map(|k| roots.iter().map(|p| p.grad_jet(&v, k, &sub)).collect())
        .collect();
    let da: Vec<Vec<Vec<f64>>> = (dg.iter())
        .map(|dk| {
            (dk.iter())
                .map(|t| {
                    (0..t.len() / M)
                        .map(|i| (0..M).map(|m| z[m] * t[m + M * i]).sum())
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut z_full = vec![0.0; DV];
    z_full[N..].copy_from_slice(&z);
    let hz: Vec<Vec<f64>> = (roots.iter())
        .map(|p| {
            (0..M)
                .map(|m| (0..M).map(|n| p.c[2][N + m + DV * (N + n)] * z[n]).sum())
                .collect()
        })
        .collect();
    let dhz: Vec<Vec<f64>> = (roots.iter())
        .map(|p| {
            let t = contract(&contract(&p.c[3], DV, 3, &v, N), DV, 2, &z_full, 1);
            (0..M * N).map(|e| t[N + e % M + DV * (e / M)]).collect()
        })
        .collect();
    // b^C, eq. bx at dynamic weights, and z^C.
    let ex = model.etilde.grad_jet(&uu, 1, &sub);
    let bx: Vec<f64> = (0..M * N)
        .map(|e| {
            let (m, c) = (e % M, e / M);
            let mut s = ex[e];
            for q in 0..R {
                s += om[q + R * c] * hz[q][m] + w0[q] * dhz[q][e];
                for t in 0..R {
                    s += bw[q] * w1[q + R * t] * dg[0][t][e];
                    for u in 0..R {
                        s += bw[q] * w2[q + R * (t + R * u)] * de[0][u][c] * g[m + M * t];
                    }
                }
            }
            s
        })
        .collect();
    let dp = model.etilde.grad_jet(&uu, 1, &wu());
    let rhs_c: Vec<f64> = (0..M * N)
        .map(|e| {
            let (m, c) = (e % M, e / M);
            bx[e] + gwt(m, &|s| dp[s + R * c] + da[0][s][c])
        })
        .collect();
    let zc: Vec<f64> = solve(&jt, &rhs_c).into_iter().map(|x| -x).collect();
    let a_dot: Vec<f64> = (0..R * N)
        .map(|e| {
            let (q, c) = (e % R, e / R);
            da[0][q][c] + (0..M).map(|m| g[m + M * q] * zc[m + M * c]).sum::<f64>()
        })
        .collect();
    // The fixed-weight pieces, with the W′ term at the mix.
    let e3 = model.etilde.jet(&uu, 3);
    let z_terms = splits(&|a, b, c| {
        (0..M)
            .map(|m| {
                zc[m + M * c]
                    * (0..R)
                        .map(|q| w0[q] * dg[1][q][m + M * (a + N * b)])
                        .sum::<f64>()
            })
            .sum()
    });
    let mut cubic: Vec<f64> = (0..N * N * N)
        .map(|i| {
            let mut s = e3[i] + z_terms[i];
            for q in 0..R {
                s += w0[q] * da[2][q][i];
                for t in 0..R {
                    s += bw[q] * w1[q + R * t] * de[2][t][i];
                }
            }
            s
        })
        .collect();
    // The Hessian's dynamic_first at each z^C, with no weight row.
    let firsts: Vec<Vec<f64>> = (0..N)
        .map(|c| {
            let moved: Vec<f64> = (0..R * N)
                .map(|e| {
                    let (q, x) = (e % R, e / R);
                    (0..M).map(|m| zc[m + M * c] * dg[0][q][m + M * x]).sum()
                })
                .collect();
            let mut h = vec![0.0; N * N];
            dynamic_first((&om, &moved, &[0.0; R * N]), &mut h);
            h
        })
        .collect();
    for (o, x) in cubic
        .iter_mut()
        .zip(splits(&|a, b, c| firsts[c][a + N * b]))
    {
        *o += x;
    }
    let flat =
        |d: &[Vec<f64>]| -> Vec<f64> { (0..R * d[0].len()).map(|e| d[e % R][e / R]).collect() };
    let scalars = Scalars {
        energies: e0.clone(),
        total: flat(&de[0]),
        second: flat(&de[1]),
        b: bw.clone(),
        a_second: flat(&da[1]),
        p_dot: dp,
        a_dot,
    };
    dynamic_third(Some(model.weights), &scalars.roots(), &mut cubic).unwrap();
    let w_third = (0..N * N * N)
        .map(|i| {
            let (a, b, c) = (i / (N * N), (i / N) % N, i % N);
            (0..R.pow(4))
                .map(|e| {
                    let (q, s, t, u) = (e % R, e / R % R, e / (R * R) % R, e / (R * R * R));
                    bw[q] * w3[e] * de[0][s][a] * de[0][t][b] * de[0][u][c]
                })
                .sum()
        })
        .collect();
    let scale = e0.iter().fold(0.0_f64, |m, x| m.max(x.abs())) + 1.0;
    (
        Assembled {
            cubic,
            w_third,
            scale,
        },
        scalars,
    )
}

/// The third derivative of `f` at 0, Richardson over h and 2h, and the
/// ladder's spread.
fn richardson(f: &dyn Fn(f64) -> f64, h: f64) -> (f64, f64) {
    let d = |s: f64| (f(2.0 * s) - 2.0 * f(s) + 2.0 * f(-s) - f(-2.0 * s)) / (2.0 * s.powi(3));
    let r = |s: f64| (4.0 * d(s) - d(2.0 * s)) / 3.0;
    let value = r(h);
    (value, (value - r(2.0 * h)).abs())
}

/// R(h)'s rounding bound for evaluations off by ε at `scale`: the pytest's.
fn rounding(scale: f64, h: f64) -> f64 {
    (12.0 + 3.0 / 8.0) / 3.0 * f64::EPSILON * scale / h.powi(3)
}

/// `t` (`N³`) along `d` thrice.
fn along(t: &[f64], d: &[f64]) -> f64 {
    (0..N * N * N)
        .map(|e| t[e] * d[e / (N * N)] * d[(e / N) % N] * d[e % N])
        .sum()
}

#[test]
fn the_corrections_close_the_dynamically_weighted_third_difference() {
    for (seed, beta) in CASES {
        let model = Model::new(seed, beta);
        let (got, _) = assemble(&model);
        let without: Vec<f64> = (got.cubic.iter().zip(&got.w_third))
            .map(|(a, b)| a - b)
            .collect();
        let mut rng = Seeded(seed ^ 0x5217);
        let (mut worst, mut bar, mut off, mut size) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for _ in 0..DIRECTIONS {
            let d: Vec<f64> = (0..N).map(|_| rng.next()).collect();
            let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            let d: Vec<f64> = d.iter().map(|x| x / norm).collect();
            let exact = |s: f64| model.exact(&d.iter().map(|x| s * x).collect::<Vec<_>>());
            let (reference, spread) = richardson(&exact, STEP);
            worst = worst.max((along(&got.cubic, &d) - reference).abs());
            off = off.max((along(&without, &d) - reference).abs());
            bar = bar.max(2.0 * (spread + rounding(got.scale, STEP)));
            size = size.max(reference.abs());
        }
        println!(
            "dw3 β {beta}: off {worst:.2e}, bar {bar:.2e}, max {size:.2e}; without W‴ {off:.2e}"
        );
        assert!(worst <= bar, "β {beta}: off {worst:.2e} past {bar:.2e}");
        assert!(
            off >= 10.0 * bar,
            "β {beta}: without W‴ only {off:.2e}, under 10 × {bar:.2e}"
        );
    }
}

#[test]
fn the_weight_responses_sum_to_zero_over_the_roots() {
    for (seed, beta) in CASES {
        let model = Model::new(seed, beta);
        let (_, base) = assemble(&model);
        let w1 = model.weights.jacobian(&base.energies);
        for k in 0..R {
            let column: f64 = (0..R).map(|q| w1[q + R * k]).sum();
            let row: f64 = (0..R).map(|s| w1[k + R * s]).sum();
            assert!(
                column.abs() <= 1e-12 && row.abs() <= 1e-12,
                "β {beta}: W′'s column {k} sums to {column:.2e}, its row {row:.2e}"
            );
        }
        // So one constant added to every root's b, D_AB a and ṗ moves nothing.
        let shift = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| v + 0.37).collect() };
        let moved = Scalars {
            energies: base.energies.clone(),
            total: base.total.clone(),
            second: base.second.clone(),
            b: shift(&base.b),
            a_second: shift(&base.a_second),
            p_dot: shift(&base.p_dot),
            a_dot: base.a_dot.clone(),
        };
        let (mut x, mut y) = (vec![0.0; N * N * N], vec![0.0; N * N * N]);
        dynamic_third(Some(model.weights), &base.roots(), &mut x).unwrap();
        dynamic_third(Some(model.weights), &moved.roots(), &mut y).unwrap();
        let largest = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let miss = (x.iter().zip(&y)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            miss <= 1e-12 * largest.max(1.0),
            "β {beta}: the shift moved the products by {miss:.2e} of {largest:.2e}"
        );
    }
}

#[test]
fn no_beta_adds_nothing_and_a_weight_under_the_floor_is_refused() {
    let zeros = [0.0; 2];
    let roots = Roots {
        energies: &[-1.0, 2.0],
        total: &[0.1, -0.2],
        second: &[0.3, 0.4],
        b: &[0.5, 0.6],
        a_second: &[0.7, 0.8],
        p_dot: &zeros,
        a_dot: &zeros,
    };
    let mut cubic = [0.0];
    dynamic_third(None, &roots, &mut cubic).unwrap();
    assert_eq!(cubic, [0.0]);
    // sech²(30) / (1 + sech²(30)): the upper root's weight is ~1e-26.
    let e =
        dynamic_third(Some(DynamicWeights::new(10.0).unwrap()), &roots, &mut cubic).unwrap_err();
    assert!(e.to_string().contains("dynamic_weights_beta = 10"), "{e}");
    assert_eq!(cubic, [0.0]);
}
