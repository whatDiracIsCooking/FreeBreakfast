//! The dynamic weights' parts of the QD-NEVPT2 Hessian
//! (`docs/nevpt2_hessian.md`, "Dynamic weights"):
//! `hessian::dynamic_first` and `dynamic_second` with
//! `hessian_tangents::weight_tangents`' ẇ, at seeded random inputs on the
//! host, no device; ẇ against the weights' difference is
//! `tests/device/nevpt2_weight_tangents_device.rs`'.
//!
//! **The model** (check (c)): R roots, k coordinates x and n CASSCF
//! parameters λ, each root's energy quadratic in (x, λ), the weights
//! w(E) at β, the CASSCF's stationarity F = Σ_r w_r g_r = 0 at the point,
//! and the functional Ẽ = Σ_r ρ_r E_r + N(ω, x, λ), N cubic in the weights
//! as parameters ω, x and λ, expanded about a point off the CASSCF's so
//! its cubic term reaches the second derivative there. Its energy
//! 𝓔(x) = Ẽ(w(E), x, λ(x)) is differentiated twice directly, λ's first
//! and second responses from F's, with no multiplier. The assembly is the
//! page's: the fixed-weight pieces at the mix v = ρ + q + u (N's product
//! along t with its weight slot, E_ρ's places at v, the Z terms, zero for a
//! quadratic E) plus the two corrections.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_core::error_handling::ErrorKind;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::nevpt2::hessian::{dynamic_first, dynamic_second};
use fb_mcscf::nevpt2::hessian_tangents::{WEIGHT_FLOOR, weight_tangents};

/// β, Eh⁻¹: the roots below spread over about 1/β.
const BETA: f64 = 3.0;
/// Roots, coordinates and CASSCF parameters of the model.
const R: usize = 3;
const K: usize = 3;
const N: usize = 4;

/// splitmix64's stream from `seed`, uniform in [-1, 1).
fn seeded(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
        })
        .collect()
}

/// The largest |a|.
fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The largest |a − b| over the largest |b|.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    worst / largest(b)
}

/// The roots' energies, spread over about 0.3 Eh so every weight at β is
/// well over the floor.
fn energies() -> Vec<f64> {
    let jitter = seeded(11, R);
    (0..R)
        .map(|r| -1.0 + 0.15 * r as f64 + 0.03 * jitter[r])
        .collect()
}

/// A converged weight under the floor is refused `Numerical` by ẇ and by
/// H″, naming β.
#[test]
fn a_weight_under_the_floor_is_refused_naming_beta() {
    let dw = DynamicWeights::new(BETA).unwrap();
    // sech²(3 × 3) ≈ 6e-8: the upper root's weight is under 1e-6.
    let e = [-1.0, 2.0];
    let w = dw.weights(&e);
    assert!(w[1] < WEIGHT_FLOOR, "the constructed weight {:.2e}", w[1]);
    let mut w_dot = [0.0; 2];
    let error = weight_tangents(Some(dw), &e, &[0.1, 0.2], &mut w_dot).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Numerical);
    assert!(
        error.to_string().contains("dynamic_weights_beta = 3"),
        "{error}"
    );
    let mut h = [0.0];
    let error = dynamic_second(Some(dw), (&e, &[0.1, 0.2], &[0.1, 0.2]), &mut h).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Numerical);
    assert!(
        error.to_string().contains("dynamic_weights_beta = 3"),
        "{error}"
    );
}

/// Column-major `rows × cols` `m`'s element (i, j).
fn at(m: &[f64], rows: usize, i: usize, j: usize) -> f64 {
    m[i + rows * j]
}

/// x for A x = b, A `n × n` column-major, by Gaussian elimination with
/// partial pivoting.
fn solve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let (mut a, mut x) = (a.to_vec(), b.to_vec());
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| at(&a, n, i, c).abs().total_cmp(&at(&a, n, j, c).abs()))
            .unwrap();
        for j in 0..n {
            a.swap(c + n * j, pivot + n * j);
        }
        x.swap(c, pivot);
        for i in c + 1..n {
            let f = at(&a, n, i, c) / at(&a, n, c, c);
            for j in c..n {
                a[i + n * j] -= f * a[c + n * j];
            }
            x[i] -= f * x[c];
        }
    }
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|j| at(&a, n, c, j) * x[j]).sum();
        x[c] = (x[c] - s) / at(&a, n, c, c);
    }
    x
}

/// The host model of the module doc: v = (x, λ), m = k + n of them, and
/// the functional's variables u = (ω, x, λ), d = R + m of them.
struct Model {
    dw: DynamicWeights,
    /// E_r's value, gradient and Hessian in v at v = 0: `e0[r]`,
    /// `c[r + R i]`, `q[r][i + m j]`.
    e0: Vec<f64>,
    c: Vec<f64>,
    q: Vec<Vec<f64>>,
    /// ρ, a mixture.
    rho: Vec<f64>,
    /// N's gradient, Hessian and third derivative in u at its expansion's
    /// centre `centre`, off the point u₀ = (w(E₀), 0, 0) so the cubic term
    /// reaches the point's second derivative.
    n1: Vec<f64>,
    n2: Vec<f64>,
    n3: Vec<f64>,
    centre: Vec<f64>,
    /// u₀'s weights.
    w0: Vec<f64>,
}

const M: usize = K + N;
const D: usize = R + M;

impl Model {
    /// The seeded model, F = 0 at v = 0.
    fn new() -> Model {
        let dw = DynamicWeights::new(BETA).unwrap();
        let e0 = energies();
        let w0 = dw.weights(&e0);
        let mut c: Vec<f64> = seeded(21, R * M).iter().map(|x| 0.5 * x).collect();
        // The last root's λ gradient cancels the others' at the point.
        for i in K..M {
            let rest: f64 = (0..R - 1).map(|r| w0[r] * c[r + R * i]).sum();
            c[R - 1 + R * i] = -rest / w0[R - 1];
        }
        let q = (0..R as u64)
            .map(|r| {
                let a = seeded(31 + r, M * M);
                let mut q: Vec<f64> = (0..M * M)
                    .map(|at| 0.3 * (a[at] + a[at / M + M * (at % M)]))
                    .collect();
                // The λλ block positive definite: the CASSCF a minimum.
                for i in K..M {
                    q[i + M * i] += 2.0;
                }
                q
            })
            .collect();
        let rho = vec![0.5, 0.3, 0.2];
        let n1: Vec<f64> = seeded(41, D);
        let a = seeded(42, D * D);
        let n2: Vec<f64> = (0..D * D)
            .map(|at| 0.5 * (a[at] + a[at / D + D * (at % D)]))
            .collect();
        // T symmetric in its three indices: the mean of its permutations.
        let t = seeded(43, D * D * D);
        let ix = |i: usize, j: usize, k: usize| i + D * (j + D * k);
        let mut n3 = vec![0.0; D * D * D];
        for i in 0..D {
            for j in 0..D {
                for k in 0..D {
                    n3[ix(i, j, k)] = (t[ix(i, j, k)]
                        + t[ix(i, k, j)]
                        + t[ix(j, i, k)]
                        + t[ix(j, k, i)]
                        + t[ix(k, i, j)]
                        + t[ix(k, j, i)])
                        / 6.0;
                }
            }
        }
        let offset = seeded(44, D);
        let centre = (0..D)
            .map(|i| if i < R { w0[i] } else { 0.0 } - 0.3 * offset[i])
            .collect();
        Model {
            dw,
            e0,
            c,
            q,
            rho,
            n1,
            n2,
            n3,
            centre,
            w0,
        }
    }

    /// N's gradient in u at u.
    fn n_gradient(&self, u: &[f64]) -> Vec<f64> {
        let d: Vec<f64> = (0..D).map(|i| u[i] - self.centre[i]).collect();
        (0..D)
            .map(|i| {
                let mut g = self.n1[i];
                for j in 0..D {
                    g += self.n2[i + D * j] * d[j];
                    for k in 0..D {
                        g += 0.5 * self.n3[i + D * (j + D * k)] * d[j] * d[k];
                    }
                }
                g
            })
            .collect()
    }

    /// N's Hessian in u at u, `d × d`.
    fn n_hessian(&self, u: &[f64]) -> Vec<f64> {
        let d: Vec<f64> = (0..D).map(|i| u[i] - self.centre[i]).collect();
        (0..D * D)
            .map(|ij| self.n2[ij] + (0..D).map(|k| self.n3[ij + D * D * k] * d[k]).sum::<f64>())
            .collect()
    }

    /// The roots' gradients in v at v = 0, and W′ there.
    fn roots(&self) -> (Vec<Vec<f64>>, Vec<f64>) {
        let g = (0..R)
            .map(|r| (0..M).map(|i| self.c[r + R * i]).collect())
            .collect();
        (g, self.dw.jacobian(&self.e0))
    }

    /// The corrected CP operator dF/dλ = Σ_r w_r Q_r,λλ + Σ_rs W′_rs g_r g_sᵀ
    /// at the point, `n × n`.
    fn operator(&self) -> Vec<f64> {
        let (g, wp) = self.roots();
        (0..N * N)
            .map(|at| {
                let (i, j) = (K + at % N, K + at / N);
                let fixed: f64 = (0..R).map(|r| self.w0[r] * self.q[r][i + M * j]).sum();
                let moving: f64 = (0..R * R)
                    .map(|rs| wp[rs] * g[rs % R][i] * g[rs / R][j])
                    .sum();
                fixed + moving
            })
            .collect()
    }

    /// The CP columns λ^x, `n × k`, and each root's total first derivative
    /// dE_s/dx, `R × k`, from dF/dx = 0 with the weights moving.
    fn responses(&self) -> (Vec<f64>, Vec<f64>) {
        let (g, wp) = self.roots();
        let a = self.operator();
        let mut lambda = vec![0.0; N * K];
        let mut total = vec![0.0; R * K];
        for x in 0..K {
            let rhs: Vec<f64> = (K..M)
                .map(|i| {
                    let fixed: f64 = (0..R).map(|r| self.w0[r] * self.q[r][i + M * x]).sum();
                    let moving: f64 = (0..R * R)
                        .map(|rs| wp[rs] * g[rs % R][i] * g[rs / R][x])
                        .sum();
                    -(fixed + moving)
                })
                .collect();
            let column = solve(&a, &rhs);
            for s in 0..R {
                total[s + R * x] = g[s][x] + (0..N).map(|i| g[s][K + i] * column[i]).sum::<f64>();
            }
            lambda[N * x..][..N].copy_from_slice(&column);
        }
        (lambda, total)
    }

    /// d²𝓔/dx dy directly, by differentiating 𝓔(x) = Ẽ(w(E(v)), v),
    /// v = (x, λ(x)), twice, F(v(x)) = 0 twice for λ^xy, with no multiplier,
    /// `k × k` at `x + k y`:
    ///
    /// ```text
    /// d²𝓔 = u_xᵀ ∇²Ẽ u_y + ∇Ẽ · u_xy        u_x = (ẇ^x, e_x, λ^x)    u_xy = (ẅ^xy, 0, λ^xy)
    /// ẅ_r = Σ_s W′_rs (v_xᵀ Q_s v_y + g_s·λ^xy) + Σ_st W″_rst dE_s/dx dE_t/dy
    /// (dF/dλ) λ^xy = −Σ_r (ẅ⁰_r g_r + ẇ^x_r Q_r v_y + ẇ^y_r Q_r v_x)        (the λ rows)
    /// ```
    ///
    /// ẅ⁰ ẅ without its λ^xy term, which the corrected operator takes.
    fn exact(&self) -> Vec<f64> {
        let (g, wp) = self.roots();
        let w2 = self.dw.hessian(&self.e0);
        let (lambda, total) = self.responses();
        let a = self.operator();
        let u0: Vec<f64> = self.w0.iter().copied().chain([0.0; M]).collect();
        let (gn, hn) = (self.n_gradient(&u0), self.n_hessian(&u0));
        let v_of = |x: usize| -> Vec<f64> {
            (0..M)
                .map(|i| {
                    if i < K {
                        f64::from(u8::from(i == x))
                    } else {
                        lambda[i - K + N * x]
                    }
                })
                .collect()
        };
        let w_dot = |x: usize| -> Vec<f64> {
            (0..R)
                .map(|r| (0..R).map(|s| wp[r + R * s] * total[s + R * x]).sum())
                .collect()
        };
        let bilinear = |m: &[f64], n: usize, a: &[f64], b: &[f64]| -> f64 {
            (0..n * n).map(|at| a[at % n] * m[at] * b[at / n]).sum()
        };
        let mut out = vec![0.0; K * K];
        for y in 0..K {
            for x in 0..K {
                let (vx, vy, wx, wy) = (v_of(x), v_of(y), w_dot(x), w_dot(y));
                let curvature: Vec<f64> =
                    (0..R).map(|s| bilinear(&self.q[s], M, &vx, &vy)).collect();
                let ddw0: Vec<f64> = (0..R)
                    .map(|r| {
                        let first: f64 = (0..R).map(|s| wp[r + R * s] * curvature[s]).sum();
                        let second: f64 = (0..R * R)
                            .map(|st| {
                                w2[r + R * st] * total[st % R + R * x] * total[st / R + R * y]
                            })
                            .sum();
                        first + second
                    })
                    .collect();
                let rhs: Vec<f64> = (K..M)
                    .map(|i| {
                        -(0..R)
                            .map(|r| {
                                let qy: f64 = (0..M).map(|j| self.q[r][i + M * j] * vy[j]).sum();
                                let qx: f64 = (0..M).map(|j| self.q[r][i + M * j] * vx[j]).sum();
                                ddw0[r] * g[r][i] + wx[r] * qy + wy[r] * qx
                            })
                            .sum::<f64>()
                    })
                    .collect();
                let lxy = solve(&a, &rhs);
                let g_l = |s: usize| (0..N).map(|i| g[s][K + i] * lxy[i]).sum::<f64>();
                let ddw: Vec<f64> = (0..R)
                    .map(|r| ddw0[r] + (0..R).map(|s| wp[r + R * s] * g_l(s)).sum::<f64>())
                    .collect();
                let ux: Vec<f64> = wx.iter().copied().chain(vx.iter().copied()).collect();
                let uy: Vec<f64> = wy.iter().copied().chain(vy.iter().copied()).collect();
                let along: f64 = (0..R).map(|r| gn[r] * ddw[r]).sum::<f64>()
                    + (0..N).map(|i| gn[R + K + i] * lxy[i]).sum::<f64>();
                let rho: f64 = (0..R).map(|r| self.rho[r] * (curvature[r] + g_l(r))).sum();
                out[x + K * y] = bilinear(&hn, D, &ux, &uy) + along + rho;
            }
        }
        out
    }

    /// The page's assembly at the point, and the corrections' share: the
    /// fixed-weight pieces at the mix v plus [`dynamic_first`] and
    /// [`dynamic_second`], `k × k` at `x + k y`.
    fn assembled(&self) -> (Vec<f64>, Vec<f64>) {
        let weights = Some(self.dw);
        let (g, wp) = self.roots();
        let (lambda, total) = self.responses();
        let mut w_dot = vec![0.0; R * K];
        weight_tangents(weights, &self.e0, &total, &mut w_dot).unwrap();
        // The multipliers: (J + Σ_rs g_s W′_rs g_rᵀ) z = −(b + G q).
        let u0: Vec<f64> = self.w0.iter().copied().chain([0.0; M]).collect();
        let (gn, n2) = (self.n_gradient(&u0), self.n_hessian(&u0));
        let p: Vec<f64> = gn[..R].to_vec();
        let q_mix: Vec<f64> = (0..R)
            .map(|s| (0..R).map(|r| wp[r + R * s] * p[r]).sum())
            .collect();
        let rhs: Vec<f64> = (K..M)
            .map(|i| {
                let b: f64 = (0..R).map(|r| self.rho[r] * g[r][i]).sum::<f64>() + gn[R + i];
                let gq: f64 = (0..R).map(|s| g[s][i] * q_mix[s]).sum();
                -(b + gq)
            })
            .collect();
        let a: Vec<f64> = (0..N * N)
            .map(|at| {
                let (i, j) = (K + at % N, K + at / N);
                let fixed: f64 = (0..R).map(|r| self.w0[r] * self.q[r][i + M * j]).sum();
                let moving: f64 = (0..R * R)
                    .map(|rs| g[rs / R][i] * wp[rs] * g[rs % R][j])
                    .sum();
                fixed + moving
            })
            .collect();
        let z = solve(&a, &rhs);
        let a_r: Vec<f64> = (0..R)
            .map(|r| (0..N).map(|i| g[r][K + i] * z[i]).sum())
            .collect();
        let u_mix: Vec<f64> = (0..R)
            .map(|s| (0..R).map(|r| wp[r + R * s] * a_r[r]).sum())
            .collect();
        let mix: Vec<f64> = (0..R).map(|s| self.rho[s] + q_mix[s] + u_mix[s]).collect();
        assert!((mix.iter().sum::<f64>() - 1.0).abs() < 1e-12, "v sums to 1");

        // Each coordinate's direction in v, (e_x, λ^x), and in u, with ẇ^x.
        let t_v = |x: usize| -> Vec<f64> {
            (0..M)
                .map(|i| match i {
                    i if i < K => f64::from(u8::from(i == x)),
                    i => lambda[i - K + N * x],
                })
                .collect()
        };
        let t_u = |x: usize, with_w: bool| -> Vec<f64> {
            (0..R)
                .map(|r| if with_w { w_dot[r + R * x] } else { 0.0 })
                .chain(t_v(x))
                .collect()
        };
        let bilinear = |m: &[f64], n: usize, a: &[f64], b: &[f64]| -> f64 {
            (0..n * n).map(|at| a[at % n] * m[at] * b[at / n]).sum()
        };
        let mut fixed = [0.0; K * K];
        let mut n_dot = vec![0.0; R * K];
        let mut moved = vec![0.0; R * K];
        for y in 0..K {
            let full = t_u(y, true);
            // Ṅ(t_y): the product's weight row along t_y, ẇ^y included.
            for r in 0..R {
                n_dot[r + R * y] = (0..D).map(|j| n2[r + D * j] * full[j]).sum();
                moved[r + R * y] = (0..N)
                    .map(|i| {
                        z[i] * (0..M)
                            .map(|j| self.q[r][K + i + M * j] * t_v(y)[j])
                            .sum::<f64>()
                    })
                    .sum();
            }
            for x in 0..K {
                // N's product along t_y, weight slot in, against t_x's other
                // slots; E_ρ's places at the mix; the Z terms are 0.
                let product = bilinear(&n2, D, &t_u(x, false), &full);
                let places: f64 = (0..R)
                    .map(|s| mix[s] * bilinear(&self.q[s], M, &t_v(x), &t_v(y)))
                    .sum();
                fixed[x + K * y] = product + places;
            }
        }
        let mut corrections = vec![0.0; K * K];
        dynamic_first((&w_dot, &moved, &n_dot), &mut corrections);
        let b: Vec<f64> = (0..R).map(|r| a_r[r] + p[r]).collect();
        dynamic_second(weights, (&self.e0, &b, &total), &mut corrections).unwrap();
        let whole = fixed.iter().zip(&corrections).map(|(f, c)| f + c).collect();
        (whole, corrections)
    }
}

/// **(c)**: the corrections plus the fixed-weight pieces at the mix equal
/// the model's second derivative with the weights moving, taken directly
/// (no multiplier, λ^xy solved), at 1e-10 of its largest element, and the
/// assembled k × k is symmetric at 1e-12; with the corrections dropped it
/// misses by more than ten times the bar. Both sides are closed forms in
/// the same arithmetic, so the bar is the issue's, far over their rounding.
#[test]
fn the_corrections_complete_the_hessian_on_a_model() {
    let model = Model::new();
    let reference = model.exact();
    let (whole, corrections) = model.assembled();
    let error = relative(&whole, &reference);
    let asymmetry = (0..K * K)
        .map(|at| (whole[at] - whole[at / K + K * (at % K)]).abs())
        .fold(0.0_f64, f64::max)
        / largest(&whole);
    let without: Vec<f64> = whole.iter().zip(&corrections).map(|(w, c)| w - c).collect();
    let missed = relative(&without, &reference);
    eprintln!(
        "the model's Hessian: {error:.2e} relative, asymmetry {asymmetry:.2e}; without the \
         corrections {missed:.2e}; largest {:.3e}",
        largest(&reference)
    );
    assert!(
        error < 1e-10,
        "the assembly is off the model by {error:.2e}"
    );
    assert!(
        asymmetry < 1e-12,
        "the assembly's asymmetry {asymmetry:.2e}"
    );
    assert!(missed > 1e-9, "the corrections move it only {missed:.2e}");
}

/// At β = 0, no dynamic weights, ẇ and both corrections vanish
/// identically.
#[test]
fn at_no_beta_the_weight_slot_and_the_corrections_vanish() {
    let mut w_dot = vec![1.0; R * K];
    let total = seeded(51, R * K);
    weight_tangents(None, &energies(), &total, &mut w_dot).unwrap();
    assert!(w_dot.iter().all(|&w| w == 0.0));
    let mut h = vec![0.0; K * K];
    dynamic_first((&w_dot, &seeded(52, R * K), &seeded(53, R * K)), &mut h);
    dynamic_second(None, (&energies(), &seeded(54, R), &total), &mut h).unwrap();
    assert!(h.iter().all(|&x| x == 0.0));
}
