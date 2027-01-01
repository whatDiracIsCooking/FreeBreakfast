//! Holds the model space's frame and its first-order turn along ḣ.
//!
//! **The frame's turn.** Along ḣ, with `G = Vᵀ ḣ′ V`, the frame moves by
//! `ė = diag G` and `V̇ = V Ω`, `Ω_KL = G_KL / (e_L − e_K)`, a pair of e
//! within round-off that ḣ turns between refused. A rung's frame `V_t =
//! V R` is its own h's, and at fixed multipliers the walk at `V R` is the
//! walk at V with ȳ turned by R and H̄′ by `R · Rᵀ` (every T mixes by V as
//! its rows do), so each rung holds its ȳ turned into its frame and turns
//! what it read back: the rungs are the walk at the base frame, exact by
//! degree as above, h′ moving A. The turn is then first order in Ω and
//! analytic: every root's rows take `ẏ′_K = Σ_L Ω_LK y′_L` before the
//! multipliers' tangent, which reads `Ċ̄′ = Ωᵀ C̄′ + C̄′ Ω` in Q̇_N and in
//! ȳ̇'s `−Σ_N C̄′_PN w_N`, and the tangent walk holds Ω ȳ and `Ω H̄′ + H̄′
//! Ωᵀ` beside ȳ̇ and H̄̇′, the turn's share of B, S₁ and the slabs' bars
//! through every T and of `h̄ = V H̄′ Vᵀ`. At h and ḣ diagonal V = 1 and
//! Ω = 0, and the product is the diagonal one's.

use fb_core::error_handling::{Error, Result};

use super::super::pc::frame;
use crate::class_solve::relative_cut;

/// The model space's frame and its turn along ḣ (the module's "The
/// uniform product"), every n × n matrix row-major: `h′ = V e Vᵀ`, the
/// multipliers on C′ `C̄′ = Vᵀ W̄ V`, and with `G = Vᵀ ḣ′ V` the first
/// order `ė = diag G` and `V̇ = V Ω`, `Ω_KL = G_KL / (e_L − e_K)`, so
/// `Ċ̄′ = Ωᵀ C̄′ + C̄′ Ω`.
pub(super) struct FrameTurn {
    n: usize,
    /// V, column-major as [`frame`] gives it: column K the eigenvector of
    /// `e[K]`.
    v: Vec<f64>,
    pub(super) e: Vec<f64>,
    pub(super) e_dot: Vec<f64>,
    omega: Vec<f64>,
    pub(super) cb: Vec<f64>,
    pub(super) cb_dot: Vec<f64>,
}

impl FrameTurn {
    /// The frame of `h` and its turn along `h_dot` at the weights `w_bar`,
    /// over `n` roots.
    ///
    /// # Errors
    /// `InvalidConfig`, its message from `what`, for a pair of h′'s
    /// eigenvalues within round-off of each other, `100 ε √n` of h′'s
    /// largest, that ḣ turns the frame between: V̇ divides by their gap.
    #[expect(
        clippy::disallowed_macros,
        reason = "the frame's n × n matrices on the host"
    )]
    pub(super) fn new(
        what: &str,
        h: &[f64],
        h_dot: &[f64],
        w_bar: &[f64],
        n: usize,
    ) -> Result<Self> {
        let (_, e, v) = frame(h, n);
        let vv = |m: usize, k: usize| v[k * n + m];
        let sandwich = |x: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; n * n];
            for p in 0..n {
                for q in 0..n {
                    let mut sum = 0.0;
                    for i in 0..n {
                        for j in 0..n {
                            sum += vv(i, p) * x[i * n + j] * vv(j, q);
                        }
                    }
                    out[p * n + q] = sum;
                }
            }
            out
        };
        let mean = (0..n).map(|k| h_dot[k * (n + 1)]).sum::<f64>() / n as f64;
        let g = sandwich(h_dot);
        let e_dot = (0..n).map(|k| g[k * (n + 1)] - mean).collect();
        let scale = fb_core::primitives::max_abs(&e);
        let cut = relative_cut(n, 0.0) * scale;
        let mut omega = vec![0.0; n * n];
        for k in 0..n {
            for l in (0..n).filter(|&l| l != k) {
                let gap = e[l] - e[k];
                if g[k * n + l] == 0.0 {
                    continue;
                }
                if gap.abs() <= cut {
                    return Err(Error::config(format!(
                        "{what}: h′'s eigenvalues {k} and {l} are {:e} apart, within the \
                         round-off {cut:e} of its largest, and ḣ turns the frame between them",
                        gap.abs()
                    )));
                }
                omega[k * n + l] = g[k * n + l] / gap;
            }
        }
        let cb = sandwich(w_bar);
        let mut cb_dot = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                cb_dot[p * n + q] = (0..n)
                    .map(|r| omega[r * n + p] * cb[r * n + q] + cb[p * n + r] * omega[r * n + q])
                    .sum();
            }
        }
        Ok(Self {
            n,
            v,
            e,
            e_dot,
            omega,
            cb,
            cb_dot,
        })
    }

    /// `R = Vᵀ V_t`, V_t the frame of `h_t`: `V_t = V R`, R orthogonal,
    /// whatever order and signs [`frame`] gives V_t's columns.
    #[expect(clippy::disallowed_macros, reason = "R, n × n on the host")]
    pub(super) fn to(&self, h_t: &[f64]) -> Vec<f64> {
        let n = self.n;
        let v_t = frame(h_t, n).2;
        let mut r = vec![0.0; n * n];
        for l in 0..n {
            for k in 0..n {
                r[l * n + k] = (0..n).map(|i| self.v[l * n + i] * v_t[k * n + i]).sum();
            }
        }
        r
    }

    /// `onto_K += scale Σ_L Ω_LK from_L` over rows laid root by root,
    /// `stride` doubles a root.
    pub(super) fn turn_rows(&self, scale: f64, from: &[f64], onto: &mut [f64], stride: usize) {
        let n = self.n;
        for k in 0..n {
            for l in (0..n).filter(|&l| self.omega[l * n + k] != 0.0) {
                let w = scale * self.omega[l * n + k];
                let (to, of) = (k * stride..(k + 1) * stride, l * stride..(l + 1) * stride);
                for (x, y) in onto[to].iter_mut().zip(&from[of]) {
                    *x += w * y;
                }
            }
        }
    }

    /// `onto += Ω H̄′ + H̄′ Ωᵀ`.
    pub(super) fn turn_frame(&self, h_frame: &[f64], onto: &mut [f64]) {
        let n = self.n;
        for x in 0..n {
            for y in 0..n {
                onto[x * n + y] += (0..n)
                    .map(|z| {
                        self.omega[x * n + z] * h_frame[z * n + y]
                            + h_frame[x * n + z] * self.omega[y * n + z]
                    })
                    .sum::<f64>();
            }
        }
    }
}
