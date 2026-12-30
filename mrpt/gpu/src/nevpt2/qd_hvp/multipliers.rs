//! Forms a ket's amplitudes and the reverse pass's multipliers on its own tables,
//! and their tangent along a direction.
//!
//! # One finish for every coupling
//!
//! L = Σ_IN W_IN C_IN. Per perturber t of a finished class, the coupling
//! with ket N is g = −T N / d, d = N Δ + H over ket N's own tables (N, H,
//! Δ), T the mean T̄_IN of the two ordered pairs' packed norms, and the
//! diagonal is the same g at T = N. g is linear in T, so with τ = Σ_I W_IN
//! T̄_IN (T̄_NN = N) and c = −N / d ket N's amplitude, the reverse pass's
//! multipliers are
//!
//! ```text
//! P = −τ H / d² + W_NN c     Q = τ N / d²     R = τ N² / d²      on N's own N, H, Δ
//! B_MN = ½ (W_MN c^N + W_NM c^M)                                  on each ordered norm of {M, N}
//! ```
//!
//! exactly what [`sc_effective_hamiltonian_adjoint`](crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint)
//! seeds (its own walk's Park Eqs. 36–38 at W_NN plus the couplings' share
//! A = Σ_{I≠N} W_IN T̄ c² through D). A one-function class has
//! c = −1 / (Δ + η) whatever the ket's norm, so P = W_NN c, Q = 0, R = τ c² and η̄ = Σ R
//! onto its blocks as `a Y ∂X + (a X + b Y) ∂Y`, a = η̄ / S and b = −2 η a.
//! A perturber the energy's guard drops (|N| ≤ 1e-14) has c = 0 and no
//! multiplier, as the energy leaves it.
//!
//! # The two terms
//!
//! The bars are Σ over the tables of a multiplier times the table's
//! derivative, so their tangent along a direction ẋ is two terms:
//!
//! - **the multipliers' tangent**, written analytically from (Ṫ, Ṅ, Ḣ, Δ̇),
//!   ḋ = Ṅ Δ + N Δ̇ + Ḣ and τ̇ = Σ_I W_IN Ṫ̄_IN (Ṫ̄_NN = Ṅ):
//!
//!   ```text
//!   Ṗ = −(τ̇ H + τ Ḣ) / d² + 2 τ H ḋ / d³ + W_NN ċ,   ċ = −Ṅ / d + N ḋ / d²
//!   Q̇ = (τ̇ N + τ Ṅ) / d² − 2 τ N ḋ / d³
//!   Ṙ = (τ̇ N² + 2 τ N Ṅ) / d² − 2 τ N² ḋ / d³
//!   Ḃ_MN = ½ (W_MN ċ^N + W_NM ċ^M)
//!   ```
//!
//!   (a one-function class's ċ = c² (Δ̇ + η̇), Ṗ = W_NN ċ, Ṙ = τ̇ c² + 2 τ c
//!   ċ, and (ȧ, ḃ) from η̄̇ = Σ Ṙ, η̇ and Ṡ), and one reverse pass at those
//!   multipliers takes them onto every bar: each ket's own walk under
//!   [`Seed::Fixed`](crate::nevpt2::sc_adjoint), each ordered pair's norm walk
//!   under `Seed::Transition`;
//! - **the bars at fixed multipliers, differentiated**: the six shifted
//!   passes of each walk at its base multipliers, by
//!   [`crate::nevpt2::sc_hvp`]'s weights, which also give Ṫ, Ṅ, Ḣ, Δ̇, ⟨X, Y⟩˙ and
//!   Ṡ from what each pass read.

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};

use super::sc::WHO;
use crate::class::Class;
use crate::nevpt2::sc::NUMERICAL_ZERO;
use crate::nevpt2::sc_adjoint::Report;
#[cfg(doc)]
use crate::nevpt2::sc_adjoint::Seed;
use crate::nevpt2::sc_hvp::LINE;

/// Whether a ket's perturber `t` is one the energy's guard drops: |N| ≤
/// 1e-14, never a one-function class's.
pub(super) fn guarded(read: &Report<impl Deref<Target = [f64]>>, t: usize) -> bool {
    read.eta.is_none() && read.norm[t].abs() <= NUMERICAL_ZERO
}

/// A ket's amplitudes c at what its walk read into `out`: −N / d, d = N Δ
/// + H, or a one-function class's −1 / (Δ + η); 0 on a guarded perturber.
#[debug_requires(out.len() == read.norm.len(), "out is a perturber's row")]
pub(super) fn amplitudes_into(read: &Report<impl Deref<Target = [f64]>>, out: &mut [f64]) {
    for (t, o) in out.iter_mut().enumerate() {
        *o = match read.eta {
            Some((xy, s)) => -1.0 / (read.delta[t] + xy / s),
            None if guarded(read, t) => 0.0,
            None => {
                let n = read.norm[t];
                -n / (n * read.delta[t] + read.h[t])
            }
        };
    }
}

/// The amplitudes' tangent at `read` along the reads' derivatives `dot`
/// into `out`: ċ = −Ṅ / d + N ḋ / d², or a one-function class's c² (Δ̇ +
/// η̇).
#[debug_requires(out.len() == read.norm.len(), "out is a perturber's row")]
pub(super) fn amplitudes_dot_into(
    read: &Report<impl Deref<Target = [f64]>>,
    dot: &Report<impl Deref<Target = [f64]>>,
    out: &mut [f64],
) {
    for (t, o) in out.iter_mut().enumerate() {
        *o = match (read.eta, dot.eta) {
            (Some((xy, s)), Some((xy_dot, s_dot))) => {
                let eta = xy / s;
                let c = -1.0 / (read.delta[t] + eta);
                c * c * (dot.delta[t] + (xy_dot - eta * s_dot) / s)
            }
            _ if guarded(read, t) => 0.0,
            _ => {
                let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
                let d = n * delta + h;
                let d_dot = dot.norm[t] * delta + n * dot.delta[t] + dot.h[t];
                -dot.norm[t] / d + n * d_dot / (d * d)
            }
        };
    }
}

/// The reads' derivatives along the line into `dot`, from the shifted
/// passes' reads `rungs` ([`LINE`]'s order, + then −) at the step `s`, by
/// the exact weights, `dot`'s rows zeroed first and its ⟨X, Y⟩˙ and ⟨Y,
/// Y⟩˙ where `read` has them; `Numerical` when a rung read another form.
pub(super) fn derivative_into(
    class: Class,
    read: &Report<impl Deref<Target = [f64]>>,
    rungs: &[Report<impl Deref<Target = [f64]>>],
    s: f64,
    dot: &mut Report<impl DerefMut<Target = [f64]>>,
) -> Status {
    for row in [&mut dot.norm, &mut dot.h, &mut dot.delta] {
        row.fill(0.0);
    }
    dot.eta = read.eta.map(|_| (0.0, 0.0));
    for ((k, weight), pair) in LINE.iter().zip(rungs.chunks(2)) {
        for (sign, r) in [1.0, -1.0].iter().zip(pair) {
            let coefficient = sign * weight / (2.0 * k * s);
            if r.eta.is_some() != read.eta.is_some() {
                return Err(Error::numerical(format!(
                    "{WHO}: the {class:?} walk at the rung {:e} read {}one function where the \
                     base point read {}",
                    sign * k * s,
                    if r.eta.is_some() { "" } else { "no " },
                    if read.eta.is_some() { "one" } else { "none" },
                )));
            }
            for (to, from) in [
                (&mut dot.norm, &r.norm),
                (&mut dot.h, &r.h),
                (&mut dot.delta, &r.delta),
            ] {
                for (d, x) in to.iter_mut().zip(from.iter()) {
                    *d += coefficient * x;
                }
            }
            if let (Some(d), Some(x)) = (dot.eta.as_mut(), r.eta) {
                d.0 += coefficient * x.0;
                d.1 += coefficient * x.1;
            }
        }
    }
    Ok(())
}

/// A quantity at the point and its tangent along the direction.
pub(super) struct Dotted<T> {
    /// At the point.
    pub(super) at: T,
    /// Its tangent.
    pub(super) dot: T,
}

/// A ket's multipliers on its own tables, in the amplitudes' order, and a
/// one-function class's block coefficients (a, b), as [`Seed::Fixed`]
/// takes them, its rows `B`'s.
pub(super) struct Fixed<B> {
    pub(super) p: B,
    pub(super) q: B,
    pub(super) r: B,
    pub(super) eta: (f64, f64),
}

impl<B: DerefMut<Target = [f64]>> Fixed<B> {
    /// At what the ket's walk read, its amplitudes `c`, τ and its own
    /// weight `w` (the module's "One finish for every coupling"), in the
    /// rows `[p, q, r]`, each overwritten; zero on a guarded perturber.
    #[debug_requires(
        rows.iter().all(|r| r.len() == read.norm.len()),
        "each row is a perturber's"
    )]
    pub(super) fn at(
        read: &Report<impl Deref<Target = [f64]>>,
        c: &[f64],
        tau: &[f64],
        w: f64,
        rows: [B; 3],
    ) -> Self {
        let count = read.norm.len();
        let [mut p, mut q, mut r] = rows;
        for row in [&mut p, &mut q, &mut r] {
            row.fill(0.0);
        }
        let mut f = Self {
            p,
            q,
            r,
            eta: (0.0, 0.0),
        };
        if let Some((xy, s)) = read.eta {
            let mut eta_bar = 0.0;
            for t in 0..count {
                f.p[t] = w * c[t];
                f.r[t] = tau[t] * c[t] * c[t];
                eta_bar += f.r[t];
            }
            let a = eta_bar / s;
            f.eta = (a, -2.0 * (xy / s) * a);
            return f;
        }
        for t in (0..count).filter(|&t| !guarded(read, t)) {
            let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
            let d2 = (n * delta + h).powi(2);
            f.p[t] = -tau[t] * h / d2 + w * c[t];
            f.q[t] = tau[t] * n / d2;
            f.r[t] = tau[t] * n * n / d2;
        }
        f
    }

    /// The multipliers' tangent at the reads `read` along their
    /// derivatives `dot`, the amplitudes and their tangent `c`, τ and τ̇ and
    /// the ket's own weight `w` (the module's "The two terms"), in the rows
    /// `[p, q, r]`, each overwritten.
    #[debug_requires(
        rows.iter().all(|r| r.len() == read.at.norm.len()),
        "each row is a perturber's"
    )]
    pub(super) fn tangent(
        read: Dotted<&Report<impl Deref<Target = [f64]>>>,
        c: Dotted<&[f64]>,
        tau: Dotted<&[f64]>,
        w: f64,
        rows: [B; 3],
    ) -> Self {
        let Dotted { at: read, dot } = read;
        let Dotted { at: c, dot: c_dot } = c;
        let Dotted {
            at: tau,
            dot: tau_dot,
        } = tau;
        let count = read.norm.len();
        let [mut p, mut q, mut r] = rows;
        for row in [&mut p, &mut q, &mut r] {
            row.fill(0.0);
        }
        let mut f = Self {
            p,
            q,
            r,
            eta: (0.0, 0.0),
        };
        if let (Some((xy, s)), Some((xy_dot, s_dot))) = (read.eta, dot.eta) {
            let eta = xy / s;
            let eta_dot = (xy_dot - eta * s_dot) / s;
            let (mut eta_bar, mut eta_bar_dot) = (0.0, 0.0);
            for t in 0..count {
                f.p[t] = w * c_dot[t];
                f.r[t] = tau_dot[t] * c[t] * c[t] + 2.0 * tau[t] * c[t] * c_dot[t];
                eta_bar += tau[t] * c[t] * c[t];
                eta_bar_dot += f.r[t];
            }
            let a = eta_bar / s;
            let a_dot = eta_bar_dot / s - eta_bar * s_dot / (s * s);
            f.eta = (a_dot, -2.0 * (eta_dot * a + eta * a_dot));
            return f;
        }
        for t in (0..count).filter(|&t| !guarded(read, t)) {
            let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
            let (n_dot, h_dot) = (dot.norm[t], dot.h[t]);
            let d = n * delta + h;
            let d_dot = n_dot * delta + n * dot.delta[t] + h_dot;
            let (d2, d3) = (d * d, d * d * d);
            let (tau, tau_dot) = (tau[t], tau_dot[t]);
            f.p[t] = -(tau_dot * h + tau * h_dot) / d2 + 2.0 * tau * h * d_dot / d3 + w * c_dot[t];
            f.q[t] = (tau_dot * n + tau * n_dot) / d2 - 2.0 * tau * n * d_dot / d3;
            f.r[t] =
                (tau_dot * n * n + 2.0 * tau * n * n_dot) / d2 - 2.0 * tau * n * n * d_dot / d3;
        }
        f
    }
}
