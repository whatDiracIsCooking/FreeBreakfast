//! Carries a ket's tables, amplitudes and multipliers as jets along the line.

use crate::nevpt2::sc_adjoint::Report;
use crate::nevpt2::sc_second::{Jet, Multipliers, guarded, inv, lin, mul};

/// The jet of a ket's table `k` (N, H or Δ) at perturber `t` from its
/// tables' `[F, Ḟ, F̈]`.
fn table(jets: &[Report; 3], k: usize, t: usize) -> Jet {
    jets.each_ref().map(|r| match k {
        0 => r.norm[t],
        1 => r.h[t],
        _ => r.delta[t],
    })
}

/// A one-function class's η = ⟨X, Y⟩ / S and S, each as a jet, from its
/// tables' `[F, Ḟ, F̈]`; none for any other class.
fn one_function(jets: &[Report; 3]) -> Option<(Jet, Jet)> {
    let [a, b, c] = jets.each_ref().map(|r| r.eta);
    let ((x0, s0), (x1, s1), (x2, s2)) = (a?, b?, c?);
    let s = [s0, s1, s2];
    Some((mul([x0, x1, x2], inv(s)), s))
}

/// A ket's amplitudes' jet per perturber from its tables' `[F, Ḟ, F̈]`:
/// c = −N / d, d = N Δ + H, or a one-function class's −1 / (Δ + η); zero on
/// a guarded perturber.
pub(super) fn amplitudes(jets: &[Report; 3]) -> Vec<Jet> {
    let one = one_function(jets);
    (0..jets[0].norm.len())
        .map(|t| match one {
            Some((eta, _)) => inv(lin(table(jets, 2, t), 1.0, eta, 1.0)).map(|x| -x),
            None if guarded(&jets[0], t) => [0.0; 3],
            None => {
                let n = table(jets, 0, t);
                mul(n, inv(denominator(jets, t))).map(|x| -x)
            }
        })
        .collect()
}

/// d = N Δ + H's jet at perturber `t`.
fn denominator(jets: &[Report; 3], t: usize) -> Jet {
    lin(
        mul(table(jets, 0, t), table(jets, 2, t)),
        1.0,
        table(jets, 1, t),
        1.0,
    )
}

/// A ket's multipliers on its own tables and their first and second
/// tangents along the line (the parent's "The three terms"), from its
/// tables' `[F, Ḟ, F̈]`, τ's jet `tau` and its own weight `w`: P, Q, R and a
/// one-function class's (a, b); zero on a guarded perturber.
#[expect(
    clippy::disallowed_macros,
    reason = "the multipliers, a double a perturber, as the reverse's own finish"
)]
pub(super) fn finish(jets: &[Report; 3], tau: &[Jet], w: f64) -> [Multipliers; 3] {
    let count = jets[0].norm.len();
    let mut out: [Multipliers; 3] = std::array::from_fn(|_| Multipliers {
        p: vec![0.0; count],
        q: vec![0.0; count],
        r: vec![0.0; count],
        eta: (0.0, 0.0),
    });
    let c = amplitudes(jets);
    let one = one_function(jets);
    let mut eta_bar = [0.0; 3];
    for t in 0..count {
        let (c, tau) = (c[t], tau[t]);
        let (p, q, r) = if one.is_some() {
            // P = W c, Q = 0, R = τ c².
            let r = mul(tau, mul(c, c));
            eta_bar = lin(eta_bar, 1.0, r, 1.0);
            (c.map(|x| w * x), [0.0; 3], r)
        } else if guarded(&jets[0], t) {
            continue;
        } else {
            // P = −τ H u² + W c, Q = τ N u², R = τ N² u², u = 1 / d.
            let (n, h) = (table(jets, 0, t), table(jets, 1, t));
            let u = inv(denominator(jets, t));
            let tau_u2 = mul(tau, mul(u, u));
            (
                lin(mul(tau_u2, h), -1.0, c, w),
                mul(tau_u2, n),
                mul(tau_u2, mul(n, n)),
            )
        };
        for (k, m) in out.iter_mut().enumerate() {
            m.p[t] = p[k];
            m.q[t] = q[k];
            m.r[t] = r[k];
        }
    }
    if let Some((eta, s)) = one {
        let a = mul(eta_bar, inv(s));
        let b = mul(eta, a).map(|x| -2.0 * x);
        for (k, m) in out.iter_mut().enumerate() {
            m.eta = (a[k], b[k]);
        }
    }
    out
}
