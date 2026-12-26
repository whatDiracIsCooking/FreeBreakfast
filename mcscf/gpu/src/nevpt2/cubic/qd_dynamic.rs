//! A QD state's CASSCF side at dynamic weights (`docs/nevpt2_cubic.md`,
//! "Dynamic weights", eq. dw3): [`casscf`], every term of the
//! cubic past k = 3 that is not E^corr's or Φ^SA's, over
//! [`qd_body::casscf`](super::qd_body::casscf) at the mix v = ρ + W′ᵀ b in
//! ρ's place, with
//!
//! - **the cross terms** Σ_(AB|C) Σ_r (ẇ^A_r λ̃^C·D_B g_r + ẇ^B_r λ̃^C·D_A
//!   g_r), D_B g_r along (κ_nr, c) in the global frame from the own-frame
//!   rows [`rho_share`](crate::nevpt2::cubic_response::rho_share) gives at
//!   ρ = e_r;
//! - **μ^A's rows** −G W′ᵀ μ^A in W^A, beside b^A's; and
//! - [`dynamic_third`].
//!
//! W″ and W‴ are [`dynamic_third`]'s alone, so the k = 3 this side goes with
//! is `df_cubic::k3_averaged`'s at the mix, linear in W′.

use contracts::debug_requires;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::dynamic::{Roots, dynamic_third};
use super::koo::commutator;
use super::qd_body::casscf::{Tenants, casscf_turned};
use crate::df_cubic::K2Inputs;
use crate::dynamic_weights::DynamicWeights;
use crate::hessian_response::Columns;
use crate::nevpt2::hessian_tangents::weight_floor;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::RelaxedHessian;
use crate::zvector::rotating_pairs;

/// The dynamic weights and what [`casscf`] reads a root, R roots and n
/// coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Rates<'a> {
    /// w(E), whose value at the roots' energies is the converged weights.
    pub weights: DynamicWeights,
    /// [`dynamic_third`]'s, D_AB E_s and D_AB a_r along (κ_nr, c) in the
    /// global frame, a_r at the Lagrangian's whole (Z, {z_r}, Θ), as
    /// `df_hessian::root_path` gives them.
    pub roots: Roots<'a>,
    /// g_r, each root's packed orbital gradient, a root after another.
    pub gradients: &'a [f64],
    /// D_A g_r in the own frame along the whole x^A, `rho_share`'s rows at
    /// ρ = e_r: a column a coordinate, root 0's first.
    pub moved: &'a [f64],
}

/// ẇ^A = W′ D_A E at `r + R A`.
fn rates(w1: &[f64], total: &[f64], r: usize) -> Vec<f64> {
    (0..total.len())
        .map(|i| {
            (0..r)
                .map(|s| w1[i % r + r * s] * total[s + r * (i / r)])
                .sum()
        })
        .collect()
}

/// The CASSCF side at dynamic weights (the module's) added onto `into`'s
/// eight, each `(3 n_atom)³` at `(A n + B) n + C`:
/// [`qd_body::casscf`](super::qd_body::casscf::casscf)'s first six, E_ρ's
/// three at the mix, then the cross terms and [`dynamic_third`]. The inputs
/// are that function's, at the converged weights, with `shares` b^A's E_ρ,
/// Z, pairs and weights' shares summed, μ held; ζ is zero.
///
/// # Errors
/// `Unsupported` where two converged weights agree, and [`dynamic_third`]'s,
/// both before any device work; `qd_body::casscf`'s.
///
/// # Panics
/// `qd_body::casscf`'s.
#[debug_requires(
    eq!(w.len(), roots.len().pow(2))
        && eq!(rates.roots.energies.len(), roots.len())
        && eq!(rates.roots.b.len(), roots.len())
        && eq!(rates.gradients.len(), roots.len() * columns.count),
    "W n_roots², and E, b and g a root"
)]
#[debug_requires(
    eq!(rates.roots.total.len() * z.len(), roots.len() * lambdas.len())
        && eq!(rates.moved.len(), roots.len() * lambdas.len())
        && eq!(columns.size(), z.len()),
    "D_A E_s and D_A g_r a coordinate a root, in the operator's layout"
)]
#[debug_requires(
    eq!(kappa.0.len(), kappa.1.len())
        && eq!(shares.len() * z.len(), lambdas.len() * columns.count)
        && eq!(kappa.0.len() * z.len(), lambdas.len() * x_n.len()),
    "κ and the shares a column a coordinate"
)]
#[debug_requires(
    into.iter().all(|t| t.len() == into[0].len())
        && eq!(into[0].len() * z.len().pow(3), lambdas.len().pow(3)),
    "each part is (3 n_atom)³"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "qd_body::casscf's, and the weights' rates"
)]
#[allow(clippy::type_complexity, reason = "qd_body::casscf's stacks")]
#[track_caller]
pub fn casscf(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, relaxed, sets): (
        &mut Tenants<'_>,
        &mut RelaxedHessian<'_, '_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (average, roots, columns): (&K2Inputs<'_>, &[K2Inputs<'_>], &Columns<'_>),
    (w, z): (&[f64], &[f64]),
    (lambdas, kappa, shares, x_n): (&[f64], (&[f64], &[f64]), &[f64], &[f64]),
    rates: &Rates<'_>,
    into: [&mut [f64]; 8],
) -> Status {
    let weights = average.point.weights;
    if !rotating_pairs(weights).all(|rotates| rotates) {
        return Err(Error::unsupported(
            "the NEVPT2 cubic at dynamic weights: two converged weights agree, a degenerate \
             pair of CASSCF roots",
        ));
    }
    let scalars = &rates.roots;
    weight_floor(rates.weights, scalars.energies)?;
    let r = weights.len();
    let (count, lr, size) = (columns.count, columns.rows, z.len());
    let n = lambdas.len() / size;
    let n_pairs = size - count - lr;
    let w1 = rates.weights.jacobian(scalars.energies);
    let w_dot = self::rates(&w1, scalars.total, r);

    // diag v, v = ρ + W′ᵀ b.
    #[allow(clippy::disallowed_macros, reason = "n_roots² on the host")]
    let mut mix = vec![0.0; r * r];
    for s in 0..r {
        let q: f64 = (0..r).map(|p| w1[p + r * s] * scalars.b[p]).sum();
        mix[s + r * s] = w[s + r * s] + q;
    }

    // W^A's shares with μ^A's rows, −Σ_s (W′ᵀ μ^A)_s g_s.
    let mut whole = shares.to_vec();
    for (c, column) in whole.chunks_mut(count).enumerate() {
        for (s, g) in rates.gradients.chunks(count).enumerate() {
            let back: f64 = (0..r)
                .map(|p| w1[p + r * s] * (scalars.p_dot[p + r * c] + scalars.a_dot[p + r * c]))
                .sum();
            column.iter_mut().zip(g).for_each(|(o, g)| *o += back * g);
        }
    }

    let [e2, e1, e0, z_terms, koo, mz, cross, third] = into;
    #[allow(
        clippy::disallowed_macros,
        reason = "ζ^C, its part and λ̃^C on the host"
    )]
    let (zetas, mut unused, mut turned) = (
        vec![0.0; n * n_pairs],
        vec![0.0; n.pow(3)],
        vec![0.0; n * size],
    );
    casscf_turned(
        manager,
        dims,
        held,
        (tenants, relaxed, sets),
        (average, roots, columns),
        (&mix, z),
        (lambdas, &zetas, kappa, &whole, x_n),
        Some(&mut turned),
        [e2, e1, e0, z_terms, koo, mz, &mut unused],
    )?;
    let m = x_n.len().isqrt();
    let (_, nc, na) = tenants.orbitals();
    let packed = Pairs::new(m, nc, na)?;
    cross_terms(
        &packed,
        (m, lr),
        kappa,
        (&w_dot, rates.gradients, rates.moved),
        &turned,
        cross,
    );
    dynamic_third(Some(rates.weights), scalars, third)
}

/// The cross terms (the module's) added onto `into`: at root r, D_B g_r
/// along (κ_nr, c) in the global frame is `moved`'s own-frame column with
/// \[M_B, G_r\] on its orbital rows, M_B = κ_oo^B + ½ κ_nr^B and G_r the
/// antisymmetric matrix g_r fills (eq. wsh's turn); its CI rows take none,
/// (H − E_r) c_r zero at the point, and its pair rows are zero along the CP
/// columns.
fn cross_terms(
    pairs: &Pairs,
    (m, lr): (usize, usize),
    (nr, oo): (&[f64], &[f64]),
    (w_dot, gradients, moved): (&[f64], &[f64], &[f64]),
    turned: &[f64],
    into: &mut [f64],
) {
    let (count, m2) = (pairs.count(), m * m);
    let r = gradients.len() / count;
    let n = w_dot.len() / r;
    let size = turned.len() / n;
    // Σ_r ẇ^A_r D_B g_r at one B, a row an A: the orbital and CI rows.
    #[allow(
        clippy::disallowed_macros,
        reason = "n coordinates' rows and n_mo² works on the host"
    )]
    let (mut rows, mut full, mut turn) =
        (vec![0.0; n * (count + lr)], vec![0.0; m2], vec![0.0; m2]);
    for b in 0..n {
        rows.fill(0.0);
        let half: Vec<f64> = (oo[b * m2..][..m2].iter())
            .zip(&nr[b * m2..][..m2])
            .map(|(o, k)| o + 0.5 * k)
            .collect();
        for (root, g) in gradients.chunks(count).enumerate() {
            for q in 0..m {
                for p in q + 1..m {
                    let v = pairs.position(p, q).map_or(0.0, |at| g[at]);
                    (full[p + m * q], full[q + m * p]) = (v, -v);
                }
            }
            turn.fill(0.0);
            commutator(m, 1.0, &half, &full, &mut turn);
            let mut column = moved[(root * n + b) * size..][..count + lr].to_vec();
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = pairs.position(p, q) {
                        column[at] += turn[p + m * q];
                    }
                }
            }
            for (a, row) in rows.chunks_mut(count + lr).enumerate() {
                let rate = w_dot[root + r * a];
                row.iter_mut()
                    .zip(&column)
                    .for_each(|(o, v)| *o += rate * v);
            }
        }
        for (a, row) in rows.chunks(count + lr).enumerate() {
            for (c, lambda) in turned.chunks(size).enumerate() {
                let v: f64 = row.iter().zip(lambda).map(|(x, y)| x * y).sum();
                // Once an ordering of (A, B, C): ẇ's coordinate a, g's b
                // and λ̃'s c on every index in turn.
                for (x, y, z) in [
                    (a, b, c),
                    (b, a, c),
                    (a, c, b),
                    (b, c, a),
                    (c, a, b),
                    (c, b, a),
                ] {
                    into[(x * n + y) * n + z] += v;
                }
            }
        }
    }
}
