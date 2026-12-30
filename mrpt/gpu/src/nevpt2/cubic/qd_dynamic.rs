//! Computes a QD state's body at dynamic weights (`docs/nevpt2_cubic.md`,
//! "Dynamic weights", eq. dw3).
//!
//! It holds [`body`], term (i)'s parts past k = 3, its two sides in
//! [`qd_body`]'s one layout, the functional one ([`qd_body::functional`])
//! along the weight slot; and the other side, [`casscf`], every term that
//! is not E^corr's or Φ^SA's, over [`qd_body::casscf`] at the mix v = ρ +
//! W′ᵀ b in ρ's place, with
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

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, Part, PartMut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mcscf::adjoint_xy::Skeleton;
use fb_mcscf::df_cubic::K2Inputs;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;

use super::accumulate;
use super::dynamic::{Roots, dynamic_third};
use super::koo::commutator;
use super::qd_body::casscf::{Inputs, Parts, Tenants, casscf_turned};
use super::qd_body::{self, functional};
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::hessian_tangents::weight_floor;
use crate::nevpt2::sc_hvp::EmptyReport;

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

impl Rates<'_> {
    /// The weight slot ẇ^A = W′ D_A E of every coordinate, at `r + R A`:
    /// what [`body`] hands its functional side and its caller the Hessian
    /// product of the first-order adjoints.
    #[must_use]
    pub fn slot(&self) -> Vec<f64> {
        let (r, total) = (self.roots.energies.len(), self.roots.total);
        let w1 = self.weights.jacobian(self.roots.energies);
        (0..total.len())
            .map(|i| {
                (0..r)
                    .map(|s| w1[i % r + r * s] * total[s + r * (i / r)])
                    .sum()
            })
            .collect()
    }

    /// [`hold`] at these.
    fn hold(&self, weights: &[f64]) -> Status {
        hold(self.weights, self.roots.energies, weights)
    }
}

/// Whether the state average at the converged `weights`, w at `energies`,
/// has a cubic.
///
/// # Errors
/// `Unsupported` where two weights agree; [`dynamic_third`]'s.
pub(super) fn hold(w: DynamicWeights, energies: &[f64], weights: &[f64]) -> Status {
    if !rotating_pairs(weights).all(|rotates| rotates) {
        return Err(Error::unsupported(
            "the NEVPT2 cubic at dynamic weights: two converged weights agree, a \
             degenerate pair of CASSCF roots",
        ));
    }
    weight_floor(w, energies)
}

/// Adds the CASSCF side at dynamic weights (the module's) onto `into`'s
/// eight, each `(3 n_atom)³` at `(A n + B) n + C`.
///
/// They are [`qd_body::casscf`](super::qd_body::casscf::casscf)'s first
/// six, E_ρ's three at the mix, then the cross terms and
/// [`dynamic_third`]. The inputs are that function's, at the converged
/// weights, with `shares` b^A's E_ρ, Z, pairs and weights' shares summed,
/// μ held; ζ is zero.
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
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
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
    rates.hold(weights)?;
    let scalars = &rates.roots;
    let r = weights.len();
    let (count, lr, size) = (columns.count, columns.rows, z.len());
    let n = lambdas.len() / size;
    let n_pairs = size - count - lr;
    let w1 = rates.weights.jacobian(scalars.energies);
    let w_dot = rates.slot();

    // diag v, v = ρ + W′ᵀ b.
    #[expect(clippy::disallowed_macros, reason = "n_roots² on the host")]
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
    #[expect(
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
        tenants,
        relaxed,
        &Inputs {
            sets,
            average,
            roots,
            columns,
            w: &mix,
            z,
            lambdas,
            zetas: &zetas,
            kappa_nr: kappa.0,
            kappa_oo: kappa.1,
            shares: &whole,
            x_n,
        },
        Parts {
            into: [e2, e1, e0, z_terms, koo, mz, &mut unused],
            turned: Some(&mut turned),
        },
    )?;
    let m = x_n.len().isqrt();
    let (_, nc, na) = tenants.orbitals();
    let packed = Pairs::new(m, nc, na)?;
    cross_terms(
        &Cross {
            pairs: &packed,
            m,
            lr,
            kappa_nr: kappa.0,
            kappa_oo: kappa.1,
            w_dot: &w_dot,
            gradients: rates.gradients,
            moved: rates.moved,
            turned: &turned,
        },
        cross,
    );
    dynamic_third(Some(rates.weights), scalars, third)
}

/// Writes term (i)'s cubic past k = 3 at dynamic weights into `total`, eq.
/// dw3 symmetrized.
///
/// It is the twelve parts the sides compute added onto `parts`,
/// [`casscf`]'s eight in its order and then the functional side's
/// `skeleton_second`, `rotation`, `product` and `multiplier_zc`, and the
/// sum by [`accumulate`] of `k3`, the caller's k = 3 arrays (none where it
/// adds them itself), and those. Returns the product's raw asymmetry, the
/// sum's asymmetry and its sum rule, as [`qd_body::qd_body`] does.
///
/// The arguments are [`qd_body::qd_body`]'s less ζ's, W, the Lagrangian's
/// (Z, {z_r}, Θ) and the host stacks as [`casscf`] takes them, and `rates`.
/// `first_order` is taken along [`Rates::slot`] too, which this does not
/// add to it, and `product` is [`functional::functional`]'s closure, a
/// line's slot and its p̈ in it.
///
/// # Errors
/// [`casscf`]'s refusals, before any device work;
/// [`functional::functional`]'s and [`casscf`]'s, each part holding what
/// came before.
///
/// # Panics
/// [`functional::functional`]'s and [`casscf`]'s.
#[debug_requires(
    k3.iter().all(|p| p.len() == total.len())
        && parts.iter().all(|p| p.len() == total.len()),
    "k = 3 and every part are total's size"
)]
#[debug_requires(
    eq!(average.0.point.weights, point.1.0),
    "the two sides are at one state average"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn body<P, H, G>(
    tenants: &mut qd_body::Tenants<'_>,
    f: &Functional,
    manager: &EriManager,
    eri: (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    build: (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>),
        ((&[f64], &[f64]), &[PointCharge]),
    ),
    point: (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (
            &[f64],
            (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        ),
    ),
    (adjoint, first_order, stacks, zc): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
        ),
        Part<'_, f64>,
    ),
    (empty, product): (&[EmptyReport], P),
    ends: (&mut Option<H>, &mut Option<G>, &mut [f64]),
    (pieces, raw): (Skeleton<'_>, &mut [f64]),
    relaxed: &mut RelaxedHessian<'_, '_>,
    average: (&K2Inputs<'_>, &[K2Inputs<'_>], &Columns<'_>),
    (w, z): (&[f64], &[f64]),
    host: (&[f64], (&[f64], &[f64]), &[f64], &[f64]),
    rates: &Rates<'_>,
    k3: &[&[f64]],
    mut parts: [&mut [f64]; 12],
    total: &mut [f64],
) -> Result<(f64, f64, f64)>
where
    P: FnMut(
        &GpuResources,
        (&mut Sigma<'_>, &mut [f64]),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
        &mut PartMut<'_, f64>,
        &mut [f64],
    ) -> Status,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    G: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    rates.hold(point.1.0)?;
    let strings = point.1.1.1;
    let slot = rates.slot();
    let [
        e2,
        e1,
        e0,
        z_terms,
        koo,
        mz,
        cross,
        third,
        second,
        rotation,
        products,
        mzc,
    ] = parts.each_mut().map(|part| &mut **part);
    let asymmetry = functional::functional(
        &mut tenants.functional,
        f,
        manager,
        eri,
        held,
        build,
        point,
        adjoint,
        first_order,
        (
            stacks.0,
            stacks.1,
            stacks.2,
            stacks.3,
            stacks.4,
            Some(&slot),
        ),
        zc,
        (empty, product),
        ends,
        pieces,
        raw,
        (second, rotation, products, mzc),
    )?;
    casscf(
        manager,
        eri.0,
        held,
        (&mut tenants.casscf, relaxed, strings),
        average,
        (w, z),
        host,
        rates,
        [e2, e1, e0, z_terms, koo, mz, cross, third],
    )?;
    let n = stacks.0.len() / (f.n_mo() * f.n_mo());
    let all: Vec<&[f64]> = (k3.iter().copied())
        .chain(parts.iter().map(|part| &**part))
        .collect();
    let (sum_asymmetry, sum_rule) = accumulate(&all, total, n);
    Ok((asymmetry, sum_asymmetry, sum_rule))
}

/// What [`cross_terms`] reads: the packed pairs of `m` orbitals, the CI
/// rows' count `lr`, κ_nr and κ_oo (`n_mo²` a coordinate), the weight slot
/// ẇ at `r + R A`, [`Rates`]' g_r and D_A g_r, and λ̃^C, a column a
/// coordinate.
struct Cross<'a> {
    pairs: &'a Pairs,
    m: usize,
    lr: usize,
    kappa_nr: &'a [f64],
    kappa_oo: &'a [f64],
    w_dot: &'a [f64],
    gradients: &'a [f64],
    moved: &'a [f64],
    turned: &'a [f64],
}

/// The cross terms (the module's) added onto `into`: at root r, D_B g_r
/// along (κ_nr, c) in the global frame is `moved`'s own-frame column with
/// \[M_B, G_r\] on its orbital rows, M_B = κ_oo^B + ½ κ_nr^B and G_r the
/// antisymmetric matrix g_r fills (eq. wsh's turn); its CI rows take none,
/// (H − E_r) c_r zero at the point, and its pair rows are zero along the CP
/// columns.
fn cross_terms(cross: &Cross<'_>, into: &mut [f64]) {
    let &Cross {
        pairs,
        m,
        lr,
        kappa_nr: nr,
        kappa_oo: oo,
        w_dot,
        gradients,
        moved,
        turned,
    } = cross;
    let (count, m2) = (pairs.count(), m * m);
    let r = gradients.len() / count;
    let n = w_dot.len() / r;
    let size = turned.len() / n;
    // Σ_r ẇ^A_r D_B g_r at one B, a row an A: the orbital and CI rows.
    #[expect(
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Two weights alike and one under the floor are each refused by name;
    /// distinct ones above it are not.
    #[test]
    fn agreeing_weights_and_one_under_the_floor_are_refused() {
        let w = DynamicWeights::new(3.0).unwrap();
        let refused = |energies: &[f64]| hold(w, energies, &w.weights(energies));
        assert!(refused(&[-1.2, -1.0, -0.9]).is_ok());
        let alike = refused(&[-1.2, -1.0, -1.0]).unwrap_err().to_string();
        assert!(alike.contains("two converged weights agree"), "{alike}");
        let under = refused(&[-1.2, -1.0, 9.0]).unwrap_err().to_string();
        assert!(under.contains("under the floor"), "{under}");
    }
}
