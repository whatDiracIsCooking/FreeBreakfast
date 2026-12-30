//! Computes b^A's E_ρ and weights' shares at a QD state at dynamic weights
//! (`docs/nevpt2_cubic.md`, "Dynamic weights").
//!
//! They are D_A of the rows of E_ρ + Σ_r (z·g_r) w_r − μ·w(E) that move
//! with E_ρ, ω and w(E), over a run of coordinates, in the fixture's own
//! frame, μ and z = (Z, {z_r}, Θ) held. With b = −μ, q_s = Σ_r b_r W′_rs,
//! ẇ^A = W′ D_A E and ∂_x the row of an orbital or a root's generator at
//! the point,
//!
//! ```text
//! Σ_s (ρ_s + q_s) D_A g_s + Σ_s q̇^A_s g_s + Σ_r ẇ^A_r ∂_x(z·g_r),
//! q̇^A_s = Σ_r b_r Σ_t W″_rst D_A E_t
//! ```
//!
//! - **D_A g_s** is [`super::rho_share`] at ρ = e_s, linear in ρ, so the
//!   first sum is every root's at the mix ρ + q, its κ_oo rows with it.
//! - **g_s** has orbital rows alone, the roots being H's.
//! - **∂_x(z·g_r)** is the ω rows' transpose, what Z's and the pairs' shares
//!   hold at fixed ω. z·g_r at C e^δ is d/dε E_r(C e^δ e^{εK(Z)}, c), and
//!   [`super::rho_share`] at ρ = e_r along the one direction z, its
//!   tangents \[h, K(Z)\], \[B, K(Z)\] and z_r + Σ_s Θ_sr c_s, is the
//!   gradient of the other order, d/dε E_r(C e^{εK(Z)} e^δ); the orbital
//!   rows' difference is \[K(Z), G_r\], G_r the antisymmetric matrix g_r
//!   fills. Half of it is added: [`super::qd_z_share`] takes
//!   D_A g_SA = 0, which at fixed ω is −Σ_r ẇ^A_r g_r, and so leaves
//!   −½ \[K(Z), Σ_r ẇ^A_r G_r\] out. On the κ_oo rows it leaves the whole
//!   out and E_r is invariant, so they are zero. The CI and pair rows gain
//!   none, (H − E_r) c_r being zero, and a root's row is taken off every
//!   root, the moving projector's part being that order's alone.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core_gpu::device::{GpuResources, HostSliceMut, PartMut};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::orbital_pairs::Pairs;

use super::super::adjoint::Functional;
use super::super::cubic::koo::commutator;
use super::rho_share::{QdRhoShare, rho_share};

/// The weights' function and what [`qd_weight_share`] reads a root, R
/// roots.
#[derive(Clone, Copy, Debug)]
pub struct Moving<'a> {
    /// w(E).
    pub weights: DynamicWeights,
    /// The roots' energies, hartree.
    pub energies: &'a [f64],
    /// D_A E_s of the k coordinates, at `s + R A`.
    pub total: &'a [f64],
    /// b = −μ.
    pub b: &'a [f64],
    /// g_r, each root's packed orbital gradient, a root after another.
    pub gradients: &'a [f64],
}

/// Returns the shares (the module's doc), in [`QdRhoShare`]'s layout, at
/// the MO integrals `(h_mo, b_mo)` and the orthonormal `roots` as
/// [`rho_share`] takes them.
///
/// `rho` is the state's ρ, `each` root's [`rho_share`] at ρ = e_r over the
/// k coordinates, `m` the weights' and `(z_o, z_c, theta)` the held
/// multipliers, Z over [`Pairs`]' packed order, z every root's full layout
/// and Θ every pair r < s, s inner; `sigma`, `sets`, `scratch`, `b_line`
/// and the host end as [`rho_share`] takes them, and `b_dot` [B, K(Z)],
/// B's size.
///
/// # Errors
/// [`rho_share`]'s; [`Pairs::new`]'s.
#[debug_requires(
    eq!(each.len(), rho.len())
        && eq!(m.energies.len(), rho.len())
        && eq!(m.b.len(), rho.len())
        && eq!(roots.len(), rho.len() * n_det)
        && eq!(m.gradients.len(), rho.len() * z_o.len()),
    "a share, an energy, a b, a root and a gradient a weight"
)]
#[debug_requires(
    each.iter().all(|s| s.koo.len() * rho.len() == m.total.len() * h_mo.len()),
    "each share and D_A E over the same coordinates"
)]
#[debug_requires(
    eq!(z_c.len(), roots.len()) && eq!(2 * theta.len(), rho.len() * (rho.len() - 1)),
    "z is every root's full layout and Θ every pair"
)]
#[debug_requires(eq!(b_dot.len(), b_mo.len()), "[B, K(Z)] is B's size")]
#[expect(
    clippy::too_many_arguments,
    reason = "rho_share's, the shares, the weights' and the multipliers"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "b^A's rows are held on the host, as rho_share's"
)]
#[track_caller]
pub fn qd_weight_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (&[f64], &[f64]),
    (roots, n_det): (&[f64], usize),
    (rho, each): (&[f64], &[QdRhoShare]),
    m: &Moving<'_>,
    (z_o, z_c, theta): (&[f64], &[f64], &[f64]),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (scratch, b_line, b_dot): (&mut PartMut<'_, f64>, &mut [f64], &mut [f64]),
    host: &mut Option<H>,
) -> Result<QdRhoShare> {
    let (n_mo, r, count) = (f.n_mo(), rho.len(), z_o.len());
    let m2 = n_mo * n_mo;
    let k = m.total.len() / r;
    let per = each[0].rows.len() / k;
    let pairs = Pairs::new(n_mo, f.counts.core, f.counts.act)?;
    let (w1, w2) = (
        m.weights.jacobian(m.energies),
        m.weights.hessian(m.energies),
    );
    let (mut rows, mut koo) = (vec![0.0; k * per], vec![0.0; k * m2]);
    let axpy = |s: f64, x: &[f64], y: &mut [f64]| {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += s * x);
    };

    // The mix's share and q̇'s.
    for (s, share) in each.iter().enumerate() {
        let q: f64 = (0..r).map(|p| m.b[p] * w1[p + r * s]).sum();
        axpy(rho[s] + q, &share.rows, &mut rows);
        axpy(rho[s] + q, &share.koo, &mut koo);
        let g = &m.gradients[s * count..(s + 1) * count];
        for (column, total) in rows.chunks_mut(per).zip(m.total.chunks(r)) {
            let q_dot: f64 = (0..r * r)
                .map(|i| m.b[i % r] * w2[i % r + r * (s + r * (i / r))] * total[i / r])
                .sum();
            axpy(q_dot, g, &mut column[..count]);
        }
    }

    // The direction z: K(Z), [h, K], [B, K] and the roots' motion.
    let mut turn = vec![0.0; m2];
    for q in 0..n_mo {
        for p in q + 1..n_mo {
            let v = pairs.position(p, q).map_or(0.0, |at| z_o[at]);
            (turn[p + n_mo * q], turn[q + n_mo * p]) = (v, -v);
        }
    }
    let mut h_dot = vec![0.0; m2];
    commutator(n_mo, 1.0, h_mo, &turn, &mut h_dot);
    let fits = b_mo.len() / m2;
    b_dot.fill(0.0);
    let at = |i: usize, j: usize| fits * (j + n_mo * i);
    for l in 0..n_mo {
        for j in 0..n_mo {
            // (B K)_ij = Σ_l B_il K_lj, and [B, K] its symmetric part twice.
            let v = turn[l + n_mo * j];
            if v == 0.0 {
                continue;
            }
            for i in 0..n_mo {
                let from = &b_mo[at(i, l)..][..fits];
                axpy(v, from, &mut b_dot[at(i, j)..][..fits]);
                axpy(v, from, &mut b_dot[at(j, i)..][..fits]);
            }
        }
    }
    let mut c_dot = z_c.to_vec();
    let every = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for ((low, high), t) in every.zip(theta) {
        let root = |s: usize| &roots[s * n_det..(s + 1) * n_det];
        axpy(*t, root(high), &mut c_dot[low * n_det..][..n_det]);
        axpy(-t, root(low), &mut c_dot[high * n_det..][..n_det]);
    }

    // Each root's ∂_x(z·g_r), at ẇ^A_r.
    for s in 0..r {
        let mut one = vec![0.0; r];
        one[s] = 1.0;
        let mut along = rho_share(
            gpu,
            f,
            (h_mo, b_mo),
            ((roots, n_det), &one),
            (&h_dot, &*b_dot, &c_dot),
            (&mut *sigma, sets),
            (&mut *scratch, &mut *b_line),
            host,
        )?;
        for row in along.rows[count..count + r * n_det].chunks_mut(n_det) {
            for root in roots.chunks(n_det) {
                let v: f64 = row.iter().zip(root).map(|(x, c)| x * c).sum();
                axpy(-v, root, row);
            }
        }
        let (mut full, mut frame) = (vec![0.0; m2], vec![0.0; m2]);
        let g = &m.gradients[s * count..(s + 1) * count];
        for q in 0..n_mo {
            for p in q + 1..n_mo {
                let v = pairs.position(p, q).map_or(0.0, |at| g[at]);
                (full[p + n_mo * q], full[q + n_mo * p]) = (v, -v);
            }
        }
        commutator(n_mo, 0.5, &turn, &full, &mut frame);
        for q in 0..n_mo {
            for p in q + 1..n_mo {
                if let Some(at) = pairs.position(p, q) {
                    along.rows[at] += frame[p + n_mo * q];
                }
            }
        }
        for (a, total) in m.total.chunks(r).enumerate() {
            let rate: f64 = (0..r).map(|t| w1[s + r * t] * total[t]).sum();
            axpy(rate, &along.rows, &mut rows[a * per..(a + 1) * per]);
        }
    }
    Ok(QdRhoShare { rows, koo })
}
