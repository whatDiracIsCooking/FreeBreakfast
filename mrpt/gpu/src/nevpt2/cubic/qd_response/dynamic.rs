//! What dynamic weights add to [`qd_response`](super::qd_response())
//! (`docs/nevpt2_cubic.md`, "Dynamic weights"): [`Dynamic`], the caller's
//! scalars a root, whose weights' motion ẇ^A = W′ D_A E is one more slot of
//! each coordinate's tangent; b^A's E_ρ share with the weights' and its ω
//! rows, from each root's own [`rho_share`]; and the body's [`Rates`].

use std::ops::DerefMut;

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{GpuResources, HostSliceMut, PartMut};

use super::Host;
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::cubic::dynamic::Roots;
use crate::nevpt2::cubic::qd_dynamic::{Rates, hold};
use crate::nevpt2::cubic::response::cartesian::expand;
use crate::nevpt2::cubic_response::qd_weight_rows::add_root;
use crate::nevpt2::cubic_response::qd_weight_share::{Moving, qd_weight_share};
use crate::nevpt2::cubic_response::rho_share::{QdRhoShare, rho_share};
use fb_mcscf::dynamic_weights::DynamicWeights;

/// The weights' function and each root's scalars at the Lagrangian's
/// (Z, {z_r}, Θ), R roots over every Cartesian, n of them.
#[derive(Clone, Copy, Debug)]
pub struct Dynamic<'a> {
    /// w(E), whose value at the roots' energies is the average's weights.
    pub weights: DynamicWeights,
    /// D_x E_s at `s + R x`.
    pub total: &'a [f64],
    /// D_xy E_s along (κ_nr, c) in the global frame at `s + R (x + n y)`.
    pub second: &'a [f64],
    /// D_xy a_r likewise, a_r = z·g_r.
    pub a_second: &'a [f64],
    /// b_r = a_r + p_r = −μ_r.
    pub b: &'a [f64],
    /// g_r, each root's packed orbital gradient, a root after another.
    pub gradients: &'a [f64],
}

/// The coordinates' first derivatives: D_A E_s at `s + R A` and ẇ^A.
pub(super) struct Kept {
    total: Vec<f64>,
    pub(super) slot: Vec<f64>,
}

impl Dynamic<'_> {
    /// The refusals of a state average at `weights`, before any device
    /// work ([`hold`]).
    pub(super) fn holds(&self, energies: &[f64], weights: &[f64]) -> Status {
        hold(self.weights, energies, weights)
    }

    /// [`Kept`] along Q's `rows`, `k × x`.
    #[allow(clippy::disallowed_methods, reason = "a number a root and coordinate")]
    pub(super) fn kept(&self, energies: &[f64], rows: &[f64], x: usize) -> Kept {
        let r = energies.len();
        let w1 = self.weights.jacobian(energies);
        let total: Vec<f64> = (rows.chunks(x))
            .flat_map(|row| {
                (0..r).map(move |s| {
                    (row.iter().enumerate())
                        .map(|(c, q)| q * self.total[s + r * c])
                        .sum::<f64>()
                })
            })
            .collect();
        let slot = (total.chunks(r))
            .flat_map(|e| {
                let w1 = &w1;
                (0..r).map(move |q| (0..r).map(|s| w1[q + r * s] * e[s]).sum())
            })
            .collect();
        Kept { total, slot }
    }

    /// b^A's E_ρ share at ρ with the weights' ([`qd_weight_share`]), and
    /// the product's `p_dot` made its ω rows, over the coordinates of
    /// `directions` = (ḣ, Ḃ, ċ) along Q's `rows`; each root's D_A g_r onto
    /// the projected Cartesians in `host`, whose point and Lagrangian this
    /// reads.
    #[allow(
        clippy::too_many_arguments,
        reason = "rho_share's, the coordinates and the host arrays"
    )]
    #[allow(
        clippy::disallowed_methods,
        clippy::disallowed_macros,
        reason = "each root's share, the library's host vectors"
    )]
    #[track_caller]
    pub(super) fn shares<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        f: &Functional,
        (energies, rho, kept): (&[f64], &[f64], &Kept),
        (rows, x): (&[f64], usize),
        directions: (&[f64], &[f64], &[f64]),
        p_dot: &mut [f64],
        (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
        scratch: &mut PartMut<'_, f64>,
        end: &mut Option<H>,
        host: &mut Host,
    ) -> Result<QdRhoShare> {
        let (r, k) = (rho.len(), rows.len() / x);
        let (count, ny) = (self.gradients.len() / r, host.roots.len());
        let per = host.lagrangian.len();
        let at_point = (&host.h_mo[..], &host.b_mo[..]);
        let at_roots = (&host.roots[..], ny / r);
        let (z_o, rest) = host.lagrangian.split_at(count);
        let (z_c, theta) = rest.split_at(ny);
        let mut each = Vec::with_capacity(r);
        for (s, moved) in host.moved.chunks_mut(x * per).enumerate() {
            let mut one = vec![0.0; r];
            one[s] = 1.0;
            let share = rho_share(
                gpu,
                f,
                at_point,
                (at_roots, &one),
                directions,
                (&mut *sigma, sets),
                (&mut *scratch, &mut host.b_line),
                end,
            )?;
            expand(rows, x, (per, |c, l| share.rows[c * per + l]), moved);
            add_root(p_dot, (s, r), &share.rows[..k * per], (z_o, z_c));
            each.push(share);
        }
        let moving = Moving {
            weights: self.weights,
            energies,
            total: &kept.total,
            b: self.b,
            gradients: self.gradients,
        };
        qd_weight_share(
            gpu,
            f,
            at_point,
            at_roots,
            (rho, &each),
            &moving,
            (z_o, z_c, theta),
            (sigma, sets),
            (scratch, &mut host.b_line, &mut host.b_turned),
            end,
        )
    }

    /// −μ^A onto the projected Cartesians at `r + R x`, from the solve's
    /// `mu` along Q's `rows`, and as many zeros: [`Roots`]' `p_dot` and
    /// `a_dot`, read as their sum alone.
    #[allow(clippy::disallowed_macros, reason = "two numbers a root and Cartesian")]
    pub(super) fn back(&self, mu: &[f64], (rows, x): (&[f64], usize)) -> [Vec<f64>; 2] {
        let r = self.b.len();
        let mut back = vec![0.0; r * x];
        expand(rows, x, (r, |c, s| -mu[c * r + s]), &mut back);
        [back, vec![0.0; r * x]]
    }

    /// The body's rates at [`Dynamic::back`] and [`Host`]'s D_x g_r.
    pub(super) fn rates<'a>(
        &'a self,
        energies: &'a [f64],
        [p_dot, a_dot]: &'a [Vec<f64>; 2],
        moved: &'a [f64],
    ) -> Rates<'a> {
        Rates {
            weights: self.weights,
            roots: Roots {
                energies,
                total: self.total,
                second: self.second,
                b: self.b,
                a_second: self.a_second,
                p_dot,
                a_dot,
            },
            gradients: self.gradients,
            moved,
        }
    }
}
