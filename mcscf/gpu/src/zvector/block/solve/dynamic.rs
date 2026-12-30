//! Adds the dynamic weights' term to a batch's λ by Woodbury: W′ in its orientation, β and
//! the roots' Z-vectors' share.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::super::super::GPU0;
use super::super::{BlockTenants, Dynamic};
use super::{Batch, Extents, Parts, System, rotations};
use crate::dynamic_response::woodbury;
use crate::{OP_N, OP_T, home};

impl BlockTenants<'_> {
    /// W′, or W′ᵀ transposed, at the dynamic weights.
    pub(super) fn weight_jacobian(&mut self, system: &System<'_>, at: Extents) {
        let Parts { w_prime, .. } = self.parts(at);
        let (r, transposed) = (at.r, system.transposed);
        if let Some(d) = system.dynamic {
            let jacobian = d.weights.0.jacobian(d.weights.1);
            for (at, to) in w_prime.iter_mut().enumerate() {
                let (row, col) = (at % r, at / r);
                *to = if transposed {
                    jacobian[col + r * row]
                } else {
                    jacobian[at]
                };
            }
        }
    }

    /// Dynamic weights: (1 + M W′) β = Gᵀ λ₀, M = GᵀY, Y = −Z, and Θ's
    /// share of λ = λ₀ − Y W′ β; transposed, W′ᵀ in W′'s place.
    pub(super) fn woodbury_beta(
        &mut self,
        held: &mut Held<'_>,
        d: &Dynamic<'_>,
        weights: &[f64],
        at: Extents,
        batch: Batch,
    ) -> Status {
        let Parts {
            lambda_o,
            dots,
            h_io,
            theta,
            m,
            lu,
            x,
            w_prime,
            gl,
            c,
            ..
        } = self.parts(at);
        let Extents {
            r, p, k, ni, ri, ..
        } = at;
        let Batch { kb, nk, kbi, .. } = batch;
        let (z_o, _, z_theta) = d.z;
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            kbi,
            ni,
            1.0,
            &d.gradients,
            ni,
            &part(lambda_o, 0, nk),
            ni,
            0.0,
            &mut part_mut(dots, 0, r * kb),
            ri,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ri,
            ni,
            -1.0,
            &d.gradients,
            ni,
            &z_o,
            ni,
            0.0,
            &mut part_mut(dots, r * k, r * r),
            ri,
        )?;
        let host = home(h_io, "block solve's reads");
        let host = turn_read!(gpu.stream().download(host, &part(dots, 0, r * k + r * r))?)?;
        gl[..r * kb].copy_from_slice(&host[..r * kb]);
        m.copy_from_slice(&host[r * k..][..r * r]);
        *h_io = Some(host);
        woodbury(
            (&*m, &*w_prime),
            d.weights.0.beta(),
            &gl[..r * kb],
            (&mut *lu, &mut *x),
            &mut c[..r * kb],
        )?;
        for j in 0..kb {
            let all = r * (r - 1) / 2;
            for (place, (pair, _, _)) in rotations(weights).enumerate() {
                theta[j * p + place] += (0..r)
                    .map(|q| z_theta[q * all + pair] * c[j * r + q])
                    .sum::<f64>();
            }
        }
        Ok(())
    }

    /// Dynamic weights: λ_o and λ_c of λ = λ₀ − Y W′ β, the roots' z_o and
    /// z_c times the correction.
    pub(super) fn add_roots(
        &mut self,
        held: &mut Held<'_>,
        d: &Dynamic<'_>,
        at: Extents,
        batch: Batch,
    ) -> Status {
        let Parts {
            lambda_o,
            lambda_c,
            dots,
            h_io,
            c,
            ..
        } = self.parts(at);
        let Extents { r, ni, li, ri, .. } = at;
        let Batch {
            kb, nk, lk, kbi, ..
        } = batch;
        let (z_o, z_c, _) = d.z;
        let gpu = held.gpu(GPU0);
        let mut host = home(h_io, "block solve's reads");
        host[..r * kb].copy_from_slice(&c[..r * kb]);
        host = turn_read!(gpu.stream().upload(&mut part_mut(dots, 0, r * kb), host)?)?;
        *h_io = Some(host);
        let correction = part(dots, 0, r * kb);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            kbi,
            ri,
            1.0,
            &z_o,
            ni,
            &correction,
            ri,
            1.0,
            &mut part_mut(lambda_o, 0, nk),
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            li,
            kbi,
            ri,
            1.0,
            &z_c,
            li,
            &correction,
            ri,
            1.0,
            &mut part_mut(lambda_c, 0, lk),
            li,
        )?;
        Ok(())
    }
}
