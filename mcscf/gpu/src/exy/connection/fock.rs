//! Holds step 3 of the connection terms: the generalized Fock matrix and,
//! at a rotation, its derivative.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{GpuResources, Part, part, part_mut};
use fb_recipes::Parity;

use super::super::Tenants;
use super::{Sizes, rotated_tenants};
use crate::gradient::whole;
use crate::{OP_N, OP_T, as_i32, as_i64};

impl Tenants<'_> {
    /// Step 3: h in the MO basis, then F, at a rotation F_L over it, and
    /// `−sym(F)`.
    pub(super) fn generalized_fock(
        &mut self,
        gpu: &GpuResources,
        c: Part<'_, f64>,
        h: Part<'_, f64>,
        sizes: &Sizes,
        kappa: Option<Part<'_, f64>>,
    ) -> Status {
        self.fock_at_point(gpu, c, h, sizes)?;
        if let Some(k) = kappa {
            self.rotated_integrals(gpu, sizes, &k)?;
            self.fock_at_rotation(gpu, sizes, &k)?;
        }
        let m = sizes.m;
        let Tenants { fock, neg_sym, .. } = self;
        let (fock, mut neg_sym) = (whole(fock), whole(neg_sym));
        fb_recipes::symmetrize(gpu, m, (-0.5, Parity::Symmetric), &fock, &mut neg_sym)
    }

    /// h in the MO basis, then F: `h[:, occ] D` and `Σ_Q,r B_Q,rp G_Q,rq`
    /// into its occupied columns.
    fn fock_at_point(
        &mut self,
        gpu: &GpuResources,
        c: Part<'_, f64>,
        h: Part<'_, f64>,
        sizes: &Sizes,
    ) -> Status {
        let Sizes {
            n, m, o, q, mi, oi, ..
        } = *sizes;
        let Tenants {
            d_occ,
            b_all,
            g_fit,
            h_mo,
            fock,
            half,
            ..
        } = self;
        let (d_occ, b_all, g_fit) = (whole(d_occ), whole(b_all), whole(g_fit));
        let (mut h_mo, mut fock, mut half) = (whole(h_mo), whole(fock), whole(half));
        fb_recipes::congruence(
            gpu,
            (m, n, n, m),
            (OP_T, &c),
            &h,
            (OP_N, &c),
            (1.0, 0.0),
            &mut half,
            &mut h_mo,
        )?;
        gpu.stream().zero(&mut fock)?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, oi, 1.0, &h_mo, mi, &d_occ, oi, 0.0, &mut fock, mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            as_i32(q * o)?,
            1.0,
            &b_all,
            as_i32(q * m)?,
            &g_fit,
            as_i32(q * o)?,
            1.0,
            &mut fock,
            mi,
        )?;
        Ok(())
    }

    /// B′ = B K − K B, `K B_Q` a column r of B at a time as `slab_r Kᵀ`;
    /// G′ = B′_oo Γ through R's room; h′ = h K − K h.
    fn rotated_integrals(
        &mut self,
        gpu: &GpuResources,
        sizes: &Sizes,
        k: &Part<'_, f64>,
    ) -> Status {
        let Sizes {
            m,
            o,
            q,
            mi,
            oi,
            qi,
            ooi,
            ..
        } = *sizes;
        let qoo = q * o * o;
        let Tenants {
            gamma_occ,
            b_all,
            h_mo,
            r,
            rotation,
            ..
        } = self;
        let rot = rotated_tenants(rotation);
        let (gamma_occ, b_all, h_mo, mut r) =
            (whole(gamma_occ), whole(b_all), whole(h_mo), whole(r));
        // B′ = B K − K B, `K B_Q` a column r of B at a time as
        // `slab_r Kᵀ`; G′ = B′_oo Γ through R's room, which holds
        // `n_aux n_occ²` (a chunk is at least `n_aux / n_atom`); h′ =
        // h K − K h.
        gpu.gemm(
            OP_N,
            OP_N,
            as_i32(q * m)?,
            mi,
            mi,
            1.0,
            &b_all,
            as_i32(q * m)?,
            k,
            mi,
            0.0,
            &mut rot.b,
            as_i32(q * m)?,
        )?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            mi,
            mi,
            -1.0,
            &b_all,
            qi,
            as_i64(q * m)?,
            k,
            mi,
            0,
            1.0,
            &mut rot.b,
            qi,
            as_i64(q * m)?,
            mi,
        )?;
        gpu.stream().copy_2d(
            &mut part_mut(&mut r, 0, qoo),
            as_i32(q * o)?,
            &rot.b,
            as_i32(q * m)?,
            as_i32(q * o)?,
            oi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            qi,
            ooi,
            ooi,
            1.0,
            &part(&r, 0, qoo),
            qi,
            &gamma_occ,
            ooi,
            0.0,
            &mut rot.g,
            qi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &h_mo, mi, k, mi, 0.0, &mut rot.h, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, -1.0, k, mi, &h_mo, mi, 1.0, &mut rot.h, mi,
        )?;
        Ok(())
    }

    /// F_L = F Kᵀ + h K D + Σ_Q,a B_Q,ap G̃_Q,aq + Σ_Q,r B_Q,rp G′_Q,rq, over
    /// F.
    fn fock_at_rotation(&mut self, gpu: &GpuResources, sizes: &Sizes, k: &Part<'_, f64>) -> Status {
        let Sizes {
            m,
            o,
            q,
            mi,
            oi,
            qi,
            ..
        } = *sizes;
        let mm = m * m;
        let Tenants {
            d_occ,
            b_all,
            g_fit,
            h_mo,
            fock,
            f_tau,
            h_tau,
            rotation,
            ..
        } = self;
        let rot = rotated_tenants(rotation);
        let (d_occ, b_all, g_fit, h_mo) = (whole(d_occ), whole(b_all), whole(g_fit), whole(h_mo));
        let (mut fock, mut f_tau, mut h_tau) = (whole(fock), whole(f_tau), whole(h_tau));
        // F_L = F Kᵀ + h K D + Σ_Q,a B_Q,ap G̃_Q,aq + Σ_Q,r B_Q,rp G′_Q,rq,
        // G̃_Q,aq = Σ_r K_ar G_Q,rq into Y′'s room, F_L formed in the
        // τ products' room and then over F.
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            mi,
            oi,
            1.0,
            &g_fit,
            qi,
            as_i64(q * o)?,
            k,
            mi,
            0,
            0.0,
            &mut rot.y,
            qi,
            as_i64(q * m)?,
            oi,
        )?;
        let mut f_l = part_mut(&mut f_tau, 0, mm);
        gpu.gemm(
            OP_N, OP_T, mi, mi, mi, 1.0, &fock, mi, k, mi, 0.0, &mut f_l, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, k, mi, 0.0, &mut h_tau, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, oi, 1.0, &h_tau, mi, &d_occ, oi, 1.0, &mut f_l, mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            as_i32(q * m)?,
            1.0,
            &b_all,
            as_i32(q * m)?,
            &rot.y,
            as_i32(q * m)?,
            1.0,
            &mut f_l,
            mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            as_i32(q * o)?,
            1.0,
            &b_all,
            as_i32(q * m)?,
            &rot.g,
            as_i32(q * o)?,
            1.0,
            &mut f_l,
            mi,
        )?;
        gpu.stream().copy_device(&mut fock, &f_l)?;
        Ok(())
    }
}
