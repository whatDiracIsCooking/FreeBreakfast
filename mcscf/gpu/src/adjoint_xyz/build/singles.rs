//! Works step 5 of the build, a single coordinate z after another: its store, its metric
//! weight, its AO forms and its pairs' Gram matrices.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, LEFT, LOWER, NON_UNIT, part, part_mut};
use fb_core_gpu::turn_read;
use fb_recipes::Parity;

use super::super::{HostWork, Tenants};
use super::{Call, Extents, between_factor, left_times, pair_sum, to_ao};
use crate::gradient::whole;
use crate::{OP_N, OP_T, as_i32};

impl<'a> Tenants<'a> {
    /// Step 5: each single z's store, AO forms, metric weight and its pairs' Gram matrices into
    /// block z of the split accumulator.
    pub(super) fn singles(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        host: &mut HostWork<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Extents { nx, .. } = call.at;
        let mut split = whole(&mut self.split);
        gpu.stream().zero(&mut split)?;
        for z in 0..nx {
            io = self.single_store(gpu, call, z, host, io)?;
            self.metric_weight(gpu, call, z)?;
            self.overlap_forms(gpu, call, z)?;
            self.gram_of_w(gpu, call, z)?;
            self.every_y(gpu, call, z)?;
            self.tau_grams(gpu, call, z)?;
        }
        Ok(io)
    }

    /// Λ^z, and z's store L⁻ᵀ (Λ^z + 2 τ^z Λ) down into the run of stores.
    fn single_store(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        z: usize,
        host: &mut HostWork<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Extents {
            mm,
            qmm,
            q2,
            qi,
            mmi,
            dims_qm,
            ..
        } = call.at;
        let lambda = whole(&mut self.lambda);
        let mut lz = whole(&mut self.lz);
        let mut yb = whole(&mut self.yb);
        let mu = whole(&mut self.mu);
        let tau = whole(&mut self.tau);
        let factor = whole(&mut self.factor);
        let stores = &mut *host.stores;
        let tau_z = part(&tau, z * mm, mm);
        let mu_z = part(&mu, z * q2, q2);
        // Λ^z, and the store L⁻ᵀ (Λ^z + 2 τ^z Λ), down.
        gpu.gemm(
            OP_N, OP_N, qi, mmi, qi, 1.0, &mu_z, qi, &lambda, qi, 0.0, &mut lz, qi,
        )?;
        gpu.stream().copy_device(&mut yb, &lz)?;
        left_times(gpu, dims_qm, &tau_z, &lambda, 2.0, 1.0, &mut yb)?;
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, mmi, 1.0, &factor, qi, &mut yb, qi,
        )?;
        io = turn_read!(gpu.stream().download(io, &yb)?)?;
        stores[z * qmm..(z + 1) * qmm].copy_from_slice(&io[..qmm]);
        Ok(io)
    }

    /// sym H̃^z into `sq_c`, and z's metric weight L⁻ᵀ (−½ sym H̃^z − (3/2) sym(Gs μ^z)) L⁻¹.
    fn metric_weight(&mut self, gpu: &GpuResources, call: &Call<'_>, z: usize) -> Status {
        let Extents {
            q,
            mm,
            qmm,
            q2,
            qi,
            mmi,
            dims_qm,
            ..
        } = call.at;
        let b = whole(&mut self.b);
        let lambda = whole(&mut self.lambda);
        let mut yb = whole(&mut self.yb);
        let w = whole(&mut self.w);
        let mu = whole(&mut self.mu);
        let tau = whole(&mut self.tau);
        let mut q_w = whole(&mut self.q_w);
        let factor = whole(&mut self.factor);
        let gs = whole(&mut self.gs);
        let mut sq_a = whole(&mut self.sq_a);
        let mut sq_b = whole(&mut self.sq_b);
        let mut sq_c = whole(&mut self.sq_c);
        let tau_z = part(&tau, z * mm, mm);
        let mu_z = part(&mu, z * q2, q2);
        let u_z = part(&w, z * qmm, qmm);
        // H̃^z = Λ (U^z + 2 τ^z B)ᵀ, its symmetric part kept in sq_c;
        // the weight L⁻ᵀ (−½ sym H̃^z − (3/2) sym(Gs μ^z)) L⁻¹.
        gpu.gemm(
            OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &u_z, qi, 0.0, &mut sq_a, qi,
        )?;
        left_times(gpu, dims_qm, &tau_z, &b, 1.0, 0.0, &mut yb)?;
        gpu.gemm(
            OP_N, OP_T, qi, qi, mmi, 2.0, &lambda, qi, &yb, qi, 1.0, &mut sq_a, qi,
        )?;
        fb_recipes::symmetrize(gpu, q, (0.5, Parity::Symmetric), &sq_a, &mut sq_c)?;
        gpu.gemm(
            OP_N, OP_N, qi, qi, qi, 1.0, &gs, qi, &mu_z, qi, 0.0, &mut sq_a, qi,
        )?;
        fb_recipes::symmetrize(gpu, q, (-0.75, Parity::Symmetric), &sq_a, &mut sq_b)?;
        let mut weight = part_mut(&mut q_w, z * q2, q2);
        gpu.geam(
            OP_N,
            OP_N,
            qi,
            qi,
            1.0,
            &sq_b,
            qi,
            -0.5,
            &sq_c,
            qi,
            &mut weight,
            qi,
        )?;
        between_factor(gpu, q, &factor, 1.0, &mut weight)?;
        Ok(())
    }

    /// Ŵ^z into `wk2`, z's overlap weight and its density C (τ^z h̄ + h̄ τ^z) Cᵀ.
    fn overlap_forms(&mut self, gpu: &GpuResources, call: &Call<'_>, z: usize) -> Status {
        let Extents {
            n, m, n2, mm, mi, ..
        } = call.at;
        let Call { c, .. } = *call;
        let tau = whole(&mut self.tau);
        let n_st = whole(&mut self.n_st);
        let v_st = whole(&mut self.v_st);
        let mut ao_d = whole(&mut self.ao_d);
        let mut ao_w = whole(&mut self.ao_w);
        let h_bar = whole(&mut self.h_bar);
        let xs = whole(&mut self.xs);
        let mut wk = whole(&mut self.wk);
        let mut wk2 = whole(&mut self.wk2);
        let mut wk3 = whole(&mut self.wk3);
        let mut half = whole(&mut self.half);
        let tau_z = part(&tau, z * mm, mm);
        // Ŵ^z; the overlap weight −½ C Ŵ^z Cᵀ − (3/2) C sym(Xs τ^z) Cᵀ;
        // the density C (τ^z h̄ + h̄ τ^z) Cᵀ.
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &part(&n_st, z * mm, mm),
            mi,
            1.0,
            &part(&v_st, z * mm, mm),
            mi,
            &mut wk,
            mi,
        )?;
        fb_recipes::symmetrize(gpu, m, (1.0, Parity::Symmetric), &wk, &mut wk2)?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &xs, mi, &tau_z, mi, 0.0, &mut wk, mi,
        )?;
        fb_recipes::symmetrize(gpu, m, (-0.75, Parity::Symmetric), &wk, &mut wk3)?;
        gpu.geam(
            OP_N, OP_N, mi, mi, 1.0, &wk3, mi, -0.5, &wk2, mi, &mut wk, mi,
        )?;
        to_ao(
            gpu,
            n,
            m,
            &c,
            &wk,
            &mut half,
            &mut part_mut(&mut ao_w, z * n2, n2),
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &tau_z, mi, &h_bar, mi, 0.0, &mut wk, mi,
        )?;
        fb_recipes::symmetrize(gpu, m, (1.0, Parity::Symmetric), &wk, &mut wk3)?;
        to_ao(
            gpu,
            n,
            m,
            &c,
            &wk3,
            &mut half,
            &mut part_mut(&mut ao_d, z * n2, n2),
        )?;
        Ok(())
    }

    /// 3 ⟨τ^x, Ŵ^z τ^y⟩ onto block z, Ŵ^z in `wk2`.
    fn gram_of_w(&mut self, gpu: &GpuResources, call: &Call<'_>, z: usize) -> Status {
        let Extents {
            m,
            nx,
            nxx,
            mi,
            nxi,
            mmi,
            ..
        } = call.at;
        let tau = whole(&mut self.tau);
        let mut sa = whole(&mut self.sa);
        let wk2 = whole(&mut self.wk2);
        let mut split = whole(&mut self.split);
        // 3 ⟨τ^x, Ŵ^z τ^y⟩.
        let mut block = part_mut(&mut split, z * nxx, nxx);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            as_i32(m * nx)?,
            mi,
            1.0,
            &wk2,
            mi,
            &tau,
            mi,
            0.0,
            &mut sa,
            mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, nxi, nxi, mmi, 3.0, &tau, mmi, &sa, mmi, 1.0, &mut block, nxi,
        )?;
        Ok(())
    }

    /// Every y's three sums into the stacks, and 3 ⟨μ^x, sym(H̃^z) μ^y⟩ onto block z.
    fn every_y(&mut self, gpu: &GpuResources, call: &Call<'_>, z: usize) -> Status {
        let Extents {
            mm,
            qmm,
            nx,
            q2,
            nxx,
            mi,
            qi,
            nxi,
            q2i,
            dims_qm,
            ..
        } = call.at;
        let b = whole(&mut self.b);
        let lambda = whole(&mut self.lambda);
        let lz = whole(&mut self.lz);
        let mut yb = whole(&mut self.yb);
        let w = whole(&mut self.w);
        let mu = whole(&mut self.mu);
        let tau = whole(&mut self.tau);
        let h1 = whole(&mut self.h1);
        let mut sa = whole(&mut self.sa);
        let mut sb = whole(&mut self.sb);
        let mut sc = whole(&mut self.sc);
        let mut sq_b = whole(&mut self.sq_b);
        let sq_c = whole(&mut self.sq_c);
        let h_bar = whole(&mut self.h_bar);
        let mut wk = whole(&mut self.wk);
        let mut split = whole(&mut self.split);
        let u_z = part(&w, z * qmm, qmm);
        let mut block = part_mut(&mut split, z * nxx, nxx);
        // Every y: Σ Λ τ^y U^z + h̄ τ^y h1^z, Σ Λ^z U^y and Σ Λ^z τ^y B
        // into the three stacks; 3 ⟨μ^x, sym(H̃^z) μ^y⟩ at once.
        for y in 0..nx {
            let tau_y = part(&tau, y * mm, mm);
            let (mut sa_y, mut sb_y, mut sc_y) = (
                part_mut(&mut sa, y * mm, mm),
                part_mut(&mut sb, y * mm, mm),
                part_mut(&mut sc, y * mm, mm),
            );
            left_times(gpu, dims_qm, &tau_y, &u_z, 1.0, 0.0, &mut yb)?;
            pair_sum(gpu, dims_qm, &lambda, &yb, 1.0, 0.0, &mut sa_y)?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &tau_y,
                mi,
                &part(&h1, z * mm, mm),
                mi,
                0.0,
                &mut wk,
                mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &wk, mi, 1.0, &mut sa_y, mi,
            )?;
            pair_sum(
                gpu,
                dims_qm,
                &lz,
                &part(&w, y * qmm, qmm),
                1.0,
                0.0,
                &mut sb_y,
            )?;
            left_times(gpu, dims_qm, &tau_y, &b, 1.0, 0.0, &mut yb)?;
            pair_sum(gpu, dims_qm, &lz, &yb, 1.0, 0.0, &mut sc_y)?;
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                qi,
                qi,
                1.0,
                &sq_c,
                qi,
                &part(&mu, y * q2, q2),
                qi,
                0.0,
                &mut sq_b,
                qi,
            )?;
            gpu.gemv(
                OP_T,
                q2i,
                nxi,
                3.0,
                &mu,
                q2i,
                &sq_b,
                1.0,
                &mut part_mut(&mut block, y * nx, nx),
            )?;
        }
        Ok(())
    }

    /// 2 ⟨τ^x, ·⟩ over the three stacks onto block z, the second's at both orders.
    fn tau_grams(&mut self, gpu: &GpuResources, call: &Call<'_>, z: usize) -> Status {
        let Extents { nxx, nxi, mmi, .. } = call.at;
        let tau = whole(&mut self.tau);
        let sa = whole(&mut self.sa);
        let sb = whole(&mut self.sb);
        let sc = whole(&mut self.sc);
        let mut split = whole(&mut self.split);
        let mut block = part_mut(&mut split, z * nxx, nxx);
        // 2 ⟨τ^x, ·⟩ over the first and third stacks, the second's at
        // both orders.
        for (stack, at_y) in [(&sa, false), (&sb, false), (&sb, true), (&sc, false)] {
            if at_y {
                gpu.gemm(
                    OP_T, OP_N, nxi, nxi, mmi, 2.0, stack, mmi, &tau, mmi, 1.0, &mut block, nxi,
                )?;
            } else {
                gpu.gemm(
                    OP_T, OP_N, nxi, nxi, mmi, 2.0, &tau, mmi, stack, mmi, 1.0, &mut block, nxi,
                )?;
            }
        }
        Ok(())
    }
}
