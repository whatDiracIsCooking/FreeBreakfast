//! Holds the stages of [`Tenants::build`], one a numbered step: the stacks and Gram matrices
//! on gpu0, the walk, the forms down and the explicit pass.

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, LEFT, LOWER, NON_UNIT, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Bases, HessianInto, Store};
use fb_recipes::Parity;

use super::{Call, Extents, Metric, Skeleton, Tenants};
use crate::gradient::whole;
use crate::{OP_N, OP_T, RIGHT, as_i32, as_i64};

impl<'a> Tenants<'a> {
    /// Step 1: h̄, Λ and sym(X) up, h_MO, the metric's factor and M¹ transposed, then every
    /// coordinate's τ^x and h̄ h1^x into the two stacks.
    pub(super) fn adjoint_up(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Extents {
            n,
            m,
            q,
            n2,
            mm,
            qmm,
            nx,
            mi,
            ..
        } = call.at;
        let Call {
            c,
            h,
            metric,
            m1,
            ao,
            adjoint,
            ..
        } = *call;
        let mut lambda = whole(&mut self.lambda);
        let mut tau = whole(&mut self.tau);
        let mut stack = whole(&mut self.stack);
        let mut m1t = whole(&mut self.m1t);
        let mut factor = whole(&mut self.factor);
        let mut tile = whole(&mut self.tile);
        let mut h_mo = whole(&mut self.h_mo);
        let mut x_sym = whole(&mut self.x_sym);
        let mut h_bar = whole(&mut self.h_bar);
        let mut work = whole(&mut self.work);
        let mut half = whole(&mut self.half);
        let mut ao_dev = whole(&mut self.ao);
        let flag = &mut self.flag;
        io[..mm].copy_from_slice(adjoint.h_bar);
        io = turn_read!(gpu.stream().upload(&mut h_bar, io)?)?;
        io[..qmm].copy_from_slice(adjoint.lambda.1);
        io = turn_read!(gpu.stream().upload(&mut lambda, io)?)?;
        io[..mm].copy_from_slice(adjoint.x);
        io = turn_read!(gpu.stream().upload(&mut work, io)?)?;
        fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &work, &mut x_sym)?;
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
        gpu.stream().copy_device(&mut factor, &metric)?;
        // The manager factored this metric at its build and refused one
        // not positive definite: the flag is not read.
        fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
        fb_recipes::transpose(gpu, (q, q, 3), &m1, &mut m1t)?;
        for x in 0..nx {
            io[..n2].copy_from_slice(&ao.0[x * n2..(x + 1) * n2]);
            io = turn_read!(gpu.stream().upload(&mut ao_dev, io)?)?;
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &part(&ao_dev, 0, n2),
                (OP_N, &c),
                (-0.5, 0.0),
                &mut half,
                &mut part_mut(&mut tau, x * mm, mm),
            )?;
            io[..n2].copy_from_slice(&ao.1[x * n2..(x + 1) * n2]);
            io = turn_read!(gpu.stream().upload(&mut ao_dev, io)?)?;
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &part(&ao_dev, 0, n2),
                (OP_N, &c),
                (1.0, 0.0),
                &mut half,
                &mut work,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &h_bar,
                mi,
                &work,
                mi,
                0.0,
                &mut part_mut(&mut stack, x * mm, mm),
                mi,
            )?;
        }
        Ok(io)
    }

    /// Step 2 on gpu0: B up from `io`, then sym(G), G = Λ Bᵀ over the pairs.
    pub(super) fn symmetric_g(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Extents { q, qi, mmi, .. } = call.at;
        let mut b = whole(&mut self.b);
        let lambda = whole(&mut self.lambda);
        let mut g = whole(&mut self.g);
        let mut sq_a = whole(&mut self.sq_a);
        io = turn_read!(gpu.stream().upload(&mut b, io)?)?;
        gpu.gemm(
            OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &b, qi, 0.0, &mut sq_a, qi,
        )?;
        fb_recipes::symmetrize(gpu, q, (0.5, Parity::Symmetric), &sq_a, &mut g)?;
        Ok(io)
    }

    /// Step 3: ⟨sym(G) μ^x, μ^y⟩, μ^x a coordinate at a time.
    pub(super) fn metric_gram(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        functions: &[Range<usize>],
    ) -> Status {
        let Extents { q, nx, qi, .. } = call.at;
        let m1t = whole(&mut self.m1t);
        let factor = whole(&mut self.factor);
        let g = whole(&mut self.g);
        let mut sq_a = whole(&mut self.sq_a);
        let mut sq_b = whole(&mut self.sq_b);
        let mut products = whole(&mut self.products);
        let metric_of = Metric {
            factor: part(&factor, 0, q * q),
            m1t: part(&m1t, 0, 3 * q * q),
            functions,
            q,
        };
        gpu.stream().zero(&mut products)?;
        for (atom, f) in functions.iter().enumerate() {
            if f.is_empty() {
                continue;
            }
            for k in 0..3 {
                let x = 3 * atom + k;
                gpu.stream().zero(&mut sq_a)?;
                gpu.stream().copy_device(
                    &mut part_mut(&mut sq_a, q * f.start, q * f.len()),
                    &part(&metric_of.m1t, k * q * q + q * f.start, q * f.len()),
                )?;
                fb_recipes::symmetrize(gpu, q, (1.0, Parity::Symmetric), &sq_a, &mut sq_b)?;
                fb_recipes::trsm(
                    gpu,
                    LEFT,
                    LOWER,
                    OP_N,
                    NON_UNIT,
                    qi,
                    qi,
                    -0.5,
                    &metric_of.factor,
                    qi,
                    &mut sq_b,
                    qi,
                )?;
                fb_recipes::trsm(
                    gpu,
                    RIGHT,
                    LOWER,
                    OP_T,
                    NON_UNIT,
                    qi,
                    qi,
                    1.0,
                    &metric_of.factor,
                    qi,
                    &mut sq_b,
                    qi,
                )?;
                gpu.gemm(
                    OP_N, OP_N, qi, qi, qi, 1.0, &g, qi, &sq_b, qi, 0.0, &mut sq_a, qi,
                )?;
                metric_of.against_mu(
                    gpu,
                    &mut sq_a,
                    &mut sq_b,
                    &mut part_mut(&mut products, (4 * nx + x) * nx, nx),
                )?;
            }
        }
        Ok(())
    }

    /// Step 4: the walk, each run's W^y onto N^y and into the column y of ⟨μ^x, H^y⟩.
    pub(super) fn walk_runs(
        &mut self,
        call: &Call<'_>,
        held: &mut Held<'_>,
        functions: &[Range<usize>],
    ) -> Status {
        let Extents {
            m,
            q,
            atoms,
            most,
            mm,
            qmm,
            nx,
            mi,
            qi,
            mmi,
            qmi,
            ..
        } = call.at;
        let Call {
            manager,
            dims,
            bases,
            c,
            m1,
            ..
        } = *call;
        let lambda = whole(&mut self.lambda);
        let mut slab = whole(&mut self.slab);
        let mut stack = whole(&mut self.stack);
        let m1t = whole(&mut self.m1t);
        let factor = whole(&mut self.factor);
        let mut sq_a = whole(&mut self.sq_a);
        let mut sq_b = whole(&mut self.sq_b);
        let mut products = whole(&mut self.products);
        let records = &mut self.records;
        let metric_of = Metric {
            factor: part(&factor, 0, q * q),
            m1t: part(&m1t, 0, 3 * q * q),
            functions,
            q,
        };
        manager.transform_derivative(
            dims,
            Bases::new(bases.0, bases.1),
            held,
            records,
            0..atoms,
            (c, m),
            (c, m),
            m1,
            (&mut slab, most),
            |gpu, run, w| {
                for j in 0..3 * run.len() {
                    let at = 3 * run.start + j;
                    let w_y = part(&w, j * qmm, qmm);
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        mi,
                        mi,
                        qmi,
                        1.0,
                        &lambda,
                        qmi,
                        &w_y,
                        qmi,
                        1.0,
                        &mut part_mut(&mut stack, at * mm, mm),
                        mi,
                    )?;
                    gpu.gemm(
                        OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &w_y, qi, 0.0, &mut sq_a, qi,
                    )?;
                    metric_of.against_mu(
                        gpu,
                        &mut sq_a,
                        &mut sq_b,
                        &mut part_mut(&mut products, (nx + at) * nx, nx),
                    )?;
                }
                Ok(())
            },
        )?;
        Ok(())
    }

    /// Step 5: ⟨τ^x, N^y⟩, V^y into the stack and ⟨τ^x, V^y⟩, then ⟨τ^x, sym(X) τ^y⟩.
    pub(super) fn tau_grams(&mut self, gpu: &GpuResources, call: &Call<'_>) -> Status {
        let Extents {
            m,
            q,
            mm,
            nx,
            mi,
            qi,
            nxi,
            mmi,
            qmi,
            ..
        } = call.at;
        let b = whole(&mut self.b);
        let lambda = whole(&mut self.lambda);
        let mut y = whole(&mut self.y);
        let tau = whole(&mut self.tau);
        let mut stack = whole(&mut self.stack);
        let h_mo = whole(&mut self.h_mo);
        let x_sym = whole(&mut self.x_sym);
        let h_bar = whole(&mut self.h_bar);
        let mut work = whole(&mut self.work);
        let mut products = whole(&mut self.products);
        let gram = |gpu: &GpuResources,
                    stack: &PartMut<'_, f64>,
                    products: &mut PartMut<'_, f64>,
                    at: usize|
         -> Status {
            gpu.gemm(
                OP_T,
                OP_N,
                nxi,
                nxi,
                mmi,
                1.0,
                &tau,
                mmi,
                stack,
                mmi,
                0.0,
                &mut part_mut(products, at * nx * nx, nx * nx),
                nxi,
            )
        };
        gram(gpu, &stack, &mut products, 0)?;
        for at in 0..nx {
            let tau_y = part(&tau, at * mm, mm);
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                qi,
                mi,
                mi,
                1.0,
                &b,
                qi,
                as_i64(q * m)?,
                &tau_y,
                mi,
                0,
                0.0,
                &mut y,
                qi,
                as_i64(q * m)?,
                mi,
            )?;
            let mut v_y = part_mut(&mut stack, at * mm, mm);
            gpu.gemm(
                OP_T, OP_N, mi, mi, qmi, 1.0, &lambda, qmi, &y, qmi, 0.0, &mut v_y, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &tau_y, mi, &h_mo, mi, 0.0, &mut work, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &work, mi, 1.0, &mut v_y, mi,
            )?;
        }
        gram(gpu, &stack, &mut products, 2)?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            as_i32(m * nx)?,
            mi,
            1.0,
            &x_sym,
            mi,
            &tau,
            mi,
            0.0,
            &mut stack,
            mi,
        )?;
        gram(gpu, &stack, &mut products, 3)?;
        Ok(())
    }

    /// Step 6: the AO forms C h̄ Cᵀ, −½ C sym(X) Cᵀ and −½ L⁻ᵀ sym(G) L⁻¹, down.
    pub(super) fn ao_forms(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        into: &mut Skeleton<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Extents {
            q, n2, ni, mi, qi, ..
        } = call.at;
        let Call { c, .. } = *call;
        let factor = whole(&mut self.factor);
        let g = whole(&mut self.g);
        let mut sq_a = whole(&mut self.sq_a);
        let x_sym = whole(&mut self.x_sym);
        let h_bar = whole(&mut self.h_bar);
        let mut half = whole(&mut self.half);
        let mut d_ao = whole(&mut self.d_ao);
        let mut w_ao = whole(&mut self.w_ao);
        for (from, alpha, to) in [(&h_bar, 1.0, &mut d_ao), (&x_sym, -0.5, &mut w_ao)] {
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, alpha, &c, ni, from, mi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 0.0, to, ni)?;
        }
        io = turn_read!(gpu.stream().download(io, &d_ao)?)?;
        into.density.copy_from_slice(&io[..n2]);
        io = turn_read!(gpu.stream().download(io, &w_ao)?)?;
        into.weight.copy_from_slice(&io[..n2]);
        gpu.stream().copy_device(&mut sq_a, &g)?;
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, qi, -0.5, &factor, qi, &mut sq_a, qi,
        )?;
        fb_recipes::trsm(
            gpu, RIGHT, LOWER, OP_N, NON_UNIT, qi, qi, 1.0, &factor, qi, &mut sq_a, qi,
        )?;
        io = turn_read!(gpu.stream().download(io, &sq_a)?)?;
        into.w.copy_from_slice(&io[..q * q]);
        Ok(io)
    }

    /// Step 7: the explicit pass's store, L⁻ᵀ Λ, down into `io`.
    pub(super) fn store_down(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Extents { qi, mmi, .. } = call.at;
        let lambda = whole(&mut self.lambda);
        let mut y = whole(&mut self.y);
        let factor = whole(&mut self.factor);
        gpu.stream().copy_device(&mut y, &lambda)?;
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, mmi, 1.0, &factor, qi, &mut y, qi,
        )?;
        io = turn_read!(gpu.stream().download(io, &y)?)?;
        Ok(io)
    }

    /// Step 8: ⟨Λ, t^xy⟩ onto Φ, the explicit pass at the store in `io`.
    pub(super) fn explicit_pass(
        &mut self,
        call: &Call<'_>,
        held: &mut Held<'_>,
        into: &mut Skeleton<'_>,
        io: &PinnedScratch<'a, f64>,
    ) -> Status {
        let Extents { qmm, .. } = call.at;
        let Call {
            manager,
            dims,
            bases,
            c,
            ..
        } = *call;
        let pass = &mut self.pass;
        manager.hessian(
            dims,
            Bases::new(bases.0, bases.1),
            held,
            pass,
            &[],
            Store::new(&io[..qmm], c, c, 0.5),
            HessianInto {
                three_center: &mut *into.phi,
                exchange: None,
                gradient: None,
                cross: None,
                localized: None,
            },
        )?;
        Ok(())
    }

    /// Step 9: the Gram matrices down and onto Φ, and the copies' host end home.
    pub(super) fn grams_down(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        into: &mut Skeleton<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Status {
        let Extents { nx, .. } = call.at;
        let products = whole(&mut self.products);
        let h_io = &mut self.h_io;
        io = turn_read!(gpu.stream().download(io, &products)?)?;
        let block = |k: usize, x: usize, y: usize| io[(k * nx + y) * nx + x];
        for x in 0..nx {
            for y in 0..nx {
                into.phi[x * nx + y] += block(4, x, y)
                    + 3.0 * block(3, x, y)
                    + block(1, x, y)
                    + block(1, y, x)
                    + 2.0 * (block(0, x, y) + block(0, y, x))
                    + block(2, x, y)
                    + block(2, y, x);
            }
        }
        *h_io = Some(io);
        Ok(())
    }
}
