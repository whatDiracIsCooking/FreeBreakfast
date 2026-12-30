//! Closes the build: the orderings, everything down to the host, the manager's two passes
//! and the host's sums.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, LEFT, LOWER, NON_UNIT, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Bases, CubicInto, Store, sum_splits};
use fb_integrals_host::df_metric_hessian::metric_second_into;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use super::super::{HostWork, Tenants};
use super::{Call, Extents, between_factor, down, host_cubics, to_ao};
use crate::gradient::whole;
use crate::{OP_N, OP_T, as_i32};

impl<'a> Tenants<'a> {
    /// Step 6: the orderings' (5/2) ⟨μ^z, Gs μ^x μ^y⟩ and (5/2) ⟨τ^z, Xs τ^x τ^y⟩ into their
    /// accumulator.
    pub(super) fn orderings(&mut self, gpu: &GpuResources, call: &Call<'_>) -> Status {
        let Extents { nx, .. } = call.at;
        let mut perm = whole(&mut self.perm);
        gpu.stream().zero(&mut perm)?;
        for x in 0..nx {
            self.mu_orderings(gpu, call, x)?;
            self.tau_orderings(gpu, call, x)?;
        }
        Ok(())
    }

    /// (5/2) ⟨μ^z, Gs μ^x μ^y⟩ for every y into block x of the orderings' accumulator.
    fn mu_orderings(&mut self, gpu: &GpuResources, call: &Call<'_>, x: usize) -> Status {
        let Extents {
            nx,
            q2,
            nxx,
            qi,
            nxi,
            q2i,
            ..
        } = call.at;
        let mu = whole(&mut self.mu);
        let gs = whole(&mut self.gs);
        let mut sq_a = whole(&mut self.sq_a);
        let mut sq_b = whole(&mut self.sq_b);
        let mut perm = whole(&mut self.perm);
        let mut block = part_mut(&mut perm, x * nxx, nxx);
        gpu.gemm(
            OP_N,
            OP_N,
            qi,
            qi,
            qi,
            1.0,
            &gs,
            qi,
            &part(&mu, x * q2, q2),
            qi,
            0.0,
            &mut sq_a,
            qi,
        )?;
        for y in 0..nx {
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                qi,
                qi,
                1.0,
                &sq_a,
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
                2.5,
                &mu,
                q2i,
                &sq_b,
                0.0,
                &mut part_mut(&mut block, y * nx, nx),
            )?;
        }
        Ok(())
    }

    /// (5/2) ⟨τ^z, Xs τ^x τ^y⟩ onto block x of the orderings' accumulator.
    fn tau_orderings(&mut self, gpu: &GpuResources, call: &Call<'_>, x: usize) -> Status {
        let Extents {
            m,
            mm,
            nx,
            nxx,
            mi,
            nxi,
            mmi,
            ..
        } = call.at;
        let tau = whole(&mut self.tau);
        let mut sa = whole(&mut self.sa);
        let xs = whole(&mut self.xs);
        let mut wk = whole(&mut self.wk);
        let mut perm = whole(&mut self.perm);
        let mut block = part_mut(&mut perm, x * nxx, nxx);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &xs,
            mi,
            &part(&tau, x * mm, mm),
            mi,
            0.0,
            &mut wk,
            mi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            as_i32(m * nx)?,
            mi,
            1.0,
            &wk,
            mi,
            &tau,
            mi,
            0.0,
            &mut sa,
            mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, nxi, nxi, mmi, 2.5, &tau, mmi, &sa, mmi, 1.0, &mut block, nxi,
        )?;
        Ok(())
    }

    /// Step 7: the accumulators, the AO forms and the metric weights down, then the single
    /// tensor's forms and the cubic's store L⁻ᵀ Λ.
    pub(super) fn everything_down(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        host: &mut HostWork<'_>,
        io: PinnedScratch<'a, f64>,
    ) -> Status {
        let Extents {
            n,
            m,
            q,
            mi,
            qi,
            mmi,
            ..
        } = call.at;
        let Call { c, .. } = *call;
        let lambda = whole(&mut self.lambda);
        let mut yb = whole(&mut self.yb);
        let ao_d = whole(&mut self.ao_d);
        let ao_w = whole(&mut self.ao_w);
        let q_w = whole(&mut self.q_w);
        let factor = whole(&mut self.factor);
        let gs = whole(&mut self.gs);
        let mut sq_a = whole(&mut self.sq_a);
        let h_bar = whole(&mut self.h_bar);
        let xs = whole(&mut self.xs);
        let mut wk = whole(&mut self.wk);
        let mut half = whole(&mut self.half);
        let mut ao_dev = whole(&mut self.ao);
        let split = whole(&mut self.split);
        let perm = whole(&mut self.perm);
        let h_io = &mut self.h_io;
        let split_host = &mut *host.split;
        let perm_host = &mut *host.perm;
        let densities = &mut *host.densities;
        let weights = &mut *host.weights;
        let metric_weights = &mut *host.metric_weights;
        let density = &mut *host.density;
        let weight = &mut *host.weight;
        let w0 = &mut *host.w0;
        let store = &mut *host.store;
        let mut io = down(gpu, io, &split, split_host)?;
        io = down(gpu, io, &perm, perm_host)?;
        io = down(gpu, io, &ao_d, densities)?;
        io = down(gpu, io, &ao_w, weights)?;
        io = down(gpu, io, &q_w, metric_weights)?;
        to_ao(gpu, n, m, &c, &h_bar, &mut half, &mut ao_dev)?;
        io = down(gpu, io, &ao_dev, density)?;
        gpu.geam(OP_N, OP_N, mi, mi, -0.5, &xs, mi, 0.0, &xs, mi, &mut wk, mi)?;
        to_ao(gpu, n, m, &c, &wk, &mut half, &mut ao_dev)?;
        io = down(gpu, io, &ao_dev, weight)?;
        gpu.stream().copy_device(&mut sq_a, &gs)?;
        between_factor(gpu, q, &factor, -0.5, &mut sq_a)?;
        io = down(gpu, io, &sq_a, w0)?;
        gpu.stream().copy_device(&mut yb, &lambda)?;
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, mmi, 1.0, &factor, qi, &mut yb, qi,
        )?;
        io = down(gpu, io, &yb, store)?;
        gpu.stream().zero(&mut ao_dev)?;
        *h_io = Some(io);
        Ok(())
    }

    /// Step 8: ⟨Λ, U^xyz⟩ at one zero Coulomb pair, and the pairs' Hessian pass over the run of
    /// stores.
    pub(super) fn passes(
        &mut self,
        call: &Call<'_>,
        held: &mut Held<'_>,
        host: &mut HostWork<'_>,
        into: &mut [f64],
    ) -> Status {
        let Extents { n2, qmm, nx, .. } = call.at;
        let Call {
            manager,
            dims,
            bases,
            c,
            ..
        } = *call;
        let ao_dev = whole(&mut self.ao);
        let hessian = &mut self.hessian;
        let cubic = &mut self.cubic;
        let zero = &mut *host.zero;
        let store = &mut *host.store;
        let stores = &mut *host.stores;
        let pairs = &mut *host.pairs;
        zero.fill(0.0);
        manager.cubic(
            dims,
            Bases::new(bases.0, bases.1),
            held,
            cubic,
            &[(&*zero, part(&ao_dev, 0, n2))],
            Store::new(&*store, c, c, 0.5),
            CubicInto {
                three_center: &mut *into,
                exchange: None,
                hessian: None,
            },
        )?;
        let stores = &*stores;
        let run: Vec<_> = (0..nx)
            .map(|z| {
                (
                    Store::new(&stores[z * qmm..(z + 1) * qmm], c, c, 0.5),
                    &[][..],
                )
            })
            .collect();
        manager.hessian_run(
            dims,
            Bases::new(bases.0, bases.1),
            held,
            hessian,
            &run,
            (&mut *pairs, None),
        )?;
        Ok(())
    }
}

/// Step 9, on the host: the single tensor's integrals, every single z's pair integrals onto the
/// split accumulator, summed over the splits, and the orderings' six.
pub(super) fn host_sums(call: &Call<'_>, host: &mut HostWork<'_>, into: &mut [f64]) {
    let Extents { n2, nx, nxx, .. } = call.at;
    let Call {
        bases, molecule, ..
    } = *call;
    let density = &mut *host.density;
    let weight = &mut *host.weight;
    let w0 = &mut *host.w0;
    let cubic_work = &mut *host.work;
    let metric_weights = &mut *host.metric_weights;
    let metric_pairs = &mut *host.metric_pairs;
    let split_host = &mut *host.split;
    let densities = &mut *host.densities;
    let weights = &mut *host.weights;
    let pairs = &mut *host.pairs;
    let perm_host = &mut *host.perm;
    host_cubics(call, &*density, &*weight, &*w0, cubic_work, into);
    let charges = point_charges(molecule);
    metric_second_into(bases.1, metric_weights, metric_pairs);
    let t = split_host;
    for z in 0..nx {
        let d_z = &densities[z * n2..(z + 1) * n2];
        let terms = [
            kinetic_hessian(bases.0, d_z),
            potential_en_hessian(bases.0, &charges, d_z),
            overlap_hessian(bases.0, &weights[z * n2..(z + 1) * n2]),
        ];
        let block = &mut t[z * nxx..(z + 1) * nxx];
        for (at, v) in block.iter_mut().enumerate() {
            *v += pairs[z * nxx + at]
                + metric_pairs[z * nxx + at]
                + terms.iter().map(|t| t[at]).sum::<f64>();
        }
        fb_core::primitives::symmetrize(block, nx);
    }
    sum_splits(nx, t);
    let at = |a: usize, b: usize, c: usize| (a * nx + b) * nx + c;
    for x in 0..nx {
        for y in 0..nx {
            for z in 0..nx {
                let orderings = perm_host[at(x, y, z)]
                    + perm_host[at(x, z, y)]
                    + perm_host[at(y, x, z)]
                    + perm_host[at(y, z, x)]
                    + perm_host[at(z, x, y)]
                    + perm_host[at(z, y, x)];
                into[at(x, y, z)] += t[at(x, y, z)] + orderings;
            }
        }
    }
}
