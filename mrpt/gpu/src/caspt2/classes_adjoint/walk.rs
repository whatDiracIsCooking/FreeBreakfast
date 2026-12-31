//! V's reverse: each batch's slab against the bar on its rows, onto Λ and
//! S̄.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, blas_extent, part,
    part_mut, split_at_mut,
};
use fb_recipes::Parity;

use super::super::solve::up;
use super::super::{Inputs, Solved};
use super::{BASIS, tuples_of};
use crate::class::{Class, sizes, slab_dims, t_dims, tuples, walked, y_dims};
use crate::integrals::{LambdaTarget, slab, slab_adjoint};
use crate::intermediates::einsum;
use crate::nevpt2::pc::Walk;
use crate::nevpt2::pc_adjoint::{Basis, matrix_bars, swapped};

/// V's reverse, over the state's slabs.
pub(super) struct Reverse<'a, 'i> {
    pub(super) gpu: &'a GpuResources,
    pub(super) inputs: &'a Inputs<'i>,
    pub(super) class: Class,
    /// The batch of the class's batch axis.
    pub(super) step: usize,
    /// The bar on PC's walk's rows, `m` a tuple.
    pub(super) rows: Vec<f64>,
}

impl Reverse<'_, '_> {
    /// Sijrs's slab bars, its rows' bars themselves, onto `lambda`.
    #[track_caller]
    pub(super) fn sijrs<H>(
        &self,
        mut lambda: impl LambdaTarget,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (c, blocks) = (self.inputs.space.counts, &self.inputs.blocks);
        let (block, ..) = walked(self.class)[0];
        let one = tuples_of(self.class, &c, 1);
        for (k, rows) in self.rows.chunks(self.step * one).enumerate() {
            let (mut bar, mut work) = split_at_mut(scratch, rows.len());
            up(self.gpu, host, &mut bar, rows)?;
            let from = k * self.step;
            let range = from..from + rows.len() / one;
            slab_adjoint(
                self.gpu,
                &c,
                blocks,
                block,
                range,
                &bar,
                &mut lambda,
                &mut work,
            )?;
        }
        Ok(())
    }

    /// V's bars: each batch's slab x against the rows' bar z, x̄ onto
    /// `lambda`, and `S̄ = Σ_t x_t z_tᵀ Uᵀ` into `s_bar`, unsymmetrized,
    /// over the class's `basis` and its raw S; `tenants` U's place, which
    /// it fills, T's, T̄'s and `s_bar`, `d²` each.
    #[track_caller]
    pub(super) fn linear<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        basis: &Solved,
        s: Part<'_, f64>,
        tenants: [&mut PartMut<'_, f64>; 4],
        mut lambda: impl LambdaTarget,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, c) = (self.gpu, self.class, self.inputs.space.counts);
        let blocks = &self.inputs.blocks;
        let (n, (d, extent)) = (c.act, sizes(class, &c));
        let m = basis.u.len() / d;
        let (di, mi) = (blas_extent(BASIS, d)?, blas_extent(BASIS, m)?);
        let [u, t, t_bar, s_bar] = tenants;
        let (mut u, mut t) = (part_mut(u, 0, d * m), part_mut(t, 0, d * m));
        let mut t_bar = part_mut(t_bar, 0, d * m);
        walk.put(&mut u, basis.u.iter().copied())?;
        // T = Sᵀ U, S symmetrized as the solve's, row-major d × m.
        fb_recipes::symmetrize(gpu, d, (0.5, Parity::Symmetric), &s, s_bar)?;
        gpu.gemm(
            OP_T, OP_N, mi, di, di, 1.0, &u, di, &*s_bar, di, 0.0, &mut t, mi,
        )?;
        gpu.stream().zero(&mut t_bar)?;
        // A paired class's own rows are its first slab's; Srsi's exchange
        // rows are the partners', already in z.
        let (block, spec, ..) = walked(class)[0];
        let (onto_x, onto_t) = (swapped(spec, 0)?, swapped(spec, 1)?);
        let td = t_dims(class, n, m);
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + self.step).min(extent);
            let (first, count) = (tuples(class, &c, b0) * m, tuples(class, &c, b1 - b0) * m);
            let (dims, out) = (slab_dims(block, &c, b1 - b0), y_dims(class, &c, b1 - b0, m));
            let len = dims.iter().product();
            let (mut z, mut rest) = split_at_mut(scratch, count);
            let (mut x, mut rest) = split_at_mut(&mut rest, len);
            let (mut x_bar, mut work) = split_at_mut(&mut rest, len);
            walk.put(&mut z, self.rows[first..first + count].iter().copied())?;
            slab(gpu, &c, blocks, block, b0..b1, &mut x, &mut work)?;
            let z = (part(&z, 0, count), &out[..]);
            let ops = [z, (part(&x, 0, len), &dims[..])];
            einsum(gpu, &onto_t, &ops, None, 1.0, (&mut t_bar, &td), &mut work)?;
            gpu.stream().zero(&mut x_bar)?;
            let ops = [z, (part(&t, 0, d * m), &td[..])];
            einsum(
                gpu,
                &onto_x,
                &ops,
                None,
                1.0,
                (&mut x_bar, &dims),
                &mut work,
            )?;
            slab_adjoint(
                gpu,
                &c,
                blocks,
                block,
                b0..b1,
                &x_bar,
                &mut lambda,
                &mut work,
            )?;
            b0 = b1;
        }
        let (none, mut no_one) = (part(&t_bar, 0, 0), part_mut(scratch, 0, 0));
        let u = part(&u, 0, d * m);
        let basis = Basis { u, d, m, n1: 0 };
        matrix_bars(
            gpu,
            class,
            basis,
            part(&t_bar, 0, d * m),
            none,
            s_bar,
            &mut no_one,
        )
    }
}
