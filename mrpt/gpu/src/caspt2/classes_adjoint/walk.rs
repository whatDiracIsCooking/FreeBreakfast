//! V's reverse: each batch's slabs and one-body rows against the bar on its
//! rows, onto Λ, F^I, S̄ and S̄₁.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut,
    blas_extent, part, part_mut, split_at_mut,
};
use fb_recipes::Parity;
use fb_recipes::einsum::{Block, permute};

use super::super::Inputs;
use super::super::classes::{rows_block, rows_of};
use super::super::solve::up;
use super::{BASIS, tuples_of};
use crate::class::{
    Class, n1, one_body, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::class_solve::Walk;
use crate::class_solve::adjoint::{Basis, matrix_bars};
use crate::integrals::{LambdaTarget, slab, slab_adjoint};
use crate::intermediates::adjoint::swapped;
use crate::intermediates::einsum;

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

    /// V's bars: each batch's slabs x and one-body rows h1 against the
    /// rows' bar z, x̄ onto `lambda`, h̄1 onto F^I's bar `inactive`, and
    /// `S̄ = Σ_t x_t z_tᵀ Uᵀ` and `S̄₁ = Σ_t h1_t z_tᵀ Uᵀ` into `at`'s,
    /// unsymmetrized, over `basis`' U and `at`'s raw S and S₁.
    #[track_caller]
    pub(super) fn linear<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        at: &mut Linear<'_>,
        inactive: &mut PartMut<'_, f64>,
        mut lambda: impl LambdaTarget,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, c) = (self.gpu, self.class, self.inputs.space.counts);
        let (d, extent) = sizes(class, &c);
        let n1 = n1(class, c.act);
        let m = at.basis.len() / d;
        let (di, mi) = (blas_extent(BASIS, d)?, blas_extent(BASIS, m)?);
        walk.put(&mut at.u, at.basis.iter().copied())?;
        // T = Sᵀ U, S symmetrized as the solve's or a transition's as it
        // is, row-major d × m, and t1 = S₁ᵀ U, row-major n1 × m.
        let (u, to) = (&at.u, &mut at.t);
        if at.transition.is_some() {
            gpu.gemm(OP_T, OP_T, mi, di, di, 1.0, u, di, &at.s, di, 0.0, to, mi)?;
        } else {
            fb_recipes::symmetrize(gpu, d, (0.5, Parity::Symmetric), &at.s, &mut at.s_bar)?;
            gpu.gemm(
                OP_T, OP_N, mi, di, di, 1.0, u, di, &at.s_bar, di, 0.0, to, mi,
            )?;
        }
        if n1 > 0 {
            let (ni, to) = (blas_extent(BASIS, n1)?, &mut at.t1);
            gpu.gemm(OP_T, OP_T, mi, ni, di, 1.0, u, di, &at.s1, ni, 0.0, to, mi)?;
        }
        for bar in [&mut at.t_bar, &mut at.t1_bar, &mut at.rows_bar] {
            gpu.stream().zero(bar)?;
        }
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + self.step).min(extent);
            self.batch(walk, at, b0..b1, m, &mut lambda, scratch)?;
            b0 = b1;
        }
        if n1 > 0 {
            let (onto, dims) = rows_of(class, &self.inputs.space);
            let from = (&at.rows_bar, &Block::whole(&dims));
            permute(gpu, 1.0, from, 1.0, (inactive, &onto))?;
        }
        let u = part(&at.u, 0, d * m);
        let bars = [&at.t_bar, &at.t1_bar].map(|p| part(p, 0, p.len()));
        let basis = Basis { u, d, m, n1 };
        matrix_bars(
            gpu,
            class,
            basis,
            bars[0],
            bars[1],
            &mut at.s_bar,
            &mut at.s1_bar,
        )
    }

    /// The batch `range` of [`Reverse::linear`]: T̄, t̄1, h̄1 and Λ's.
    #[track_caller]
    fn batch<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        at: &mut Linear<'_>,
        range: Range<usize>,
        m: usize,
        lambda: &mut impl LambdaTarget,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, c) = (self.gpu, self.class, self.inputs.space.counts);
        let (blocks, delta) = (&self.inputs.blocks, walk.inputs.delta);
        let (n, nb) = (c.act, range.len());
        let (first, count) = (
            tuples(class, &c, range.start) * m,
            tuples(class, &c, nb) * m,
        );
        let out = y_dims(class, &c, nb, m);
        let (mut z, mut rest) = split_at_mut(scratch, count);
        walk.put(&mut z, self.rows[first..first + count].iter().copied())?;
        let z = (part(&z, 0, count), &out[..]);
        let forward = usize::from(at.transition.is_some()) * count;
        let (mut y, mut rest) = split_at_mut(&mut rest, forward);
        gpu.stream().zero(&mut y)?;
        let row = rows_block(class, &c, range.start, nb);
        let row_dims = row.dims().to_vec();
        let row_len = one_body(class).map_or(0, |_| row_dims.iter().product());
        let (mut h1, mut rest) = split_at_mut(&mut rest, row_len);
        let (mut h1_bar, mut rest) = split_at_mut(&mut rest, row_len);
        if let Some(spec) = one_body(class) {
            let (whole, td) = (Block::whole(&row_dims), t1_dims(class, n, m));
            permute(gpu, 1.0, (&at.h1, &row), 0.0, (&mut h1, &whole))?;
            let ops = [z, (part(&h1, 0, row_len), &row_dims[..])];
            let to = (&mut at.t1_bar, &td[..]);
            einsum(gpu, &swapped(spec, 1)?, &ops, None, 1.0, to, &mut rest)?;
            gpu.stream().zero(&mut h1_bar)?;
            let ops = [z, (part(&at.t1, 0, at.t1.len()), &td[..])];
            let to = (&mut h1_bar, &row_dims[..]);
            einsum(gpu, &swapped(spec, 0)?, &ops, None, 1.0, to, &mut rest)?;
            permute(gpu, 1.0, (&h1_bar, &whole), 1.0, (&mut at.rows_bar, &row))?;
            if forward > 0 {
                let ops = [
                    (part(&h1, 0, row_len), &row_dims[..]),
                    (part(&at.t1, 0, at.t1.len()), &td[..]),
                ];
                einsum(gpu, spec, &ops, None, 1.0, (&mut y, &out), &mut rest)?;
            }
        }
        // The y share 0 alone: Srsi's exchange rows are the partners',
        // already in z.
        let td = t_dims(class, n, m);
        let t_len: usize = td.iter().product();
        for &(block, spec, _, second) in walked(class).iter().filter(|w| w.2 == 0) {
            let dims = slab_dims(block, &c, nb);
            let len = dims.iter().product();
            let (mut x, mut rest) = split_at_mut(&mut rest, len);
            let (mut x_bar, mut work) = split_at_mut(&mut rest, len);
            slab(gpu, &c, blocks, block, range.clone(), &mut x, &mut work)?;
            let ops = [z, (part(&x, 0, len), &dims[..])];
            let mut t_bar = part_mut(&mut at.t_bar, second * t_len, t_len);
            let to = (&mut t_bar, &td[..]);
            einsum(gpu, &swapped(spec, 1)?, &ops, None, 1.0, to, &mut work)?;
            gpu.stream().zero(&mut x_bar)?;
            let ops = [z, (part(&at.t, second * t_len, t_len), &td[..])];
            let to = (&mut x_bar, &dims[..]);
            einsum(gpu, &swapped(spec, 0)?, &ops, None, 1.0, to, &mut work)?;
            if forward > 0 {
                let ops = [
                    (part(&x, 0, len), &dims[..]),
                    (part(&at.t, second * t_len, t_len), &td[..]),
                ];
                einsum(gpu, spec, &ops, None, 1.0, (&mut y, &out), &mut work)?;
            }
            if class == Class::Sr {
                // h1 holds −Σ_b (rb|bc), the slab's diagonal over (a, b).
                let ops = [
                    (delta, &[n, n][..]),
                    (part(&h1_bar, 0, row_len), &row_dims[..]),
                ];
                let to = (&mut x_bar, &dims[..]);
                einsum(gpu, SR_DIAGONAL, &ops, None, -1.0, to, &mut work)?;
            }
            slab_adjoint(
                gpu,
                &c,
                blocks,
                block,
                range.clone(),
                &x_bar,
                &mut *lambda,
                &mut work,
            )?;
        }
        if let Some(rows) = &mut at.transition {
            let to = &mut rows[first..first + count];
            walk.read(&y, |y| to.copy_from_slice(y))?;
        }
        Ok(())
    }
}

/// Sr's one-body exchange's bar onto its slab `[r, a, b, c] = (rb|ac)`.
pub(super) const SR_DIAGONAL: &str = "ab,rc->rabc";

/// What [`Reverse::linear`] reads and fills, over a class's d functions,
/// `m` modes and n1 one-body ones.
pub(super) struct Linear<'a> {
    /// U on the host, `d × m` column-major.
    pub(super) basis: &'a [f64],
    /// S and S₁ as they are built, row-major.
    pub(super) s: Part<'a, f64>,
    pub(super) s1: Part<'a, f64>,
    /// The one-body rows, the forward's.
    pub(super) h1: Part<'a, f64>,
    /// U, T and T̄, `d m` each, and S̄, `d²`.
    pub(super) u: PartMut<'a, f64>,
    pub(super) t: PartMut<'a, f64>,
    pub(super) t_bar: PartMut<'a, f64>,
    pub(super) s_bar: PartMut<'a, f64>,
    /// t1 and t̄1, `n1 m` each, S̄₁, `d n1`, and h1's bar.
    pub(super) t1: PartMut<'a, f64>,
    pub(super) t1_bar: PartMut<'a, f64>,
    pub(super) s1_bar: PartMut<'a, f64>,
    pub(super) rows_bar: PartMut<'a, f64>,
    /// Of a transition, whose S is read as it is built: where PC's walk's
    /// rows y of V itself are written, laid as the bar's.
    pub(super) transition: Option<&'a mut [f64]>,
}
