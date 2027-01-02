//! The W pass: one walk of the derivative over the atoms, which pairs a
//! batch's Λ̇ with every coordinate's W and accumulates the next batch's W
//! (#5052's decision).

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, OP_N, OP_T, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::derivative;
use fb_mrpt::nevpt2::hessian::accumulate;

/// What a walk reads.
pub struct Source<'a> {
    pub manager: &'a EriManager,
    pub dims: &'a EriDims,
    pub basis: &'a BasisSet,
    pub aux: &'a BasisSet,
    /// S^x and h^x on the host, every Cartesian's AO block.
    pub ao: (&'a [f64], &'a [f64]),
    /// M¹ and C on gpu0.
    pub m1: Part<'a, f64>,
    pub c: Part<'a, f64>,
    pub n_mo: usize,
    pub n_atom: usize,
}

/// Q on gpu0: its rows, k of them over `n_x` Cartesians, Qᵀ column-major.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub q_t: Part<'a, f64>,
    pub n_x: usize,
}

impl Rows<'_> {
    /// The coordinates `run` of them alone.
    pub fn of(&self, run: Range<usize>) -> Part<'_, f64> {
        part(&self.q_t, run.start * self.n_x, run.len() * self.n_x)
    }

    pub fn k(&self) -> usize {
        self.q_t.len() / self.n_x
    }
}

/// The doubles a walk takes: an atom's h^x, τ^x and W^x.
#[must_use]
pub fn scratch_len(n_mo: usize, n_aux: usize) -> usize {
    3 * (2 + n_aux) * n_mo * n_mo
}

impl Source<'_> {
    /// The atom's h^x, τ^x and W^x, each of its three Cartesians, into the
    /// head of `run`.
    ///
    /// # Errors
    /// [`derivative::Tenants::integrals`]'.
    pub fn atom<D: DeviceSliceMut<f64>>(
        &self,
        held: &mut Held<'_>,
        walk: &mut derivative::Tenants<'_>,
        atom: usize,
        run: &mut D,
    ) -> Status {
        let (m2, n2) = (self.n_mo.pow(2), self.dims.n_ao.pow(2));
        let block = 3 * atom * n2..3 * (atom + 1) * n2;
        let (mut h, mut rest) = split_at_mut(run, 3 * m2);
        let (mut tau, mut w) = split_at_mut(&mut rest, 3 * m2);
        walk.integrals(
            self.manager,
            (self.dims, (self.basis, self.aux)),
            held,
            atom..atom + 1,
            (&self.ao.0[block.clone()], &self.ao.1[block]),
            self.m1,
            self.c,
            (
                &mut h,
                &mut tau,
                &mut part_mut(&mut w, 0, 3 * self.dims.n_aux * m2),
            ),
        )
    }

    /// One walk over every atom. `pairing += Q ⟨W^x, Λ̇_j⟩`, `k × b`
    /// column-major, for the `b` directions of `lambda`; and into `next`'s
    /// slab, zeroed first, `W_J = Σ_x Q_Jx W^x` of its coordinates J, where
    /// there is a next batch. `run` holds [`scratch_len`].
    ///
    /// # Errors
    /// [`Self::atom`]'s, a gemm's or the zero's.
    pub fn pass<D: DeviceSliceMut<f64>>(
        &self,
        held: &mut Held<'_>,
        walk: &mut derivative::Tenants<'_>,
        q: Rows<'_>,
        (lambda, pairing): (Part<'_, f64>, &mut impl DeviceSliceMut<f64>),
        mut next: Option<(Range<usize>, &mut impl DeviceSliceMut<f64>)>,
        run: &mut D,
    ) -> Status {
        let m2 = self.n_mo.pow(2);
        let bq = self.dims.n_aux * m2;
        let narrow = |n: usize| i32::try_from(n).expect("a 32-bit extent");
        let b = lambda.len() / bq;
        let (bqi, ki, xi, bi) = (narrow(bq), narrow(q.k()), narrow(q.n_x), narrow(b));
        if let Some((_, slab)) = &mut next {
            held.gpu(0).stream().zero(*slab)?;
        }
        // A run's rows in Cartesians sit past its integrals.
        let (mut run, mut cartesian) = split_at_mut(run, scratch_len(self.n_mo, self.dims.n_aux));
        for atom in 0..self.n_atom {
            self.atom(held, walk, atom, &mut run)?;
            let gpu = held.gpu(0);
            let w = part(&run, 6 * m2, 3 * bq);
            gpu.gemm(
                OP_T,
                OP_N,
                3,
                bi,
                bqi,
                1.0,
                &w,
                bqi,
                &lambda,
                bqi,
                0.0,
                &mut cartesian,
                3,
            )?;
            // Q's columns of this atom: Qᵀ's rows from 3 atom.
            let at = 3 * atom;
            let q_x = part(&q.q_t, at, (q.k() - 1) * q.n_x + 3);
            gpu.gemm(
                OP_T, OP_N, ki, bi, 3, 1.0, &q_x, xi, &cartesian, 3, 1.0, pairing, ki,
            )?;
            if let Some((j, slab)) = &mut next {
                accumulate(gpu, (q.of(j.clone()), q.n_x), (at, 3), (w, bq), *slab)?;
            }
        }
        Ok(())
    }
}
