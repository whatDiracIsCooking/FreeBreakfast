//! Builds Φ_xyz in the layout's tenants: the stacks on gpu0, the manager's walk and passes,
//! and the host's sums, in the order of the parent's table.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, LEFT, LOWER, NON_UNIT, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Bases, EriDims, EriManager};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;
use fb_recipes::Parity;

use self::sums::host_sums;
#[cfg(doc)]
use super::Spans;
use super::{GPU0, Shape, Tenants};
use crate::gradient::{MoAdjoint, whole};
use crate::hessian_explicit::atom_functions;
use crate::{OP_N, OP_T, RIGHT, as_i32, as_i64, home};

mod singles;
mod sums;

/// `out = C A Cᵀ` for the `m × m` A at C, `n × m`, through `half`.
// Not `fb_recipes::congruence`: it takes `C A` first, the recipe `A Cᵀ`.
fn to_ao(
    gpu: &GpuResources,
    n: usize,
    m: usize,
    c: &Part<'_, f64>,
    a: &impl DeviceSlice<f64>,
    half: &mut PartMut<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (ni, mi) = (as_i32(n)?, as_i32(m)?);
    gpu.gemm(OP_N, OP_N, ni, mi, mi, 1.0, c, ni, a, mi, 0.0, half, ni)?;
    gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, half, ni, c, ni, 0.0, out, ni)
}

/// `out = α (t X_Q)_Q + β out` over every aux index, X in
/// [`EriManager::transform`]'s layout (`n_aux × n_mo × n_mo`) and t
/// `n_mo × n_mo` symmetric: one strided-batched gemm over the second
/// orbital index.
fn left_times(
    gpu: &GpuResources,
    of: Stack,
    t: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    alpha: f64,
    beta: f64,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let Stack { q, m } = of;
    let (qi, mi, qm) = (as_i32(q)?, as_i32(m)?, as_i64(q * m)?);
    gpu.gemm_strided_batched(
        OP_N, OP_T, qi, mi, mi, alpha, x, qi, qm, t, mi, 0, beta, out, qi, qm, mi,
    )
}

/// `out = α Σ_Q A_Q X_Q + β out`, `n_mo × n_mo`, for A and X in
/// [`EriManager::transform`]'s layout, each A_Q symmetric.
fn pair_sum(
    gpu: &GpuResources,
    of: Stack,
    a: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    alpha: f64,
    beta: f64,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let Stack { q, m } = of;
    let (mi, qmi) = (as_i32(m)?, as_i32(q * m)?);
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, alpha, a, qmi, x, qmi, beta, out, mi,
    )
}

/// The metric's lower factor L, for `L⁻ᵀ A L⁻¹` in place, scaled by α.
fn between_factor(
    gpu: &GpuResources,
    q: usize,
    factor: &impl DeviceSlice<f64>,
    alpha: f64,
    a: &mut PartMut<'_, f64>,
) -> Status {
    let qi = as_i32(q)?;
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, qi, alpha, factor, qi, a, qi,
    )?;
    fb_recipes::trsm(
        gpu, RIGHT, LOWER, OP_N, NON_UNIT, qi, qi, 1.0, factor, qi, a, qi,
    )
}

/// The host's terms of the single tensor, each written into `work` then
/// added onto `into`: the kinetic and potential cubics at `density`, the
/// overlap cubic at `weight` and the metric cubic at `w`.
fn host_cubics(
    call: &Call<'_>,
    density: &[f64],
    weight: &[f64],
    w: &[f64],
    work: &mut [f64],
    into: &mut [f64],
) {
    let ((basis, aux), molecule) = (call.bases, call.molecule);
    let charges = point_charges(molecule);
    let mut add = |work: &[f64]| into.iter_mut().zip(work).for_each(|(t, v)| *t += v);
    kinetic_cubic_into(basis, density, work);
    add(work);
    potential_en_cubic_into(basis, &charges, density, work);
    add(work);
    overlap_cubic_into(basis, weight, work);
    add(work);
    metric_cubic_into(aux, w, work);
    add(work);
}

/// The head of `from`, `to`'s length of it, down into `to` through `io`,
/// and `io` back.
fn down<'a>(
    gpu: &GpuResources,
    io: PinnedScratch<'a, f64>,
    from: &impl DeviceSlice<f64>,
    to: &mut [f64],
) -> Result<PinnedScratch<'a, f64>> {
    let io = turn_read!(gpu.stream().download(io, from)?)?;
    to.copy_from_slice(&io[..to.len()]);
    Ok(io)
}

/// Holds the extents one `build` works at: `n_ao`, `n_mo`, `n_aux`, the atoms, their products
/// and the ones BLAS takes.
#[derive(Clone, Copy)]
struct Extents {
    n: usize,
    m: usize,
    q: usize,
    atoms: usize,
    n2: usize,
    mm: usize,
    qmm: usize,
    nx: usize,
    q2: usize,
    nxx: usize,
    mi: i32,
    qi: i32,
    nxi: i32,
    mmi: i32,
    q2i: i32,
    dims_qm: Stack,
}

/// Holds the extents of a stack in [`EriManager::transform`]'s layout: `n_aux` and `n_mo`.
#[derive(Clone, Copy)]
struct Stack {
    q: usize,
    m: usize,
}

/// Holds what every stage of one `build` reads: the manager and its bases, the orbitals, the
/// integrals, the fit, the caller's adjoint and the extents.
#[derive(Clone, Copy)]
struct Call<'c> {
    manager: &'c EriManager,
    dims: &'c EriDims,
    bases: (&'c BasisSet, &'c BasisSet),
    molecule: &'c Molecule,
    c: Part<'c, f64>,
    h: Part<'c, f64>,
    metric: Part<'c, f64>,
    m1: Part<'c, f64>,
    ao: (&'c [f64], &'c [f64]),
    adjoint: &'c MoAdjoint<'c>,
    at: Extents,
}

impl Tenants<'_> {
    /// Φ into `into` (the module's table), through the host `work`
    /// ([`Spans::host`]), at the orbitals `c`, `n_ao ×
    /// n_mo` on gpu0, and the caller's `adjoint`, on the host: h̄, Λ in
    /// [`EriManager::transform`]'s layout over (C, C) and X. `h` is the
    /// core Hamiltonian, `n_ao²` on gpu0; `metric` is the fit's metric
    /// `(P|Q)`, `n_aux²` on gpu0, factored here, and `m1` M¹ on gpu0, `3
    /// n_aux²` (`fb_integrals_host`'s `metric_derivative_into`); `ao` are
    /// S^x and h^x over every coordinate, `3 n_atom n_ao²` each, coordinate
    /// x the block at x (`hessian_shell`'s first derivatives).
    ///
    /// The tensor is `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`,
    /// `x = 3 A + k`, hartree/bohr³, symmetric in (x, y, z) to rounding.
    ///
    /// The manager is the SCF's, made at a least holding [`Spans::least`]'s; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, everything else on gpu0's stream; `bases` are the orbital
    /// and aux sets it was built for, on `molecule`'s atoms.
    ///
    /// # Errors
    /// `Unsupported` for a basis past the cubic kernels
    /// ([`EriManager::cubic_reach`]), before anything is enqueued; an
    /// enqueue's, a launch's or a read's failure, and the manager calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took
    /// the copies' host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.atoms, bases.0.natoms() as usize)
            && eq!(bases.1.natoms(), bases.0.natoms())
            && eq!(molecule.natoms(), bases.0.natoms()),
        "the tenants were laid out for this manager and its two bases on the molecule's atoms"
    )]
    #[debug_requires(
        fits_i32!((dims.n_aux * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!((3 * self.shape.atoms * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!(dims.n_aux.checked_mul(dims.n_aux))
            && fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_aux n_mo², 3 n_atom n_mo², n_aux² and n_ao² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.shape.m)
            && eq!(h.len(), dims.n_ao * dims.n_ao)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux),
        "C is n_ao × n_mo, h n_ao², the metric n_aux² and M¹ 3 n_aux²"
    )]
    #[debug_requires(
        eq!(ao.0.len(), 3 * self.shape.atoms * dims.n_ao * dims.n_ao) && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(adjoint.h_bar.len(), self.shape.m * self.shape.m)
            && eq!(adjoint.x.len(), self.shape.m * self.shape.m)
            && eq!(adjoint.lambda.1.len(), dims.n_aux * self.shape.m * self.shape.m),
        "h̄ and X are n_mo², Λ n_aux × n_mo × n_mo"
    )]
    #[debug_requires(
        adjoint.lambda.0.iter().all(Option::is_none),
        "Λ is on the host, no row of it on a device"
    )]
    #[debug_requires(
        eq!(into.len(), (3 * self.shape.atoms).pow(3))
            && eq!(work.len(), self.shape.host().iter().sum::<usize>()),
        "Φ is (3 n_atom)³ and the host work Spans::host's"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn build(
        &mut self,
        manager: &EriManager,
        (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
        held: &mut Held<'_>,
        c: Part<'_, f64>,
        h: Part<'_, f64>,
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        ao: (&[f64], &[f64]),
        adjoint: &MoAdjoint<'_>,
        (into, work): (&mut [f64], &mut [f64]),
    ) -> Status {
        EriManager::cubic_reach(dims)?;
        let Shape { n, m, q, atoms } = self.shape;
        let (n2, mm, qmm, nx) = (n * n, m * m, q * m * m, 3 * atoms);
        let (q2, nxx) = (q * q, nx * nx);
        // The extents the BLAS takes, each within the contracts' i32.
        let (mi, qi, nxi) = (as_i32(m)?, as_i32(q)?, as_i32(nx)?);
        let (mmi, q2i) = (as_i32(mm)?, as_i32(q2)?);
        let functions = atom_functions(bases.1);
        let mut host = self.shape.cut(work);
        let mut io = home(&mut self.h_io, "copies'");
        let dims_qm = Stack { q, m };
        let at = Extents {
            n,
            m,
            q,
            atoms,
            n2,
            mm,
            qmm,
            nx,
            q2,
            nxx,
            mi,
            qi,
            nxi,
            mmi,
            q2i,
            dims_qm,
        };
        let call = &Call {
            manager,
            dims,
            bases,
            molecule,
            c,
            h,
            metric,
            m1,
            ao,
            adjoint,
            at,
        };

        // 1. On gpu0: h̄, Λ and sym(X) up; h_MO; the metric's factor; every
        //    coordinate's τ^x = −½ Cᵀ S^x C, h1^x = Cᵀ h^x C and
        //    μ^x = −½ L⁻¹ M^x L⁻ᵀ into their stacks.
        {
            let gpu = held.gpu(GPU0);
            io = self.adjoint_up(gpu, call, io)?;
            self.metric_firsts(gpu, call, &functions)?;
        }

        // 2. B over every MO pair up to gpu0; G = Λ Bᵀ over the pairs and
        //    its symmetric part.
        manager.transform(dims, bases.0, held, (c, m), (c, m), (None, &mut io[..qmm]))?;
        {
            let gpu = held.gpu(GPU0);
            io = self.pair_weights(gpu, call, io)?;
        }

        // 3. The walk, one run of every atom: every W^x into its stack.
        self.first_derivatives(call, held)?;

        let gpu = held.gpu(GPU0);
        // 4. N^z and V^z into their stacks, then U^z = W^z − μ^z B in place.
        self.first_order_sums(gpu, call)?;

        // 5. Each single z: its store, its AO forms, its metric weight and
        //    its pairs' Gram matrices into block z of the split accumulator.
        io = self.singles(gpu, call, &mut host, io)?;

        // 6. The orderings: (5/2) ⟨μ^z, Gs μ^x μ^y⟩ and (5/2) ⟨τ^z, Xs τ^x
        //    τ^y⟩ at `(x 3 n_atom + y) 3 n_atom + z`.
        self.orderings(gpu, call)?;

        // 7. The single tensor's forms, C h̄ Cᵀ, −½ C Xs Cᵀ and
        //    −½ L⁻ᵀ Gs L⁻¹, and the cubic's store L⁻ᵀ Λ; everything down.
        self.everything_down(gpu, call, &mut host, io)?;

        // 8. ⟨Λ, U^xyz⟩ at one zero Coulomb pair; the pairs' Hessian pass
        //    over the run of stores.
        self.passes(call, held, &mut host, into)?;

        // 9. On the host: the single tensor's integrals; every single z's
        //    pair integrals onto the split accumulator, symmetrized in the
        //    pair, summed over the splits; the orderings' six.
        host_sums(call, &mut host, into);
        Ok(())
    }
}

impl<'a> Tenants<'a> {
    /// Step 1's uploads and first orders: h̄, Λ and sym(X) up, h_MO, the metric's factor, and every
    /// coordinate's τ^x and h1^x into their stacks.
    fn adjoint_up(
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
            ..
        } = call.at;
        let Call {
            c,
            h,
            metric,
            ao,
            adjoint,
            ..
        } = *call;
        let mut lambda = whole(&mut self.lambda);
        let mut tau = whole(&mut self.tau);
        let mut h1 = whole(&mut self.h1);
        let mut factor = whole(&mut self.factor);
        let mut tile = whole(&mut self.tile);
        let mut h_mo = whole(&mut self.h_mo);
        let mut h_bar = whole(&mut self.h_bar);
        let mut xs = whole(&mut self.xs);
        let mut wk = whole(&mut self.wk);
        let mut half = whole(&mut self.half);
        let mut ao_dev = whole(&mut self.ao);
        let flag = &mut self.flag;
        io[..mm].copy_from_slice(adjoint.h_bar);
        io = turn_read!(gpu.stream().upload(&mut h_bar, io)?)?;
        io[..qmm].copy_from_slice(adjoint.lambda.1);
        io = turn_read!(gpu.stream().upload(&mut lambda, io)?)?;
        io[..mm].copy_from_slice(adjoint.x);
        io = turn_read!(gpu.stream().upload(&mut wk, io)?)?;
        fb_recipes::symmetrize(gpu, m, (0.5, Parity::Symmetric), &wk, &mut xs)?;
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
                &mut part_mut(&mut h1, x * mm, mm),
            )?;
        }
        Ok(io)
    }

    /// Step 1's μ stack: every coordinate's μ^x = −½ L⁻¹ M^x L⁻ᵀ.
    fn metric_firsts(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        functions: &[Range<usize>],
    ) -> Status {
        let Extents { q, q2, qi, .. } = call.at;
        let Call { m1, .. } = *call;
        let mut mu = whole(&mut self.mu);
        let factor = whole(&mut self.factor);
        let mut sq_a = whole(&mut self.sq_a);
        let mut sq_c = whole(&mut self.sq_c);
        // M^x = Ŝ + Ŝᵀ, Ŝ M¹'s slab k at the rows of atom A's functions,
        // its transpose's columns copied from M¹_kᵀ.
        gpu.stream().zero(&mut mu)?;
        for (atom, f) in functions.iter().enumerate() {
            if f.is_empty() {
                continue;
            }
            for k in 0..3 {
                let x = 3 * atom + k;
                let slab_k = part(&m1, k * q2, q2);
                fb_recipes::transpose(gpu, (q, q, 1), &slab_k, &mut sq_c)?;
                gpu.stream().zero(&mut sq_a)?;
                gpu.stream().copy_device(
                    &mut part_mut(&mut sq_a, q * f.start, q * f.len()),
                    &part(&sq_c, q * f.start, q * f.len()),
                )?;
                let mut mu_x = part_mut(&mut mu, x * q2, q2);
                fb_recipes::symmetrize(gpu, q, (1.0, Parity::Symmetric), &sq_a, &mut mu_x)?;
                fb_recipes::trsm(
                    gpu, LEFT, LOWER, OP_N, NON_UNIT, qi, qi, -0.5, &factor, qi, &mut mu_x, qi,
                )?;
                fb_recipes::trsm(
                    gpu, RIGHT, LOWER, OP_T, NON_UNIT, qi, qi, 1.0, &factor, qi, &mut mu_x, qi,
                )?;
            }
        }
        Ok(())
    }

    /// Step 2 on gpu0: B up from `io`, G = Λ Bᵀ over the pairs and its symmetric part.
    fn pair_weights(
        &mut self,
        gpu: &GpuResources,
        call: &Call<'_>,
        mut io: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Extents { q, qi, mmi, .. } = call.at;
        let mut b = whole(&mut self.b);
        let lambda = whole(&mut self.lambda);
        let mut g = whole(&mut self.g);
        let mut gs = whole(&mut self.gs);
        io = turn_read!(gpu.stream().upload(&mut b, io)?)?;
        gpu.gemm(
            OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &b, qi, 0.0, &mut g, qi,
        )?;
        fb_recipes::symmetrize(gpu, q, (0.5, Parity::Symmetric), &g, &mut gs)?;
        Ok(io)
    }

    /// Step 3: the walk's one run of every atom, every W^x into its stack.
    fn first_derivatives(&mut self, call: &Call<'_>, held: &mut Held<'_>) -> Status {
        let Extents { m, atoms, .. } = call.at;
        let Call {
            manager,
            dims,
            bases,
            c,
            m1,
            ..
        } = *call;
        let mut w = whole(&mut self.w);
        let records = &mut self.records;
        manager.transform_derivative(
            dims,
            Bases::new(bases.0, bases.1),
            held,
            records,
            0..atoms,
            (c, m),
            (c, m),
            m1,
            (&mut w, atoms),
            |_, _, _| Ok(()),
        )?;
        Ok(())
    }

    /// Step 4: N^z and V^z into their stacks, then U^z = W^z − μ^z B in place.
    fn first_order_sums(&mut self, gpu: &GpuResources, call: &Call<'_>) -> Status {
        let Extents {
            mm,
            qmm,
            nx,
            q2,
            mi,
            qi,
            mmi,
            dims_qm,
            ..
        } = call.at;
        let b = whole(&mut self.b);
        let lambda = whole(&mut self.lambda);
        let mut yb = whole(&mut self.yb);
        let mut w = whole(&mut self.w);
        let mu = whole(&mut self.mu);
        let tau = whole(&mut self.tau);
        let h1 = whole(&mut self.h1);
        let mut n_st = whole(&mut self.n_st);
        let mut v_st = whole(&mut self.v_st);
        let h_mo = whole(&mut self.h_mo);
        let h_bar = whole(&mut self.h_bar);
        let mut wk = whole(&mut self.wk);
        for z in 0..nx {
            let (mut n_z, mut v_z) = (
                part_mut(&mut n_st, z * mm, mm),
                part_mut(&mut v_st, z * mm, mm),
            );
            let (tau_z, h1_z) = (part(&tau, z * mm, mm), part(&h1, z * mm, mm));
            pair_sum(
                gpu,
                dims_qm,
                &lambda,
                &part(&w, z * qmm, qmm),
                1.0,
                0.0,
                &mut n_z,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &h1_z, mi, 1.0, &mut n_z, mi,
            )?;
            left_times(gpu, dims_qm, &tau_z, &b, 1.0, 0.0, &mut yb)?;
            pair_sum(gpu, dims_qm, &lambda, &yb, 1.0, 0.0, &mut v_z)?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &tau_z, mi, &h_mo, mi, 0.0, &mut wk, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &wk, mi, 1.0, &mut v_z, mi,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                mmi,
                qi,
                -1.0,
                &part(&mu, z * q2, q2),
                qi,
                &b,
                qi,
                1.0,
                &mut part_mut(&mut w, z * qmm, qmm),
                qi,
            )?;
        }
        Ok(())
    }
}
