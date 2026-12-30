//! Builds Φ_xyz in the layout's tenants: the stacks on gpu0, the manager's walk and passes,
//! and the host's sums, in the order of the parent's table.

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
use fb_integrals::df_eri::{CubicInto, EriDims, EriManager, Store, sum_splits};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::df_metric_hessian::metric_second_into;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_recipes::Parity;

#[cfg(doc)]
use super::Spans;
use super::{GPU0, HostWork, Shape, Tenants};
use crate::gradient::{MoAdjoint, whole};
use crate::hessian_explicit::atom_functions;
use crate::{OP_N, OP_T, RIGHT, as_i32, as_i64, home};

/// `out = C A Cᵀ` for the `m × m` A at C, `n × m`, through `half`.
// Not `fb_recipes::congruence`: it takes `C A` first, the recipe `A Cᵀ`.
fn to_ao(
    gpu: &GpuResources,
    (n, m): (usize, usize),
    (c, a): (&Part<'_, f64>, &impl DeviceSlice<f64>),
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
    (q, m): (usize, usize),
    (t, x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (alpha, beta): (f64, f64),
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (qi, mi, qm) = (as_i32(q)?, as_i32(m)?, as_i64(q * m)?);
    gpu.gemm_strided_batched(
        OP_N, OP_T, qi, mi, mi, alpha, x, qi, qm, t, mi, 0, beta, out, qi, qm, mi,
    )
}

/// `out = α Σ_Q A_Q X_Q + β out`, `n_mo × n_mo`, for A and X in
/// [`EriManager::transform`]'s layout, each A_Q symmetric.
fn pair_sum(
    gpu: &GpuResources,
    (q, m): (usize, usize),
    (a, x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (alpha, beta): (f64, f64),
    out: &mut PartMut<'_, f64>,
) -> Status {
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
    (basis, aux, molecule): (&BasisSet, &BasisSet, &Molecule),
    (density, weight, w): (&[f64], &[f64], &[f64]),
    work: &mut [f64],
    into: &mut [f64],
) {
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
        reason = "the manager's passes, the orbitals, the integrals, the fit, the adjoint and where Φ goes"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, term by term")]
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
        let Tenants {
            b,
            lambda,
            lz,
            yb,
            w,
            mu,
            tau,
            h1,
            n_st,
            v_st,
            sa,
            sb,
            sc,
            ao_d,
            ao_w,
            q_w,
            factor,
            tile,
            flag,
            g,
            gs,
            sq_a,
            sq_b,
            sq_c,
            h_mo,
            h_bar,
            xs,
            wk,
            wk2,
            wk3,
            half,
            ao: ao_dev,
            split,
            perm,
            h_io,
            hessian,
            cubic,
            records,
            ..
        } = self;
        let (mut b, mut lambda, mut lz, mut yb) = (whole(b), whole(lambda), whole(lz), whole(yb));
        let (mut w, mut mu, mut tau, mut h1) = (whole(w), whole(mu), whole(tau), whole(h1));
        let (mut n_st, mut v_st) = (whole(n_st), whole(v_st));
        let (mut sa, mut sb, mut sc) = (whole(sa), whole(sb), whole(sc));
        let (mut ao_d, mut ao_w, mut q_w) = (whole(ao_d), whole(ao_w), whole(q_w));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let (mut g, mut gs) = (whole(g), whole(gs));
        let (mut sq_a, mut sq_b, mut sq_c) = (whole(sq_a), whole(sq_b), whole(sq_c));
        let (mut h_mo, mut h_bar, mut xs) = (whole(h_mo), whole(h_bar), whole(xs));
        let (mut wk, mut wk2, mut wk3) = (whole(wk), whole(wk2), whole(wk3));
        let (mut half, mut ao_dev) = (whole(half), whole(ao_dev));
        let (mut split, mut perm) = (whole(split), whole(perm));
        // The extents the BLAS takes, each within the contracts' i32.
        let (mi, qi, nxi) = (as_i32(m)?, as_i32(q)?, as_i32(nx)?);
        let (mmi, q2i) = (as_i32(mm)?, as_i32(q2)?);
        let functions = atom_functions(bases.1);
        let HostWork {
            stores,
            pairs,
            metric_pairs,
            split: split_host,
            perm: perm_host,
            work: cubic_work,
            densities,
            weights,
            metric_weights,
            density,
            weight,
            w0,
            store,
            zero,
        } = self.shape.cut(work);
        let mut io = home(h_io, "copies'");
        let dims_qm = (q, m);

        // 1. On gpu0: h̄, Λ and sym(X) up; h_MO; the metric's factor; every
        //    coordinate's τ^x = −½ Cᵀ S^x C, h1^x = Cᵀ h^x C and
        //    μ^x = −½ L⁻¹ M^x L⁻ᵀ into their stacks.
        {
            let gpu = held.gpu(GPU0);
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
        }

        // 2. B over every MO pair up to gpu0; G = Λ Bᵀ over the pairs and
        //    its symmetric part.
        manager.transform(dims, bases.0, held, (c, m), (c, m), (None, &mut io[..qmm]))?;
        {
            let gpu = held.gpu(GPU0);
            io = turn_read!(gpu.stream().upload(&mut b, io)?)?;
            gpu.gemm(
                OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &b, qi, 0.0, &mut g, qi,
            )?;
            fb_recipes::symmetrize(gpu, q, (0.5, Parity::Symmetric), &g, &mut gs)?;
        }

        // 3. The walk, one run of every atom: every W^x into its stack.
        manager.transform_derivative(
            dims,
            bases,
            held,
            records,
            0..atoms,
            (c, m),
            (c, m),
            m1,
            (&mut w, atoms),
            |_, _, _| Ok(()),
        )?;

        let gpu = held.gpu(GPU0);
        // 4. N^z and V^z into their stacks, then U^z = W^z − μ^z B in place.
        for z in 0..nx {
            let (mut n_z, mut v_z) = (
                part_mut(&mut n_st, z * mm, mm),
                part_mut(&mut v_st, z * mm, mm),
            );
            let (tau_z, h1_z) = (part(&tau, z * mm, mm), part(&h1, z * mm, mm));
            pair_sum(
                gpu,
                dims_qm,
                (&lambda, &part(&w, z * qmm, qmm)),
                (1.0, 0.0),
                &mut n_z,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &h1_z, mi, 1.0, &mut n_z, mi,
            )?;
            left_times(gpu, dims_qm, (&tau_z, &b), (1.0, 0.0), &mut yb)?;
            pair_sum(gpu, dims_qm, (&lambda, &yb), (1.0, 0.0), &mut v_z)?;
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

        // 5. Each single z: its store, its AO forms, its metric weight and
        //    its pairs' Gram matrices into block z of the split accumulator.
        gpu.stream().zero(&mut split)?;
        for z in 0..nx {
            let (tau_z, mu_z) = (part(&tau, z * mm, mm), part(&mu, z * q2, q2));
            let u_z = part(&w, z * qmm, qmm);
            // Λ^z, and the store L⁻ᵀ (Λ^z + 2 τ^z Λ), down.
            gpu.gemm(
                OP_N, OP_N, qi, mmi, qi, 1.0, &mu_z, qi, &lambda, qi, 0.0, &mut lz, qi,
            )?;
            gpu.stream().copy_device(&mut yb, &lz)?;
            left_times(gpu, dims_qm, (&tau_z, &lambda), (2.0, 1.0), &mut yb)?;
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, mmi, 1.0, &factor, qi, &mut yb, qi,
            )?;
            io = turn_read!(gpu.stream().download(io, &yb)?)?;
            stores[z * qmm..(z + 1) * qmm].copy_from_slice(&io[..qmm]);

            // H̃^z = Λ (U^z + 2 τ^z B)ᵀ, its symmetric part kept in sq_c;
            // the weight L⁻ᵀ (−½ sym H̃^z − (3/2) sym(Gs μ^z)) L⁻¹.
            gpu.gemm(
                OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &u_z, qi, 0.0, &mut sq_a, qi,
            )?;
            left_times(gpu, dims_qm, (&tau_z, &b), (1.0, 0.0), &mut yb)?;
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
                (n, m),
                (&c, &wk),
                &mut half,
                &mut part_mut(&mut ao_w, z * n2, n2),
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &tau_z, mi, &h_bar, mi, 0.0, &mut wk, mi,
            )?;
            fb_recipes::symmetrize(gpu, m, (1.0, Parity::Symmetric), &wk, &mut wk3)?;
            to_ao(
                gpu,
                (n, m),
                (&c, &wk3),
                &mut half,
                &mut part_mut(&mut ao_d, z * n2, n2),
            )?;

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

            // Every y: Σ Λ τ^y U^z + h̄ τ^y h1^z, Σ Λ^z U^y and Σ Λ^z τ^y B
            // into the three stacks; 3 ⟨μ^x, sym(H̃^z) μ^y⟩ at once.
            for y in 0..nx {
                let tau_y = part(&tau, y * mm, mm);
                let (mut sa_y, mut sb_y, mut sc_y) = (
                    part_mut(&mut sa, y * mm, mm),
                    part_mut(&mut sb, y * mm, mm),
                    part_mut(&mut sc, y * mm, mm),
                );
                left_times(gpu, dims_qm, (&tau_y, &u_z), (1.0, 0.0), &mut yb)?;
                pair_sum(gpu, dims_qm, (&lambda, &yb), (1.0, 0.0), &mut sa_y)?;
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
                    (&lz, &part(&w, y * qmm, qmm)),
                    (1.0, 0.0),
                    &mut sb_y,
                )?;
                left_times(gpu, dims_qm, (&tau_y, &b), (1.0, 0.0), &mut yb)?;
                pair_sum(gpu, dims_qm, (&lz, &yb), (1.0, 0.0), &mut sc_y)?;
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
        }

        // 6. The orderings: (5/2) ⟨μ^z, Gs μ^x μ^y⟩ and (5/2) ⟨τ^z, Xs τ^x
        //    τ^y⟩ at `(x 3 n_atom + y) 3 n_atom + z`.
        gpu.stream().zero(&mut perm)?;
        for x in 0..nx {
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
        }

        // 7. The single tensor's forms, C h̄ Cᵀ, −½ C Xs Cᵀ and
        //    −½ L⁻ᵀ Gs L⁻¹, and the cubic's store L⁻ᵀ Λ; everything down.
        let mut io = down(gpu, io, &split, split_host)?;
        io = down(gpu, io, &perm, perm_host)?;
        io = down(gpu, io, &ao_d, densities)?;
        io = down(gpu, io, &ao_w, weights)?;
        io = down(gpu, io, &q_w, metric_weights)?;
        to_ao(gpu, (n, m), (&c, &h_bar), &mut half, &mut ao_dev)?;
        io = down(gpu, io, &ao_dev, density)?;
        gpu.geam(OP_N, OP_N, mi, mi, -0.5, &xs, mi, 0.0, &xs, mi, &mut wk, mi)?;
        to_ao(gpu, (n, m), (&c, &wk), &mut half, &mut ao_dev)?;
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

        // 8. ⟨Λ, U^xyz⟩ at one zero Coulomb pair; the pairs' Hessian pass
        //    over the run of stores.
        zero.fill(0.0);
        manager.cubic(
            dims,
            bases,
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
        manager.hessian_run(dims, bases, held, hessian, &run, (&mut *pairs, None))?;

        // 9. On the host: the single tensor's integrals; every single z's
        //    pair integrals onto the split accumulator, symmetrized in the
        //    pair, summed over the splits; the orderings' six.
        host_cubics(
            (bases.0, bases.1, molecule),
            (&*density, &*weight, &*w0),
            cubic_work,
            into,
        );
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
        Ok(())
    }
}
