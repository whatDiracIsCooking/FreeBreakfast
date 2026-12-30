//! Differentiates the cubic's explicit pass and its fit along an orbital rotation.
//!
//! **The rotation**, [`Tenants::rotated`]: both tensors' derivative along
//! C → C (1 + ε K) at fixed MO-basis RDMs, as
//! [`crate::hessian_explicit::Tenants::rotated`] is the Hessian's: k = 3's
//! share of z's orbital part z_o at a state average's root, on the
//! average's RDMs (`docs/casscf_cubic.md`, "A state average's root"),
//! formed from C, K and the RDMs and never from a store at displaced
//! orbitals. Every object of the density is a polynomial in C, so each
//! derivative is the product rule's sum: a store's two orbital factors by
//! its symmetrized slab against (C_occ, C̃_occ), C̃ = C K, and each fitted
//! object at the derivative of what it fits.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, LEFT, LOWER, NON_UNIT, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{
    Bases, CoulombPair, EriDims, EriManager, FitOf, ResidentScratch, Store, sum_splits,
};
use fb_integrals_host::df_metric_hessian::metric_second_into;
use fb_integrals_host::pool::HostPool;

#[cfg(doc)]
use super::Spans;
use super::{
    Blas, Extents, Fitted, Functional, GPU0, Manager, MetricRows, Rotation, Shape, Space, Tenants,
    build, first_order, gauge, gram_add, metric_weights, symmetrized, table,
};
use crate::gradient::{self, whole};
use crate::hessian_explicit::atom_functions;
use crate::{OP_N, OP_T, as_i32, as_i64, home};

impl Tenants<'_> {
    /// [`build`]'s tensor and [`Self::fit`]'s, each differentiated along
    /// the orbital rotation C → C (1 + ε K) at fixed MO-basis RDMs (the
    /// module's "The rotation"), into `pass` and `fit` for the functional
    /// at ω = 1 and `(γ, Γ)`: z's orbital part z_o at a state average's
    /// root, its base the average's RDMs. `c` is C, `n_ao × n_mo` on gpu0,
    /// and `kappa` the generator K, `n_mo × n_mo` there (column-major, C's
    /// columns), C̃ = C K; `metric` and `m1` are [`Self::fit`]'s.
    ///
    /// `cubic` holds [`EriManager::cubic_scratch`]'s tenants at four
    /// Coulomb pairs, `fit` [`EriManager::fit_scratch`]'s, and `pass` and
    /// `records` [`Self::fit`]'s, each past its own start on every GPU.
    /// The manager is made at a least holding [`Self::fit`]'s,
    /// [`EriManager::transform_least`] at `(n_occ, n_occ)`,
    /// [`EriManager::coulomb_vector_least`], the fit's chunk of a column of
    /// the store and its partner, and [`EriManager::three_center_least`]
    /// at a store of `n_occ × n_mo` and four pairs, its passes over every
    /// GPU with the GPU guards and the manager's in `held`. `molecule` and
    /// `pool` are [`build`]'s. Both tensors are written.
    ///
    /// | Tensor | Its derivative |
    /// |---|---|
    /// | `pass` | [`build`] at the derivative of its density at ω's own part 0: B over (C_occ, C_occ) and its derivative `B′ = X + Xᵀ`, X over (C̃_occ, C_occ) ([`EriManager::transform`]); the store `S(B′)` in the gradient's table over (C_occ, C_occ) beside `sym S(B)` over (C_occ, C̃_occ), one store over (C_occ, C) by one gemm with K, each fitted ([`EriManager::fit`]); W′ the two fits' weights and the four Coulomb pairs' `(d_aL + d_cL, D_c)`, `(d_c, D_aL)`, `(d_c + d_a, D_cL)`, `(d_cL, D_a)`, `D_L` the densities' derivatives; D′ = D_cL + D_aL |
    /// | `fit` | [`Self::fit`]'s three terms by the product rule: c′ = L⁻ᵀ B′ and `c^x′ = Y + Yᵀ`, `Y = L⁻ᵀ (B^[x] − ¼ L⁻¹ M^x c′)` over (C̃_occ, C_occ); the run's pass at two densities a coordinate, `S(c^z′)` over (C_occ, C_occ) with its pairs' derivatives and `sym S(c^z)` over (C_occ, C̃_occ) with D_cL and D_aL; `W^(z)′` from `S^z′ cᵀ + S^z c′ᵀ`; the Gram matrices at (S′, c) and (S, c′) |
    ///
    /// # Errors
    /// [`Self::fit`]'s and [`build`]'s.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. As
    /// [`Self::fit`]'s.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.atoms, bases.0.natoms() as usize)
            && eq!(molecule.natoms(), bases.0.natoms()),
        "the tenants were laid out for these dimensions, the bases on the molecule"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux)
            .checked_mul((n_core + self.shape.a) * (n_core + self.shape.a))),
        "every coordinate's block, 3 n_atom n_aux n_occ², is a 32-bit extent"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux)
            && eq!(kappa.len(), n_mo * n_mo),
        "C is n_ao × n_mo, the metric n_aux², M¹ 3 n_aux² and K n_mo²"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.a.pow(2)) && eq!(gamma2.len(), self.shape.a.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(pass.len(), (3 * self.shape.atoms).pow(3)) && eq!(fit.len(), pass.len()),
        "each tensor is (3 n_atom)³"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn rotated(
        &mut self,
        manager: &EriManager,
        (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
        (held, pool): (&mut Held<'_>, &HostPool),
        (cubic, fit_scratch, run_scratch, records): (
            &mut ResidentScratch<'_>,
            &mut ResidentScratch<'_>,
            &mut ResidentScratch<'_>,
            &mut ResidentScratch<'_>,
        ),
        (c, n_mo): (Part<'_, f64>, usize),
        n_core: usize,
        (gamma, gamma2): (&[f64], &[f64]),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        kappa: Part<'_, f64>,
        (pass, fit): (&mut [f64], &mut [f64]),
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        EriManager::cubic_reach(dims)?;
        let Shape {
            n, m, q, a, atoms, ..
        } = self.shape;
        let (nc, o, n3) = (n_core, n_core + a, 3 * atoms);
        let e = Extents::new(q, o, n3);
        let (o2, n33, blk) = (e.o2, n3.pow(3), e.blk);
        let (ni, mi, qi, ai, ci, oi) = (
            as_i32(n)?,
            as_i32(m)?,
            as_i32(q)?,
            as_i32(a)?,
            as_i32(nc)?,
            as_i32(o)?,
        );
        let (o2i, n3i) = (as_i32(o2)?, as_i32(n3)?);
        let (blkl, q2l) = (as_i64(blk)?, as_i64(q * q)?);
        let blas = Blas {
            e,
            qi,
            o2i,
            n3i,
            blkl,
            q2l,
        };
        let orbitals = Orbitals {
            n,
            m,
            q,
            nc,
            a,
            o,
            ni,
            mi,
            ai,
            ci,
            oi,
            c,
            kappa,
        };
        let rdms = Functional {
            gamma,
            gamma2,
            omega: 1.0,
        };
        let space = Space { q, nc, a };
        let at = Manager {
            manager,
            dims,
            bases,
        };
        let host = Host { molecule, pool };
        let functions = atom_functions(bases.1);
        let rows = MetricRows {
            functions: &functions,
            m1,
            e,
        };

        // 1. On gpu0: γ, C̃_occ = C K_occ, D_c = 2 C_core C_coreᵀ, D_a =
        //    (C_act γ) C_actᵀ, their derivatives D_cL and D_aL, and the
        //    metric's factor.
        {
            let gpu = held.gpu(GPU0);
            self.core_densities(gpu, &orbitals, gamma)?;
            self.active_densities(gpu, &orbitals, metric)?;
        }

        // 2. The fitted vectors d_c, d_a, d_cL and d_aL, and the pairs'
        //    d_aL + d_cL and d_c + d_a.
        self.coulomb_vectors(at, held, &orbitals)?;

        // 3. B over (C_occ, C_occ), and B′ = X + Xᵀ, X over (C̃_occ, C_occ).
        self.partners(at, held, &orbitals)?;

        // 4. The pass's store: S(B′) and S(B) in the gradient's table, each
        //    fitted, W′ their two weights and the four pairs'; sym S(c)
        //    widened by K, S(c′) in its occupied columns, the one store over
        //    (C_occ, C).
        self.pass_store(at, held, fit_scratch, &orbitals, rdms)?;

        // 5. The pass at the derivative density.
        self.derivative_pass(at, host, held, cubic, &orbitals, pass)?;

        // 6. The fitted pairs c = L⁻ᵀ B and c′ = L⁻ᵀ B′.
        self.pairs_and_derivative(held.gpu(GPU0), blas)?;

        // 7. c^x over (C_occ, C_occ), and Y over (C̃_occ, C_occ) at c′ and
        //    −¼, so that c^x′ = Y + Yᵀ.
        self.fits_and_derivative(at, held, records, &orbitals, &rows)?;

        // 8. c^x and c^x′ transposed and down, c^x′ symmetrized on the host
        //    and up between; then on the host each one's store, vectors and
        //    S, S(c^z) symmetrized over its pair.
        let gpu = held.gpu(GPU0);
        let (fits, fits_l) = self.stores_and_derivative(gpu, e, space, rdms)?;

        // 9. S and S′ up, transposed, and W^(z)′ = −½ sym(S^z′ cᵀ + S^z
        //    c′ᵀ) down, and its metric term on the host.
        self.weight_derivative_term(gpu, pool, bases.1, fits, fits_l, blas)?;

        // 10. The run's pass, two densities a coordinate: S(c^z′) over
        //     (C_occ, C_occ) with its pairs' derivatives, and sym S(c^z)
        //     over (C_occ, C̃_occ) with D_cL and D_aL.
        self.derivative_run(at, held, run_scratch, &orbitals, e)?;

        // 11. The Gram matrices at (S′, c) and (S, c′), and down.
        let back = self.gram_derivative(held.gpu(GPU0), &rows)?;

        // 12. The three terms summed over the splits.
        let h_run = &rotation_tenants(&mut self.rotation).h_run;
        let metric_term = &self.h_terms[n33..];
        let n32 = n3 * n3;
        for (zz, out) in fit.chunks_mut(n32).enumerate() {
            let (p, r) = (&h_run[2 * zz * n32..], &h_run[(2 * zz + 1) * n32..]);
            for (k, t) in out.iter_mut().enumerate() {
                let i = zz * n32 + k;
                *t = p[k] + r[k] + metric_term[i] + back[i];
            }
        }
        self.h_gram = Some(back);
        sum_splits(n3, fit);
        Ok(())
    }
}

/// The orbitals C and the generator K on gpu0 with their extents:
/// `n_ao`, `n_mo`, `n_aux`, the core, active and occupied orbitals, and
/// those BLAS reads as 32-bit arguments.
#[derive(Clone, Copy)]
struct Orbitals<'a> {
    n: usize,
    m: usize,
    q: usize,
    nc: usize,
    a: usize,
    o: usize,
    ni: i32,
    mi: i32,
    ai: i32,
    ci: i32,
    oi: i32,
    c: Part<'a, f64>,
    kappa: Part<'a, f64>,
}

/// The host's side of the derivative pass: the molecule and the pool.
#[derive(Clone, Copy)]
struct Host<'a> {
    molecule: &'a Molecule,
    pool: &'a HostPool,
}

/// The rotation's tenants.
///
/// # Panics
/// If the spans were laid out without the rotation.
fn rotation_tenants<'r, 'a>(rotation: &'r mut Option<Rotation<'a>>) -> &'r mut Rotation<'a> {
    rotation
        .as_mut()
        .expect("the spans were laid out with the rotation")
}

impl<'a> Tenants<'a> {
    /// Uploads γ and forms C̃_occ = C K_occ, D_c = 2 C_core C_coreᵀ and
    /// its derivative D_cL on gpu0.
    fn core_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        gamma: &[f64],
    ) -> Status {
        let Orbitals {
            n,
            m,
            nc,
            a,
            o,
            ni,
            mi,
            ci,
            oi,
            c,
            kappa,
            ..
        } = *orbitals;
        let rot = rotation_tenants(&mut self.rotation);
        let (mut gamma_device, mut c_tilde) = (whole(&mut rot.gamma), whole(&mut rot.c_tilde));
        let (mut d_core, mut d_core_l) = (whole(&mut rot.d_core), whole(&mut rot.d_core_l));
        let mut up = home(&mut self.h_cx, "uploads'");
        up[..a * a].copy_from_slice(gamma);
        self.h_cx = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            oi,
            mi,
            1.0,
            &c,
            ni,
            &part(&kappa, 0, m * o),
            mi,
            0.0,
            &mut c_tilde,
            ni,
        )?;
        if nc > 0 {
            let c_core = part(&c, 0, n * nc);
            let c_tilde_core = part(&c_tilde, 0, n * nc);
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ci,
                2.0,
                &c_core,
                ni,
                &c_core,
                ni,
                0.0,
                &mut d_core,
                ni,
            )?;
            for (left, right, beta) in
                [(&c_tilde_core, &c_core, 0.0), (&c_core, &c_tilde_core, 1.0)]
            {
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ci,
                    2.0,
                    left,
                    ni,
                    right,
                    ni,
                    beta,
                    &mut d_core_l,
                    ni,
                )?;
            }
        } else {
            gpu.stream().zero(&mut d_core)?;
            gpu.stream().zero(&mut d_core_l)?;
        }
        Ok(())
    }

    /// Forms D_a = (C_act γ) C_actᵀ, its derivative D_aL and D_cL + D_aL
    /// on gpu0, and factors `metric`.
    fn active_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        metric: Part<'_, f64>,
    ) -> Status {
        let Orbitals {
            n,
            q,
            nc,
            a,
            ni,
            ai,
            c,
            ..
        } = *orbitals;
        let c_act = part(&c, n * nc, n * a);
        let rot = rotation_tenants(&mut self.rotation);
        let (gamma_device, c_tilde) = (whole(&mut rot.gamma), whole(&mut rot.c_tilde));
        let (mut half, mut d_act) = (whole(&mut rot.half), whole(&mut rot.d_act));
        let (d_core_l, mut d_act_l, mut d_sum) = (
            whole(&mut rot.d_core_l),
            whole(&mut rot.d_act_l),
            whole(&mut rot.d_sum),
        );
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            ai,
            ai,
            1.0,
            &c_act,
            ni,
            &gamma_device,
            ai,
            0.0,
            &mut half,
            ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, ai, 1.0, &half, ni, &c_act, ni, 0.0, &mut d_act, ni,
        )?;
        let c_tilde_act = part(&c_tilde, n * nc, n * a);
        let half_part = part(&half, 0, n * a);
        for (left, right, beta) in [
            (&c_tilde_act, &half_part, 0.0),
            (&half_part, &c_tilde_act, 1.0),
        ] {
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                1.0,
                left,
                ni,
                right,
                ni,
                beta,
                &mut d_act_l,
                ni,
            )?;
        }
        gpu.geam(
            OP_N, OP_N, ni, ni, 1.0, &d_core_l, ni, 1.0, &d_act_l, ni, &mut d_sum, ni,
        )?;
        let (mut factor, mut tile) = (whole(&mut self.factor), whole(&mut self.tile));
        gpu.stream().copy_device(&mut factor, &metric)?;
        // The manager factored this metric at its build and refused one
        // not positive definite: the flag is not read.
        fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, &mut self.flag)
    }

    /// Writes the fitted vectors d_c, d_a, d_cL and d_aL, then the
    /// pairs' d_aL + d_cL and d_c + d_a, on the host.
    fn coulomb_vectors(
        &mut self,
        at: Manager<'_>,
        held: &mut Held<'_>,
        orbitals: &Orbitals<'_>,
    ) -> Status {
        let Orbitals { n, q, .. } = *orbitals;
        let rot = rotation_tenants(&mut self.rotation);
        let (dc, da, dcl, dal) = (
            part(&rot.d_core, 0, n * n),
            part(&rot.d_act, 0, n * n),
            part(&rot.d_core_l, 0, n * n),
            part(&rot.d_act_l, 0, n * n),
        );
        let (v_c, rest) = rot.h_vectors.split_at_mut(q);
        let (v_a, rest) = rest.split_at_mut(q);
        let (v_cl, rest) = rest.split_at_mut(q);
        let (v_al, rest) = rest.split_at_mut(q);
        let (v_first, v_third) = rest.split_at_mut(q);
        for (density, into) in [
            (dc, &mut *v_c),
            (da, &mut *v_a),
            (dcl, &mut *v_cl),
            (dal, &mut *v_al),
        ] {
            at.manager
                .coulomb_vector(at.dims, at.bases.0, held, density, into)?;
        }
        for i in 0..q {
            v_first[i] = v_al[i] + v_cl[i];
            v_third[i] = v_c[i] + v_a[i];
        }
        Ok(())
    }

    /// Writes B over (C_occ, C_occ) and B′ = X + Xᵀ, X over (C̃_occ,
    /// C_occ), on the host.
    fn partners(
        &mut self,
        at: Manager<'_>,
        held: &mut Held<'_>,
        orbitals: &Orbitals<'_>,
    ) -> Status {
        let Orbitals { n, q, o, c, .. } = *orbitals;
        let c_occ = part(&c, 0, n * o);
        let rot = rotation_tenants(&mut self.rotation);
        let (partner, partner_l) = rot.h_partners.split_at_mut(q * o * o);
        at.manager.transform(
            at.dims,
            at.bases.0,
            held,
            (c_occ, o),
            (c_occ, o),
            (None, partner),
        )?;
        at.manager.transform(
            at.dims,
            at.bases.0,
            held,
            (part(&rot.c_tilde, 0, n * o), o),
            (c_occ, o),
            (None, partner_l),
        )?;
        symmetrized(partner_l, q, o);
        Ok(())
    }

    /// Forms the derivative pass's store over (C_occ, C), its metric
    /// weight W′ and its density D_cL + D_aL, each on the host.
    fn pass_store(
        &mut self,
        at: Manager<'_>,
        held: &mut Held<'_>,
        fit_scratch: &mut ResidentScratch<'_>,
        orbitals: &Orbitals<'_>,
        rdms: Functional<'_>,
    ) -> Status {
        let Orbitals {
            m,
            q,
            nc,
            a,
            o,
            mi,
            oi,
            kappa,
            ..
        } = *orbitals;
        let (blk, space) = (q * o * o, Space { q, nc, a });
        let rot = rotation_tenants(&mut self.rotation);
        let v = |k: usize| &rot.h_vectors[k * q..(k + 1) * q];
        let (v_c, v_a, v_cl, v_al, v_first, v_third) = (v(0), v(1), v(2), v(3), v(4), v(5));
        let (partner, partner_l) = rot.h_partners.split_at(blk);
        let (table_l, table_b) = rot.h_tables.split_at_mut(blk);
        let (w_l, w_b) = rot.h_w.split_at_mut(q * q);
        table(partner_l, table_l, space, rdms);
        table(partner, table_b, space, rdms);
        at.manager.fit(
            at.dims,
            held,
            fit_scratch,
            usize::MAX,
            FitOf::host(table_l, partner),
            w_l,
        )?;
        at.manager.fit(
            at.dims,
            held,
            fit_scratch,
            usize::MAX,
            FitOf::host(table_b, partner_l),
            w_b,
        )?;
        for (l, b) in w_l.iter_mut().zip(w_b.iter()) {
            *l += b;
        }
        gradient::add_coulomb_weight(
            w_l,
            q,
            &[(v_first, v_c), (v_c, v_al), (v_third, v_cl), (v_cl, v_a)],
        );
        symmetrized(table_b, q, o);
        let gpu = held.gpu(GPU0);
        let (mut symmetric, mut wide) = (whole(&mut rot.symmetric), whole(&mut rot.wide));
        let mut up = home(&mut self.h_cx, "uploads'");
        up[..blk].copy_from_slice(table_b);
        self.h_cx = Some(turn_read!(gpu.stream().upload(&mut symmetric, up)?)?);
        let mut store = home(&mut rot.h_wide, "widened store");
        store.fill(0.0);
        store[..blk].copy_from_slice(table_l);
        let store = turn_read!(gpu.stream().upload(&mut wide, store)?)?;
        gpu.gemm(
            OP_N,
            OP_T,
            as_i32(q * o)?,
            mi,
            oi,
            1.0,
            &symmetric,
            as_i32(q * o)?,
            &part(&kappa, 0, m * o),
            mi,
            1.0,
            &mut wide,
            as_i32(q * o)?,
        )?;
        rot.h_wide = Some(turn_read!(gpu.stream().download(store, &wide)?)?);
        let d_sum = whole(&mut rot.d_sum);
        rot.h_density = Some(turn_read!(
            gpu.stream()
                .download(home(&mut rot.h_density, "density's derivative"), &d_sum)?
        )?);
        Ok(())
    }

    /// Runs [`build`] at the derivative density into `pass`.
    fn derivative_pass(
        &mut self,
        at: Manager<'_>,
        host: Host<'_>,
        held: &mut Held<'_>,
        cubic: &mut ResidentScratch<'_>,
        orbitals: &Orbitals<'_>,
        pass: &mut [f64],
    ) -> Status {
        let Orbitals { n, m, q, o, c, .. } = *orbitals;
        let c_occ = part(&c, 0, n * o);
        let rot = rotation_tenants(&mut self.rotation);
        let (dc, da, dcl, dal) = (
            part(&rot.d_core, 0, n * n),
            part(&rot.d_act, 0, n * n),
            part(&rot.d_core_l, 0, n * n),
            part(&rot.d_act_l, 0, n * n),
        );
        let v = |k: usize| &rot.h_vectors[k * q..(k + 1) * q];
        let (v_c, v_cl, v_first, v_third) = (v(0), v(2), v(4), v(5));
        let store = rot.h_wide.as_ref().expect("the widened store is home");
        let density = rot.h_density.as_ref().expect("the density is home");
        let coulomb = [(v_first, dc), (v_c, dal), (v_third, dcl), (v_cl, da)];
        build(
            at.manager,
            (at.dims, at.bases, host.molecule),
            (held, host.pool),
            cubic,
            (Store::new(&store[..q * o * m], c_occ, c, -1.0), &coulomb),
            (&density[..n * n], &rot.h_w[..q * q], 0.0),
            (pass, &mut rot.h_term[..]),
        )
    }

    /// Forms the fitted pairs c = L⁻ᵀ B and c′ = L⁻ᵀ B′ on gpu0.
    fn pairs_and_derivative(&mut self, gpu: &GpuResources, blas: Blas) -> Status {
        let Blas { e, qi, o2i, .. } = blas;
        let rot = rotation_tenants(&mut self.rotation);
        let factor = whole(&mut self.factor);
        let (mut pairs, mut pairs_l) = (whole(&mut self.pairs), whole(&mut rot.pairs));
        let (partner, partner_l) = rot.h_partners.split_at(e.blk);
        for (from, into) in [(partner, &mut pairs), (partner_l, &mut pairs_l)] {
            let mut up = home(&mut self.h_cx, "uploads'");
            up[..e.blk].copy_from_slice(from);
            self.h_cx = Some(turn_read!(gpu.stream().upload(into, up)?)?);
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, o2i, 1.0, &factor, qi, into, qi,
            )?;
        }
        Ok(())
    }

    /// Forms c^x over (C_occ, C_occ) and Y over (C̃_occ, C_occ) at c′
    /// and −¼ on gpu0, a run of atoms at a time.
    fn fits_and_derivative(
        &mut self,
        at: Manager<'_>,
        held: &mut Held<'_>,
        records: &mut ResidentScratch<'_>,
        orbitals: &Orbitals<'_>,
        rows: &MetricRows<'_>,
    ) -> Status {
        let Shape { atoms, most, .. } = self.shape;
        let Orbitals { n, o, c, .. } = *orbitals;
        let c_occ = part(&c, 0, n * o);
        let rot = rotation_tenants(&mut self.rotation);
        let factor = whole(&mut self.factor);
        let (pairs, pairs_l) = (whole(&mut self.pairs), whole(&mut rot.pairs));
        let (mut slab, mut term) = (whole(&mut self.slab), whole(&mut self.term));
        let (mut cx, mut cx_l) = (whole(&mut self.cx), whole(&mut rot.cx));
        for (left, (fitted, alpha), out) in [
            (c_occ, (&pairs, -0.5), &mut cx),
            (part(&rot.c_tilde, 0, n * o), (&pairs_l, -0.25), &mut cx_l),
        ] {
            at.manager.transform_derivative(
                at.dims,
                Bases::new(at.bases.0, at.bases.1),
                held,
                records,
                0..atoms,
                (left, o),
                (c_occ, o),
                rows.m1,
                (&mut slab, most),
                |gpu, run, derivative| {
                    gauge(
                        gpu,
                        rows,
                        &run,
                        &derivative,
                        Fitted {
                            factor: &factor,
                            pairs: fitted,
                            alpha,
                        },
                        &mut term,
                        out,
                    )
                },
            )?;
        }
        Ok(())
    }

    /// Transposes c^x and c^x′, symmetrizes c^x′, and writes each one's
    /// store, vectors and S on the host: the two fits' host ends.
    fn stores_and_derivative(
        &mut self,
        gpu: &GpuResources,
        e: Extents,
        space: Space,
        rdms: Functional<'_>,
    ) -> Result<(PinnedScratch<'a, f64>, PinnedScratch<'a, f64>)> {
        let Extents { q, o, blk, n3, .. } = e;
        let rot = rotation_tenants(&mut self.rotation);
        let (cx, mut ct) = (whole(&mut self.cx), whole(&mut self.ct));
        let (mut cx_l, mut ct_l) = (whole(&mut rot.cx), whole(&mut rot.ct));
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx, &mut ct)?;
        let mut fits = turn_read!(
            gpu.stream()
                .download(home(&mut self.h_cx, "first-order fits"), &cx)?
        )?;
        let mut fits_l = turn_read!(
            gpu.stream()
                .download(home(&mut rot.h_cx, "first-order fits' derivatives"), &cx_l)?
        )?;
        symmetrized(&mut fits_l[..n3 * blk], q, o);
        fits_l = turn_read!(gpu.stream().upload(&mut cx_l, fits_l)?)?;
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx_l, &mut ct_l)?;
        for (c, (cz, cz_l)) in fits
            .chunks_mut(blk)
            .zip(fits_l.chunks_mut(blk))
            .take(n3)
            .enumerate()
        {
            let at = c * blk..(c + 1) * blk;
            let vectors = 3 * q * c..3 * q * (c + 1);
            first_order(
                cz,
                &mut self.h_store[at.clone()],
                &mut self.h_vectors[vectors.clone()],
                space,
                rdms,
            );
            first_order(
                cz_l,
                &mut rot.h_store[at.clone()],
                &mut rot.h_first[vectors],
                space,
                rdms,
            );
            symmetrized(&mut self.h_store[at], q, o);
        }
        Ok((fits, fits_l))
    }

    /// Uploads S and S′ from the fits, transposes them, and writes the
    /// metric term of W^(z)′ = −½ sym(S^z′ cᵀ + S^z c′ᵀ) on the host.
    fn weight_derivative_term(
        &mut self,
        gpu: &GpuResources,
        pool: &HostPool,
        aux: &BasisSet,
        fits: PinnedScratch<'a, f64>,
        fits_l: PinnedScratch<'a, f64>,
        blas: Blas,
    ) -> Status {
        let Blas {
            e,
            qi,
            o2i,
            n3i,
            blkl,
            q2l,
        } = blas;
        let (q, n3) = (e.q, e.n3);
        let rot = rotation_tenants(&mut self.rotation);
        let (pairs, pairs_l) = (whole(&mut self.pairs), whole(&mut rot.pairs));
        let (mut cx, mut cx_l) = (whole(&mut self.cx), whole(&mut rot.cx));
        let (mut st, mut st_l) = (whole(&mut self.st), whole(&mut rot.st));
        let mut xw = whole(&mut self.x);
        self.h_cx = Some(turn_read!(gpu.stream().upload(&mut cx, fits)?)?);
        rot.h_cx = Some(turn_read!(gpu.stream().upload(&mut cx_l, fits_l)?)?);
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx, &mut st)?;
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx_l, &mut st_l)?;
        for (s, fitted, beta) in [(&cx_l, &pairs, 0.0), (&cx, &pairs_l, 1.0)] {
            gpu.gemm_strided_batched(
                OP_N, OP_T, qi, qi, o2i, 1.0, s, qi, blkl, fitted, qi, 0, beta, &mut xw, qi, q2l,
                n3i,
            )?;
        }
        let mut w = turn_read!(
            gpu.stream()
                .download(home(&mut self.h_x, "metric weights"), &xw)?
        )?;
        metric_weights(&mut w[..n3 * q * q], q);
        let (_, metric_term) = self.h_terms.split_at_mut(n3.pow(3));
        pool.install(|| metric_second_into(aux, &w, metric_term));
        self.h_x = Some(w);
        Ok(())
    }

    /// Runs the pass over two densities a coordinate, S(c^z′) over
    /// (C_occ, C_occ) and sym S(c^z) over (C_occ, C̃_occ), into the
    /// run's terms on the host.
    fn derivative_run(
        &mut self,
        at: Manager<'_>,
        held: &mut Held<'_>,
        run_scratch: &mut ResidentScratch<'_>,
        orbitals: &Orbitals<'_>,
        e: Extents,
    ) -> Status {
        let Extents { q, blk, n3, .. } = e;
        let Orbitals { n, o, c, .. } = *orbitals;
        let c_occ = part(&c, 0, n * o);
        let rot = rotation_tenants(&mut self.rotation);
        let (dc, da, dcl, dal) = (
            part(&rot.d_core, 0, n * n),
            part(&rot.d_act, 0, n * n),
            part(&rot.d_core_l, 0, n * n),
            part(&rot.d_act_l, 0, n * n),
        );
        let (h_vectors, h_store) = (&self.h_vectors, &self.h_store);
        let (h_first, h_store_l) = (&rot.h_first, &rot.h_store);
        let c_tilde_occ = part(&rot.c_tilde, 0, n * o);
        let coulomb: Vec<[CoulombPair<'_>; 2]> = (0..n3)
            .flat_map(|c| {
                let first = &h_vectors[3 * q * c..3 * q * (c + 1)];
                let first_l = &h_first[3 * q * c..3 * q * (c + 1)];
                [
                    [(&first_l[2 * q..], dc), (&first_l[..q], da)],
                    [(&first[2 * q..], dcl), (&first[..q], dal)],
                ]
            })
            .collect();
        let run: Vec<(Store<'_>, &[CoulombPair<'_>])> = (0..2 * n3)
            .map(|d| {
                let c = d / 2;
                let store = if d % 2 == 0 {
                    Store::new(&h_store_l[c * blk..(c + 1) * blk], c_occ, c_occ, -1.0)
                } else {
                    Store::new(&h_store[c * blk..(c + 1) * blk], c_occ, c_tilde_occ, -1.0)
                };
                (store, &coulomb[d][..])
            })
            .collect();
        at.manager.hessian_run(
            at.dims,
            Bases::new(at.bases.0, at.bases.1),
            held,
            run_scratch,
            &run,
            (&mut rot.h_run[..], None),
        )
    }

    /// Forms the Gram matrices at (S′, c) and (S, c′) on gpu0 and
    /// downloads them.
    fn gram_derivative(
        &mut self,
        gpu: &GpuResources,
        rows: &MetricRows<'_>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let rot = rotation_tenants(&mut self.rotation);
        let (mut cx, ct, st) = (
            whole(&mut self.cx),
            whole(&mut self.ct),
            whole(&mut self.st),
        );
        let (ct_l, st_l) = (whole(&mut rot.ct), whole(&mut rot.st));
        let (mut z, mut gram) = (whole(&mut self.z), whole(&mut self.gram));
        gpu.stream().zero(&mut gram)?;
        for (s, f) in [(&st_l, &ct), (&st, &ct_l)] {
            gram_add(gpu, rows, s, f, &mut cx, &mut z, &mut gram)?;
        }
        turn_read!(
            gpu.stream()
                .download(home(&mut self.h_gram, "Gram matrices"), &gram)?
        )
    }
}
