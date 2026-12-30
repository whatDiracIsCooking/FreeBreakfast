//! Holds steps 1 to 3 of [`Tenants::rotated`]'s walk: the densities, the
//! fitted vectors and the widened store.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, Part, part, part_mut};
use fb_core_gpu::turn_read;

use super::super::{GPU0, Orbitals, Passes, Rotation, Shape, Stores, Tenants};
use super::{Extents, Rdms, Vectors, rotation_of};
use crate::gradient::{self, whole};
use crate::{OP_N, OP_T, home};

impl<'a> Tenants<'a> {
    /// Step 1, on gpu0: K's host end, C̃_occ = C K_occ and P± = C_occ ±
    /// C̃_occ; D_c, D̄_a and the side D_c + 2 D̄_a; D_cL, D_aL and the side
    /// D_cL + 2 D_aL; C_occ G at ω = 1; the metric's factor.
    #[track_caller]
    pub(super) fn rotated_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
        rdms: &Rdms<'_>,
        metric: Part<'_, f64>,
        kappa: Part<'_, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let k = self.rotated_orbitals(gpu, orbitals, extents, rdms.gamma, kappa)?;
        self.rotated_core_densities(gpu, orbitals, extents)?;
        self.rotated_active_densities(gpu, orbitals, extents)?;
        self.side_densities(gpu, orbitals, extents, rdms, metric)?;
        Ok(k)
    }

    /// γ̄ up, K's host end down, which it returns, C̃_occ = C K_occ and
    /// P± = C_occ ± C̃_occ.
    #[track_caller]
    fn rotated_orbitals(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
        gamma: &[f64],
        kappa: Part<'_, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Shape { m, .. } = self.shape;
        let o = orbitals.nc + orbitals.a;
        let Extents { ni, mi, oi, .. } = *extents;
        let (c, c_occ) = (orbitals.c, orbitals.occ);
        let Tenants {
            gamma: gamma_device,
            h_gamma,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            plus,
            minus,
            h_kappa,
            ..
        } = rotation_of(rotation);
        let mut gamma_device = whole(gamma_device);
        let (mut c_tilde, mut plus, mut minus) = (whole(c_tilde), whole(plus), whole(minus));
        let mut up = home(h_gamma, "γ");
        up.copy_from_slice(gamma);
        *h_gamma = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
        let k = turn_read!(gpu.stream().download(home(h_kappa, "K"), &kappa)?)?;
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
        for (sign, into) in [(1.0, &mut plus), (-1.0, &mut minus)] {
            gpu.geam(
                OP_N, OP_N, ni, oi, 1.0, &c_occ, ni, sign, &c_tilde, ni, into, ni,
            )?;
        }
        Ok(k)
    }

    /// D_c, D_cL and C_occ G's core columns; zeros without a core.
    fn rotated_core_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
    ) -> Status {
        let n = self.shape.n;
        let (c_core, nc) = (orbitals.core, orbitals.nc);
        let Extents { ni, ci, .. } = *extents;
        let Tenants {
            d_core,
            right,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            d_core: d_core_l,
            ..
        } = rotation_of(rotation);
        let (mut d_core, mut right) = (whole(d_core), whole(right));
        let (c_tilde, mut d_core_l) = (whole(c_tilde), whole(d_core_l));
        let c_tilde_core = part(&c_tilde, 0, n * nc.max(1));
        if nc > 0 {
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
            for (left, right_factor, beta) in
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
                    right_factor,
                    ni,
                    beta,
                    &mut d_core_l,
                    ni,
                )?;
            }
            gpu.stream()
                .copy_device(&mut part_mut(&mut right, 0, n * nc), &c_core)?;
        } else {
            gpu.stream().zero(&mut d_core)?;
            gpu.stream().zero(&mut d_core_l)?;
        }
        Ok(())
    }

    /// C_act γ̄, C_occ G's active columns, D̄_a = (C_act γ̄) C_actᵀ and
    /// D_aL = C̃_act (C_act γ̄)ᵀ + (C_act γ̄) C̃_actᵀ.
    fn rotated_active_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
    ) -> Status {
        let n = self.shape.n;
        let (c_act_orbitals, nc, a) = (orbitals.act, orbitals.nc, orbitals.a);
        let Extents { ni, ai, .. } = *extents;
        let Tenants {
            d_act,
            gamma: gamma_device,
            half,
            right,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            d_act: d_act_l,
            ..
        } = rotation_of(rotation);
        let (mut d_act, gamma_device) = (whole(d_act), whole(gamma_device));
        let (mut half, mut right) = (whole(half), whole(right));
        let (c_tilde, mut d_act_l) = (whole(c_tilde), whole(d_act_l));
        let c_tilde_act = part(&c_tilde, n * nc, n * a);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            ai,
            ai,
            1.0,
            &c_act_orbitals,
            ni,
            &gamma_device,
            ai,
            0.0,
            &mut half,
            ni,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut right, n * nc, n * a), &half)?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            ai,
            1.0,
            &half,
            ni,
            &c_act_orbitals,
            ni,
            0.0,
            &mut d_act,
            ni,
        )?;
        let half_part = part(&half, 0, n * a);
        for (left, right_factor, beta) in [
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
                right_factor,
                ni,
                beta,
                &mut d_act_l,
                ni,
            )?;
        }
        Ok(())
    }

    /// The Coulomb sides D_c + 2 D̄_a and D_cL + 2 D_aL, the base's C_occ
    /// G_b and D_b, and the metric's factor.
    #[track_caller]
    fn side_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
        rdms: &Rdms<'_>,
        metric: Part<'_, f64>,
    ) -> Status {
        let Shape { n, q, .. } = self.shape;
        let (c_core, c_act_orbitals) = (orbitals.core, orbitals.act);
        let (nc, a, base) = (orbitals.nc, orbitals.a, rdms.base);
        let Extents { ni, ai, .. } = *extents;
        let Tenants {
            d,
            d_core,
            d_act,
            gamma: gamma_device,
            half,
            factor,
            tile,
            flag,
            h_gamma,
            rotation,
            ..
        } = self;
        let Rotation {
            d_core: d_core_l,
            d_act: d_act_l,
            d_side,
            d_base,
            right_base,
            ..
        } = rotation_of(rotation);
        let (mut d, d_core, d_act) = (whole(d), whole(d_core), whole(d_act));
        let (mut gamma_device, mut half) = (whole(gamma_device), whole(half));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let (d_core_l, d_act_l, mut d_side) = (whole(d_core_l), whole(d_act_l), whole(d_side));
        let (mut d_base, mut right_base) = (whole(d_base), whole(right_base));
        gpu.geam(
            OP_N, OP_N, ni, ni, 1.0, &d_core, ni, 2.0, &d_act, ni, &mut d, ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            1.0,
            &d_core_l,
            ni,
            2.0,
            &d_act_l,
            ni,
            &mut d_side,
            ni,
        )?;
        // The base's C_act γ_b in C_act γ̄'s tenant, spent: C_occ G_b
        // and D_b = (C_act γ_b) C_actᵀ.
        if let Some((gamma_b, _)) = base {
            let mut up = home(h_gamma, "γ");
            up.copy_from_slice(gamma_b);
            *h_gamma = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ai,
                ai,
                1.0,
                &c_act_orbitals,
                ni,
                &gamma_device,
                ai,
                0.0,
                &mut half,
                ni,
            )?;
            if nc > 0 {
                gpu.stream()
                    .copy_device(&mut part_mut(&mut right_base, 0, n * nc), &c_core)?;
            }
            gpu.stream()
                .copy_device(&mut part_mut(&mut right_base, n * nc, n * a), &half)?;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                1.0,
                &half,
                ni,
                &c_act_orbitals,
                ni,
                0.0,
                &mut d_base,
                ni,
            )?;
        }
        gpu.stream().copy_device(&mut factor, &metric)?;
        // The manager factored this metric at its build and refused one
        // not positive definite: the flag is not read.
        fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)
    }

    /// Step 2: the fitted vectors d_c, d̄_a, d_cL, d_aL, then the pairs'
    /// d_aL + d_cL and d_c + d̄_a, and the sides' d_c + 2 d̄_a and d_cL +
    /// 2 d_aL; with a base, d_b, its pair's d_c + d_b merged into the
    /// first, D_b into D_aL's tenant for the second, and its first side's
    /// D_c + 2 D_b in D_b's and d_c + 2 d_b.
    pub(super) fn rotated_vectors(
        &mut self,
        passes: &mut Passes<'_, '_>,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
        rdms: &Rdms<'_>,
    ) -> Status {
        let Shape { n, q, .. } = self.shape;
        let (c_act_orbitals, base) = (orbitals.act, rdms.base);
        let Extents { ni, ai, .. } = *extents;
        let (manager, dims) = (passes.manager, passes.dims);
        let bases = (passes.basis, passes.aux);
        let held = &mut *passes.held;
        let Tenants {
            d_core,
            d_act,
            half,
            rotation,
            ..
        } = self;
        let Rotation {
            d_core: d_core_l,
            d_act: d_act_l,
            d_base,
            h_vectors,
            ..
        } = rotation_of(rotation);
        let (d_core, d_act, half) = (whole(d_core), whole(d_act), whole(half));
        let (d_core_l, mut d_act_l, mut d_base) = (whole(d_core_l), whole(d_act_l), whole(d_base));
        let (d_c, rest) = h_vectors.split_at_mut(q);
        let (d_sa, rest) = rest.split_at_mut(q);
        let (d_cl, rest) = rest.split_at_mut(q);
        let (d_al, rest) = rest.split_at_mut(q);
        let (v1, rest) = rest.split_at_mut(q);
        let (v3, rest) = rest.split_at_mut(q);
        let (v_side, rest) = rest.split_at_mut(q);
        let (v_side_l, rest) = rest.split_at_mut(q);
        let (d_b, v_side_b) = rest.split_at_mut(q);
        let v_side_b = &mut v_side_b[..q];
        for (density, into) in [
            (&d_core, &mut *d_c),
            (&d_act, &mut *d_sa),
            (&d_core_l, &mut *d_cl),
            (&d_act_l, &mut *d_al),
        ] {
            manager.coulomb_vector(dims, bases.0, held, part(density, 0, n * n), into)?;
        }
        if base.is_some() {
            manager.coulomb_vector(dims, bases.0, held, part(&d_base, 0, n * n), d_b)?;
            let gpu = held.gpu(GPU0);
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                1.0,
                &half,
                ni,
                &c_act_orbitals,
                ni,
                1.0,
                &mut d_act_l,
                ni,
            )?;
            gpu.stream().copy_device(&mut d_base, &d_core)?;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                2.0,
                &half,
                ni,
                &c_act_orbitals,
                ni,
                1.0,
                &mut d_base,
                ni,
            )?;
        }
        for i in 0..q {
            v1[i] = d_al[i] + d_cl[i];
            v3[i] = d_c[i] + d_sa[i];
            v_side[i] = d_c[i] + 2.0 * d_sa[i];
            v_side_l[i] = d_cl[i] + 2.0 * d_al[i];
            if base.is_some() {
                v1[i] += d_c[i] + d_b[i];
                v_side_b[i] = d_c[i] + 2.0 * d_b[i];
            }
        }
        Ok(())
    }

    /// Step 3: T^w, the widened store at the base's functional (a zero one
    /// without) and (γ̄, Γ̄) with K folded in, fitted in place with its
    /// Wᴷ, then the pairs' Wᴶ onto it, the base's (d_c + d_b, d_c) in the
    /// first's merged vector.
    pub(super) fn rotated_store(
        &mut self,
        passes: &mut Passes<'_, '_>,
        orbitals: &Orbitals<'_>,
        rdms: &Rdms<'_>,
        k: &[f64],
        stores: &mut Stores<'_>,
        w: &mut [f64],
    ) -> Status {
        let Shape { m, q, .. } = self.shape;
        let (c, c_occ, nc, a) = (orbitals.c, orbitals.occ, orbitals.nc, orbitals.a);
        let (o, a2) = (nc + a, a * a);
        let Rdms {
            gamma,
            gamma2,
            base,
        } = *rdms;
        let (store, partner) = (&mut *stores.store, &mut *stores.partner);
        let (manager, dims) = (passes.manager, passes.dims);
        let bases = (passes.basis, passes.aux);
        let held = &mut *passes.held;
        let Tenants { fit, rotation, .. } = self;
        let Rotation {
            h_tmp,
            h_zero,
            h_vectors,
            ..
        } = rotation_of(rotation);
        let Vectors {
            d_c,
            d_sa,
            d_cl,
            d_al,
            v1,
            v3,
            d_b,
            ..
        } = Vectors::of(h_vectors, q);
        manager.transform(dims, bases.0, held, (c, m), (c_occ, o), (None, partner))?;
        store.fill(0.0);
        h_zero.fill(0.0);
        let (zero, zero2) = h_zero.split_at(a2);
        let functional = match base {
            Some((gamma_b, gamma2_b)) => (gamma_b, gamma2_b, 1.0),
            None => (zero, &zero2[..a2 * a2], 0.0),
        };
        gradient::widened_store(
            partner,
            store,
            &mut h_tmp[..q * o * o],
            (q, nc, a, m),
            &k[..m * m],
            (functional, (gamma, gamma2)),
        );
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            (None, store),
            (None, partner),
            w,
        )?;
        gradient::add_coulomb_weight(w, q, &[(v1, d_c), (d_c, d_al), (v3, d_cl), (d_cl, d_sa)]);
        if base.is_some() {
            gradient::add_coulomb_weight(w, q, &[(d_c, d_b)]);
        }
        Ok(())
    }
}
