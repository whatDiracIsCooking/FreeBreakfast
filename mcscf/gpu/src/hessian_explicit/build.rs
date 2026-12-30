//! Builds the explicit two-electron part's five pieces at fixed orbitals.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, LEFT, LOWER, NON_UNIT, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Bases, CrossSide, EriDims, EriManager, FitOf, HessianInto, Store};

use super::gauge::{Factors, Fit, Room, Runs, gram_of, r_gauge};
#[cfg(doc)]
use super::least;
use super::{GPU0, Orbitals, Passes, Pieces, SIDES, Shape, Stores, Tenants};
use crate::gradient::{self, whole};
use crate::{OP_N, OP_T, as_i32, home};

/// The extents the BLAS takes, each within the contracts' i32.
struct Extents {
    ni: i32,
    qi: i32,
    ai: i32,
    a2i: i32,
    ci: i32,
}

/// The functional `E_ω(γ, Γ)`: γ, Γ and the core's switch ω.
#[derive(Clone, Copy)]
struct Functional<'f> {
    gamma: &'f [f64],
    gamma2: &'f [f64],
    omega: f64,
}

/// The fitted vectors of step 2 in the tenants' host end: d_c, d_a, the
/// explicit pass's first pair's ω d_c + d_a and the first Coulomb side's
/// ω d_c + 2 d_a.
struct Vectors<'v> {
    d_c: &'v [f64],
    d_a: &'v [f64],
    v: &'v [f64],
    v_side: &'v [f64],
}

impl<'v> Vectors<'v> {
    /// The four vectors of `n_aux` each from the front of `end`.
    fn of(end: &'v [f64], q: usize) -> Self {
        let (d_c, rest) = end.split_at(q);
        let (d_a, rest) = rest.split_at(q);
        let (v, v_side) = rest.split_at(q);
        Self {
            d_c,
            d_a,
            v,
            v_side: &v_side[..q],
        }
    }
}

impl<'a> Tenants<'a> {
    /// The explicit two-electron part's five pieces into `into` (the
    /// module's table), for the functional `E_ω(γ, Γ)` at the orbitals `c`,
    /// `n_ao × n_mo` on gpu0: columns `[0, n_core)` the core, then `n_act`
    /// active, then the virtuals. γ, Γ and ω are [`gradient::build`]'s, on
    /// the host in `make_rdm12`'s spin-summed convention: one root's, or a
    /// mix's. `metric` is the fit's metric `(P|Q)`, `n_aux²` on gpu0,
    /// factored here, and `m1` M¹ on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A
    /// the centre of P at `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`). `store` and `partner` are the host's
    /// `n_aux × n_occ × n_occ`: on return [`gradient::store`]'s partner T
    /// and its store, fitted by [`EriManager::fit`].
    ///
    /// The tenants run as often as the body calls them, a root after a
    /// root, and no gradient pass runs: the store is [`gradient::store`]'s
    /// and the pairs the module's own. The manager is the SCF's, made at a
    /// least holding [`least`]'s, its passes over every GPU with the GPU
    /// guards and the manager's in `held`; `bases` are the orbital and aux
    /// sets it was built for.
    ///
    /// # Errors
    /// `Unsupported` for a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]), before anything is enqueued; an
    /// enqueue's, a launch's or a read's failure, and the manager calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took a
    /// host end of the tenants with it.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.a, n_act)
            && eq!(self.shape.atoms, bases.0.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux).checked_mul(n_act * n_act)),
        "every coordinate's active block, 3 n_atom n_aux n_act², is a 32-bit extent"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux),
        "C is n_ao × n_mo, the metric n_aux² and M¹ 3 n_aux²"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * (n_core + n_act))
            && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_occ"
    )]
    #[debug_requires(
        [
            into.three_center.len(),
            into.cross_coulomb.len(),
            into.cross_exchange.len(),
            into.cross_active.len(),
        ]
        .iter()
        .all(|&len| len == 9 * self.shape.atoms * self.shape.atoms)
            && eq!(into.w.len(), dims.n_aux * dims.n_aux),
        "each piece is 3 n_atom × 3 n_atom and W n_aux²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn build(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        mut into: Pieces<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let _ = n_mo;
        let n = self.shape.n;
        let (nc, a) = (n_core, n_act);
        // The extents the BLAS takes, each within the contracts' i32.
        let extents = Extents {
            ni: as_i32(n)?,
            qi: as_i32(self.shape.q)?,
            ai: as_i32(a)?,
            a2i: as_i32(a * a)?,
            ci: as_i32(nc)?,
        };
        let orbitals = Orbitals {
            c,
            core: part(&c, 0, n * nc.max(1)),
            act: part(&c, n * nc, n * a),
            occ: part(&c, 0, n * (nc + a)),
            nc,
            a,
        };
        let functional = Functional {
            gamma,
            gamma2,
            omega,
        };
        let mut passes = Passes {
            manager,
            dims,
            basis: bases.0,
            aux: bases.1,
            held,
        };
        let mut stores = Stores { store, partner };

        self.explicit_densities(
            passes.held.gpu(GPU0),
            &orbitals,
            &extents,
            &functional,
            &metric,
        )?;
        self.fit_vectors(&mut passes, omega)?;
        self.fit_store(&mut passes, &orbitals, &functional, &mut stores, into.w)?;
        let sides = self.exchange_slabs(passes.held.gpu(GPU0), &orbitals, &extents, &stores)?;
        let sides = self.explicit_pass(&mut passes, &orbitals, m1, &stores, sides, &mut into)?;
        let [side, partner_side] = sides;
        self.h_side = Some(side);
        self.h_partner_side = Some(partner_side);
        self.fit_active_pairs(passes.held.gpu(GPU0), &orbitals, &extents, stores.partner)?;
        self.active_blocks(&mut passes, &orbitals, m1)?;
        self.active_gram(passes.held.gpu(GPU0), a, gamma2, into.cross_active)
    }

    /// Step 1, on gpu0: D_c, D_a, the first Coulomb side's ω D_c + 2 D_a
    /// into D, C_occ G and the metric's factor.
    #[track_caller]
    fn explicit_densities(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
        functional: &Functional<'_>,
        metric: &Part<'_, f64>,
    ) -> Status {
        let Shape { n, q, .. } = self.shape;
        let Orbitals {
            core: c_core,
            act: c_act_orbitals,
            nc,
            a,
            ..
        } = *orbitals;
        let Extents { ni, ai, ci, .. } = *extents;
        let Functional { gamma, omega, .. } = *functional;
        let Tenants {
            d,
            d_core,
            d_act,
            gamma: gamma_device,
            half,
            right,
            factor,
            tile,
            flag,
            h_gamma,
            ..
        } = self;
        let (mut d, mut d_core, mut d_act) = (whole(d), whole(d_core), whole(d_act));
        let (mut gamma_device, mut half, mut right) =
            (whole(gamma_device), whole(half), whole(right));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let mut up = home(h_gamma, "γ");
        up.copy_from_slice(gamma);
        *h_gamma = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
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
            // C_occ G's core columns, ω C_core.
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ci,
                omega,
                &c_core,
                ni,
                0.0,
                &c_core,
                ni,
                &mut part_mut(&mut right, 0, n * nc),
                ni,
            )?;
        } else {
            gpu.stream().zero(&mut d_core)?;
        }
        // C_act γ, C_occ G's active columns, and D_a = (C_act γ) C_actᵀ.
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
        gpu.geam(
            OP_N, OP_N, ni, ni, omega, &d_core, ni, 2.0, &d_act, ni, &mut d, ni,
        )?;
        gpu.stream().copy_device(&mut factor, metric)?;
        // The manager factored this metric at its build and refused one
        // not positive definite: the flag is not read.
        fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)
    }

    /// Step 2: the fitted vectors d_c, d_a, the explicit pass's first
    /// pair's ω d_c + d_a and the first Coulomb side's ω d_c + 2 d_a.
    fn fit_vectors(&mut self, passes: &mut Passes<'_, '_>, omega: f64) -> Status {
        let Shape { n, q, .. } = self.shape;
        let Tenants {
            d_core,
            d_act,
            h_vectors,
            ..
        } = self;
        let (d_core, d_act) = (whole(d_core), whole(d_act));
        let (manager, dims, basis) = (passes.manager, passes.dims, passes.basis);
        let (d_c, rest) = h_vectors.split_at_mut(q);
        let (d_a, rest) = rest.split_at_mut(q);
        let (v, v_side) = rest.split_at_mut(q);
        let v_side = &mut v_side[..q];
        manager.coulomb_vector(dims, basis, passes.held, part(&d_core, 0, n * n), d_c)?;
        manager.coulomb_vector(dims, basis, passes.held, part(&d_act, 0, n * n), d_a)?;
        for (((v, s), c), a) in v.iter_mut().zip(v_side.iter_mut()).zip(&*d_c).zip(&*d_a) {
            *v = omega * c + a;
            *s = omega * c + 2.0 * a;
        }
        Ok(())
    }

    /// Step 3: the gradient's store and partner, the store fitted in place
    /// with its Wᴷ, then the two pairs' Wᴶ onto it, which is what the
    /// gradient's pass leaves, without the pass.
    fn fit_store(
        &mut self,
        passes: &mut Passes<'_, '_>,
        orbitals: &Orbitals<'_>,
        functional: &Functional<'_>,
        stores: &mut Stores<'_>,
        w: &mut [f64],
    ) -> Status {
        let q = self.shape.q;
        let (manager, dims) = (passes.manager, passes.dims);
        let Functional {
            gamma,
            gamma2,
            omega,
        } = *functional;
        let Vectors { d_c, d_a, v, .. } = Vectors::of(&self.h_vectors, q);
        gradient::store(
            manager,
            (dims, passes.basis),
            passes.held,
            orbitals.occ,
            (orbitals.nc, orbitals.a),
            (gamma, gamma2, omega),
            (&mut *stores.store, &mut *stores.partner),
        )?;
        manager.fit(
            dims,
            passes.held,
            &mut self.fit,
            usize::MAX,
            FitOf::host(&mut *stores.store, &*stores.partner),
            w,
        )?;
        gradient::add_coulomb_weight(w, q, &[(v, d_c), (d_c, d_a)]);
        Ok(())
    }

    /// Step 4: the exchange sides' slabs, `(Q, i, p)` at `Q + n_aux (i +
    /// n_core p)`, the host ends taken and handed back: c over (C_core,
    /// C_occ), L⁻ᵀ times the partner's core rows, and the fitted store's
    /// core rows.
    #[track_caller]
    fn exchange_slabs(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
        stores: &Stores<'_>,
    ) -> Result<[PinnedScratch<'a, f64>; SIDES]> {
        let q = self.shape.q;
        let (nc, o) = (orbitals.nc, orbitals.nc + orbitals.a);
        let qi = extents.qi;
        let (store, partner) = (&*stores.store, &*stores.partner);
        let Tenants {
            factor,
            core,
            h_side,
            h_partner_side,
            ..
        } = self;
        let (factor, mut core) = (whole(factor), whole(core));
        let (mut side, mut partner_side) = (home(h_side, "side"), home(h_partner_side, "side"));
        if nc > 0 {
            for p in 0..o {
                for i in 0..nc {
                    let (from, to) = (q * (i + o * p), q * (i + nc * p));
                    side[to..to + q].copy_from_slice(&partner[from..from + q]);
                    partner_side[to..to + q].copy_from_slice(&store[from..from + q]);
                }
            }
            side = turn_read!(gpu.stream().upload(&mut core, side)?)?;
            fb_recipes::trsm(
                gpu,
                LEFT,
                LOWER,
                OP_T,
                NON_UNIT,
                qi,
                as_i32(nc * o)?,
                1.0,
                &factor,
                qi,
                &mut core,
                qi,
            )?;
            side = turn_read!(gpu.stream().download(side, &core)?)?;
        }
        Ok([side, partner_side])
    }

    /// Step 5: the explicit pass over the gradient's store and pairs, with
    /// the J and core-exchange cross sides, whose slabs `sides` it hands
    /// back.
    fn explicit_pass(
        &mut self,
        passes: &mut Passes<'_, '_>,
        orbitals: &Orbitals<'_>,
        m1: Part<'_, f64>,
        stores: &Stores<'_>,
        sides: [PinnedScratch<'a, f64>; SIDES],
        into: &mut Pieces<'_>,
    ) -> Result<[PinnedScratch<'a, f64>; SIDES]> {
        let Shape { n, q, .. } = self.shape;
        let Orbitals {
            core: c_core,
            occ: c_occ,
            nc,
            a,
            ..
        } = *orbitals;
        let o = nc + a;
        let Tenants {
            d,
            d_core,
            d_act,
            right,
            h_vectors,
            pass,
            ..
        } = self;
        let (d, d_core, d_act, right) = (whole(d), whole(d_core), whole(d_act), whole(right));
        let Vectors { d_c, v, v_side, .. } = Vectors::of(h_vectors, q);
        let Pieces {
            three_center,
            cross_coulomb,
            cross_exchange,
            ..
        } = into;
        let [side, partner_side] = sides;
        {
            let sides = (nc > 0).then(|| {
                let first = CrossSide::new(
                    &side[..q * nc * o],
                    c_core,
                    c_occ,
                    (v_side, part(&d, 0, n * n)),
                );
                let second = CrossSide::new(
                    &partner_side[..q * nc * o],
                    c_core,
                    part(&right, 0, n * o),
                    (d_c, part(&d_core, 0, n * n)),
                );
                [[first, second]]
            });
            if sides.is_none() {
                cross_coulomb.fill(0.0);
                cross_exchange.fill(0.0);
            }
            let cross = sides.as_ref().map(|sides| {
                (
                    m1,
                    &sides[..],
                    [&mut **cross_coulomb, &mut **cross_exchange],
                )
            });
            passes.manager.hessian(
                passes.dims,
                Bases::new(passes.basis, passes.aux),
                passes.held,
                pass,
                &[(v, part(&d_core, 0, n * n)), (d_c, part(&d_act, 0, n * n))],
                Store::new(&*stores.store, c_occ, c_occ, -1.0),
                HessianInto {
                    three_center,
                    exchange: None,
                    gradient: None,
                    cross,
                    localized: None,
                },
            )?;
        }
        Ok([side, partner_side])
    }

    /// Step 6: the active pairs fitted, c_aa = L⁻ᵀ T_aa, `(Q, u, t)` at
    /// `Q + n_aux (u + n_act t)` as the derivative's blocks.
    #[track_caller]
    fn fit_active_pairs(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        extents: &Extents,
        partner: &[f64],
    ) -> Status {
        let q = self.shape.q;
        let (nc, a) = (orbitals.nc, orbitals.a);
        let o = nc + a;
        let Extents { qi, a2i, .. } = *extents;
        let Tenants {
            factor,
            c_act,
            h_act,
            ..
        } = self;
        let (factor, mut c_act) = (whole(factor), whole(c_act));
        let mut up = home(h_act, "active pairs");
        for t in 0..a {
            for u in 0..a {
                let (from, to) = (q * (nc + u + o * (nc + t)), q * (u + a * t));
                up[to..to + q].copy_from_slice(&partner[from..from + q]);
            }
        }
        *h_act = Some(turn_read!(gpu.stream().upload(&mut c_act, up)?)?);
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, a2i, 1.0, &factor, qi, &mut c_act, qi,
        )
    }

    /// Step 7: every coordinate's active block in the r gauge.
    fn active_blocks(
        &mut self,
        passes: &mut Passes<'_, '_>,
        orbitals: &Orbitals<'_>,
        m1: Part<'_, f64>,
    ) -> Status {
        let Shape { q, most, .. } = self.shape;
        let (c_act_orbitals, a) = (orbitals.act, orbitals.a);
        let blk = q * a * a;
        let Tenants {
            factor,
            c_act,
            slab,
            metric_term,
            blocks,
            records,
            ..
        } = self;
        let (factor, c_act) = (whole(factor), whole(c_act));
        let (mut slab, mut metric_term, mut blocks) =
            (whole(slab), whole(metric_term), whole(blocks));
        r_gauge(
            passes,
            records,
            Factors {
                left: c_act_orbitals,
                right: c_act_orbitals,
                a,
            },
            Fit {
                m1,
                factor: part(&factor, 0, q * q),
                pairs: part(&c_act, 0, blk),
            },
            Room {
                slab: &mut slab,
                metric_term: &mut metric_term,
                blocks: &mut blocks,
            },
            most,
        )
    }

    /// Step 8: the Gram matrix `Σ Γ r^x r^y`, and down into `cross_active`.
    #[track_caller]
    fn active_gram(
        &mut self,
        gpu: &GpuResources,
        a: usize,
        gamma2: &[f64],
        cross_active: &mut [f64],
    ) -> Status {
        let Shape { q, atoms, most, .. } = self.shape;
        let (a2, n3) = (a * a, 3 * atoms);
        let blk = q * a2;
        let Tenants {
            gamma2: gamma2_device,
            metric_term,
            blocks,
            gram,
            h_gamma2,
            h_gram,
            ..
        } = self;
        let (mut gamma2_device, mut metric_term) = (whole(gamma2_device), whole(metric_term));
        let (blocks, mut gram) = (whole(blocks), whole(gram));
        let mut up = home(h_gamma2, "Γ");
        up.copy_from_slice(gamma2);
        *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
        gram_of(
            gpu,
            part(&blocks, 0, n3 * blk),
            part(&blocks, 0, n3 * blk),
            part(&gamma2_device, 0, a2 * a2),
            &mut metric_term,
            &mut gram,
            Runs { q, a2, n3, most },
        )?;
        let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
        cross_active.copy_from_slice(&back[..n3 * n3]);
        *h_gram = Some(back);
        Ok(())
    }
}
