//! Builds the explicit two-electron part's five pieces at fixed orbitals.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{DeviceSlice, LEFT, LOWER, NON_UNIT, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{CrossSide, EriDims, EriManager, HessianInto, Store};

use super::gauge::{gram_of, r_gauge};
#[cfg(doc)]
use super::least;
use super::{GPU0, Pieces, Shape, Tenants};
use crate::gradient::{self, whole};
use crate::{OP_N, OP_T, as_i32, home};

impl Tenants<'_> {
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
        reason = "the manager's passes, the orbitals, the functional, the fit and where each piece goes"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, piece by piece")]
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
        into: Pieces<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let _ = n_mo;
        let Shape {
            n, q, atoms, most, ..
        } = self.shape;
        let (nc, a, o) = (n_core, n_act, n_core + n_act);
        let (a2, n3) = (a * a, 3 * atoms);
        let blk = q * a2;
        let Pieces {
            three_center,
            cross_coulomb,
            cross_exchange,
            cross_active,
            w,
        } = into;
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
            core,
            c_act,
            gamma2: gamma2_device,
            slab,
            metric_term,
            blocks,
            gram,
            h_gamma,
            h_gamma2,
            h_side,
            h_partner_side,
            h_act,
            h_vectors,
            h_gram,
            fit,
            pass,
            records,
            ..
        } = self;
        let (mut d, mut d_core, mut d_act) = (whole(d), whole(d_core), whole(d_act));
        let (mut gamma_device, mut half, mut right) =
            (whole(gamma_device), whole(half), whole(right));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let (mut core, mut c_act, mut gamma2_device) =
            (whole(core), whole(c_act), whole(gamma2_device));
        let (mut slab, mut metric_term) = (whole(slab), whole(metric_term));
        let (mut blocks, mut gram) = (whole(blocks), whole(gram));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, qi, ai, a2i, ci) = (as_i32(n)?, as_i32(q)?, as_i32(a)?, as_i32(a2)?, as_i32(nc)?);
        let c_core = part(&c, 0, n * nc.max(1));
        let c_act_orbitals = part(&c, n * nc, n * a);
        let c_occ = part(&c, 0, n * o);

        // 1. On gpu0: D_c, D_a, the first Coulomb side's ω D_c + 2 D_a into
        //    D, C_occ G and the metric's factor.
        {
            let gpu = held.gpu(GPU0);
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
            gpu.stream().copy_device(&mut factor, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read.
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
        }

        // 2. The fitted vectors: d_c, d_a, the explicit pass's first pair's
        //    ω d_c + d_a and the first Coulomb side's ω d_c + 2 d_a.
        let (d_c, rest) = h_vectors.split_at_mut(q);
        let (d_a, rest) = rest.split_at_mut(q);
        let (v, v_side) = rest.split_at_mut(q);
        let v_side = &mut v_side[..q];
        manager.coulomb_vector(dims, bases.0, held, part(&d_core, 0, n * n), d_c)?;
        manager.coulomb_vector(dims, bases.0, held, part(&d_act, 0, n * n), d_a)?;
        for (((v, s), c), a) in v.iter_mut().zip(v_side.iter_mut()).zip(&*d_c).zip(&*d_a) {
            *v = omega * c + a;
            *s = omega * c + 2.0 * a;
        }
        let (d_c, d_a, v, v_side) = (&*d_c, &*d_a, &*v, &*v_side);

        // 3. The gradient's store and partner, the store fitted in place
        //    with its Wᴷ, then the two pairs' Wᴶ onto it: what the gradient's
        //    pass leaves, without the pass.
        gradient::store(
            manager,
            (dims, bases.0),
            held,
            c_occ,
            (nc, a),
            (gamma, gamma2, omega),
            (store, partner),
        )?;
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            (None, store),
            (None, partner),
            w,
        )?;
        gradient::add_coulomb_weight(w, q, &[(v, d_c), (d_c, d_a)]);

        // 4. The exchange sides' slabs, `(Q, i, p)` at `Q + n_aux (i +
        //    n_core p)`: c over (C_core, C_occ), L⁻ᵀ times the partner's
        //    core rows, and the fitted store's core rows.
        let (mut side, mut partner_side) = (home(h_side, "side"), home(h_partner_side, "side"));
        if nc > 0 {
            for p in 0..o {
                for i in 0..nc {
                    let (from, to) = (q * (i + o * p), q * (i + nc * p));
                    side[to..to + q].copy_from_slice(&partner[from..from + q]);
                    partner_side[to..to + q].copy_from_slice(&store[from..from + q]);
                }
            }
            let gpu = held.gpu(GPU0);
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

        // 5. The explicit pass over the gradient's store and pairs, with the
        //    J and core-exchange cross sides.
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
            let cross = sides
                .as_ref()
                .map(|sides| (m1, &sides[..], [&mut *cross_coulomb, &mut *cross_exchange]));
            manager.hessian(
                dims,
                bases,
                held,
                pass,
                &[(v, part(&d_core, 0, n * n)), (d_c, part(&d_act, 0, n * n))],
                Store::new(&*store, c_occ, c_occ, -1.0),
                HessianInto {
                    three_center,
                    exchange: None,
                    gradient: None,
                    cross,
                    localized: None,
                },
            )?;
        }
        *h_side = Some(side);
        *h_partner_side = Some(partner_side);

        // 6. The active pairs fitted, c_aa = L⁻ᵀ T_aa, `(Q, u, t)` at
        //    `Q + n_aux (u + n_act t)` as the derivative's blocks.
        {
            let mut up = home(h_act, "active pairs");
            for t in 0..a {
                for u in 0..a {
                    let (from, to) = (q * (nc + u + o * (nc + t)), q * (u + a * t));
                    up[to..to + q].copy_from_slice(&partner[from..from + q]);
                }
            }
            let gpu = held.gpu(GPU0);
            *h_act = Some(turn_read!(gpu.stream().upload(&mut c_act, up)?)?);
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, a2i, 1.0, &factor, qi, &mut c_act, qi,
            )?;
        }

        // 7. Every coordinate's active block in the r gauge.
        r_gauge(
            manager,
            (dims, bases),
            held,
            records,
            (c_act_orbitals, c_act_orbitals, a),
            (m1, part(&factor, 0, q * q), part(&c_act, 0, blk)),
            (&mut slab, &mut metric_term, &mut blocks),
            most,
        )?;

        // 8. The Gram matrix `Σ Γ r^x r^y`, and down.
        let gpu = held.gpu(GPU0);
        let mut up = home(h_gamma2, "Γ");
        up.copy_from_slice(gamma2);
        *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
        gram_of(
            gpu,
            (part(&blocks, 0, n3 * blk), part(&blocks, 0, n3 * blk)),
            part(&gamma2_device, 0, a2 * a2),
            (&mut metric_term, &mut gram),
            (q, a2, n3, most),
        )?;
        let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
        cross_active.copy_from_slice(&back[..n3 * n3]);
        *h_gram = Some(back);
        Ok(())
    }
}
