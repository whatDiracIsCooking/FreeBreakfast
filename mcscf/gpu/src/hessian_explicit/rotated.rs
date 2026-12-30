//! Builds the five pieces' derivative along an orbital rotation.
//!
//! **The rotation**, [`Tenants::rotated`]: the same five pieces'
//! derivative along C → C (1 + ε K) at fixed MO-basis RDMs, L_xy's z_o
//! part (`docs/casscf_hessian.md`, "The state-averaged Hessian"), with
//! [`Tenants::build`]'s at a base functional folded into its two passes:
//! a state-averaged root's one explicit pass, root I's and z's densities
//! with z_o.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{CrossSide, EriDims, EriManager, HessianInto, Store};

use super::gauge::{Factors, Fit, Room, Runs, fitted, gram_of, r_gauge};
use super::{GPU0, Passes, Pieces, Rotation, Shape, Tenants};
#[cfg(doc)]
use super::{Spans, rotated_least};
use crate::gradient::{self, whole};
use crate::{OP_N, OP_T, as_i32, home};

impl Tenants<'_> {
    /// The five pieces' derivative along the orbital rotation
    /// C → C (1 + ε K) at fixed MO-basis RDMs into `into`, each where
    /// [`Self::build`] leaves it (`docs/casscf_hessian.md`, "The
    /// state-averaged Hessian": L_xy's z_o part), for the functional at
    /// ω = 1 and the averaged `(γ̄, Γ̄)`. `kappa` is the generator K, any
    /// `n_mo × n_mo` on gpu0 (column-major, C's columns): antisymmetric
    /// for a rotation, symmetric for a one-index transformation
    /// ([`crate::cubic::densities`]); C̃ = C K;
    /// `store` and `partner` are the host's `n_aux × n_occ × n_mo`: on
    /// return T^w, [`EriManager::transform`] of C by C_occ, and the
    /// widened store with K folded into its slab, fitted. Every other
    /// argument is [`Self::build`]'s.
    ///
    /// | Piece | Its derivative |
    /// |---|---|
    /// | [`Pieces::three_center`], [`Pieces::w`] | the gradient's widened store at a zero functional and `(γ̄, Γ̄)` (the Lagrangian's z_o part, `docs/casscf_gradient.md`), fitted against T^w, and the four Coulomb pairs of `½ (D_c\|D_c) + (D_c\|D̄_a)`'s derivative, `(d_aL + d_cL, D_c)`, `(d_c, D_aL)`, `(d_c + d̄_a, D_cL)`, `(d_cL, D̄_a)`; two [`EriManager::hessian`] passes, the store's columns cut between them at `n_occ` |
    /// | [`Pieces::cross_coulomb`] | by linearity in one side: the sides `(D_cL + 2 D_aL, D_c)` in the first pass and `(D_c + 2 D̄_a, D_cL)` in the second, every density symmetric |
    /// | [`Pieces::cross_exchange`] | `2 Q(r′, r)`, Q the unrotated cross's symmetric form and r′ the derivative of r over (C_core, C_occ), by exact polarization: `r′ = ½ (r[P₊] − r[P₋])`, P± = C_occ ± C̃_occ on both factors, each side of the unrotated call's shape, its slab `±c′`, `c′` the fitted pairs' derivative from T^w; the two passes' exchange differenced |
    /// | [`Pieces::cross_active`] | `2 (G + Gᵀ)`, `G_xy = Σ_tuvw Γ̄_tuvw X^x_tu r^y_vw`, X the r-gauge block of [`EriManager::transform_derivative`] over (C̃_act, C_act), its fitted pairs from T^w |
    ///
    /// **The base** `Some((γ_b, Γ_b))` folds [`Self::build`]'s pieces at the
    /// functional ω = 1 and `(γ_b, Γ_b)` into these, from the same two
    /// passes and no third (`docs/casscf_hessian.md`, "The state-averaged
    /// Hessian": root I's densities and z's, `(γ_I + γ_T, Γ_I + Γ_T)`, in
    /// the one explicit pass with z_o folded), each piece the sum of
    /// [`Self::build`]'s at the base and this call's at `None`:
    ///
    /// | Piece | The base's part |
    /// |---|---|
    /// | [`Pieces::three_center`], [`Pieces::w`] | its store, the widened store's first functional in the occupied columns `[0, n_occ)`, fitted with the rest; its pairs `(d_c + d_b, D_c)` and `(d_c, D_b)` merged into the first pass's `(d_aL + d_cL, D_c)` and `(d_c, D_aL)`, so the pass keeps two |
    /// | [`Pieces::cross_coulomb`], [`Pieces::cross_exchange`] | its pair of sides, (C_core, C_occ) at the fitted c and (C_core, C_occ G_b) at c G_b, G_b = `diag(1_core, γ_b)`, the Coulomb sides `D_c + 2 D_b` and D_c, the first pass's second pair ([`HessianInto::cross`]) |
    /// | [`Pieces::cross_active`] | `Σ Γ_b r^x r^y` over the r-gauge blocks the rotation forms, one more Gram matrix |
    ///
    /// `None` is the rotation alone, one pair of sides a pass.
    ///
    /// The manager is made at a least holding [`rotated_least`]'s: the
    /// transform of C by C_occ and the passes over the widened store are
    /// the Lagrangian gradient's shapes, and the base's pass takes two
    /// pairs of sides. Its scopes, under the caller's, its pieces in order:
    /// `densities`, `vectors`, `store` (holding the fit's), `sides`, the
    /// passes' own, `active pairs`, `r gauge` and `gram`, each but the
    /// last a stage over gpu0's stream.
    ///
    /// # Errors
    /// [`Self::build`]'s.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. As
    /// [`Self::build`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao) && le!(2, n_mo),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most \
         n_ao, and two orbitals for a rotation"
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
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux)
            && eq!(kappa.len(), n_mo * n_mo),
        "C is n_ao × n_mo, the metric n_aux², M¹ 3 n_aux² and K n_mo²"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        base.is_none_or(|(g, g2)| g.len() == n_act * n_act && g2.len() == n_act.pow(4)),
        "the base's γ is n_act² and its Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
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
        reason = "the manager's passes, the orbitals, the RDMs, the fit, the rotation and where each piece goes"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[track_caller]
    pub fn rotated(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2): (&[f64], &[f64]),
        base: Option<(&[f64], &[f64])>,
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        kappa: Part<'_, f64>,
        (store, partner): (&mut [f64], &mut [f64]),
        into: Pieces<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let Shape {
            n,
            m,
            q,
            atoms,
            most,
            ..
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
            h_gram,
            fit,
            pass,
            records,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            plus,
            minus,
            d_core: d_core_l,
            d_act: d_act_l,
            d_side,
            d_base,
            right_base,
            c_x,
            blocks: x_blocks,
            h_kappa,
            h_base_side,
            h_base_partner_side,
            h_tmp,
            h_zero,
            h_vectors,
            h_minus,
        } = rotation
            .as_mut()
            .expect("the spans were laid out with the rotation");
        let (mut d, mut d_core, mut d_act) = (whole(d), whole(d_core), whole(d_act));
        let (mut gamma_device, mut half, mut right) =
            (whole(gamma_device), whole(half), whole(right));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let (mut core, mut c_act, mut gamma2_device) =
            (whole(core), whole(c_act), whole(gamma2_device));
        let (mut slab, mut metric_term) = (whole(slab), whole(metric_term));
        let (mut blocks, mut gram) = (whole(blocks), whole(gram));
        let (mut c_tilde, mut plus, mut minus) = (whole(c_tilde), whole(plus), whole(minus));
        let (mut d_core_l, mut d_act_l, mut d_side) =
            (whole(d_core_l), whole(d_act_l), whole(d_side));
        let (mut c_x, mut x_blocks) = (whole(c_x), whole(x_blocks));
        let (mut d_base, mut right_base) = (whole(d_base), whole(right_base));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, qi, ai, ci, oi) = (
            as_i32(n)?,
            as_i32(m)?,
            as_i32(q)?,
            as_i32(a)?,
            as_i32(nc)?,
            as_i32(o)?,
        );
        let c_core = part(&c, 0, n * nc.max(1));
        let c_act_orbitals = part(&c, n * nc, n * a);
        let c_occ = part(&c, 0, n * o);

        let stage = scope!("densities");
        // 1. On gpu0: K's host end, C̃_occ = C K_occ and P± = C_occ ±
        //    C̃_occ; D_c, D̄_a and the side D_c + 2 D̄_a; D_cL, D_aL and the
        //    side D_cL + 2 D_aL; C_occ G at ω = 1; the metric's factor.
        let k = {
            let gpu = held.gpu(GPU0);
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
            let c_tilde_core = part(&c_tilde, 0, n * nc.max(1));
            let c_tilde_act = part(&c_tilde, n * nc, n * a);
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
            // C_act γ̄, C_occ G's active columns, D̄_a = (C_act γ̄) C_actᵀ
            // and D_aL = C̃_act (C_act γ̄)ᵀ + (C_act γ̄) C̃_actᵀ.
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
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
            k
        };

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("vectors");
        // 2. The fitted vectors: d_c, d̄_a, d_cL, d_aL, then the pairs'
        //    d_aL + d_cL and d_c + d̄_a, and the sides' d_c + 2 d̄_a and
        //    d_cL + 2 d_aL; with a base, d_b, its pair's d_c + d_b merged
        //    into the first, D_b into D_aL's tenant for the second, and its
        //    first side's D_c + 2 D_b in D_b's and d_c + 2 d_b.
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
        let (d_c, d_sa, d_cl, d_al, d_b) = (&*d_c, &*d_sa, &*d_cl, &*d_al, &*d_b);
        let (v1, v3, v_side, v_side_l, v_side_b) = (&*v1, &*v3, &*v_side, &*v_side_l, &*v_side_b);

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("store");
        // 3. T^w, the widened store at the base's functional (a zero one
        //    without) and (γ̄, Γ̄) with K folded in, fitted in place with
        //    its Wᴷ, then the pairs' Wᴶ onto it, the base's (d_c + d_b,
        //    d_c) in the first's merged vector.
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

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("sides");
        // 4. The exchange sides' slabs, `(Q, i, p)` at `Q + n_aux (i +
        //    n_core p)`, fitted by L⁻ᵀ: c′ of (C_core, C_occ)'s pairs,
        //    `T′_ip = Σ_r K_ri T_pr + K_rp T_ir`, and c G, `(T G)_ip`, from
        //    T^w's `T_xr` at `Q + n_aux (x + n_occ r)`.
        let (mut side, mut partner_side) = (home(h_side, "side"), home(h_partner_side, "side"));
        if nc > 0 {
            let t = |x: usize, r: usize| q * (x + o * r);
            side[..q * nc * o].fill(0.0);
            partner_side[..q * nc * o].fill(0.0);
            for p in 0..o {
                for i in 0..nc {
                    let to = q * (i + nc * p);
                    for r in 0..m {
                        let (ki, kp) = (k[r + m * i], k[r + m * p]);
                        let (from_p, from_i) = (t(p, r), t(i, r));
                        for j in 0..q {
                            side[to + j] += ki * partner[from_p + j] + kp * partner[from_i + j];
                        }
                    }
                    if p < nc {
                        partner_side[to..to + q].copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    } else {
                        for u in 0..a {
                            let g = gamma[u + a * (p - nc)];
                            let from = t(i, nc + u);
                            for j in 0..q {
                                partner_side[to + j] += g * partner[from + j];
                            }
                        }
                    }
                }
            }
            let gpu = held.gpu(GPU0);
            side = fitted(gpu, &factor, &mut core, side, qi, as_i32(nc * o)?)?;
            side = turn_read!(gpu.stream().download(side, &core)?)?;
            partner_side = fitted(gpu, &factor, &mut core, partner_side, qi, as_i32(nc * o)?)?;
            partner_side = turn_read!(gpu.stream().download(partner_side, &core)?)?;
        }
        // The base's: c, `T_ip` over (C_core, C_occ), and c G_b, as
        // [`Self::build`]'s at ω = 1, from T^w's occupied block.
        let (mut base_side, mut base_partner_side) = (
            home(h_base_side, "base side"),
            home(h_base_partner_side, "base side"),
        );
        if let (Some((gamma_b, _)), true) = (base, nc > 0) {
            let t = |x: usize, r: usize| q * (x + o * r);
            base_partner_side[..q * nc * o].fill(0.0);
            for p in 0..o {
                for i in 0..nc {
                    let to = q * (i + nc * p);
                    base_side[to..to + q].copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    if p < nc {
                        base_partner_side[to..to + q]
                            .copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    } else {
                        for u in 0..a {
                            let g = gamma_b[u + a * (p - nc)];
                            let from = t(i, nc + u);
                            for j in 0..q {
                                base_partner_side[to + j] += g * partner[from + j];
                            }
                        }
                    }
                }
            }
            let gpu = held.gpu(GPU0);
            base_side = fitted(gpu, &factor, &mut core, base_side, qi, as_i32(nc * o)?)?;
            base_side = turn_read!(gpu.stream().download(base_side, &core)?)?;
            base_partner_side = fitted(
                gpu,
                &factor,
                &mut core,
                base_partner_side,
                qi,
                as_i32(nc * o)?,
            )?;
            base_partner_side = turn_read!(gpu.stream().download(base_partner_side, &core)?)?;
        }

        stage.end([held.gpu(GPU0).stream()])?;
        // 5. The two passes: the widened store's columns `[0, cut)` with
        //    the first two pairs and P₊'s cross, the base's pair of sides
        //    beside it, `[cut, n_mo)` with the other two and P₋'s, the
        //    slab of P₋'s side −c′; the second's pieces into the rotation's
        //    own host end, then added, its exchange subtracted.
        let cut = if o < m { o } else { m - 1 };
        let (three_minus, rest) = h_minus.split_at_mut(n3 * n3);
        let (coulomb_minus, exchange_minus) = rest.split_at_mut(n3 * n3);
        let exchange_minus = &mut exchange_minus[..n3 * n3];
        let sides = q * nc * o;
        let pairs = [
            [
                (v1, part(&d_core, 0, n * n)),
                (d_c, part(&d_act_l, 0, n * n)),
            ],
            [
                (v3, part(&d_core_l, 0, n * n)),
                (d_cl, part(&d_act, 0, n * n)),
            ],
        ];
        let [first_pairs, second_pairs] = pairs;
        for (sign, outputs, (columns, pass_pairs)) in [
            (1.0, 0, (0..cut, first_pairs)),
            (-1.0, 1, (cut..m, second_pairs)),
        ] {
            let (three, coulomb, exchange) = if outputs == 0 {
                (
                    &mut *three_center,
                    &mut *cross_coulomb,
                    &mut *cross_exchange,
                )
            } else {
                (&mut *three_minus, &mut *coulomb_minus, &mut *exchange_minus)
            };
            let pair = (nc > 0).then(|| {
                let factors = if sign > 0.0 { &plus } else { &minus };
                let (vector, density) = if sign > 0.0 {
                    (v_side_l, part(&d_side, 0, n * n))
                } else {
                    (v_side, part(&d, 0, n * n))
                };
                let (t_vector, t_density) = if sign > 0.0 {
                    (d_c, part(&d_core, 0, n * n))
                } else {
                    (d_cl, part(&d_core_l, 0, n * n))
                };
                let first = CrossSide::new(
                    &side[..sides],
                    part(factors, 0, n * nc),
                    part(factors, 0, n * o),
                    (vector, density),
                );
                let second = CrossSide::new(
                    &partner_side[..sides],
                    c_core,
                    part(&right, 0, n * o),
                    (t_vector, t_density),
                );
                let base_pair = (sign > 0.0 && base.is_some()).then(|| {
                    [
                        CrossSide::new(
                            &base_side[..sides],
                            c_core,
                            c_occ,
                            (v_side_b, part(&d_base, 0, n * n)),
                        ),
                        CrossSide::new(
                            &base_partner_side[..sides],
                            c_core,
                            part(&right_base, 0, n * o),
                            (d_c, part(&d_core, 0, n * n)),
                        ),
                    ]
                });
                match base_pair {
                    Some(base_pair) => ([[first, second], base_pair], 2),
                    None => ([[first, second]; 2], 1),
                }
            });
            if pair.is_none() {
                coulomb.fill(0.0);
                exchange.fill(0.0);
            }
            let cross = pair
                .as_ref()
                .map(|(pairs, count)| (m1, &pairs[..*count], [coulomb, exchange]));
            manager.hessian(
                dims,
                bases,
                held,
                pass,
                &pass_pairs,
                Store::new(
                    &store[q * o * columns.start..q * o * columns.end],
                    c_occ,
                    part(&c, n * columns.start, n * columns.len()),
                    -1.0,
                ),
                HessianInto {
                    three_center: three,
                    exchange: None,
                    gradient: None,
                    cross,
                    localized: None,
                },
            )?;
            // P₋'s side takes −c′: r[P₊] − r[P₋] = 2 r′ to the last term.
            side[..sides].iter_mut().for_each(|v| *v = -*v);
        }
        for (into, minus_piece, sign) in [
            (&mut *three_center, &*three_minus, 1.0),
            (&mut *cross_coulomb, &*coulomb_minus, 1.0),
            (&mut *cross_exchange, &*exchange_minus, -1.0),
        ] {
            for (x, y) in into.iter_mut().zip(minus_piece) {
                *x += sign * y;
            }
        }
        *h_side = Some(side);
        *h_partner_side = Some(partner_side);
        *h_base_side = Some(base_side);
        *h_base_partner_side = Some(base_partner_side);

        let stage = scope!("active pairs");
        // 6. The active pairs fitted, c_aa = L⁻ᵀ T_aa, and the rotated
        //    ones, `c_X = L⁻ᵀ T_X`, `(T_X)_ut = Σ_r K_r,t T_ur`, both
        //    `(Q, u, t)` at `Q + n_aux (u + n_act t)` as the derivative's
        //    blocks over (C_act, C_act) and (C̃_act, C_act).
        {
            let t = |x: usize, r: usize| q * (x + o * r);
            let gpu = held.gpu(GPU0);
            let mut up = home(h_act, "active pairs");
            for tt in 0..a {
                for u in 0..a {
                    let (from, to) = (t(nc + u, nc + tt), q * (u + a * tt));
                    up[to..to + q].copy_from_slice(&partner[from..from + q]);
                }
            }
            up = fitted(gpu, &factor, &mut c_act, up, qi, as_i32(a * a)?)?;
            up[..blk].fill(0.0);
            for tt in 0..a {
                for u in 0..a {
                    let to = q * (u + a * tt);
                    for r in 0..m {
                        let kr = k[r + m * (nc + tt)];
                        if kr == 0.0 {
                            continue;
                        }
                        let from = t(nc + u, r);
                        for j in 0..q {
                            up[to + j] += kr * partner[from + j];
                        }
                    }
                }
            }
            *h_act = Some(fitted(gpu, &factor, &mut c_x, up, qi, as_i32(a * a)?)?);
        }
        *h_kappa = Some(k);

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("r gauge");
        // 7. Every coordinate's r-gauge block over (C_act, C_act) and X's
        //    over (C̃_act, C_act).
        let c_tilde_act = part(&c_tilde, n * nc, n * a);
        for (left, fitted_pairs, into) in [
            (c_act_orbitals, part(&c_act, 0, blk), &mut blocks),
            (c_tilde_act, part(&c_x, 0, blk), &mut x_blocks),
        ] {
            r_gauge(
                &mut Passes {
                    manager,
                    dims,
                    basis: bases.0,
                    aux: bases.1,
                    held,
                },
                records,
                Factors {
                    left,
                    right: c_act_orbitals,
                    a,
                },
                Fit {
                    m1,
                    factor: part(&factor, 0, q * q),
                    pairs: fitted_pairs,
                },
                Room {
                    slab: &mut slab,
                    metric_term: &mut metric_term,
                    blocks: into,
                },
                most,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;
        let _gram = scope!("gram");
        // 8. G = ⟨X^x, r^y Γ̄⟩, and the piece 2 (G + Gᵀ).
        let gpu = held.gpu(GPU0);
        let mut up = home(h_gamma2, "Γ");
        up.copy_from_slice(gamma2);
        *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
        gram_of(
            gpu,
            part(&blocks, 0, n3 * blk),
            part(&x_blocks, 0, n3 * blk),
            part(&gamma2_device, 0, a2 * a2),
            &mut metric_term,
            &mut gram,
            Runs { q, a2, n3, most },
        )?;
        let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
        for x in 0..n3 {
            for y in 0..n3 {
                cross_active[x * n3 + y] = 2.0 * (back[y + n3 * x] + back[x + n3 * y]);
            }
        }
        *h_gram = Some(back);

        // 9. The base's `Σ Γ_b r^x r^y`, Γ_b in Γ̄'s tenant, spent.
        if let Some((_, gamma2_b)) = base {
            let mut up = home(h_gamma2, "Γ");
            up.copy_from_slice(gamma2_b);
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
            for (piece, b) in cross_active.iter_mut().zip(&back[..n3 * n3]) {
                *piece += b;
            }
            *h_gram = Some(back);
        }
        Ok(())
    }
}
