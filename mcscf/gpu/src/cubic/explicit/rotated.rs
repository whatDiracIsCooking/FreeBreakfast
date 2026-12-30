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
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{DeviceSlice, LEFT, LOWER, NON_UNIT, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{CoulombPair, EriDims, EriManager, ResidentScratch, Store, sum_splits};
use fb_integrals_host::df_metric_hessian::metric_second_into;
use fb_integrals_host::pool::HostPool;

#[cfg(doc)]
use super::Spans;
use super::{
    Extents, Fitted, Functional, GPU0, MetricRows, Rotation, Shape, Space, Tenants, build,
    first_order, gauge, gram_add, metric_weights, symmetrized, table,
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
        reason = "the manager's passes, the orbitals, the RDMs, the fit, the rotation and the tensors"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, term by term")]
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
            n,
            m,
            q,
            a,
            atoms,
            most,
            ..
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
        let rdms = Functional {
            gamma,
            gamma2,
            omega: 1.0,
        };
        let space = Space { q, nc, a };
        let Tenants {
            factor,
            tile,
            flag,
            pairs,
            slab,
            term,
            cx,
            ct,
            st,
            z,
            x,
            gram,
            h_cx,
            h_store,
            h_vectors,
            h_x,
            h_terms,
            h_gram,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            gamma: gamma_device,
            half,
            d_core,
            d_act,
            d_core_l,
            d_act_l,
            d_sum,
            pairs: pairs_l,
            cx: cx_l,
            ct: ct_l,
            st: st_l,
            symmetric,
            wide,
            h_vectors: h_pass_vectors,
            h_partners,
            h_tables,
            h_w,
            h_wide,
            h_density,
            h_term,
            h_cx: h_cx_l,
            h_store: h_store_l,
            h_first,
            h_run,
        } = rotation
            .as_mut()
            .expect("the spans were laid out with the rotation");
        let (mut factor, mut tile, mut pairs) = (whole(factor), whole(tile), whole(pairs));
        let (mut slab, mut term) = (whole(slab), whole(term));
        let (mut cx, mut ct, mut st, mut z) = (whole(cx), whole(ct), whole(st), whole(z));
        let (mut xw, mut gram) = (whole(x), whole(gram));
        let (mut c_tilde, mut gamma_device, mut half) =
            (whole(c_tilde), whole(gamma_device), whole(half));
        let (mut d_core, mut d_act) = (whole(d_core), whole(d_act));
        let (mut d_core_l, mut d_act_l, mut d_sum) =
            (whole(d_core_l), whole(d_act_l), whole(d_sum));
        let (mut pairs_l, mut cx_l, mut ct_l, mut st_l) =
            (whole(pairs_l), whole(cx_l), whole(ct_l), whole(st_l));
        let (mut symmetric, mut wide) = (whole(symmetric), whole(wide));
        let c_occ = part(&c, 0, n * o);
        let c_act = part(&c, n * nc, n * a);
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
            let mut up = home(h_cx, "uploads'");
            up[..a * a].copy_from_slice(gamma);
            *h_cx = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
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
            gpu.stream().copy_device(&mut factor, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read.
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
        }
        let (dc, da, dcl, dal) = (
            part(&d_core, 0, n * n),
            part(&d_act, 0, n * n),
            part(&d_core_l, 0, n * n),
            part(&d_act_l, 0, n * n),
        );

        // 2. The fitted vectors d_c, d_a, d_cL and d_aL, and the pairs'
        //    d_aL + d_cL and d_c + d_a.
        let (v_c, rest) = h_pass_vectors.split_at_mut(q);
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
            manager.coulomb_vector(dims, bases.0, held, density, into)?;
        }
        for i in 0..q {
            v_first[i] = v_al[i] + v_cl[i];
            v_third[i] = v_c[i] + v_a[i];
        }
        let (v_c, v_a, v_cl, v_al) = (&*v_c, &*v_a, &*v_cl, &*v_al);
        let (v_first, v_third) = (&*v_first, &*v_third);

        // 3. B over (C_occ, C_occ), and B′ = X + Xᵀ, X over (C̃_occ, C_occ).
        let (partner, partner_l) = h_partners.split_at_mut(blk);
        manager.transform(dims, bases.0, held, (c_occ, o), (c_occ, o), (None, partner))?;
        manager.transform(
            dims,
            bases.0,
            held,
            (part(&c_tilde, 0, n * o), o),
            (c_occ, o),
            (None, partner_l),
        )?;
        symmetrized(partner_l, q, o);
        let (partner, partner_l) = (&*partner, &*partner_l);

        // 4. The pass's store: S(B′) and S(B) in the gradient's table, each
        //    fitted, W′ their two weights and the four pairs'; sym S(c)
        //    widened by K, S(c′) in its occupied columns, the one store over
        //    (C_occ, C).
        let (table_l, table_b) = h_tables.split_at_mut(blk);
        let (w_l, w_b) = h_w.split_at_mut(q * q);
        table(partner_l, table_l, space, rdms);
        table(partner, table_b, space, rdms);
        manager.fit(
            dims,
            held,
            fit_scratch,
            usize::MAX,
            (None, table_l),
            (None, partner),
            w_l,
        )?;
        manager.fit(
            dims,
            held,
            fit_scratch,
            usize::MAX,
            (None, table_b),
            (None, partner_l),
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
        {
            let gpu = held.gpu(GPU0);
            let mut up = home(h_cx, "uploads'");
            up[..blk].copy_from_slice(table_b);
            *h_cx = Some(turn_read!(gpu.stream().upload(&mut symmetric, up)?)?);
            let mut store = home(h_wide, "widened store");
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
            *h_wide = Some(turn_read!(gpu.stream().download(store, &wide)?)?);
            *h_density = Some(turn_read!(
                gpu.stream()
                    .download(home(h_density, "density's derivative"), &d_sum)?
            )?);
        }

        // 5. The pass at the derivative density.
        {
            let store = h_wide.as_ref().expect("the widened store is home");
            let density = h_density.as_ref().expect("the density is home");
            let coulomb = [(v_first, dc), (v_c, dal), (v_third, dcl), (v_cl, da)];
            build(
                manager,
                (dims, bases, molecule),
                (held, pool),
                cubic,
                (Store::new(&store[..q * o * m], c_occ, c, -1.0), &coulomb),
                (&density[..n * n], &*w_l, 0.0),
                (pass, &mut h_term[..]),
            )?;
        }

        // 6. The fitted pairs c = L⁻ᵀ B and c′ = L⁻ᵀ B′.
        {
            let gpu = held.gpu(GPU0);
            for (from, into) in [(partner, &mut pairs), (partner_l, &mut pairs_l)] {
                let mut up = home(h_cx, "uploads'");
                up[..blk].copy_from_slice(from);
                *h_cx = Some(turn_read!(gpu.stream().upload(into, up)?)?);
                fb_recipes::trsm(
                    gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, o2i, 1.0, &factor, qi, into, qi,
                )?;
            }
        }

        // 7. c^x over (C_occ, C_occ), and Y over (C̃_occ, C_occ) at c′ and
        //    −¼, so that c^x′ = Y + Yᵀ.
        for (left, (fitted, alpha), out) in [
            (c_occ, (&pairs, -0.5), &mut cx),
            (part(&c_tilde, 0, n * o), (&pairs_l, -0.25), &mut cx_l),
        ] {
            manager.transform_derivative(
                dims,
                bases,
                held,
                records,
                0..atoms,
                (left, o),
                (c_occ, o),
                m1,
                (&mut slab, most),
                |gpu, run, derivative| {
                    gauge(
                        gpu,
                        &rows,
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

        // 8. c^x and c^x′ transposed and down, c^x′ symmetrized on the host
        //    and up between; then on the host each one's store, vectors and
        //    S, S(c^z) symmetrized over its pair.
        let gpu = held.gpu(GPU0);
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx, &mut ct)?;
        let mut fits = turn_read!(gpu.stream().download(home(h_cx, "first-order fits"), &cx)?)?;
        let mut fits_l = turn_read!(
            gpu.stream()
                .download(home(h_cx_l, "first-order fits' derivatives"), &cx_l)?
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
                &mut h_store[at.clone()],
                &mut h_vectors[vectors.clone()],
                space,
                rdms,
            );
            first_order(
                cz_l,
                &mut h_store_l[at.clone()],
                &mut h_first[vectors],
                space,
                rdms,
            );
            symmetrized(&mut h_store[at], q, o);
        }

        // 9. S and S′ up, transposed, and W^(z)′ = −½ sym(S^z′ cᵀ + S^z
        //    c′ᵀ) down, and its metric term on the host.
        *h_cx = Some(turn_read!(gpu.stream().upload(&mut cx, fits)?)?);
        *h_cx_l = Some(turn_read!(gpu.stream().upload(&mut cx_l, fits_l)?)?);
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx, &mut st)?;
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx_l, &mut st_l)?;
        for (s, fitted, beta) in [(&cx_l, &pairs, 0.0), (&cx, &pairs_l, 1.0)] {
            gpu.gemm_strided_batched(
                OP_N, OP_T, qi, qi, o2i, 1.0, s, qi, blkl, fitted, qi, 0, beta, &mut xw, qi, q2l,
                n3i,
            )?;
        }
        let mut w = turn_read!(gpu.stream().download(home(h_x, "metric weights"), &xw)?)?;
        metric_weights(&mut w[..n3 * q * q], q);
        let (_, metric_term) = h_terms.split_at_mut(n33);
        pool.install(|| metric_second_into(bases.1, &w, metric_term));
        *h_x = Some(w);

        // 10. The run's pass, two densities a coordinate: S(c^z′) over
        //     (C_occ, C_occ) with its pairs' derivatives, and sym S(c^z)
        //     over (C_occ, C̃_occ) with D_cL and D_aL.
        let c_tilde_occ = part(&c_tilde, 0, n * o);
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
        manager.hessian_run(dims, bases, held, run_scratch, &run, (&mut h_run[..], None))?;

        // 11. The Gram matrices at (S′, c) and (S, c′), and down.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut gram)?;
        for (s, f) in [(&st_l, &ct), (&st, &ct_l)] {
            gram_add(gpu, &rows, s, f, &mut cx, &mut z, &mut gram)?;
        }
        let back = turn_read!(
            gpu.stream()
                .download(home(h_gram, "Gram matrices"), &gram)?
        )?;

        // 12. The three terms summed over the splits.
        let n32 = n3 * n3;
        for (zz, out) in fit.chunks_mut(n32).enumerate() {
            let (p, r) = (&h_run[2 * zz * n32..], &h_run[(2 * zz + 1) * n32..]);
            for (k, t) in out.iter_mut().enumerate() {
                let i = zz * n32 + k;
                *t = p[k] + r[k] + metric_term[i] + back[i];
            }
        }
        *h_gram = Some(back);
        sum_splits(n3, fit);
        Ok(())
    }
}
