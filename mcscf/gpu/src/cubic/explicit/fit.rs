//! Adds the store along the fit onto the cubic's explicit pass.
//!
//! **The store along the fit**, [`Tenants::fit`]: the second line of eq.
//! skel3 (`docs/casscf_cubic.md`, "The fit"), the fit's own 2n + 1 over
//! the first-order fits `c^x = L⁻ᵀ r^x`,
//!
//! ```text
//! Σ_(xy|z) [ Σ_P ⟨Γ^(z)_P, T_P^xy⟩ + ⟨W^(z), M^xy⟩ + ⟨W^(x,y), M^z⟩ ]
//! ```
//!
//! added onto the tensor, so [`build`] and it are the whole two-electron
//! `½ Σ Γ (pq|kl)^(xyz)` at fixed orbitals. On gpu0: the fitted pairs `c
//! = L⁻ᵀ B` over (C_occ, C_occ), and every coordinate's r^x by
//! [`EriManager::transform_derivative`] moved to the r gauge as the
//! Hessian's active block is ([`crate::hessian_explicit`], "The
//! gauges"), one more trsm to c^x. On the host, each c^x's store Γ^(z) in
//! the gradient's table (`fb_mcscf::gradient`, "The store") and its two
//! Coulomb pairs `(ω d_c^z + d_a^z, D_c)` and `(d_c^z, D_a)`, `d^z` the
//! pairs' traces against D_c and D_a; and `S^z`, the store at twice its
//! slab, as the fit's weight `sym(store cᵀ) = −½ Σ Γ c c` reads it, with
//! the pairs folded in, so that `Σ Γ_pqkl a_pq b_kl = Σ S(a)_P,kl b_P,kl`
//! (at a = c^x and b = M c^y the Hessian's cross terms). Then
//!
//! - `Σ_P ⟨Γ^(z)_P, T_P^xy⟩` by [`EriManager::hessian_run`] over the run
//!   of stores, one density a coordinate z;
//! - `W^(z) = −½ (X^z + X^zᵀ)`, `X^z = S^z cᵀ` by one strided-batched
//!   gemm, and [`metric_second_into`] over the run;
//! - `⟨W^(x,y), M^z⟩ = −Σ_(P on A) (⟨S^x_P, (M¹_k c^y)_P⟩ + ⟨(M¹_k
//!   S^x)_P, c^y_P⟩)`, z = 3 A + k, by M¹'s rows on the atom alone: both
//!   blocks transposed, a pair of occupied orbitals fastest, `M¹_k`
//!   applied by a strided-batched gemm a k, and two gemms an atom and k
//!   over its aux rows.
//!
//! Each is summed over the splits of `(x, y, z)` ([`sum_splits`]) on the
//! host and added.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, LEFT, LOWER, NON_UNIT, Part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{
    Bases, CoulombPair, EriDims, EriManager, ResidentScratch, Store, sum_splits,
};
use fb_integrals_host::df_metric_hessian::metric_second_into;
use fb_integrals_host::pool::HostPool;

use super::{
    Blas, Extents, Fitted, Functional, GPU0, Manager, MetricRows, Shape, Space, Tenants,
    first_order, gauge, gram_add, metric_weights,
};
use crate::gradient::whole;
use crate::hessian_explicit::atom_functions;
use crate::{OP_N, OP_T, home};

impl Tenants<'_> {
    /// The store along the fit (the module's) added onto `into`, for the
    /// functional `E_ω(γ, Γ)` of [`crate::gradient`] at the occupied
    /// orbitals `c_occ`, `n_ao × n_occ` on gpu0, and its densities D_c and
    /// D_a there, `n_ao²` each. γ, Γ and ω are [`crate::gradient::build`]'s;
    /// `metric` is `(P|Q)`, `n_aux²` on gpu0, factored here, and `m1` M¹
    /// as [`crate::hessian_explicit::Tenants::build`] takes it. `partner`
    /// is the half-fitted `B = L⁻¹ (mn|P)` over (C_occ, C_occ), `n_aux ×
    /// n_occ × n_occ`, as that call leaves it.
    ///
    /// `pass` holds [`EriManager::hessian_scratch`]'s tenants at two
    /// Coulomb pairs and `records` [`EriManager::transform_derivative_scratch`]'s,
    /// each past its own start on every GPU. The manager is the SCF's,
    /// made at a least holding [`EriManager::transform_derivative_least`]
    /// at `(n_occ, n_occ)` and [`EriManager::three_center_least`] at a
    /// store of `n_occ × n_occ` and two pairs, its passes over every GPU
    /// with the GPU guards and the manager's in `held`; `bases` are the
    /// orbital and aux sets it was built for. `pool` runs the host's metric
    /// term.
    ///
    /// # Errors
    /// `Unsupported` for a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]), before anything is enqueued;
    /// an enqueue's, a launch's or a read's failure, and the manager
    /// calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took a
    /// host end of the tenants with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.atoms, bases.0.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux)
            .checked_mul((n_core + self.shape.a) * (n_core + self.shape.a))),
        "every coordinate's block, 3 n_atom n_aux n_occ², is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c_occ.len(), dims.n_ao * (n_core + self.shape.a))
            && eq!(d_core.len(), dims.n_ao * dims.n_ao)
            && eq!(d_act.len(), dims.n_ao * dims.n_ao),
        "C_occ is n_ao × n_occ, D_c and D_a n_ao²"
    )]
    #[debug_requires(
        eq!(metric.len(), dims.n_aux * dims.n_aux) && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux),
        "the metric is n_aux² and M¹ 3 n_aux²"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.a.pow(2)) && eq!(gamma2.len(), self.shape.a.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(partner.len(), dims.n_aux * (n_core + self.shape.a).pow(2)),
        "B is n_aux × n_occ × n_occ"
    )]
    #[debug_requires(
        eq!(into.len(), (3 * self.shape.atoms).pow(3)),
        "the tensor is (3 n_atom)³"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn fit(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        (held, pool): (&mut Held<'_>, &HostPool),
        (pass, records): (&mut ResidentScratch<'_>, &mut ResidentScratch<'_>),
        (c_occ, n_core): (Part<'_, f64>, usize),
        (d_core, d_act): (Part<'_, f64>, Part<'_, f64>),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        partner: &[f64],
        into: &mut [f64],
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let Shape { q, a, atoms, .. } = self.shape;
        let (o, n3) = (n_core + a, 3 * atoms);
        let n33 = n3.pow(3);
        let e = Extents::new(q, o, n3);
        let blas = Blas::new(e)?;
        let at = Manager {
            manager,
            dims,
            bases,
        };

        // 1. The metric's factor and the fitted pairs c = L⁻ᵀ B.
        self.factored_pairs(held.gpu(GPU0), metric, partner, blas)?;

        // 2. Every coordinate's c^x = L⁻ᵀ (B^[x] − ½ L⁻¹ M^x c), a run of
        //    atoms at a time: M^x c from M¹'s rows on the coordinate's atom.
        let functions = atom_functions(bases.1);
        let rows = MetricRows {
            functions: &functions,
            m1,
            e,
        };
        self.first_order_fits(at, held, records, c_occ, &rows)?;

        // 3. c^x transposed, a pair of orbitals fastest, and down.
        let gpu = held.gpu(GPU0);
        let mut fits = self.fits_down(gpu, e)?;

        // 4. On the host, each coordinate's store in the gradient's table,
        //    its pairs' vectors, and S^x, twice the store with the pairs
        //    folded in (the module's), in place of c^x.
        let space = Space { q, nc: n_core, a };
        let functional = Functional {
            gamma,
            gamma2,
            omega,
        };
        self.first_orders(&mut fits, space, functional, n3);

        // 5. S^x up, transposed, and X^z = S^z cᵀ down: W^(z) = −½ (X^z +
        //    X^zᵀ), and its metric term on the host.
        self.metric_weight_term(gpu, pool, bases.1, fits, blas)?;

        // 6. Σ_P ⟨Γ^(z)_P, T_P^xy⟩, a density a coordinate.
        let point = Point {
            c_occ,
            d_core,
            d_act,
        };
        self.run_pass(at, held, pass, point, e)?;

        // 7. ⟨W^(x,y), M^z⟩ by M¹'s rows on z's atom, into Gram matrix z,
        //    and down.
        let back = self.gram_matrices(held.gpu(GPU0), &rows)?;

        // 8. The three terms, t[z][x][y] at (z 3 n_atom + x) 3 n_atom + y,
        //    summed over the splits and added.
        let (three_center, metric_term) = self.h_terms.split_at_mut(n33);
        for (t, (m, g)) in three_center
            .iter_mut()
            .zip(metric_term.iter().zip(back.iter()))
        {
            *t += m + g;
        }
        self.h_gram = Some(back);
        sum_splits(n3, three_center);
        for (i, t) in into.iter_mut().zip(three_center.iter()) {
            *i += t;
        }
        Ok(())
    }
}

/// The occupied orbitals and the densities D_c and D_a on gpu0.
#[derive(Clone, Copy)]
struct Point<'a> {
    c_occ: Part<'a, f64>,
    d_core: Part<'a, f64>,
    d_act: Part<'a, f64>,
}

impl<'a> Tenants<'a> {
    /// Factors `metric` and forms the fitted pairs `c = L⁻ᵀ B` from
    /// `partner` on gpu0.
    fn factored_pairs(
        &mut self,
        gpu: &GpuResources,
        metric: Part<'_, f64>,
        partner: &[f64],
        blas: Blas,
    ) -> Status {
        let Blas { e, qi, o2i, .. } = blas;
        let Tenants {
            factor,
            tile,
            flag,
            pairs,
            h_cx,
            ..
        } = self;
        let (mut factor, mut tile, mut pairs) = (whole(factor), whole(tile), whole(pairs));
        gpu.stream().copy_device(&mut factor, &metric)?;
        // The manager factored this metric at its build and refused one
        // not positive definite: the flag is not read.
        fb_recipes::cholesky(gpu, e.q, &mut factor, &mut tile, flag)?;
        let mut up = home(h_cx, "pairs");
        up[..e.blk].copy_from_slice(partner);
        *h_cx = Some(turn_read!(gpu.stream().upload(&mut pairs, up)?)?);
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, o2i, 1.0, &factor, qi, &mut pairs, qi,
        )
    }

    /// Forms every coordinate's first-order fit c^x over (C_occ, C_occ)
    /// on gpu0, a run of atoms at a time.
    fn first_order_fits(
        &mut self,
        at: Manager<'_>,
        held: &mut Held<'_>,
        records: &mut ResidentScratch<'_>,
        c_occ: Part<'_, f64>,
        rows: &MetricRows<'_>,
    ) -> Status {
        let Shape { atoms, most, .. } = self.shape;
        let o = rows.e.o;
        let Tenants {
            factor,
            pairs,
            slab,
            term,
            cx,
            ..
        } = self;
        let (factor, pairs) = (whole(factor), whole(pairs));
        let (mut slab, mut term, mut cx) = (whole(slab), whole(term), whole(cx));
        at.manager.transform_derivative(
            at.dims,
            Bases::new(at.bases.0, at.bases.1),
            held,
            records,
            0..atoms,
            (c_occ, o),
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
                        pairs: &pairs,
                        alpha: -0.5,
                    },
                    &mut term,
                    &mut cx,
                )
            },
        )
    }

    /// Transposes c^x, a pair of orbitals fastest, and downloads it:
    /// the fits on the host.
    fn fits_down(&mut self, gpu: &GpuResources, e: Extents) -> Result<PinnedScratch<'a, f64>> {
        let Tenants { cx, ct, h_cx, .. } = self;
        let (cx, mut ct) = (whole(cx), whole(ct));
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx, &mut ct)?;
        turn_read!(gpu.stream().download(home(h_cx, "first-order fits"), &cx)?)
    }

    /// Writes each coordinate's store, its pairs' vectors and S^x, in
    /// place of c^x in `fits`, on the host.
    fn first_orders(
        &mut self,
        fits: &mut [f64],
        space: Space,
        functional: Functional<'_>,
        n3: usize,
    ) {
        let blk = space.q * (space.nc + space.a).pow(2);
        let q = space.q;
        for c in 0..n3 {
            first_order(
                &mut fits[c * blk..(c + 1) * blk],
                &mut self.h_store[c * blk..(c + 1) * blk],
                &mut self.h_vectors[3 * q * c..3 * q * (c + 1)],
                space,
                functional,
            );
        }
    }

    /// Uploads S^x from `fits`, transposes it, and writes the metric
    /// term of `W^(z) = −½ (X^z + X^zᵀ)`, `X^z = S^z cᵀ`, on the host.
    fn metric_weight_term(
        &mut self,
        gpu: &GpuResources,
        pool: &HostPool,
        aux: &BasisSet,
        fits: PinnedScratch<'a, f64>,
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
        let Tenants {
            pairs,
            cx,
            st,
            x,
            h_cx,
            h_x,
            h_terms,
            ..
        } = self;
        let (pairs, mut cx, mut st, mut xw) = (whole(pairs), whole(cx), whole(st), whole(x));
        *h_cx = Some(turn_read!(gpu.stream().upload(&mut cx, fits)?)?);
        fb_recipes::transpose(gpu, (e.q, e.o2, e.n3), &cx, &mut st)?;
        gpu.gemm_strided_batched(
            OP_N, OP_T, qi, qi, o2i, 1.0, &cx, qi, blkl, &pairs, qi, 0, 0.0, &mut xw, qi, q2l, n3i,
        )?;
        let mut w = turn_read!(gpu.stream().download(home(h_x, "metric weights"), &xw)?)?;
        metric_weights(&mut w[..n3 * q * q], q);
        let (_, metric_term) = h_terms.split_at_mut(n3.pow(3));
        pool.install(|| metric_second_into(aux, &w, metric_term));
        *h_x = Some(w);
        Ok(())
    }

    /// Runs `Σ_P ⟨Γ^(z)_P, T_P^xy⟩` over the first-order stores, a
    /// density a coordinate, into the three-centre term on the host.
    fn run_pass(
        &mut self,
        at: Manager<'_>,
        held: &mut Held<'_>,
        pass: &mut ResidentScratch<'_>,
        point: Point<'_>,
        e: Extents,
    ) -> Status {
        let Extents { q, blk, n3, .. } = e;
        let Point {
            c_occ,
            d_core,
            d_act,
        } = point;
        let Tenants {
            h_store,
            h_vectors,
            h_terms,
            ..
        } = self;
        let coulomb: Vec<[CoulombPair<'_>; 2]> = (0..n3)
            .map(|c| {
                let vectors = &h_vectors[3 * q * c..3 * q * (c + 1)];
                [(&vectors[2 * q..], d_core), (&vectors[..q], d_act)]
            })
            .collect();
        let run: Vec<(Store<'_>, &[CoulombPair<'_>])> = (0..n3)
            .map(|c| {
                (
                    Store::new(&h_store[c * blk..(c + 1) * blk], c_occ, c_occ, -1.0),
                    &coulomb[c][..],
                )
            })
            .collect();
        let (three_center, _) = h_terms.split_at_mut(n3.pow(3));
        at.manager.hessian_run(
            at.dims,
            Bases::new(at.bases.0, at.bases.1),
            held,
            pass,
            &run,
            (three_center, None),
        )
    }

    /// Forms `⟨W^(x,y), M^z⟩` into the Gram matrices on gpu0 and
    /// downloads them.
    fn gram_matrices(
        &mut self,
        gpu: &GpuResources,
        rows: &MetricRows<'_>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Tenants {
            cx,
            ct,
            st,
            z,
            gram,
            h_gram,
            ..
        } = self;
        let (mut cx, ct, st) = (whole(cx), whole(ct), whole(st));
        let (mut z, mut gram) = (whole(z), whole(gram));
        gpu.stream().zero(&mut gram)?;
        gram_add(gpu, rows, &st, &ct, &mut cx, &mut z, &mut gram)?;
        turn_read!(
            gpu.stream()
                .download(home(h_gram, "Gram matrices"), &gram)?
        )
    }
}
