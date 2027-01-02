//! The explicit pass across every GPU: [`EriManager::hessian`], its twin
//! over a run of densities, and one GPU's share of either.

use std::ops::Range;
use std::sync::atomic::Ordering;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{LockId, ManagerId};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Part, part};
use fb_core_gpu::flow::{Held, fan_out};

use super::cross::{CrossInput, Rotation, cross_terms};
use super::resident::{Carve, OnGpu};
use super::{HessianInto, MAX_DENSITIES, MAX_PAIRS, System};
use crate::df_eri::gradient::{
    Bases, Carved, Columns, CoulombPair, CutOptions, Kernel, OneStore, PassGpu, Plan, Records,
    ResidentScratch, Space, Store, Stores, Terms, copies_of, copy_parts, three_center,
};
use crate::df_eri::layout::share;
use crate::df_eri::manager::GpuState;
use crate::df_eri::{EriDims, EriManager, GPU0};
use crate::records::BraRecords;

impl EriManager {
    /// The explicit pass: the three-center part of the Hessian's explicit
    /// term, the gradient's three-center weight at the second-derivative
    /// integrals (`docs/hessian.md`, "The equations"), over a caller's store
    /// of `n_occ` by `k` orbitals and a list of Coulomb pairs, the Γ
    /// [`Self::three_center`] takes (`docs/mp2_gradient.md`, "The store"),
    ///
    /// ```text
    /// Σ Γ d²(mn|P)/dR_x dR_y,    Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_pairs d_P D_mn
    /// ```
    ///
    /// `store` ([`Store`]) is S, L, R and s: S the host's `n_aux × n_occ × k`,
    /// element `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, fitted by its
    /// caller; L the left factor, `n_ao × n_occ`, and R the right one,
    /// `n_ao × k`, both on gpu0, their columns counted from their lengths;
    /// and the scale s. Each of `coulomb` is a fitted vector d, `n_aux` on
    /// the host, against a density D, `n_ao²` on gpu0 ([`CoulombPair`]).
    /// The list may be empty: Γ is then the store's term alone, `Γᴷ`, with
    /// no `d ⊗ vec D` gemm, and with `into.exchange` the pairs' part is
    /// zero. The cross terms take their own pairs, in `into.cross`.
    /// The DF-RHF Hessian is the case `k = n_occ`, `L = R = C`, S the
    /// fitted occupied pairs [`Self::gradient`] leaves at one factor, s =
    /// −1 and one pair `(d, D)`, `D = 2 C Cᵀ` and `d = 2 Σ_i c_ii`; the MP2
    /// Hessian's is the MP2 gradient's store at `k = n_mo` and its two
    /// pairs. It has no first pass and no fit: it reads the store, not B,
    /// and L only for the cross terms, which read the store as the DF-RHF
    /// pairs and L as C. `scratch` holds the pass's tenants of the step's
    /// lease, carved by the first pass made with it: the step's regions on
    /// every GPU hold [`Self::hessian_scratch`]'s bytes at `coulomb`'s
    /// count (zero included) and at the scratch's `past`. It takes no
    /// lock: the GPU guards and the manager's come in `held`, as for [`Self::build_jk`]; `dims` and
    /// `bases` are the ones the manager was made and built for. It writes
    /// `into` and keeps nothing of the caller's.
    ///
    /// # The pass
    ///
    /// The gradient pass's second pass at the second-derivative kernel,
    /// cut as [`Self::three_center`] cuts it, but at the J/K width: aux
    /// batches of whole aux shells, at most the width the ERI buffer and
    /// its staging hold, never past [`Self::jk_width`], every GPU over its
    /// run of them, the `g`-th of `n` equal runs. A batch of `r` rows takes
    /// what [`Self::three_center`]'s does, `r (n_ao² + n_ao n_occ + n_occ
    /// k)` doubles of the ERI buffer, so [`Self::three_center_least`] and
    /// [`Self::three_center_fits`] at the same store and pairs are its
    /// least and the plan's question.
    ///
    /// 0. **The records**, formed again on every GPU's stream in its
    ///    scratch, the screen with them; gpu0's cut the batches. On
    ///    several GPUs each density and the two factors cross from gpu0
    ///    through the host, as the gradient pass's do; the fitted vectors
    ///    go up to every GPU from its host end.
    /// 1. **Each batch**: its rows of S up, Γ by gemms, spherical as built,
    ///    then `ssd2eri3`, one launch per class and aux momentum, adding
    ///    into the GPU's accumulator, or with `into.exchange` the pairs'
    ///    Γᴶ and the store's Γᴷ each into its own. With `into.gradient`,
    ///    the same again at `ssgeri3`.
    /// 2. **The sums.** Every GPU's accumulators come down and are summed
    ///    on the host in GPU order.
    /// 3. **The cross terms**, with `into.cross` (`docs/hessian.md`, "The
    ///    passes", item 2; `docs/mp2_hessian.md`, "The Hessian"): bilinear
    ///    forms of `r^x = L⁻¹ R^x` between a store and its partner, each
    ///    a [`CrossSide`] `(S, L, R, (d, D))` of the same shape `n_aux × n_occ × k`: S
    ///    fitted, `M⁻¹` times its unfitted slab, laid out as the explicit
    ///    pass's, its left factor L (`n_ao × n_occ`) and right R (`n_ao ×
    ///    k`) on gpu0, and a Coulomb pair, D a symmetric density `n_ao²` on
    ///    gpu0 and d its own fit `M⁻¹ (P|mn) D_mn`, `n_aux` on the host.
    ///    With `R^x_ip = T^x_ip − M^x S_ip` and `T^x_ip = L_iᵀ (∂(mn|P)/∂x)
    ///    R_p`, exchange's is `−Σ_ip (r^x_S,ip · r^y_T,ip + r^x_T,ip ·
    ///    r^y_S,ip)`; with `t^x = L⁻¹ (g^x − M^x d)`, `g^x = Σ_mn
    ///    ∂(mn|P)/∂x D_mn`, Coulomb's is `½ (t^x_S · t^y_T + t^x_T ·
    ///    t^y_S)`. The DF-RHF Hessian's is the store its own partner, the
    ///    fitted occupied pairs against C on both sides at `k = n_occ` with
    ///    `(d, D)`: `−2 Σ_ij r^xᵀ_ij r^y_ij` and `t^xᵀ t^y`. The MP2
    ///    Hessian's are its separable density's (`docs/mp2_hessian.md`, "The
    ///    Hessian"). A partner that is the store, the same slab and factors,
    ///    is built once. **Two pairs** are four sides of one shape over the
    ///    same walk, each pair's products added into the one Gram matrix
    ///    of each term: the sum of two one-pair passes, the derivative
    ///    integrals formed once. Their least is
    ///    [`Self::hessian_two_pairs_least`].
    ///    Exchange's sum is over the columns (i, p), and L⁻¹ and `M^x` act
    ///    on each column alone, so a **batch** is a run of right columns p:
    ///    r for every coordinate x at the columns (i, p) of its p, `3 n_atom
    ///    n_aux n_occ` doubles a column and a side. A walk over the aux
    ///    atoms builds it: for aux atom B, `ssxeri3`'s block `X = (∇_k m
    ///    n|P)` of B's functions, formed once a batch for both sides, and on
    ///    B's rows, for each atom A, with `Y_ip = Σ_{m on A, n} L_mi R_np
    ///    X_mn,P`, `Y′_ip` the same with m and n swapped in the factors and
    ///    Z, Z′ the same over every m, `T^x_ip = −(Y_ip + Y′_ip) + [P on A]
    ///    (Z_ip + Z′_ip)`. Y′ goes through `U[m](P, i) = Σ_n X_mn,P L_ni`,
    ///    formed once a block whatever A, each atom's Y′ then R's rows on A
    ///    against it; U is held over the walks, formed on each GPU's first
    ///    batch, where the ERI buffer holds it at no more walks than
    ///    without it. After the walk `M^x S` is subtracted through `M¹`,
    ///    one trsm by L covers the batch, and its products add into
    ///    exchange's Gram matrix. gpu0's first batch's walk also contracts
    ///    X with each side's D into g, and `M^x d` is subtracted and L⁻¹
    ///    applied. A batch is the widest run of columns the ERI buffer
    ///    holds, evened over the walks, so the walks are k over that width,
    ///    never fewer than the GPUs (or k); [`Self::hessian_least`] is the
    ///    `least` a plan hands [`Self::new`] for a width. The batches are
    ///    independent, so every GPU takes its run of them, building against
    ///    its own L, with the factors and `M¹` crossing from gpu0 through
    ///    the host on several GPUs. Every GPU's Gram matrix and t are summed
    ///    onto gpu0 (as a J/K call's sums are), Coulomb's Gram matrix is
    ///    formed there, and both come down. With `into.localized` the
    ///    factors are `C U` and each batch first rotates its columns of the
    ///    store and gathers its rows ([`Localized`]); the walk's `X` and
    ///    `X C` stay whole, and everything after them runs over the
    ///    gathered rows.
    ///
    /// The cross terms read the manager's L, their two stores, factors and
    /// pairs, not B nor the explicit pass's store; with the three-center term `Σ Γ d²(mn|P)` and the host's
    /// `Σ W d²(P|Q)` at the gradient's W they are the explicit part's
    /// two-electron terms.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped
    /// (the records' screen formed again at `[eri] schwarz_threshold`), as
    /// the gradient pass's do.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer, or with `into.cross`
    /// when it holds no batch of one occupied column: raise `[eri]
    /// mem_per_gpu`.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`, or a
    /// pass at another count of Coulomb pairs.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        coulomb.iter().all(|(d, density)| {
            d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
        }),
        "each pair is n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        [store.left.len(), store.right.len()].iter().all(|len| {
            len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
        }),
        "each factor is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        eq!(store.slab.len() * dims.n_ao * dims.n_ao, dims.n_aux * store.left.len() * store.right.len()),
        "the store is n_aux × n_occ × k"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), Kernel::Hessian.len(bases.basis.natoms() as usize))
            && into.exchange.as_ref().is_none_or(|h| {
                h.len() == Kernel::Hessian.len(bases.basis.natoms() as usize)
            })
            && into.gradient.as_ref().is_none_or(|g| {
                g.len() == Kernel::Gradient.len(bases.basis.natoms() as usize)
            })
            && into.cross.as_ref().is_none_or(|(_, _, [j, k])| {
                j.len() == Kernel::Hessian.len(bases.basis.natoms() as usize)
                    && k.len() == Kernel::Hessian.len(bases.basis.natoms() as usize)
            }),
        "each term is 3 n_atom × 3 n_atom, the gradient n_atom × 3"
    )]
    #[debug_requires(
        into.cross.as_ref().is_none_or(|(m1, _, _)| m1.len() == 3 * dims.n_aux * dims.n_aux),
        "M¹ is 3 n_aux²"
    )]
    #[debug_requires(
        into.cross.as_ref().is_none_or(|(_, pairs, _)| {
            let first = pairs.first().map(|[a, _]| (a.left.len(), a.right.len()));
            (1..=MAX_PAIRS).contains(&pairs.len())
                && pairs.iter().flatten().all(|side| {
                    let (l, r, (dv, density)) = (side.left, side.right, side.coulomb);
                    [l.len(), r.len()].iter().all(|len| {
                        len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
                    }) && side.slab.len() * dims.n_ao * dims.n_ao == dims.n_aux * l.len() * r.len()
                        && dv.len() == dims.n_aux
                        && density.len() == dims.n_ao * dims.n_ao
                        && first == Some((l.len(), r.len()))
                })
        }),
        "the cross terms are one or two pairs of a store and its partner, every side \
         n_aux × n_occ × k with whole factors, of one shape, each pair n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        into.localized.as_ref().is_none_or(|loc| {
            into.cross.as_ref().is_some_and(|(_, pairs, _)| {
                let [a, b] = &pairs[0];
                pairs.len() == 1
                    && std::ptr::eq(a.slab, b.slab)
                    && a.left.as_ptr().addr() == b.left.as_ptr().addr()
                    && a.right.as_ptr().addr() == b.right.as_ptr().addr()
                    && a.left.len() == a.right.len()
                    && loc.rotation.len() * dims.n_ao * dims.n_ao == a.left.len() * a.left.len()
            }) && loc.threshold >= 0.0
        }),
        "localized cross terms are one pair, a store that is its own partner at k = n_occ, \
         U n_occ × n_occ, τ not negative"
    )]
    #[debug_requires(lt!(0, bases.basis.natoms()), "a molecule of at least one atom")]
    #[debug_requires(
        le!(Self::reached(dims, || Self::cross_least(dims, bases.aux, &store, &into)).0, self.least.0)
            && le!(Self::reached(dims, || Self::cross_least(dims, bases.aux, &store, &into)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn hessian(
        &self,
        dims: &EriDims,
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        coulomb: &[CoulombPair<'_>],
        store: Store<'_>,
        into: HessianInto<'_>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let Store {
            slab,
            left,
            right,
            scale,
        } = store;
        let shape = Columns {
            left: left.len() / d.n_ao,
            right: right.len() / d.n_ao,
        };
        let n_atom = bases.basis.natoms() as usize;
        let (hl, gl) = (Kernel::Hessian.len(n_atom), Kernel::Gradient.len(n_atom));
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();

        // The records and tenants on every GPU, carved by the first pass;
        // then the accumulators zeroed and each pair's fitted vector in
        // its host end.
        let stage = fb_core_gpu::scope!("records");
        let system = System {
            d,
            basis: bases.basis,
            aux: bases.aux,
        };
        let ons = tenants(scratch, system, self.threshold, &mut gpus, coulomb.len())?;
        let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
        fan_out(work, |(gpu, on)| on.prepare(gpu, coulomb, d.n_aux))?;
        stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        let st0 = &state[GPU0];
        let one = OneStore {
            shape,
            pairs: coulomb.len(),
            n_gpus,
        };
        let (bra0, split) = (&ons[GPU0].bra, into.exchange.is_some());
        let Some(p) = self.plan(d, bases, bra0, one, Space::of(st0), split) else {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no Hessian batch of one aux shell fits the ERI buffer; \
                 raise it",
            ));
        };

        // Each density and the two factors to the other GPUs through the
        // host, behind the caller's work and the records.
        let srcs: Vec<Part<'_, f64>> = (coulomb.iter().map(|pair| pair.1))
            .chain([left, right])
            .collect();
        copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;

        // The pass, every GPU over its run of the aux batches.
        let groups = Groups {
            srcs: &srcs,
            slabs: &[(slab, scale)],
            gradient_too: into.gradient.is_some(),
        };
        explicit_pass(&p, &mut gpus, &mut state, ons, &groups)?;
        drop(p);

        // The cross terms, every GPU over its share of the pairs of batches.
        let HessianInto {
            three_center,
            exchange: apart,
            gradient,
            cross,
            localized,
        } = into;
        if let Some((m1, pairs, terms)) = cross {
            let stage = fb_core_gpu::scope!("cross terms");
            let input = CrossInput {
                pairs,
                m1,
                localized: localized.as_ref().map(|loc| Rotation {
                    u: loc.rotation,
                    tau: loc.threshold,
                }),
            };
            let (kept, columns) =
                cross_terms(system, &mut gpus, &mut state, &self.l, ons, &input, terms)?;
            self.hessian_columns.store(columns, Ordering::Relaxed);
            if let Some(loc) = localized {
                *loc.kept = kept;
            }
            stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        }

        // The sums over the GPUs in GPU order, on the host, onto gpu0's
        // host ends, which the next pass zeroes on the device first.
        let h_h = summed_hessian(ons);
        three_center.copy_from_slice(&h_h[..hl]);
        if let Some(h_k) = apart {
            h_k.copy_from_slice(&h_h[hl..2 * hl]);
        }
        if let Some(gradient) = gradient {
            let h_g = summed_gradient(ons);
            for (k, v) in gradient.iter_mut().enumerate() {
                *v = h_g[k] + h_g[gl + k];
            }
        }
        Ok(())
    }

    /// The explicit pass of [`Self::hessian`] over a run of densities, each
    /// its own store and Coulomb pairs: density z's term `Σ Γ^z
    /// d²(mn|P)/dR_x dR_y`, Γ^z over `run[z]` as [`Self::hessian`] forms it,
    /// goes to slice z of `three_center`, `(3 n_atom)²` each at `x 3
    /// n_atom + y`, over its whole Γ^z or, with `exchange`, over its pairs'
    /// part there and its store's in `exchange`'s slice z, as
    /// [`HessianInto::exchange`]. The stores may differ in their factors,
    /// shape and scale; every density takes as many Coulomb pairs as the
    /// scratch was carved at. Up to `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`
    /// densities share a batch's launches of `ssd2eri3`'s several-density
    /// form, the second-derivative integrals formed once for all of them,
    /// each density's Γ a slab of the ERI buffer's batch; fewer where a
    /// batch of one aux shell of more does not fit, one at the least, so
    /// [`Self::three_center_least`] at the widest store is its least. A
    /// density's slice is the one [`Self::hessian`] gives at its store and
    /// pairs, but for the order of the kernels' adds. `scratch` is the
    /// Hessian's ([`Self::hessian_scratch`] at the pairs' count). It takes
    /// no lock: the GPU guards and the manager's come in `held`. It writes
    /// the slices and keeps nothing of the caller's. The cubics call it at
    /// their first-order stores ([`Self::cubic_first_order`]).
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure; `Unsupported` past
    /// the derivative kernels' reach ([`Self::derivatives_reach`]), or when
    /// no batch of one aux shell fits the ERI buffer.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`, or a
    /// pass at another count of Coulomb pairs.
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(lt!(0, run.len()), "the run is at least one density")]
    #[debug_requires(
        run.iter().all(|(store, pairs)| {
            [store.left.len(), store.right.len()].iter().all(|len| {
                len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
            }) && store.slab.len() * dims.n_ao * dims.n_ao
                == dims.n_aux * store.left.len() * store.right.len()
                && pairs.len() == run[0].1.len()
                && pairs.iter().all(|(d, density)| {
                    d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
                })
        }),
        "each store is n_aux × n_l × k with whole factors, and each density takes as many \
         pairs as the first, each n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(three_center.0.len(), run.len() * Kernel::Hessian.len(bases.basis.natoms() as usize))
            && three_center.1.as_ref().is_none_or(|h| h.len() == three_center.0.len()),
        "each term is a (3 n_atom)² slice a density"
    )]
    #[debug_requires(lt!(0, bases.basis.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn hessian_run(
        &self,
        dims: &EriDims,
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        run: &[(Store<'_>, &[CoulombPair<'_>])],
        three_center: (&mut [f64], Option<&mut [f64]>),
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (three_center, mut exchange) = three_center;
        let n_atom = bases.basis.natoms() as usize;
        let hl = Kernel::Hessian.len(n_atom);
        let pairs = run[0].1.len();
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let stage = fb_core_gpu::scope!("records");
        let system = System {
            d,
            basis: bases.basis,
            aux: bases.aux,
        };
        let ons = tenants(scratch, system, self.threshold, &mut gpus, pairs)?;
        stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        let split = exchange.is_some();
        let mut done = 0;
        while done < run.len() {
            // The most of the densities left, up to a launch's, whose batch
            // of one aux shell fits; one density when none past it does.
            let Some(mut p) =
                self.widest_launch(system, &ons[GPU0].bra, &run[done..], &state, split)
            else {
                return Err(Error::unsupported(
                    "[eri] mem_per_gpu: no Hessian batch of one aux shell fits the ERI buffer; \
                     raise it",
                ));
            };
            p.pairs_a_density = pairs;
            let dens = p.dens;
            let chunk = &run[done..done + dens];
            let coulomb: Vec<CoulombPair<'_>> = chunk
                .iter()
                .flat_map(|(_, pairs)| pairs.iter().copied())
                .collect();
            let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
            fan_out(work, |(gpu, on)| on.prepare(gpu, &coulomb, d.n_aux))?;
            // Each density's pairs' densities and its two factors to the
            // other GPUs through the host.
            let srcs: Vec<Part<'_, f64>> = (chunk.iter())
                .flat_map(|(s, pairs)| (pairs.iter().map(|pair| pair.1)).chain([s.left, s.right]))
                .collect();
            copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;
            let slabs: Vec<(&[f64], f64)> = chunk.iter().map(|(s, _)| (s.slab, s.scale)).collect();
            let groups = Groups {
                srcs: &srcs,
                slabs: &slabs,
                gradient_too: false,
            };
            explicit_pass(&p, &mut gpus, &mut state, ons, &groups)?;
            drop(p);
            // The sums over the GPUs in GPU order, on the host, onto gpu0's
            // host end, which the next pass zeroes on the device first.
            let h_h = summed_hessian(ons);
            let len = hl * dens;
            three_center[hl * done..][..len].copy_from_slice(&h_h[..len]);
            if let Some(h_k) = exchange.as_deref_mut() {
                h_k[hl * done..][..len].copy_from_slice(&h_h[len..2 * len]);
            }
            done += dens;
        }
        Ok(())
    }

    /// Cuts the widest launch of [`Self::hessian_run`] over the densities
    /// `rest`: the most of them, up to a launch's, whose batch of one aux
    /// shell fits gpu0's ERI buffer and staging in `state`.
    ///
    /// One density when none past it does, `None` when not one does. The
    /// copies are each density's pairs' densities and its two factors, on
    /// several GPUs.
    fn widest_launch<'p>(
        &self,
        system: System<'p>,
        bra: &BraRecords<'_>,
        rest: &[(Store<'_>, &[CoulombPair<'_>])],
        state: &[GpuState],
        split: bool,
    ) -> Option<Plan<'p>> {
        let System { d, basis, aux } = system;
        let (n2, n_gpus, pairs) = (d.n_ao * d.n_ao, state.len(), rest[0].1.len());
        let shapes: Vec<(usize, usize)> = (rest.iter())
            .map(|(s, _)| (s.left.len() / d.n_ao, s.right.len() / d.n_ao))
            .collect();
        let st0 = &state[GPU0];
        let room = Space::of(st0);
        let most = rest.len().min(MAX_DENSITIES);
        let options = CutOptions {
            split,
            past_jk: false,
        };
        (1..=most).rev().find_map(|dens| {
            let copies: Vec<usize> = if n_gpus > 1 {
                (rest[..dens].iter())
                    .flat_map(|(s, _)| {
                        std::iter::repeat_n(n2, pairs).chain([s.left.len(), s.right.len()])
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let stores = Stores {
                shapes: &shapes[..dens],
                copies: &copies,
                n_gpus,
                dens,
            };
            self.cut(d, Bases { basis, aux }, bra, stores, room, options)
        })
    }
}

/// Carves the explicit pass's tenants on every GPU, in `scratch`, on the
/// first pass made with it, and returns them.
///
/// Each GPU's are its records and its tenants at `pairs` Coulomb pairs a
/// density.
fn tenants<'c, 's>(
    scratch: &'c mut ResidentScratch<'s>,
    system: System<'_>,
    threshold: f64,
    gpus: &mut [&mut GpuResources],
    pairs: usize,
) -> Result<&'c mut Vec<OnGpu<'s>>> {
    let (lease, past, carved) = scratch.parts("hessian", |c| matches!(c, Carved::Hessian(_)));
    if matches!(carved, Carved::Nothing) {
        let carve = Carve {
            system,
            threshold,
            lease,
            past,
            pairs,
        };
        *carved = Carved::Hessian(fan_out(
            gpus.iter_mut().collect(),
            |gpu: &mut &mut GpuResources| OnGpu::carve(gpu, &carve),
        )?);
    }
    let Carved::Hessian(ons) = carved else {
        unreachable!("the scratch holds a pass's tenants")
    };
    Ok(ons)
}

/// What every GPU's share of the explicit pass reads beside the plan.
struct Groups<'a, 'p> {
    /// gpu0's parts in groups, one a density of the launch: its pairs'
    /// densities, one a pair, then its left and right factors.
    srcs: &'a [Part<'p, f64>],
    /// Each group's store's slab and scale.
    slabs: &'a [(&'p [f64], f64)],
    /// Whether the pass runs again at `ssgeri3`.
    gradient_too: bool,
}

/// Runs the explicit pass on every GPU over its run of the plan's aux
/// batches ([`explicit`]), at gpu0's parts or the GPU's copies of them.
fn explicit_pass(
    p: &Plan<'_>,
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    ons: &mut [OnGpu<'_>],
    groups: &Groups<'_, '_>,
) -> Status {
    let n_gpus = gpus.len();
    let stage = fb_core_gpu::scope!("explicit pass");
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(ons.iter_mut())
        .collect();
    fan_out(work, |((gpu, st), on)| {
        let g = gpu.gpu();
        let run = share(p.batches.len(), g, n_gpus);
        let copies = copies_of(g, st, &p.gl);
        let mine: Vec<Part<'_, f64>> = if copies.is_empty() {
            groups.srcs.to_vec()
        } else {
            (copies.iter().zip(groups.srcs))
                .map(|(copy, src)| part(copy, 0, src.len()))
                .collect()
        };
        explicit(p, run, gpu, st, on, &mine, groups)
    })?;
    stage.end(gpus.iter().map(|gpu| gpu.stream()))
}

/// Sums the Hessian's accumulators over the GPUs in GPU order, on the
/// host, onto gpu0's host end, and returns it.
fn summed_hessian<'o>(ons: &'o mut [OnGpu<'_>]) -> &'o [f64] {
    let (on0, rest) = ons.split_first_mut().expect("at least one GPU");
    let h_h = on0
        .h_h
        .as_mut()
        .expect("the accumulators' host end is home");
    for on in rest {
        let h = on.h_h.as_ref().expect("the accumulators' host end is home");
        h_h.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x);
    }
    h_h
}

/// Sums the gradient's accumulators over the GPUs in GPU order, on the
/// host, onto gpu0's host end, and returns it.
fn summed_gradient<'o>(ons: &'o mut [OnGpu<'_>]) -> &'o [f64] {
    let (on0, rest) = ons.split_first_mut().expect("at least one GPU");
    let h_g = on0
        .h_g
        .as_mut()
        .expect("the accumulators' host end is home");
    for on in rest {
        let g = on.h_g.as_ref().expect("the accumulators' host end is home");
        h_g.iter_mut().zip(g.iter()).for_each(|(s, x)| *s += x);
    }
    h_g
}

/// The explicit pass on one GPU, over its `run` of the aux batches: the
/// pairs' fitted vectors up from their host end, then [`three_center`] at
/// `ssd2eri3` into `on.h`, and with `groups.gradient_too` at `ssgeri3`
/// into `on.g`, at `mine`, the GPU's parts in groups, one a density of the
/// launch: its pairs' densities, one a pair (`on.pairs` of them), then its
/// left and right factors, the group's store's slab and scale in
/// `groups.slabs`; at the end the accumulators down into their host ends.
/// One group is one Γ over its store and pairs; several are
/// [`EriManager::hessian_run`]'s densities, each its own store and pairs,
/// `p.dens` a launch.
fn explicit(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    mine: &[Part<'_, f64>],
    groups: &Groups<'_, '_>,
) -> Status {
    let Groups {
        slabs,
        gradient_too,
        ..
    } = *groups;
    let OnGpu {
        pairs,
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        dv,
        h,
        g,
        h_dv,
        h_h,
        h_g,
        ..
    } = on;
    let (q, pairs) = (p.d.n_aux, *pairs);
    // The fitted vectors up on the ring stream, behind the records.
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_dv.take().expect("the fitted vectors' host end is home");
        let d_up = (ring.stream()).upload(&mut *dv, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_dv = Some(ring_wait!(d_up)?);
    }
    let records = Records {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
    };
    let groups: Vec<_> = mine.chunks(pairs + 2).collect();
    let dv = &*dv;
    let coulomb: Vec<_> = (groups.iter().enumerate())
        .flat_map(|(i, group)| {
            (group[..pairs].iter().enumerate())
                .map(move |(j, &density)| (part(dv, q * (pairs * i + j), q), density))
        })
        .collect();
    let stores: Vec<_> = (groups.iter().zip(slabs))
        .map(|(group, &(slab, scale))| Store {
            slab: (None, slab),
            left: group[pairs],
            right: group[pairs + 1],
            scale,
        })
        .collect();
    let terms = Terms {
        coulomb: &coulomb,
        stores: &stores,
    };
    let alone = PassGpu {
        gpu,
        st: &mut *st,
        from0: None,
    };
    three_center(p, run.clone(), alone, records, terms, Kernel::Hessian, h)?;
    if gradient_too {
        let alone = PassGpu {
            gpu,
            st: &mut *st,
            from0: None,
        };
        three_center(p, run, alone, records, terms, Kernel::Gradient, g)?;
    }
    // The accumulators down on the ring stream behind every launch, one
    // wait.
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    ring.fork_from(gpu.stream())?;
    let downs = up
        .download(h_h.take().expect("the accumulators' host end is home"), &*h)?
        .join(up.download(h_g.take().expect("the accumulators' host end is home"), &*g)?)?;
    let (h_home, g_home) = ring_wait!(downs)?;
    (*h_h, *h_g) = (Some(h_home), Some(g_home));
    ring.record_join()?;
    ring.join_into(gpu.stream())
}
