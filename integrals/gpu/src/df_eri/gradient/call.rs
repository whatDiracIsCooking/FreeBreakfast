//! Runs the gradient call whole: [`EriManager::gradient`], its twin over a
//! caller's unfitted store, and pass one and pass two on one GPU.

use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{chunk_ranges, triangle_len};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Lease, LockId, ManagerId, PinnedScratch, PinnedTenant,
};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, Part, Pending, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_integrals_sys::{GatherTables, gather_tables, packed_gather};

use super::fit::{Columns, fit, trace_of};
use super::plan::{CutOptions, Plan, Space, Stores, copy_lens, square};
use super::second_pass::{Kernel, PassGpu, Records, Terms, three_center};
use super::tenants::{Inputs, OnGpu, copies_of, copy_out, inputs};
use super::{CoulombPair, ExchangeFactor, GradientInto, ResidentScratch, Store, stores_of};
use crate::df_eri::layout::share;
use crate::df_eri::manager::GpuState;
use crate::df_eri::pass::pair_columns;
use crate::df_eri::{EriDims, EriManager, GPU0};

impl EriManager {
    /// The gradient's three-center term and the metric's weight at a
    /// Coulomb density D and exchange factors C_f, one pass over every row
    /// of B spread over every GPU of the run, each GPU's resident rows read
    /// where they lie and the rest streamed from B's host copy: for the
    /// energy
    ///
    /// ```text
    /// E = ½ tr(D J(D)) + Σ_f s_f tr(P_f K(P_f)),    P_f = C_f C_fᵀ
    /// ```
    ///
    /// (a closed shell's `½ tr(D J) − ¼ tr(D K)` at `D = 2 C Cᵀ` is one
    /// factor, `s = −1`), its two-electron gradient is
    /// `Σ Γ d(mn|P)/dR + Σ W d(P|Q)/dR`, and the pass leaves the first sum
    /// and W in `into` (`docs/gradient.md`, "The equations"); the second
    /// sum is the host's (`fb_integrals_host`'s `metric_gradient`).
    /// `coulomb` is D, `n_ao²` on gpu0, and each of `exchange` a factor
    /// ([`ExchangeFactor`]). `occupied` is, where the caller has it, the
    /// MO store's occupied block `(ij|Q)` at the one factor's C
    /// ([`Self::mo_store`]'s first block, `n_aux × k (k + 1) / 2`): the
    /// pass then takes A from it and u from its trace and runs no pass one
    /// ("From the MO store" below), which holds only for a closed shell's
    /// one factor whose D is `2 C Cᵀ`. `pairs` is the host's store of the
    /// fitted occupied pairs, `n_aux × Σ_f k_f²`, the caller's, written and
    /// read back by the pass. `scratch` is the caller's lease, whose regions on
    /// every GPU start with [`Self::gradient_scratch`]'s bytes. It takes no
    /// lock: the GPU guards and the manager's come in `held`, as for
    /// [`Self::build_jk`]; `dims` and `bases` are the ones the manager was
    /// made and built for. It reads the densities and writes `into` and
    /// `pairs`, and keeps nothing of the caller's.
    ///
    /// # The passes
    ///
    /// A batch that streams rows of B is at most as wide as the ERI buffer
    /// and its staging hold with every row of it staged, never past
    /// [`Self::jk_width`], the width one pinned buffer of a J/K call's
    /// ring stages. Pass two reads no B: it runs in aux batches of whole
    /// aux shells at a width of its own ([`Self::gradient_width`]), the
    /// widest the buffer holds beside that staging, past
    /// [`Self::jk_width`] and never past a GPU's share of the rows. Pass
    /// one runs in batches of as many rows on a GPU whose whole share is
    /// resident, which stages none, and at the staged width on a GPU that
    /// streams (`docs/gradient.md`, "The batch's width"). One room on each
    /// GPU: a batch's copies wait for the compute before it.
    ///
    /// 0. **The records**, formed again on every GPU's stream in its
    ///    scratch, the screen with them; gpu0's cut the batches. On several
    ///    GPUs D and each factor cross from gpu0 through the host, as a J/K
    ///    call's densities do.
    /// 1. **Pass one,** every GPU over its share of B's rows, the J/K
    ///    call's: a batch's packed rows are spread into squares `B_Q` by the
    ///    J/K call's gather on the GPU's first ring stream, its rows
    ///    resident on that GPU ([`Self::resident_rows`], the first of its
    ///    share, made whole there first on several GPUs if no J/K call
    ///    has, "The host copy", on [`EriManager`]) where they lie, the rest
    ///    uploaded first from the host copy; then `u_Q = B_Q · D` (gemv),
    ///    and per factor `X_Q = B_Q C` and `A_Q = Cᵀ X_Q` (strided-batched
    ///    gemms), A down into `pairs` at the batch's rows. Each GPU's rows
    ///    of u come down and are summed on the host, the other rows zero.
    /// 2. **The fit.** u goes up to every GPU and each solves `d = L⁻ᵀ u`,
    ///    one trsm against its own L. A is symmetric in ij, so the fit
    ///    runs over the factors' `Σ k (k + 1) / 2` packed pairs `i ≤ j`,
    ///    shared out as B's rows are, and each GPU fits its own, per factor
    ///    `c = L⁻ᵀ A` a column chunk at a time (up, trsm, down, each pair's
    ///    column written to its mirror's too) and `Wᴷ += −s c cᵀ` over its
    ///    chunks by syrks, a pair `i < j` at twice the weight, so the same
    ///    sum over every column at half the trsm and half the product.
    ///    `Wᴶ = −½ d dᵀ` on the host.
    /// 3. **Pass two,** every GPU over its run of the aux batches, the
    ///    `g`-th of `n` equal runs. A batch's rows of each c go up, then
    ///    `Y = c Cᵀ` and `Γᴷ += 2 s Y C`, and `Γᴶ = d ⊗ vec D`, by gemms,
    ///    spherical as built; then `ssgeri3`, one launch per class and aux
    ///    momentum on the ring stream, the batch's row count its `n_aux`,
    ///    adding into the GPU's accumulator, or with `into.exchange` Γᴶ's
    ///    and Γᴷ's each into its own.
    /// 4. **The sums.** Every GPU's accumulators and `Wᴷ` come down on its
    ///    first ring stream and are summed on the host in GPU order: the
    ///    terms are the host's, so this moves what a reduction onto gpu0
    ///    and its download would, without a receive buffer of `n_aux²` on
    ///    gpu0. On one GPU they are its own.
    ///
    /// **Its stages** are scopes of the caller's step
    /// (`docs/diagnostics.md`, "Scopes"): `pass one`, `fit` and `pass two`,
    /// each ended as a stage over every GPU's stream
    /// ([`Scope::end`](fb_core_gpu::flow::Scope::end)), and under each, on
    /// every GPU's thread, its own stages at `trace`, consecutive in a
    /// batch or a column chunk and ended over that GPU's stream and its
    /// first ring stream. Pass one's, a batch each: `rows` (B's rows up
    /// and the gather), `gemv` (u), `gemms` (X and A) and `download` (A
    /// into `pairs`). The fit's: `d` (u up and its trsm), then a column
    /// chunk each `upload`, `trsm`, `product` (into `Wᴷ`) and `download`.
    /// Pass two's, a batch each (twice a batch when split): `rows` (c's
    /// rows up), `gamma` (the gemms that form Γ) and `launches` (the
    /// cells and `ssgeri3`), and under `launches` a plain scope `cells`,
    /// the host's write of one kernel launch's cells, so its count is the
    /// pass's kernel launches. Under the run's `sync_stages`, a
    /// measurement, each stage runs to the device's end of it, which ends
    /// the overlap of a batch's copies with the compute before it; without
    /// it the pass adds no sync. The Hessian's explicit pass
    /// ([`Self::hessian`]) runs the same second pass, so pass two's three
    /// rows are in its step's times too.
    ///
    /// **From the MO store** (`docs/gradient.md`, "The passes"). Pass one's
    /// `A_Q = Cᵀ B_Q C` is the MO store's `(ij|Q)` before the fit, and at
    /// `D = 2 C Cᵀ` its `u_Q = B_Q · D` is `2 Σ_i A_Q,ii`, the block's
    /// trace. With `occupied` the pass reads B not at all: u is that trace,
    /// summed on the host, and the fit reads each packed pair's column of
    /// A from the block's rows where pass one's would be in `pairs`, so the
    /// occupied block is held once, the store's. The fit and pass two are
    /// as above, and `pass one` is not among the stages. The terms are pass
    /// one's but for the order of A's and u's sums, the store's gemms
    /// against pass one's.
    ///
    /// **Resident rows.** A batch's rows are the same doubles on its GPU
    /// whether they lay there or went up, and pass one's work on a row is
    /// that row's alone, so the pass's terms do not depend on which rows
    /// are resident, nor on how many GPUs share the rows and the batches:
    /// the same arithmetic, but for the order of the kernels' atomic adds
    /// and of the sums over the GPUs. The pass fills the resident rows
    /// first (`fill`) when no reader has since the build, so it reads them
    /// where they lie from its first call.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped
    /// (the records' screen formed again at `[eri] schwarz_threshold`), and
    /// a dropped pair's columns of B are zeros as the build left them.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer: raise `[eri]
    /// mem_per_gpu`. [`Self::gradient_fits`] asks the same of a plan.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(eq!(coulomb.len(), dims.n_ao * dims.n_ao), "D is n_ao × n_ao")]
    #[debug_requires(
        exchange.iter().all(|&(c, k, _)| 1 <= k && k <= dims.n_ao && c.len() == dims.n_ao * k),
        "each factor is n_ao × k, k at most n_ao"
    )]
    #[debug_requires(
        eq!(pairs.len(), dims.n_aux * exchange.iter().map(|f| f.1 * f.1).sum::<usize>()),
        "pairs holds n_aux rows of every factor's k² pairs"
    )]
    #[debug_requires(
        occupied.is_none_or(|oo| {
            exchange.len() == 1 && oo.len() == dims.n_aux * exchange[0].1 * (exchange[0].1 + 1) / 2
        }),
        "the MO store's occupied block is one factor's, n_aux × k (k + 1) / 2"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), 3 * bases.0.natoms() as usize)
            && eq!(into.w.len(), dims.n_aux * dims.n_aux)
            && into.exchange.as_ref().is_none_or(|(g, w)| {
                g.len() == 3 * bases.0.natoms() as usize && w.len() == dims.n_aux * dims.n_aux
            }),
        "each term is n_atom × 3 and each W n_aux × n_aux"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn gradient(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        coulomb: Part<'_, f64>,
        exchange: &[ExchangeFactor<'_>],
        occupied: Option<&[f64]>,
        pairs: &mut [f64],
        into: GradientInto<'_>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let q = d.n_aux;
        let n_atom = bases.0.natoms() as usize;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        // Pass one's resident rows, whole on each GPU once filled; from the
        // MO store the pass reads no row of B.
        if occupied.is_none() {
            self.b.fill(&mut state)?;
        }

        // The records on every GPU, and the accumulators zeroed.
        let threshold = self.threshold;
        let mut ons = fan_out(gpus.iter_mut().collect(), |gpu: &mut &mut GpuResources| {
            OnGpu::form(d, bases.into(), threshold, gpu, scratch)
        })?;
        let ks: Vec<usize> = exchange.iter().map(|f| f.1).collect();
        let st0 = &state[GPU0];
        let stores = Stores {
            shapes: &square(&ks),
            copies: &copy_lens(d.n_ao, &ks, n_gpus),
            n_gpus,
            dens: 1,
        };
        let options = CutOptions {
            split: into.exchange.is_some(),
            past_jk: true,
        };
        let (bra0, room) = (&ons[GPU0].bra, Space::of(st0));
        let Some(p) = self.cut(d, bases.into(), bra0, stores, room, options) else {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no gradient batch of one aux shell fits the ERI buffer; \
                 raise it",
            ));
        };
        self.gradient_width.store(p.width, Ordering::Relaxed);

        // D and each factor to the other GPUs through the host, behind the
        // caller's work and the records.
        copy_out(&mut state, gpus[GPU0], &p.gl, coulomb, exchange)?;

        let store = Mutex::new(&mut *pairs);
        if occupied.is_none() {
            // Pass one, every GPU over its share of B's rows, the J/K
            // call's, whose first rows are its resident ones; the rest
            // are in the host copy. A into `pairs`.
            let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
            let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
            let b: &[f64] = &host;
            let on_card = |g: usize| self.b.resident[g];
            let stage = scope!("pass one");
            let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                .zip(ons.iter_mut())
                .zip(&shares)
                .collect();
            fan_out(work, |(((gpu, st), on), share)| {
                let g = gpu.gpu();
                let copies = copies_of(g, st, &p.gl);
                let mine = inputs(&copies, coulomb, exchange);
                let rows = Rows {
                    b,
                    share: share.clone(),
                    on_card: on_card(g),
                };
                pass_one(&p, &rows, gpu, st, on, &mine, &store)
            })?;
            stage.end(gpus.iter().map(|g| g.stream()))?;
            drop(host);
        }
        hand_u(&mut ons, occupied, exchange);

        // The fit, every GPU over its share of the packed occupied pairs,
        // each pair i ≤ j of a factor once.
        let stage = scope!("fit");
        let packed: usize = exchange.iter().map(|f| triangle_len(f.1)).sum();
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(ons.iter_mut())
            .zip(self.l.iter())
            .collect();
        fan_out(work, |(((gpu, st), on), l)| {
            let mine = share(packed, gpu.gpu(), n_gpus);
            let columns = Columns {
                mine,
                occupied,
                pairs: &store,
            };
            fit(&p, exchange, gpu, st, l, on, &columns)
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;

        // Pass two, every GPU over its run of the aux batches.
        let stage = scope!("pass two");
        let pairs: &[f64] = pairs;
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(ons.iter_mut())
            .collect();
        fan_out(work, |((gpu, st), on)| {
            let g = gpu.gpu();
            let run = share(p.batches.len(), g, n_gpus);
            let copies = copies_of(g, st, &p.gl);
            let mine = inputs(&copies, coulomb, exchange);
            pass_two(&p, run, gpu, st, on, &mine, pairs)
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;

        land(ons, q, n_atom, into);
        Ok(())
    }

    /// [`Self::gradient`]'s twin over a caller's unfitted store
    /// (`docs/mp2_gradient.md`, "The store"): the fit ([`Self::fit`]), the
    /// metric's weight, then pass two ([`Self::three_center`]), the
    /// sequence a caller would otherwise write by hand. `store`'s slab is
    /// the unfitted store S⁰, `n_aux × m` column-major on the host, left
    /// fitted, `S = L⁻ᵀ S⁰`, and its factors and scale are as
    /// [`Self::three_center`] takes them ([`Store`]); `partner` is S⁰'s
    /// partner B in the fit, of the same shape, left as it was. Each of
    /// `coulomb` is a pair `(d_i, D_i)` ([`CoulombPair`]) beside `e_i`,
    /// `n_aux` on the host, the fitted vector of `D_i` itself, which the
    /// caller holds: the call forms no Coulomb vector. Its terms land in
    /// `into` as [`Self::gradient`] leaves them,
    ///
    /// ```text
    /// Wᴷ = W[S⁰, B]       Wᴶ = −½ Σ_i sym(d_i ⊗ e_i),   sym(a ⊗ b) = ½ (a bᵀ + b aᵀ)
    /// Σ (Γᴷ + Γᴶ) d(mn|P)/dR   at   Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_i d_P D_mn
    /// ```
    ///
    /// `Wᴶ + Wᴷ` in `w`, or with `exchange` `Wᴶ` there and `Wᴷ` apart,
    /// beside the pairs' three-center term and the store's. The DF-RHF
    /// gradient's one pair `(d, D)` beside `d` gives its `Wᴶ = −½ d dᵀ`;
    /// the MP2 gradient's `(d, D_rel)` beside `d_rel` and `(d_rel − d, D)`
    /// beside `d` give `½ d dᵀ − ½ (d_rel dᵀ + d d_relᵀ)`.
    ///
    /// **Densities and the store's tail.** `three_center`, `n_atom × 3` a
    /// density, counts the densities, each a slab `n_aux × n_occ × k` of
    /// the store in order as [`Self::three_center`] takes several, and `w`
    /// holds as many weights, `n_aux²` each in their order. Each density's
    /// columns are fitted in a call of their own against the partner's same
    /// columns, its `Wᴷ` its own, and the Coulomb pairs' `Wᴶ` is added to
    /// every one, as every density's Γ carries every pair's Γᴶ. The store
    /// may run past the densities' slabs: the tail is fitted in the last
    /// density's call and read by no pass, so a tail against zeros in the
    /// partner adds nothing to its weight (the MP2 Hessian's T and Γ,
    /// fitted beside S⁰). The list of pairs may be empty: `Wᴶ` is then
    /// zero. `exchange` takes one density alone.
    ///
    /// `scratch` holds the call's tenants at the start of the step's
    /// regions on every GPU, the fit's then the pass's: the step declares
    /// [`Self::three_center_scratch`]'s bytes at `coulomb`'s count past
    /// [`Self::fit_scratch`]'s at `(0, 0)`, and calls this once a run, as
    /// it calls [`Self::gradient`]. The ERI buffer holds the fit's chunk of
    /// one column of the store and of its partner, `2 n_aux` doubles, and
    /// pass two's least ([`Self::three_center_fits`]). The locks, `dims`
    /// and `bases` are as for [`Self::gradient`].
    ///
    /// **Its stages** are [`Self::fit`]'s, a `fit` scope a density, then
    /// [`Self::three_center`]'s `pass two`.
    ///
    /// # Errors
    /// [`Self::fit`]'s and [`Self::three_center`]'s. `Unsupported`, before
    /// anything is launched, for an orbital shell past g or an aux shell
    /// past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        coulomb.iter().all(|((d, density), e)| {
            d.len() == dims.n_aux
                && density.len() == dims.n_ao * dims.n_ao
                && e.len() == dims.n_aux
        }),
        "each pair is n_aux against n_ao × n_ao, beside its density's n_aux"
    )]
    #[debug_requires(
        [store.left.len(), store.right.len()].iter().all(|len| {
            len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
        }),
        "each factor is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        eq!(store.slab.len() % dims.n_aux, 0) && eq!(partner.len(), store.slab.len()),
        "the store is whole columns of n_aux rows, and the partner has its shape"
    )]
    #[debug_requires(
        lt!(0, into.three_center.len())
            && eq!(into.three_center.len() % (3 * bases.0.natoms() as usize), 0),
        "the term is n_atom × 3 a density, of one or more densities"
    )]
    #[debug_requires(
        eq!(
            into.w.len() * 3 * bases.0.natoms() as usize,
            dims.n_aux * dims.n_aux * into.three_center.len()
        ),
        "W is n_aux × n_aux a density"
    )]
    #[debug_requires(
        le!(
            dims.n_aux * store.left.len() * store.right.len() * into.three_center.len(),
            store.slab.len() * dims.n_ao * dims.n_ao * 3 * bases.0.natoms() as usize
        ),
        "the store holds n_aux × n_occ × k a density"
    )]
    #[debug_requires(
        into.exchange.as_ref().is_none_or(|(g, w)| {
            g.len() == 3 * bases.0.natoms() as usize
                && into.three_center.len() == g.len()
                && w.len() == dims.n_aux * dims.n_aux
        }),
        "exchange's terms apart are one density's n_atom × 3 and n_aux × n_aux"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn gradient_stores(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        coulomb: &[(CoulombPair<'_>, &[f64])],
        store: Store<'_, &mut [f64]>,
        partner: &[f64],
        into: GradientInto<'_>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let q = d.n_aux;
        let Store {
            slab,
            left,
            right,
            scale,
        } = store;
        let per = q * (left.len() / d.n_ao) * (right.len() / d.n_ao);
        let GradientInto {
            three_center,
            w,
            exchange,
        } = into;
        let n_dens = w.len() / (q * q);
        let (g_k, mut w_k) = exchange.map_or((None, None), |(g, w)| (Some(g), Some(w)));

        // The fit, a call a density over its own columns and the last's
        // with the store's tail: S = L⁻ᵀ S⁰ in place, and each Wᴷ.
        let mut fit = ResidentScratch::new(scratch, (0, 0));
        let mut rest: (&mut [f64], &[f64]) = (&mut *slab, partner);
        for (k, w) in w.chunks_mut(q * q).enumerate() {
            let len = if k + 1 == n_dens { rest.0.len() } else { per };
            let (here, after) = std::mem::take(&mut rest.0).split_at_mut(len);
            let (its, after_of) = rest.1.split_at(len);
            let w = match w_k.as_deref_mut() {
                Some(w_k) => w_k,
                None => w,
            };
            self.fit(d, held, &mut fit, usize::MAX, (None, here), (None, its), w)?;
            rest = (after, after_of);
        }

        // Wᴶ = −½ Σ_i sym(d_i ⊗ e_i), onto each density's Wᴷ, or alone
        // with Wᴷ apart.
        let apart = w_k.is_some();
        for w in w.chunks_mut(q * q) {
            for (col, out) in w.chunks_mut(q).enumerate() {
                for (row, v) in out.iter_mut().enumerate() {
                    let w_j: f64 = (coulomb.iter())
                        .map(|((d, _), e)| -0.25 * (d[row] * e[col] + e[row] * d[col]))
                        .sum();
                    *v = if apart { w_j } else { *v + w_j };
                }
            }
        }

        // Pass two over the densities' slabs of the fitted store, its
        // scratch past the fit's.
        let pairs: Vec<CoulombPair<'_>> = coulomb.iter().map(|&(pair, _)| pair).collect();
        self.three_center(
            d,
            bases,
            held,
            &mut ResidentScratch::new(scratch, Self::fit_scratch(d, (0, 0))),
            &pairs,
            Store {
                slab: &slab[..per * n_dens],
                left,
                right,
                scale,
            },
            three_center,
            g_k,
        )
    }
}

/// u on every GPU's host end, whole.
///
/// From the MO store's occupied block `occupied` of the one factor it is
/// the block's trace, twice, on the host, and A is read by the fit from
/// the block; from pass one it is the sum over the GPUs, each GPU's rows
/// its own and the rest zero.
fn hand_u(ons: &mut [OnGpu<'_>], occupied: Option<&[f64]>, exchange: &[ExchangeFactor<'_>]) {
    let mut u: Vec<PinnedScratch<'_, f64>> = (ons.iter_mut())
        .map(|on| on.h_d.take().expect("u's host end is home"))
        .collect();
    if let Some(oo) = occupied {
        if let Some(first) = u.first_mut() {
            trace_of(oo, exchange[0].1, first);
        }
    } else if let Some((sum, rest)) = u.split_first_mut() {
        for other in rest.iter() {
            sum.iter_mut().zip(other.iter()).for_each(|(s, x)| *s += x);
        }
    }
    // u handed to every GPU.
    if let Some((sum, rest)) = u.split_first_mut() {
        for other in rest.iter_mut() {
            other.copy_from_slice(sum);
        }
    }
    for (on, u) in ons.iter_mut().zip(u) {
        on.h_d = Some(u);
    }
}

/// The sums over the GPUs in GPU order, on the host, into `into`: the
/// accumulators' terms, `n_atom × 3` each, `Wᴷ`, and `Wᴶ` from d, `q` long.
fn land(ons: Vec<OnGpu<'_>>, q: usize, n_atom: usize, into: GradientInto<'_>) {
    let (gj, gk) = (0..3 * n_atom, 3 * n_atom..6 * n_atom);
    let mut ons = ons.into_iter();
    let mut on0 = ons.next().expect("at least one GPU");
    let (mut h_wk, h_d, mut h_g) = (
        on0.h_wk.take().expect("Wᴷ's host end is home"),
        on0.h_d.take().expect("d's host end is home"),
        on0.h_g.take().expect("the accumulators' host end is home"),
    );
    for mut on in ons {
        let (wk, g) = (
            on.h_wk.take().expect("Wᴷ's host end is home"),
            on.h_g.take().expect("the accumulators' host end is home"),
        );
        h_wk.iter_mut().zip(wk.iter()).for_each(|(s, x)| *s += x);
        h_g.iter_mut().zip(g.iter()).for_each(|(s, x)| *s += x);
    }
    let GradientInto {
        three_center,
        w,
        exchange: apart,
    } = into;
    three_center.copy_from_slice(&h_g[gj]);
    for (col, out) in w.chunks_mut(q).enumerate() {
        for (row, v) in out.iter_mut().enumerate() {
            *v = -0.5 * h_d[row] * h_d[col];
        }
    }
    match apart {
        Some((g_k, w_k)) => {
            g_k.copy_from_slice(&h_g[gk]);
            w_k.copy_from_slice(&h_wk);
        }
        None => w.iter_mut().zip(h_wk.iter()).for_each(|(v, x)| *v += x),
    }
}

/// B's rows one GPU's pass one reads: the host copy `b`, the GPU's `share`
/// of the rows, and how many of the share's first are resident on it.
struct Rows<'a> {
    b: &'a [f64],
    share: Range<usize>,
    on_card: usize,
}

/// Pass one's tenants of one GPU's ERI buffer and of its staging.
struct OneRooms {
    /// The gather's weights, as the build left them.
    weights: DeviceTenant<f64>,
    /// A batch's packed rows that came up from the host copy.
    staging: DeviceTenant<f64>,
    /// A batch's squares `B_Q`.
    squares: DeviceTenant<f64>,
    /// X, a factor's `B_Q C`.
    xy: DeviceTenant<f64>,
    /// A, every factor's occupied pairs of the batch.
    ab: DeviceTenant<f64>,
    /// The packed rows' and A's host ends, home between batches.
    h_packed: Option<PinnedTenant<f64>>,
    h_ab: Option<PinnedTenant<f64>>,
}

/// One batch of pass one: its first row of B, its rows, and their count
/// as a BLAS extent.
struct Cut {
    p0: usize,
    rows: usize,
    r: i32,
}

/// What pass one's batches read on one GPU: the plan, the GPU and its ring
/// stream, B's rows, the gather's tables, the densities and the store A
/// goes down into.
struct PassOne<'a, 'm> {
    p: &'a Plan<'a>,
    gpu: &'a GpuResources,
    ring: &'a ForkStream,
    rows: &'a Rows<'a>,
    resident: &'a DeviceBuf<f64>,
    gather: &'a GatherTables<'a, DeviceTenant<i32>>,
    mine: &'a Inputs<'a>,
    pairs: &'a Mutex<&'m mut [f64]>,
}

/// Pass one on one GPU, over its share of B's rows.
///
/// The first `rows.on_card` of the share are resident on it and the rest
/// read from `rows.b`, the host copy: batches of `p.rows_max` rows, or of
/// `p.rows_wide` where the whole share is resident, each gathered into
/// squares, its resident rows where they lie and the rest up first, then u
/// into `on.fitted` at its rows and each factor's A, down into `pairs` at
/// its rows; `on.fitted` down into `on.h_d` at the end.
fn pass_one(
    p: &Plan<'_>,
    rows: &Rows<'_>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    mine: &Inputs<'_>,
    pairs: &Mutex<&mut [f64]>,
) -> Status {
    let (d, gl, all_pairs) = (p.d, &p.gl, p.all_pairs);
    let (n, q, n_col) = (d.n_ao, d.n_aux, d.n_col);
    let n2 = n * n;
    // A share that streams no row needs no staging: its batches are the
    // second pass's, as wide.
    let (staged, wide) = (p.rows_max, p.rows_wide);
    let rows_max = if rows.on_card >= rows.share.len() {
        wide
    } else {
        staged
    };
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned, resident) = (&mut st.buf, &mut st.pinned, &st.resident);
    let mut rooms = OneRooms {
        weights: buf.tenant(&gl.r.span::<f64>(gl.weights, n_col)),
        staging: buf.tenant(&gl.r.span::<f64>(gl.staging, staged * n_col)),
        squares: buf.tenant(&gl.r.span::<f64>(gl.squares, (wide * n2).max(q))),
        xy: buf.tenant(&gl.r.span::<f64>(gl.xy, wide * n * p.kmax)),
        ab: buf.tenant(&gl.r.span::<f64>(gl.ab, wide * all_pairs)),
        h_packed: None,
        h_ab: None,
    };
    let t_dev = buf.tenant(&gl.r.span::<i32>(gl.tables, 2 * n_col));

    // The gather tables, checked and uploaded once on the ring stream,
    // which every gather launches on, behind the caller's work and the
    // records.
    ring.fork_from(gpu.stream())?;
    let mut h_t = pinned.tenant(&gl.p.span::<i32>(gl.h_tables, 2 * n_col));
    pair_columns(d, p.bases.basis, |c, m, nn, _| {
        h_t[c] = m;
        h_t[n_col + c] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    rooms.h_packed = Some(pinned.tenant(&gl.p.span::<f64>(gl.h_packed, (staged * n_col).max(q))));
    rooms.h_ab = Some(pinned.tenant(&gl.p.span::<f64>(gl.h_ab, wide * all_pairs)));
    let one = PassOne {
        p,
        gpu,
        ring,
        rows,
        resident,
        gather: &gather,
        mine,
        pairs,
    };

    // A batch of the share's rows at a time: its resident rows gathered
    // where they lie, the rest up and gathered after them, then u and
    // every factor's A, A down into `pairs`.
    for cut in chunk_ranges(rows.share.clone(), rows_max) {
        let cut = Cut {
            p0: cut.start,
            rows: cut.len(),
            r: blas_extent("rows", cut.len())?,
        };
        let packed_up = one.gather_rows(&mut rooms, &cut)?;
        one.u_rows(&rooms, &mut on.fitted, &cut)?;
        one.pair_blocks(&mut rooms, &cut)?;
        one.download(&mut rooms, &cut, packed_up)?;
    }
    drop(gather);
    // This GPU's rows of u down, the rest zero as formed.
    ring.fork_from(gpu.stream())?;
    let h_d = on.h_d.take().expect("u's host end is home");
    on.h_d = Some(ring_wait!(up.download(h_d, &on.fitted)?)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

impl<'a> PassOne<'a, '_> {
    /// The stage `rows`: the batch's packed rows spread into squares, its
    /// resident rows where they lie and the rest up from the host copy
    /// first, whose upload is returned in flight.
    fn gather_rows(
        &self,
        rooms: &mut OneRooms,
        cut: &Cut,
    ) -> Result<Option<Pending<'a, PinnedTenant<f64>>>> {
        let (gpu, ring, share, b) = (self.gpu, self.ring, &self.rows.share, self.rows.b);
        let (n2, n_col) = (self.p.d.n_ao * self.p.d.n_ao, self.p.d.n_col);
        let (p0, rows) = (cut.p0, cut.rows);
        let up = ring.stream();
        let stage = scope!(trace, "rows");
        let here = (share.start + self.rows.on_card)
            .saturating_sub(p0)
            .min(rows);
        if here > 0 {
            packed_gather(
                self.gather,
                here,
                &rooms.weights,
                &part(self.resident, n_col * (p0 - share.start), n_col * here),
                &mut part_mut(&mut rooms.squares, 0, here * n2),
            )?;
        }
        let (first, len) = (p0 + here, (rows - here) * n_col);
        let packed_up = if len > 0 {
            let mut packed = (rooms.h_packed.take()).expect("the packed rows' host end is home");
            packed[..len].copy_from_slice(&b[n_col * first..][..len]);
            let packed_up = up.upload(&mut part_mut(&mut rooms.staging, 0, len), packed)?;
            packed_gather(
                self.gather,
                rows - here,
                &rooms.weights,
                &part(&rooms.staging, 0, len),
                &mut part_mut(&mut rooms.squares, here * n2, (rows - here) * n2),
            )?;
            Some(packed_up)
        } else {
            None
        };
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        stage.end([gpu.stream(), up])?;
        Ok(packed_up)
    }

    /// The stage `gemv`: `u_Q = B_Q · D` into the batch's rows of `fitted`.
    fn u_rows(&self, rooms: &OneRooms, fitted: &mut DeviceScratch<'_, f64>, cut: &Cut) -> Status {
        let (gpu, n2) = (self.gpu, self.p.d.n_ao * self.p.d.n_ao);
        let stage = scope!(trace, "gemv");
        let sq = part(&rooms.squares, 0, cut.rows * n2);
        let n2i = blas_extent("n2", n2)?;
        gpu.gemv(
            OP_T,
            n2i,
            cut.r,
            1.0,
            &sq,
            n2i,
            &self.mine.coulomb,
            0.0,
            &mut part_mut(fitted, cut.p0, cut.rows),
        )?;
        stage.end([gpu.stream()])
    }

    /// The stage `gemms`: per factor `X_Q = B_Q C` and `A_Q = Cᵀ X_Q`, A
    /// at the factor's place in the batch's occupied pairs.
    fn pair_blocks(&self, rooms: &mut OneRooms, cut: &Cut) -> Status {
        let (gpu, n) = (self.gpu, self.p.d.n_ao);
        let (rows, r) = (cut.rows, cut.r);
        let stage = scope!(trace, "gemms");
        let sq = part(&rooms.squares, 0, rows * n * n);
        let (ni, n2i) = (blas_extent("n", n)?, blas_extent("n2", n * n)?);
        for (&(c, k, _), &at) in self.mine.exchange.iter().zip(&self.p.at_pair) {
            let ki = blas_extent("k", k)?;
            // X_Q = B_Q C, n × k per Q.
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                ni,
                ki,
                ni,
                1.0,
                &sq,
                ni,
                i64::from(n2i),
                &c,
                ni,
                0,
                0.0,
                &mut part_mut(&mut rooms.xy, 0, rows * n * k),
                ni,
                i64::from(ni) * i64::from(ki),
                r,
            )?;
            // A_(Q i),j = Σ_m X_Q(m, j) C_mi, at Q + rows (i + k j).
            gpu.gemm_strided_batched(
                OP_T,
                OP_N,
                r,
                ki,
                ni,
                1.0,
                &part(&rooms.xy, 0, rows * n * k),
                blas_extent("n * k", n * k)?,
                i64::from(ni),
                &c,
                ni,
                0,
                0.0,
                &mut part_mut(&mut rooms.ab, rows * at, rows * k * k),
                r,
                i64::from(r) * i64::from(ki),
                ki,
            )?;
        }
        stage.end([gpu.stream()])
    }

    /// The stage `download`: A down on the ring stream behind the compute
    /// and into the store at the batch's rows, the batch's upload
    /// `packed_up` waited for with it.
    fn download(
        &self,
        rooms: &mut OneRooms,
        cut: &Cut,
        packed_up: Option<Pending<'a, PinnedTenant<f64>>>,
    ) -> Status {
        let (p, gpu, ring) = (self.p, self.gpu, self.ring);
        let (q, p0, rows) = (p.d.n_aux, cut.p0, cut.rows);
        let up = ring.stream();
        // A down on the ring stream behind the compute; the next batch's
        // upload and gather after it too, so the room is free.
        let stage = scope!(trace, "download");
        ring.fork_from(gpu.stream())?;
        let a_host = (rooms.h_ab.take()).expect("the occupied pairs' host end is home");
        let a_down = up.download(a_host, &part(&rooms.ab, 0, rows * p.all_pairs))?;
        let a_host = match packed_up {
            Some(packed_up) => {
                let (a_host, packed) = ring_wait!(a_down.join(packed_up)?)?;
                rooms.h_packed = Some(packed);
                a_host
            }
            None => ring_wait!(a_down)?,
        };
        {
            let mut pairs = self.pairs.lock().unwrap_or_else(PoisonError::into_inner);
            for (&(l, k), &at) in p.shapes.iter().zip(&p.at_pair) {
                for col in 0..l * k {
                    let from = &a_host[rows * (at + col)..][..rows];
                    pairs[q * (at + col) + p0..][..rows].copy_from_slice(from);
                }
            }
        }
        rooms.h_ab = Some(a_host);
        stage.end([up])
    }
}

/// Pass two on one GPU, over its `run` of the aux batches: the gradient's
/// [`three_center`] into `on.g`; at the end `Wᴷ`, d and the accumulators
/// down into their host ends.
fn pass_two(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    inputs: &Inputs<'_>,
    pairs: &[f64],
) -> Status {
    let OnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        wk,
        fitted,
        g,
        h_wk,
        h_d,
        h_g,
    } = on;
    let records = Records {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
    };
    let terms = Terms {
        coulomb: &[(part(&*fitted, 0, p.d.n_aux), inputs.coulomb)],
        stores: &stores_of(&inputs.exchange, pairs, p.d.n_aux, &p.at_pair),
    };
    let alone = PassGpu {
        gpu,
        st: &mut *st,
        from0: None,
    };
    three_center(p, run, alone, records, terms, Kernel::Gradient, g)?;
    // The results down on the ring stream behind every launch, one wait.
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    ring.fork_from(gpu.stream())?;
    let downs = up
        .download(h_wk.take().expect("Wᴷ's host end is home"), &*wk)?
        .join(up.download(h_d.take().expect("d's host end is home"), &*fitted)?)?
        .join(up.download(h_g.take().expect("the accumulators' host end is home"), &*g)?)?;
    let ((wk_home, d_home), g_home) = ring_wait!(downs)?;
    (*h_wk, *h_d, *h_g) = (Some(wk_home), Some(d_home), Some(g_home));
    ring.record_join()?;
    ring.join_into(gpu.stream())
}
