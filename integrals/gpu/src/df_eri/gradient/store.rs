//! Runs the second pass alone over a caller's store:
//! [`EriManager::three_center`], its run of densities, and their bytes.

use std::ops::Range;
use std::sync::atomic::Ordering;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceTenant, LockId, ManagerId};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Part, part};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;

use super::plan::{
    Bases, Columns, CutOptions, Plan, Space, Stores, Widths, batch_layout, store_copy_lens,
    store_scratch,
};
use super::second_pass::{Kernel, PassGpu, Records, Terms, three_center};
use super::tenants::{StoreOnGpu, copies_of, copy_parts};
use super::{Carved, CoulombPair, MAX_DENSITIES, ResidentScratch, SplitSlab, Store};
use crate::df_eri::layout::share;
use crate::df_eri::manager::GpuState;
use crate::df_eri::{EriDims, EriManager, GPU0};

impl EriManager {
    /// The bytes of a step's scratch on each GPU, `(device, pinned)`, that
    /// ends with [`Self::three_center`]'s resident scratch, for a molecule
    /// of `n_atom` atoms and `pairs` Coulomb pairs: what the caller's
    /// `mem_budget` declares on every GPU of the run, and hands
    /// [`Self::three_center`] a [`ResidentScratch`] of at the same `past`,
    /// which the first pass carves and every later one reuses. `past` is the `(device,
    /// pinned)` bytes at the start of the step's region of each kind that
    /// are another tenant's, `(0, 0)` for a step that calls nothing else:
    /// the pass's scratch starts at the 64-byte boundary past them, and
    /// the bytes given are the whole region's, `past` included. It holds
    /// the bra and aux records (the build's scratch, formed again), each
    /// pair's fitted vector and the accumulators, each with its host end:
    /// nothing that grows with the store's k columns, whose rows are
    /// tenants of the ERI buffer ([`Self::three_center_least`]).
    ///
    /// A lease's carves last the step's body, so a step that calls
    /// [`Self::fit`] and the pass lays the fit's scratch first and the
    /// pass's past it, a [`ResidentScratch`] for each, the pass's at the
    /// same `past`; either call made again reuses its own:
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let fit = EriManager::fit_scratch(&dims, (0, 0));
    /// let alone = EriManager::three_center_scratch(&dims, 1, 2, (0, 0));
    /// // What the step declares: the fit's bytes, then the pass's.
    /// let both = EriManager::three_center_scratch(&dims, 1, 2, fit);
    /// assert!(both.0 >= fit.0 + alone.0 && both.0 < fit.0 + alone.0 + 64);
    /// assert!(both.1 >= fit.1 + alone.1 && both.1 < fit.1 + alone.1 + 64);
    /// ```
    #[must_use]
    pub fn three_center_scratch(
        dims: &EriDims,
        n_atom: usize,
        pairs: usize,
        past: (usize, usize),
    ) -> (usize, usize) {
        let s = store_scratch(dims, n_atom, pairs, past);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// The `(device, pinned)` bytes of [`Self::three_center`] over a store
    /// of `n_occ` by `k` orbitals and `pairs` Coulomb pairs on `n_gpus`
    /// GPUs, at aux batches of one aux shell and every shell pair of
    /// `dims` kept: what a plan that calls it hands [`Self::new`] as its
    /// `least`, so the ERI buffer and its staging hold a batch. A batch of
    /// `r` rows, the widest aux shell's, takes `r (n_col + n_ao² + n_ao
    /// n_occ + n_occ k)` doubles of the buffer beside the gather's `2
    /// n_col`, its cells and, on several GPUs, the copies of the pairs'
    /// densities and the two factors: the DF-RHF pass's bytes with the
    /// store's `n_occ k` a row where the fitted pairs' `n_occ²` were
    /// (`docs/mp2_gradient.md`, "What it holds").
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // Oxygen's five occupied orbitals against its fourteen, two pairs.
    /// let (n, k) = (dims.n_ao, dims.n_ao);
    /// let least = |k| EriManager::three_center_least(&dims, &aux, (5, k), 2, 1);
    /// // The widest aux shell's rows of the store, 8 bytes a double, each
    /// // region at its 64-byte boundary: nothing else moves with k.
    /// let rows = (0..aux.nshells())
    ///     .map(|s| 2 * aux.shells()[s as usize].angular_momentum() as usize + 1)
    ///     .max()
    ///     .unwrap();
    /// let more = 8 * rows * 5 * (k - 5);
    /// assert!(least(k).0.abs_diff(least(5).0 + more) < 64);
    /// assert!(least(k).1.abs_diff(least(5).1 + more) < 64);
    /// let at = |limit| EriManager::three_center_fits(&dims, &aux, (5, n), 2, 1, limit);
    /// assert!(at(Some(least(k).0 as u64)).is_ok());
    /// assert!(at(Some(least(k).0 as u64 - 1)).is_err());
    /// assert!(at(None).is_ok());
    /// ```
    #[must_use]
    pub fn three_center_least(
        dims: &EriDims,
        aux: &BasisSet,
        (n_occ, k): (usize, usize),
        pairs: usize,
        n_gpus: usize,
    ) -> (usize, usize) {
        let kept: Vec<usize> = dims.classes.iter().map(|c| c.n_pair).collect();
        let shape = Columns {
            left: n_occ,
            right: k,
        };
        let copies = store_copy_lens(dims.n_ao, shape, pairs, n_gpus);
        let stores = Stores {
            shapes: &[(n_occ, k)],
            copies: &copies,
            n_gpus,
            dens: 1,
        };
        let l = batch_layout(dims, aux, &kept, stores, Widths { staged: 1, wide: 1 });
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::three_center`] takes at aux batches of one aux shell
    /// ([`Self::three_center_least`], its arguments): the plan's question,
    /// which a caller's `mem_budget` asks before any device work, and
    /// before it hands that least to [`Self::new`], whose limit must hold
    /// it. With the key unset nothing is refused: the buffer is raised to
    /// the least ("Sizing", on [`EriManager`]).
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the pass's least batch takes of the ERI buffer.
    pub fn three_center_fits(
        dims: &EriDims,
        aux: &BasisSet,
        (n_occ, k): (usize, usize),
        pairs: usize,
        n_gpus: usize,
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::three_center_least(dims, aux, (n_occ, k), pairs, n_gpus).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the gradient's second pass over a store of \
                 {n_occ} × {k} orbitals takes {least} bytes of the ERI buffer at aux batches \
                 of one aux shell; raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// The gradient's three-center term at a caller's three-index density:
    /// [`Self::gradient`]'s pass two alone, with no pass one and no fit,
    /// over a store of `n_occ` by `k` orbitals and a list of Coulomb pairs
    /// (`docs/mp2_gradient.md`, "The store"),
    ///
    /// ```text
    /// Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_pairs d_P D_mn
    /// ```
    ///
    /// and `Σ Γ d(mn|P)/dR` left in `three_center`, `n_atom × 3` at
    /// `3 A + k`, hartree/bohr: over the whole Γ, or with `exchange` the
    /// pairs' part there and the store's in `exchange`, a second `ssgeri3`
    /// launch per class over the same cells. `store` ([`Store`]) is S, L, R
    /// and s: S the host's `n_aux × n_occ × k`, element `(Q, i, p)` at
    /// `Q + n_aux (i + n_occ p)`, fitted by its caller
    /// ([`Self::fit`]); L the left factor, `n_ao × n_occ`, and R the right
    /// one, `n_ao × k`, both on gpu0, their columns counted from their
    /// lengths; and the scale s, −1 for the closed-shell exchange. Each of
    /// `coulomb` is a fitted vector d, `n_aux` on the host, against a
    /// density D, `n_ao²` on gpu0 ([`CoulombPair`]). The list may be
    /// empty: Γ is then the store's term alone, `Γᴷ`, with no `d ⊗ vec D`
    /// gemm, and with `exchange` the pairs' part is zero. The metric's
    /// weight is the caller's: the pass leaves none.
    ///
    /// **Several densities.** `store`'s S may be several stores' one after
    /// the other, each `n_aux × n_occ × k` against the same factors and
    /// scale, and `three_center` then holds as many terms, `n_atom × 3`
    /// each in their order, each over its own Γ: its store's Γᴷ and every
    /// pair's Γᴶ. Up to `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES` of them
    /// share a batch's launches, `ssgeri3`'s several-density form forming
    /// the derivative integrals once for all of them, each density's Γ a
    /// slab of the ERI buffer's batch, so a batch is that many times
    /// narrower; fewer share one where a batch of one aux shell of more
    /// does not fit, one at the least, and more than the cap take a pass
    /// each cap's worth. `exchange` takes one density alone. The MP2
    /// Hessian's amplitudes contract each coordinate's fitted Γ^(x) so
    /// (`docs/mp2_hessian.md`, "What a run measured").
    ///
    /// The DF-RHF gradient is the case `k = n_occ`, `R = L = C_occ`, the
    /// store the fitted occupied pairs and one pair `(d, D)`, which
    /// [`Self::gradient`] runs through the same batches, gemms and
    /// launches; the MP2 gradient's is `k = n_mo`, `R = C`, and the pairs
    /// `(d, D_rel)` and `(d_rel − d, D)`.
    ///
    /// `scratch` holds the pass's tenants of the step's lease, carved by
    /// the first pass made with it: the step's regions on every GPU hold
    /// [`Self::three_center_scratch`]'s bytes at `coulomb`'s count (zero
    /// included) and at the scratch's `past`, so a step that fits its
    /// store too ([`Self::fit`]) makes the pass's scratch past
    /// [`Self::fit_scratch`]'s bytes. A later pass with the same scratch
    /// reuses them, at the same count of Coulomb pairs.
    /// The locks, `dims` and `bases` are as for [`Self::gradient`]. It
    /// reads the store, the factors and the densities, and keeps nothing
    /// of the caller's.
    ///
    /// # The pass
    ///
    /// The records are formed again on every GPU's stream, gpu0's cut the
    /// batches, and on several GPUs each density and the two factors
    /// cross from gpu0 through the host. Then every GPU runs over its run
    /// of the aux batches, the `g`-th of `n` equal runs, whole aux shells
    /// at the width [`Self::gradient`]'s pass two takes
    /// ([`Self::gradient_width`], `docs/gradient.md`, "The batch's
    /// width"): a batch's rows of S go up, `Y = S Rᵀ`, `r n_occ × n_ao`,
    /// and `Γᴷ = 2 s Y L`, then each pair's `d ⊗ vec D`, by gemms,
    /// spherical as built; then `ssgeri3`, one launch per class and aux
    /// momentum. A batch of `r` rows takes `r (n_ao² + n_ao n_occ + n_occ
    /// k)` doubles of the ERI buffer. Every GPU's accumulators come down
    /// and are summed on the host in GPU order. The term does not depend
    /// on the batches or the GPU count but for the order of the kernels'
    /// atomic adds and of the sums over the GPUs.
    ///
    /// **Its stages** are [`Self::gradient`]'s pass two's: the scope
    /// `pass two` of the caller's step, and under it on every GPU's
    /// thread, a batch each, `rows`, `gamma` and `launches`, with `cells`
    /// under the last.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer: raise `[eri]
    /// mem_per_gpu`; [`Self::three_center_fits`] asks the same of a plan.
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
        lt!(0, three_center.len()) && eq!(three_center.len() % (3 * bases.0.natoms() as usize), 0),
        "the term is n_atom × 3 a density, of one or more densities"
    )]
    #[debug_requires(
        eq!(
            store.slab.len() * dims.n_ao * dims.n_ao * 3 * bases.0.natoms() as usize,
            dims.n_aux * store.left.len() * store.right.len() * three_center.len()
        ),
        "the store is n_aux × n_occ × k a density"
    )]
    #[debug_requires(
        exchange.as_ref().is_none_or(|g| {
            g.len() == 3 * bases.0.natoms() as usize && three_center.len() == g.len()
        }),
        "exchange's term apart is one density's n_atom × 3"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[debug_requires(
        le!(Self::reached(dims, || {
            let store = (store.left.len() / dims.n_ao, store.right.len() / dims.n_ao);
            Self::three_center_least(dims, bases.1, store, coulomb.len(), 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            let store = (store.left.len() / dims.n_ao, store.right.len() / dims.n_ao);
            Self::three_center_least(dims, bases.1, store, coulomb.len(), 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn three_center(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        coulomb: &[CoulombPair<'_>],
        store: Store<'_>,
        three_center: &mut [f64],
        exchange: Option<&mut [f64]>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let n_atom = bases.0.natoms() as usize;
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
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();

        // The records and tenants on every GPU, carved by the first pass;
        // then the accumulators zeroed and each pair's fitted vector in
        // its host end.
        let ons = store_tenants(
            scratch,
            d,
            bases.0,
            bases.1,
            self.threshold,
            &mut gpus,
            coulomb.len(),
        )?;
        let len = 3 * n_atom;
        let n_dens = three_center.len() / len;
        let per = shape.left * shape.right * d.n_aux;
        let mut exchange = exchange;
        let mut done = 0;
        let stage = scope!("pass two");
        while done < n_dens {
            let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
            fan_out(work, |(gpu, on)| on.prepare(gpu, coulomb, d.n_aux))?;
            let st0 = &state[GPU0];
            // The most of the densities left, up to a launch's, whose batch
            // of one aux shell fits; one density when none past it does.
            let room = Space::of(st0);
            let most = (n_dens - done).min(MAX_DENSITIES);
            let options = CutOptions {
                split: exchange.is_some(),
                past_jk: true,
            };
            let Some(p) = (1..=most).rev().find_map(|dens| {
                let shapes = [(shape.left, shape.right); MAX_DENSITIES];
                let stores = Stores {
                    shapes: &shapes[..dens],
                    copies: &store_copy_lens(d.n_ao, shape, coulomb.len(), n_gpus),
                    n_gpus,
                    dens,
                };
                self.cut(d, bases.into(), &ons[GPU0].bra, stores, room, options)
            }) else {
                return Err(Error::unsupported(
                    "[eri] mem_per_gpu: no gradient batch of one aux shell fits the ERI buffer; \
                     raise it",
                ));
            };
            let dens = p.dens;
            self.gradient_width.store(p.width, Ordering::Relaxed);

            // Each density and the two factors to the other GPUs through
            // the host, behind the caller's work and the records.
            let srcs: Vec<Part<'_, f64>> = (coulomb.iter().map(|pair| pair.1))
                .chain([left, right])
                .collect();
            copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;

            // The pass, every GPU over its run of the aux batches, over
            // this chunk's slabs of the store.
            let slabs = &slab[per * done..][..per * dens];
            let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                .zip(ons.iter_mut())
                .collect();
            fan_out(work, |((gpu, st), on)| {
                let g = gpu.gpu();
                let run = share(p.batches.len(), g, n_gpus);
                let copies = copies_of(g, st, &p.gl);
                let mine = parts_on(&copies, &srcs);
                let chunk = StoreChunk {
                    mine: &mine,
                    slab: slabs,
                    per,
                    scale,
                };
                store_pass(&p, run, gpu, st, on, &chunk)
            })?;

            let h_g = sum_terms(ons);
            three_center[len * done..][..len * dens].copy_from_slice(&h_g[..len * dens]);
            if let Some(g_k) = exchange.as_deref_mut() {
                g_k.copy_from_slice(&h_g[len..2 * len]);
            }
            done += dens;
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        Ok(())
    }

    /// [`Self::three_center`] over a run of densities, each its own store
    /// and Coulomb pairs: density z's term `Σ Γ^z d(mn|P)/dR`, Γ^z over
    /// `run[z]`'s store and pairs as [`Self::three_center`] forms one
    /// density's, goes to slice z of `three_center`, `n_atom × 3` each.
    /// The stores may differ in their factors, shape and scale; every
    /// density takes as many pairs as the first. Up to
    /// `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES` densities share a batch's
    /// launches of `ssgeri3`'s several-density form, the derivative
    /// integrals formed once for all of them, each density's Γ a slab of
    /// the ERI buffer's batch; fewer where a batch of one aux shell of
    /// more does not fit, one at the least, so [`Self::three_center_least`]
    /// at the widest store and a density's pairs is its least. A density's
    /// slice is the one [`Self::three_center`] gives at its store and pairs
    /// alone, but for the order of the kernels' adds: the derivative pass
    /// of several adjoints at once (`docs/gradient.md`, "One pass for
    /// several adjoints"), each adjoint's store fitted beside the others'
    /// against their one partner ([`Self::fit`]).
    ///
    /// **A store's two parts.** Each slab is `(device, host)`: its leading
    /// rows of the outer orbital p on gpu0, whole `n_aux × n_l` rows, and
    /// the rest on the host, laid out as the whole's after them; `(None,
    /// host)` is the slab on the host. A batch's rows of the device part's
    /// columns come into its slot by one 2-D copy from the device part, the
    /// host columns gathered and up as for a host slab; the gemms and the
    /// launches are the same calls on the same batches, and a copy changes
    /// no double, so a density's slice is the same at any device part but
    /// for the order of the kernels' adds. On
    /// several GPUs with a device part, gpu0 runs its share first, reading
    /// the device part in place, then each other GPU in turn, every
    /// batch's rows of the device part copied on gpu0 by the same 2-D copy,
    /// down through gpu0's pinned end and up among the host columns: the
    /// GPUs then run one at a time.
    ///
    /// `scratch` is [`Self::three_center`]'s at the run's count of pairs,
    /// every density's, [`Self::three_center_scratch`] at that count and
    /// the scratch's `past`. The locks, `dims` and `bases` are as for
    /// [`Self::gradient`]; it writes the slices and keeps nothing of the
    /// caller's. Its stages are [`Self::three_center`]'s.
    ///
    /// # Errors
    /// [`Self::three_center`]'s.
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
            }) && (store.slab.0.as_ref().map_or(0, DeviceSlice::len) + store.slab.1.len())
                * dims.n_ao
                * dims.n_ao
                == dims.n_aux * store.left.len() * store.right.len()
                && (store.slab.0.as_ref().map_or(0, DeviceSlice::len) * dims.n_ao)
                    .is_multiple_of(dims.n_aux * store.left.len())
                && pairs.len() == run[0].1.len()
                && pairs.iter().all(|(d, density)| {
                    d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
                })
        }),
        "each store is n_aux × n_l × k with whole factors, its device part whole rows p, and \
         each density takes as many pairs as the first, each n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(three_center.len(), run.len() * Kernel::Gradient.len(bases.0.natoms() as usize)),
        "the term is n_atom × 3 a density"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[expect(
        clippy::type_complexity,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn three_center_run(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        run: &[(
            Store<'_, (Option<Part<'_, f64>>, &[f64])>,
            &[CoulombPair<'_>],
        )],
        three_center: &mut [f64],
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let len = Kernel::Gradient.len(bases.0.natoms() as usize);
        let (pairs, n2) = (run[0].1.len(), d.n_ao * d.n_ao);
        let shapes: Vec<(usize, usize)> = (run.iter())
            .map(|(s, _)| (s.left.len() / d.n_ao, s.right.len() / d.n_ao))
            .collect();
        let every: Vec<CoulombPair<'_>> = (run.iter())
            .flat_map(|(_, pairs)| pairs.iter().copied())
            .collect();
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let ons = store_tenants(
            scratch,
            d,
            bases.0,
            bases.1,
            self.threshold,
            &mut gpus,
            every.len(),
        )?;
        let mut done = 0;
        let stage = scope!("pass two");
        while done < run.len() {
            let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
            fan_out(work, |(gpu, on)| on.prepare(gpu, &every, d.n_aux))?;
            // The most of the densities left, up to a launch's, whose batch
            // of one aux shell fits; one density when none past it does.
            let st0 = &state[GPU0];
            let room = Space::of(st0);
            let most = (run.len() - done).min(MAX_DENSITIES);
            let options = CutOptions {
                split: false,
                past_jk: true,
            };
            let Some(mut p) = (1..=most).rev().find_map(|dens| {
                let stores = Stores {
                    shapes: &shapes[done..done + dens],
                    copies: &run_copy_lens(&run[done..done + dens], n2, pairs, n_gpus),
                    n_gpus,
                    dens,
                };
                self.cut(d, bases.into(), &ons[GPU0].bra, stores, room, options)
            }) else {
                return Err(Error::unsupported(
                    "[eri] mem_per_gpu: no gradient batch of one aux shell fits the ERI buffer; \
                     raise it",
                ));
            };
            p.pairs_a_density = pairs;
            let dens = p.dens;
            self.gradient_width.store(p.width, Ordering::Relaxed);
            let chunk = &run[done..done + dens];
            // Each density's pairs' densities and its two factors to the
            // other GPUs through the host.
            let srcs: Vec<Part<'_, f64>> = (chunk.iter())
                .flat_map(|(s, pairs)| (pairs.iter().map(|pair| pair.1)).chain([s.left, s.right]))
                .collect();
            copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;
            let slabs: Vec<_> = chunk.iter().map(|(s, _)| s.slab).collect();
            let scales: Vec<f64> = chunk.iter().map(|(s, _)| s.scale).collect();
            let pass = |gpu: &GpuResources,
                        st: &mut GpuState,
                        on: &mut StoreOnGpu<'_>,
                        from0: Option<(&GpuResources, &mut GpuState)>|
             -> Status {
                let g = gpu.gpu();
                let share_of = share(p.batches.len(), g, n_gpus);
                let copies = copies_of(g, st, &p.gl);
                let mine = parts_on(&copies, &srcs);
                let chunk = RunChunk {
                    mine: &mine,
                    slabs: &slabs,
                    scales: &scales,
                    pairs,
                    first: pairs * done,
                };
                run_pass(&p, share_of, from0, gpu, st, on, &chunk)
            };
            if n_gpus > 1 && slabs.iter().any(|(device, _)| device.is_some()) {
                // A device part on several GPUs: gpu0's share first, then
                // each other GPU's, its device rows through gpu0.
                let (gpu0, others) = gpus.split_first_mut().expect("at least one GPU");
                let (st0, sts) = state.split_first_mut().expect("at least one GPU");
                let (on0, rest) = ons.split_first_mut().expect("at least one GPU");
                pass(gpu0, st0, on0, None)?;
                for ((gpu, st), on) in others.iter_mut().zip(sts).zip(rest) {
                    pass(gpu, st, on, Some((&**gpu0, &mut *st0)))?;
                }
            } else {
                let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                    .zip(ons.iter_mut())
                    .collect();
                fan_out(work, |((gpu, st), on)| pass(gpu, st, on, None))?;
            }
            let h_g = sum_terms(ons);
            three_center[len * done..][..len * dens].copy_from_slice(&h_g[..len * dens]);
            done += dens;
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        Ok(())
    }
}

/// The pass's tenants on every GPU, in `scratch`: the records and the
/// tenants of a pass at `pairs` Coulomb pairs, carved by the first pass
/// made with the scratch.
fn store_tenants<'c, 's>(
    scratch: &'c mut ResidentScratch<'s>,
    d: &EriDims,
    basis: &BasisSet,
    aux: &BasisSet,
    threshold: f64,
    gpus: &mut [&mut GpuResources],
    pairs: usize,
) -> Result<&'c mut Vec<StoreOnGpu<'s>>> {
    let (lease, past, carved) = scratch.parts("three_center", |c| matches!(c, Carved::Store(_)));
    if matches!(carved, Carved::Nothing) {
        *carved = Carved::Store(fan_out(
            gpus.iter_mut().collect(),
            |gpu: &mut &mut GpuResources| {
                let bases = Bases { basis, aux };
                StoreOnGpu::carve(d, bases, threshold, gpu, lease, past, pairs)
            },
        )?);
    }
    let Carved::Store(ons) = carved else {
        unreachable!("the scratch holds a pass's tenants")
    };
    Ok(ons)
}

/// A GPU's parts of `srcs`: gpu0's the caller's, every other GPU's its
/// copies in `copies`, in their order.
fn parts_on<'a>(copies: &'a [DeviceTenant<f64>], srcs: &[Part<'a, f64>]) -> Vec<Part<'a, f64>> {
    if copies.is_empty() {
        srcs.to_vec()
    } else {
        (copies.iter().zip(srcs))
            .map(|(copy, src)| part(copy, 0, src.len()))
            .collect()
    }
}

/// The accumulators summed over the GPUs in GPU order, on the host, onto
/// gpu0's host end, which the next pass zeroes on the device first.
fn sum_terms<'o>(ons: &'o mut [StoreOnGpu<'_>]) -> &'o [f64] {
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

/// The lengths a GPU past gpu0 holds copies of over `chunk`'s densities on
/// `n_gpus` GPUs: each density's `pairs` densities, `n2` each, then its
/// left and right factors; none on one GPU.
fn run_copy_lens<S>(
    chunk: &[(Store<'_, S>, &[CoulombPair<'_>])],
    n2: usize,
    pairs: usize,
    n_gpus: usize,
) -> Vec<usize> {
    if n_gpus > 1 {
        (chunk.iter())
            .flat_map(|(s, _)| std::iter::repeat_n(n2, pairs).chain([s.left.len(), s.right.len()]))
            .collect()
    } else {
        Vec::new()
    }
}

/// One launch's densities of a pass over a caller's store, on one GPU:
/// `mine`, the GPU's densities, one a pair, then its left and right
/// factors; the densities' slabs of the store, `per` doubles each, and
/// their scale.
struct StoreChunk<'a> {
    mine: &'a [Part<'a, f64>],
    slab: &'a [f64],
    per: usize,
    scale: f64,
}

/// A pass over a caller's store on one GPU ([`EriManager::three_center`]),
/// over its `run` of the aux batches: the pairs' fitted vectors up from
/// their host end, then the gradient's [`three_center`] into `on.g` at
/// `chunk`'s densities, factors and slabs; at the end the accumulators
/// down into their host end.
fn store_pass(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut StoreOnGpu<'_>,
    chunk: &StoreChunk<'_>,
) -> Status {
    let StoreOnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        fitted,
        g,
        h_d,
        h_g,
    } = on;
    let q = p.d.n_aux;
    // The fitted vectors up on the ring stream, behind the records.
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_d.take().expect("the fitted vectors' host end is home");
        let d_up = ring.stream().upload(&mut *fitted, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_d = Some(ring_wait!(d_up)?);
    }
    let (densities, factors) = chunk.mine.split_at(chunk.mine.len() - 2);
    let coulomb: Vec<_> = (densities.iter().enumerate())
        .map(|(i, &density)| (part(&*fitted, q * i, q), density))
        .collect();
    // One store a density, each its own slab against the same factors.
    let stores: Vec<_> = (chunk.slab.chunks(chunk.per).take(p.dens))
        .map(|slab| Store {
            slab: (None, slab),
            left: factors[0],
            right: factors[1],
            scale: chunk.scale,
        })
        .collect();
    let records = Records {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
    };
    let terms = Terms {
        coulomb: &coulomb,
        stores: &stores,
    };
    let alone = PassGpu {
        gpu,
        st: &mut *st,
        from0: None,
    };
    three_center(p, run, alone, records, terms, Kernel::Gradient, g)?;
    // The accumulators down on the ring stream behind every launch.
    let ring: &ForkStream = &st.ring[0];
    ring.fork_from(gpu.stream())?;
    let home = h_g.take().expect("the accumulators' host end is home");
    *h_g = Some(ring_wait!(ring.stream().download(home, &*g)?)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// One launch's densities of a run, on one GPU: `mine`, the chunk's parts,
/// a density's pairs' densities then its left and right factors; each
/// density's slab `(device, host)` and scale; and the `pairs` Coulomb
/// pairs a density takes, the chunk's from the run's `first` onward.
struct RunChunk<'a> {
    mine: &'a [Part<'a, f64>],
    slabs: &'a [SplitSlab<'a>],
    scales: &'a [f64],
    pairs: usize,
    first: usize,
}

/// A pass over a chunk of a run on one GPU
/// ([`EriManager::three_center_run`]), over its `run` of the aux batches:
/// the run's fitted vectors up from their host end, then the gradient's
/// [`three_center`] into `on.g`, density i of `chunk` its own store, its
/// slab at its scale against its own factors, and its own Coulomb pairs.
/// A slab's device part is on gpu0, which `from0` is on another GPU
/// ([`three_center`]). At the end the accumulators down into their host
/// end.
fn run_pass(
    p: &Plan<'_>,
    run: Range<usize>,
    from0: Option<(&GpuResources, &mut GpuState)>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut StoreOnGpu<'_>,
    chunk: &RunChunk<'_>,
) -> Status {
    let StoreOnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        fitted,
        g,
        h_d,
        h_g,
    } = on;
    let (q, pairs, first) = (p.d.n_aux, chunk.pairs, chunk.first);
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_d.take().expect("the fitted vectors' host end is home");
        let d_up = ring.stream().upload(&mut *fitted, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_d = Some(ring_wait!(d_up)?);
    }
    let per = pairs + 2;
    let mut coulomb = Vec::new();
    let mut stores = Vec::new();
    for (i, ((&slab, &scale), parts)) in (chunk.slabs.iter().zip(chunk.scales))
        .zip(chunk.mine.chunks_exact(per))
        .enumerate()
    {
        for (j, &density) in parts[..pairs].iter().enumerate() {
            coulomb.push((part(&*fitted, q * (first + pairs * i + j), q), density));
        }
        stores.push(Store::new(slab, parts[pairs], parts[pairs + 1], scale));
    }
    let records = Records {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
    };
    let terms = Terms {
        coulomb: &coulomb,
        stores: &stores,
    };
    let on = PassGpu {
        gpu,
        st: &mut *st,
        from0,
    };
    three_center(p, run, on, records, terms, Kernel::Gradient, g)?;
    let ring: &ForkStream = &st.ring[0];
    ring.fork_from(gpu.stream())?;
    let home = h_g.take().expect("the accumulators' host end is home");
    *h_g = Some(ring_wait!(ring.stream().download(home, &*g)?)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}
