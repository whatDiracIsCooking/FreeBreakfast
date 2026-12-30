//! Runs the derivative J/K's walk, `EriManager::jk_walk`: the fit of each
//! block of the factors' columns, then each run of atoms over every aux
//! atom's block.

use std::ops::Range;
use std::sync::PoisonError;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedBuf, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent,
    part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_recipes::Parity;

use super::blocks::{
    BlockSizes, CELL_FIELDS, Sizing, WalkBlock, atom_blocks, block_sizes, bra_work,
    derivative_block, kept_on, kept_pairs, walk_blocks, walk_records,
};
use super::contract::{
    BlockRows, BlockScratch, Coulomb, Factor, FitRows, RunAtoms, Terms, contract_block,
};
use super::fit::{BlockFactors, Fitted, Pass, fit_block, sum_onto_gpu0};
use super::plan::{Widths, crossing, derivative_layout, rider_regions, run_fits};
use crate::df_eri::fragments::broadcast;
use crate::df_eri::gradient::{GpuRecords, ResidentScratch};
use crate::df_eri::layout::Regions;
use crate::df_eri::manager::GpuState;
use crate::df_eri::transform_derivative::{Rider, metric, solve, w_block};
use crate::df_eri::{EriDims, EriManager, GPU0};

/// One density's factors `(L, R)` on gpu0, R `None` for `R = L`.
pub(super) type Factors<'a> = (Part<'a, f64>, Option<Part<'a, f64>>);

/// A walk with no rider: the rider's type at a carry never called.
pub(super) type NoRider<'a> = Rider<'a, fn(&GpuResources, Range<usize>, Part<'_, f64>) -> Status>;

/// One derivative J/K walk's inputs, as the public calls take them.
pub(super) struct Call<'a> {
    pub(super) dims: &'a EriDims,
    pub(super) basis: &'a BasisSet,
    pub(super) aux: &'a BasisSet,
    /// The atoms, taken in runs.
    pub(super) atoms: Range<usize>,
    /// Each density's factors.
    pub(super) densities: &'a [Factors<'a>],
    /// The factors' columns.
    pub(super) k: usize,
    /// `M¹` on gpu0, `3 n_aux²`.
    pub(super) m1: Part<'a, f64>,
    /// The most atoms a run holds.
    pub(super) most: usize,
}

impl EriManager {
    /// [`Self::jk_derivative_densities`], [`Self::jk_derivative`] at one
    /// density, and with `rider` (one density alone) the fitted derivative
    /// transform on its walk ([`Self::jk_derivative_and_transform`]).
    #[track_caller]
    pub(super) fn jk_walk<F>(
        &self,
        call: &Call<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        mut carry: impl FnMut(
            &GpuResources,
            Range<usize>,
            Range<usize>,
            Part<'_, f64>,
            Part<'_, f64>,
        ) -> Status,
        mut rider: Option<&mut Rider<'_, F>>,
    ) -> Status
    where
        F: FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    {
        let d = call.dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = (call.basis, call.aux);
        let m = call.densities.len();
        // INVARIANT: the rider is jk_derivative_and_transform's, which hands
        // one density.
        debug_assert!(rider.is_none() || m == 1, "the rider rides one density");
        // A block's columns in all: R's pairs, then with two factors L's.
        let two = call.densities[0].1.is_some();
        let (n, q) = (d.n_ao, d.n_aux);
        let n2 = n * n;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        self.b.fill(&mut state)?;
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones, whole on it once filled; the rest are in
        // the host copy.
        let shares: Vec<(Range<usize>, usize)> = (0..n_gpus)
            .map(|g| (self.b.share(g, n_gpus), self.b.resident[g]))
            .collect();
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read: every ring stream forked
        // behind that work before it writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }

        // The records, formed on gpu0's stream in the caller's scratch by
        // the first call, the screen with them: the transform's records,
        // which either call's scratch holds.
        let recs = walk_records(
            "jk_derivative",
            d,
            basis,
            aux,
            self.threshold,
            gpus[GPU0],
            scratch,
        )?;
        let kept = kept_pairs(d, basis, &recs.bra);
        let bra_recs = bra_work(&kept);

        let sizes = BlockSizes::from(block_sizes(aux, &Sizing::Kept(&kept, &bra_recs)));
        let (buf, pinned) = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        // With the rider, its c too, past the run's D, d and c: its
        // blocks' pairs.
        let ride = rider.as_ref().map(|t| t.left.1 * t.right.1);
        let w = widest(call, sizes, buf, pinned, self.jk_width.max(1), ride)?;
        let l = derivative_layout(d, w, sizes);
        let ride = ride.map(|pairs| {
            let (regions, cf) = rider_regions(&l, d, pairs);
            RiderRoom { regions, cf, pairs }
        });
        let (ni, qi, n2i) = (
            blas_extent("n", n)?,
            blas_extent("q", q)?,
            blas_extent("n2", n2)?,
        );
        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        let walk = Walk {
            call,
            pass: Pass {
                l: &l,
                d,
                basis,
                b: &host,
                rows: w.rows,
                shares: &shares,
                l_fac: &self.l[GPU0],
                per_run: w.atoms,
            },
            recs,
            kept: &kept,
            bra_recs: &bra_recs,
            sizes,
            blocks: &blocks,
            orbital: &orbital,
            two,
            kb: if two { w.cols / 2 } else { w.cols },
            cols: w.cols,
            group: w.dens,
            ride,
            n,
            q,
            n2,
            ni,
            qi,
            n2i,
        };
        for slice in chunk_ranges(0..m, w.dens) {
            walk.group(
                &mut gpus,
                &mut state,
                slice,
                &mut carry,
                rider.as_deref_mut(),
            )?;
        }
        drop(host);
        Ok(())
    }
}

/// The call's widths: the widest block of columns at a run of one atom and
/// one density a group, the widest group beside it, the widest run beside
/// both, then the widest batch beside all three, at most `batch` rows of
/// B, in an ERI buffer of `buf` bytes and a pinned staging of `pinned`.
///
/// With a rider of `ride` pairs of its blocks' orbitals, its c fits too,
/// past the run's D, d and c. `Unsupported` when no run of one atom at one
/// column a factor fits.
fn widest(
    call: &Call<'_>,
    sizes: BlockSizes,
    buf: usize,
    pinned: usize,
    batch: usize,
    ride: Option<usize>,
) -> Result<Widths> {
    let d = call.dims;
    let two = call.densities[0].1.is_some();
    let in_all = |kb: usize| if two { 2 * kb } else { kb };
    let at = |rows: usize, s: usize, kb: usize, gn: usize| Widths {
        rows,
        atoms: s,
        cols: in_all(kb),
        dens: gn,
        lefts: None,
    };
    let fits = |w: Widths| {
        run_fits(d, w, sizes, buf, pinned)
            && ride.is_none_or(|pairs| {
                let bare = BlockSizes {
                    cells: 0,
                    h_cells: 0,
                    ..sizes
                };
                let l = derivative_layout(d, w, bare);
                rider_regions(&l, d, pairs).0.bytes() <= buf
            })
    };
    if !fits(at(1, 1, 1, 1)) {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no derivative J/K run of one atom at one column a factor fits \
             the ERI buffer; raise it, and make the manager with \
             EriManager::jk_derivative_least (EriManager::jk_derivative_fits asks the same of \
             a plan)",
        ));
    }
    let m = call.densities.len();
    let most = call.most.min(call.atoms.len());
    let kb = widest_in(1, call.k, |kb| fits(at(1, 1, kb, 1))).unwrap_or(1);
    let group = widest_in(1, m, |gn| fits(at(1, 1, kb, gn))).unwrap_or(1);
    let per_run = widest_in(1, most, |s| fits(at(1, s, kb, group))).unwrap_or(1);
    let rows = widest_in(1, batch, |r| fits(at(r, per_run, kb, group))).unwrap_or(1);
    Ok(at(rows, per_run, kb, group))
}

/// The rider's room in the ERI buffer: the regions through its c, c's
/// region among them, and its blocks' pairs.
struct RiderRoom {
    regions: Regions,
    cf: usize,
    pairs: usize,
}

/// One group of the call's densities: its first, their factors, gpu0's
/// tenants of each one's D, d and c, and the block of columns whose pairs
/// c holds.
struct Group<'a> {
    g0: usize,
    dens: &'a [Factors<'a>],
    fitting: Vec<[DeviceTenant<f64>; 3]>,
    fitted: Option<usize>,
}

/// One run of atoms: its atoms and their count, a density's stacks and
/// G's columns in the group's, the group's G columns as a BLAS extent, the
/// run's orbital rows, and the kept pairs with a shell on them (all an aux
/// atom outside the run reads of X).
struct Run {
    run: Range<usize>,
    s: usize,
    slab: usize,
    gs: usize,
    gsi: i32,
    rows: Range<usize>,
    run_kept: Vec<Vec<[i32; 4]>>,
}

/// gpu0's tenants of a run's regions, the layout's of the same names.
struct Rooms {
    g: DeviceTenant<f64>,
    jh: DeviceTenant<f64>,
    kh: DeviceTenant<f64>,
    ko: DeviceTenant<f64>,
    jp: DeviceTenant<f64>,
    x: DeviceTenant<f64>,
    scratch: BlockScratch,
    cells_dev: DeviceTenant<i32>,
}

/// One block of the factors' columns in one run: its first column, its
/// columns, a factor's elements in it as a count and as a BLAS extent, and
/// whether it is the run's first, which forms J's and G's terms.
struct Columns<'a> {
    at: &'a Run,
    j0: usize,
    o: usize,
    no: usize,
    noi: i32,
    first_block: bool,
}

/// What every stage of one walk reads: the call, the pass over B's rows
/// with the layout, the records and the kept pairs, the atoms' blocks, the
/// widths and the extents.
struct Walk<'a> {
    call: &'a Call<'a>,
    pass: Pass<'a>,
    recs: &'a GpuRecords<'a>,
    kept: &'a [Vec<[i32; 4]>],
    bra_recs: &'a [usize],
    sizes: BlockSizes,
    /// Each atom's aux shells and functions.
    blocks: &'a [(Range<usize>, Range<usize>)],
    /// Each atom's orbital functions.
    orbital: &'a [Range<usize>],
    /// Whether R is given beside L.
    two: bool,
    /// A block's columns of one factor.
    kb: usize,
    /// A block's columns in all.
    cols: usize,
    /// The densities a group.
    group: usize,
    ride: Option<RiderRoom>,
    n: usize,
    q: usize,
    n2: usize,
    ni: i32,
    qi: i32,
    n2i: i32,
}

impl Walk<'_> {
    /// One group of densities: gpu0's tenants of each one's D, d and c,
    /// each D, then every run of the call's atoms.
    fn group<F>(
        &self,
        gpus: &mut [&mut GpuResources],
        state: &mut [GpuState],
        slice: Range<usize>,
        carry: &mut impl FnMut(
            &GpuResources,
            Range<usize>,
            Range<usize>,
            Part<'_, f64>,
            Part<'_, f64>,
        ) -> Status,
        mut rider: Option<&mut Rider<'_, F>>,
    ) -> Status
    where
        F: FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    {
        let (n, q, n2, l) = (self.n, self.q, self.n2, self.pass.l);
        let (g0, gn) = (slice.start, slice.len());
        // gpu0's tenants of each density's D, d and c, the group's; a
        // run carves the rest, past the rider's fit. Every other GPU
        // carves its own of the passes over B's rows, at the same
        // spans, for the pass alone.
        let buf0 = &mut state[GPU0].buf;
        let fitting: Vec<[DeviceTenant<f64>; 3]> = (0..gn)
            .map(|i| {
                let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
                [
                    tenant(l.dm[i], n2),
                    tenant(l.dv[i], q),
                    tenant(l.cf[i], q * n * self.cols),
                ]
            })
            .collect();
        // One block is fitted once a group.
        let mut group = Group {
            g0,
            dens: &self.call.densities[g0..g0 + gn],
            fitting,
            fitted: None,
        };
        self.densities(gpus, state, &mut group)?;
        let atoms = &self.call.atoms;
        let mut first = atoms.start;
        while first < atoms.end {
            let run = first..(first + self.pass.per_run).min(atoms.end);
            first = run.end;
            self.run(gpus, state, &mut group, run, carry, rider.as_deref_mut())?;
        }
        Ok(())
    }

    /// Step 1's densities: each `D = 2 L Rᵀ` on gpu0 over every column,
    /// and on several GPUs to the others through the host.
    fn densities(
        &self,
        gpus: &[&mut GpuResources],
        state: &mut [GpuState],
        group: &mut Group<'_>,
    ) -> Status {
        let (n2, ni, l) = (self.n2, self.ni, self.pass.l);
        let several = gpus.len() > 1;
        for (i, ((left, right), [dm, ..])) in group.dens.iter().zip(&mut group.fitting).enumerate()
        {
            gpus[GPU0].gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                blas_extent("k", self.call.k)?,
                2.0,
                left,
                ni,
                &right.unwrap_or(*left),
                ni,
                0.0,
                dm,
                ni,
            )?;
            if several {
                state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
                let to_dm = l.r.span(l.dm[i], n2);
                broadcast(state, &part(dm, 0, n2), &to_dm, &l.p.span(l.h_x, n2))?;
            }
        }
        Ok(())
    }

    /// One run of atoms for one group: the rider's fit, the run's terms a
    /// block of the factors' columns at a time, G's solve, the sums over
    /// B's rows, the slabs' symmetrization and the carries.
    fn run<F>(
        &self,
        gpus: &mut [&mut GpuResources],
        state: &mut [GpuState],
        group: &mut Group<'_>,
        run: Range<usize>,
        carry: &mut impl FnMut(
            &GpuResources,
            Range<usize>,
            Range<usize>,
            Part<'_, f64>,
            Part<'_, f64>,
        ) -> Status,
        mut rider: Option<&mut Rider<'_, F>>,
    ) -> Status
    where
        F: FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    {
        let (n, n2, q) = (self.n, self.n2, self.q);
        let (g0, gn) = (group.g0, group.dens.len());
        let s = run.len();
        // The run's orbital rows, and the kept pairs with a shell
        // on them: all an aux atom outside the run reads of X.
        let gsi = blas_extent("gn * 3 * s", gn * 3 * s)?;
        let rows = self.orbital[run.start].start..self.orbital[run.end - 1].end;
        let at = Run {
            s,
            slab: 3 * s * n2,
            gs: 3 * s * q,
            gsi,
            run_kept: kept_on(self.kept, &rows),
            rows,
            run,
        };
        // The rider's c = L⁻ᵀ B from the caller's B, and its metric
        // term, first in the run: c's region is the run's own past
        // the call's c, carved below once they are done.
        if let (Some(t), Some(room)) = (rider.as_deref_mut(), &self.ride) {
            self.rider_fit(gpus[GPU0], &mut state[GPU0].buf, &at, room, t)?;
        }
        let mut rooms = self.rooms(&mut state[GPU0].buf, gn, &at);
        for t in [&mut rooms.jh, &mut rooms.kh, &mut rooms.jp, &mut rooms.g] {
            gpus[GPU0].stream().zero(t)?;
        }
        // 2. The run's terms on gpu0 a block of the factors' columns
        //    at a time, J's and G's in the first, through
        //    G = L⁻¹ (u^x − M^x d).
        for cut in chunk_ranges(0..self.call.k, self.kb) {
            let (j0, o) = (cut.start, cut.len());
            let cols = Columns {
                at: &at,
                j0,
                o,
                no: n * o,
                noi: blas_extent("no", n * o)?,
                first_block: j0 == 0,
            };
            if group.fitted != Some(j0) {
                self.fit(gpus, state, group, &cols)?;
            }
            let stage = scope!("walk");
            let gpu: &GpuResources = &*gpus[GPU0];
            let st = &mut state[GPU0];
            self.metric_terms(gpu, group, &cols, &mut rooms)?;
            self.aux_walk(gpu, st, group, &cols, &mut rooms, rider.as_deref_mut())?;
            stage.end([gpu.stream(), st.ring[0].stream()])?;
        }
        self.solve_g(gpus[GPU0], gn, &at, &mut rooms)?;
        self.sums(gpus, state, gn, &at, &mut rooms)?;
        let gpu: &GpuResources = &*gpus[GPU0];
        self.symmetrize(gpu, gn, &at, &mut rooms)?;
        carry(
            gpu,
            at.run.clone(),
            g0..g0 + gn,
            part(&rooms.jh, 0, gn * at.slab),
            part(&rooms.ko, 0, gn * at.slab),
        )?;
        // The rider's L⁻¹ over the run's blocks, then its carry.
        if let Some(t) = rider {
            self.rider_carry(gpu, &at, t)?;
        }
        Ok(())
    }

    /// The rider's `c = L⁻ᵀ B` from the caller's B, in its room of `buf`,
    /// gpu0's ERI buffer (`b fit`), and its metric term into its slab
    /// (`b metric`).
    fn rider_fit<F>(
        &self,
        gpu: &GpuResources,
        buf: &mut DeviceBuf<u8>,
        at: &Run,
        room: &RiderRoom,
        t: &mut Rider<'_, F>,
    ) -> Status {
        let (q, qi, lr) = (self.q, self.qi, room.pairs);
        let mut c = buf.tenant(&room.regions.span::<f64>(room.cf, q * lr));
        let stage = scope!("b fit");
        gpu.stream().copy_device(&mut c, &t.b)?;
        fb_recipes::trsm(
            gpu,
            LEFT,
            LOWER,
            OP_T,
            NON_UNIT,
            qi,
            blas_extent("lr", lr)?,
            1.0,
            self.pass.l_fac,
            qi,
            &mut c,
            qi,
        )?;
        stage.end([gpu.stream()])?;
        let stage = scope!("b metric");
        let slab = &mut part_mut(&mut t.slab, 0, 3 * at.s * q * lr);
        metric(
            gpu,
            (q, -0.5),
            self.blocks,
            &at.run,
            (&self.call.m1, &c),
            slab,
        )?;
        stage.end([gpu.stream()])
    }

    /// gpu0's tenants of a run's regions in `buf`, its ERI buffer, for a
    /// group of `gn` densities.
    fn rooms(&self, buf: &mut DeviceBuf<u8>, gn: usize, at: &Run) -> Rooms {
        let (n, n2, l) = (self.n, self.n2, self.pass.l);
        let (nb, kb) = (self.sizes.nb, self.kb);
        let (slab, gs) = (at.slab, at.gs);
        let mut tenant = |at: usize, len: usize| buf.tenant(&l.r.span::<f64>(at, len));
        let g = tenant(l.g, gn * gs);
        let jh = tenant(l.jh, gn * slab);
        let kh = tenant(l.kh, gn * slab);
        let ko = tenant(l.ko, gn * slab);
        let jp = tenant(l.jp, gn * slab);
        let x = tenant(l.x, 3 * n2 * nb);
        let scratch = BlockScratch {
            e: tenant(l.e, n2 * nb),
            zb: tenant(l.zb, nb * n2),
            zv: tenant(l.zv, nb * n2),
            za: tenant(l.za, nb * n2),
            cfb: tenant(l.cfb, nb * n * kb),
            fm: tenant(l.fm, nb * n * kb),
        };
        let cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * self.sizes.cells));
        Rooms {
            g,
            jh,
            kh,
            ko,
            jp,
            x,
            scratch,
            cells_dev,
        }
    }

    /// The `fit` stage: the fit of one block of columns for each density
    /// of the group, γ in the group's first fit alone.
    fn fit(
        &self,
        gpus: &mut [&mut GpuResources],
        state: &mut [GpuState],
        group: &mut Group<'_>,
        cols: &Columns<'_>,
    ) -> Status {
        let (n, j0, o, no) = (self.n, cols.j0, cols.o, cols.no);
        let gamma = group.fitted.is_none();
        let stage = scope!("fit");
        for (i, ((left, right), [dm, dv, cf])) in
            group.dens.iter().zip(&mut group.fitting).enumerate()
        {
            let c = part(left, n * j0, no);
            let rb = right.as_ref().map(|r| part(r, n * j0, no));
            fit_block(
                gpus,
                state,
                &self.pass,
                &BlockFactors {
                    left: c,
                    right: rb,
                    kb: o,
                },
                Fitted {
                    dm,
                    dv,
                    cf,
                    i,
                    gamma,
                },
            )?;
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        group.fitted = Some(j0);
        Ok(())
    }

    /// `−M^x d` into g, and K's metric term `−c_iᵀ M^x c_i`'s half, for
    /// each run atom A's aux functions and each density.
    fn metric_terms(
        &self,
        gpu: &GpuResources,
        group: &Group<'_>,
        cols: &Columns<'_>,
        rooms: &mut Rooms,
    ) -> Status {
        let (q, n2, ni, qi) = (self.q, self.n2, self.ni, self.qi);
        let (at, o, no, noi) = (cols.at, cols.o, cols.no, cols.noi);
        let (slab, gs, m1) = (at.slab, at.gs, &self.call.m1);
        // L's fitted pairs, which the metric term alone reads:
        // R's with one factor.
        let lc = if self.two { q * no } else { 0 };
        for (i, [_, dv, cf]) in group.fitting.iter().enumerate() {
            for a in at.run.clone() {
                let pa = &self.blocks[a].1;
                let qa = pa.len();
                if qa == 0 {
                    continue;
                }
                let qai = blas_extent("qa", qa)?;
                // L's c's rows on A, packed at p + qa (i + o s).
                let cs = part(cf, lc + pa.start, q * no - pa.start);
                gpu.stream()
                    .copy_2d(&mut rooms.scratch.cfb, qai, &cs, qi, qai, noi)?;
                for k in 0..3 {
                    let xl = 3 * (a - at.run.start) + k;
                    let m1k = part(m1, k * q * q + pa.start, q * q - pa.start);
                    if cols.first_block {
                        gpu.gemv(
                            OP_N,
                            qai,
                            qi,
                            -1.0,
                            &m1k,
                            qi,
                            dv,
                            1.0,
                            &mut part_mut(&mut rooms.g, gs * i + pa.start + q * xl, qa),
                        )?;
                        gpu.gemv(
                            OP_T,
                            qai,
                            qi,
                            -1.0,
                            &m1k,
                            qi,
                            &part(dv, pa.start, qa),
                            1.0,
                            &mut part_mut(&mut rooms.g, gs * i + q * xl, q),
                        )?;
                    }
                    // F = M¹[k]'s rows on A times c, at
                    // p + qa (i + o s); then −Σ_(p i) c_p,im F_p,in.
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qai,
                        noi,
                        qi,
                        1.0,
                        &m1k,
                        qi,
                        cf,
                        qi,
                        0.0,
                        &mut rooms.scratch.fm,
                        qai,
                    )?;
                    let qai_oi = blas_extent("qa * o", qa * o)?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        ni,
                        ni,
                        qai_oi,
                        -1.0,
                        &rooms.scratch.cfb,
                        qai_oi,
                        &rooms.scratch.fm,
                        qai_oi,
                        1.0,
                        &mut part_mut(&mut rooms.kh, slab * i + xl * n2, n2),
                        ni,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The walk over the aux atoms, each block's X built once and
    /// contracted with every density of the group; with the rider, its W
    /// from the same X in the first block of columns alone.
    ///
    /// A block outside the run holds the run's rows alone, so X's room
    /// holds `n_ao / rows` times the largest atom's functions of it.
    fn aux_walk<F>(
        &self,
        gpu: &GpuResources,
        st: &mut GpuState,
        group: &Group<'_>,
        cols: &Columns<'_>,
        rooms: &mut Rooms,
        mut rider: Option<&mut Rider<'_, F>>,
    ) -> Status {
        let (n, q, at) = (self.n, self.q, cols.at);
        let (ring, pinned) = (&st.ring[0], &mut st.pinned);
        let outside = BlockSizes {
            nb: self.sizes.nb * n / at.rows.len().max(1),
            ..self.sizes
        };
        let walk = walk_blocks(
            self.call.aux,
            self.blocks,
            &at.run,
            &at.run_kept,
            self.bra_recs,
            outside,
        );
        for block in &walk {
            let whole = block.own.is_some();
            // With the rider, X and its W are stages of their own.
            let riding = cols.first_block && rider.is_some();
            let stage = riding.then(|| scope!("X"));
            self.x_block(gpu, ring, pinned, at, block, rooms)?;
            if let Some(stage) = stage {
                stage.end([gpu.stream(), ring.stream()])?;
            }
            // X's rows: every row of a run atom's block, the run's
            // alone of a block outside it (the row window).
            let (r0, n_row) = if whole {
                (0, n)
            } else {
                (at.rows.start, at.rows.len())
            };
            let rows = BlockRows {
                own: block.own,
                funcs: &block.funcs,
                r0,
                n_row,
            };
            self.contract(gpu, group, cols, &rows, rooms)?;
            // The rider's W from the same X, in the first block of
            // columns alone, through Z's region.
            if let (true, Some(t)) = (riding, rider.as_deref_mut()) {
                let stage = scope!("W");
                let blk = q * t.left.1 * t.right.1;
                w_block(
                    gpu,
                    (self.pass.d, self.orbital, &at.run),
                    (block.own, &block.funcs, (r0, n_row)),
                    &rooms.x,
                    ((&t.left.0, t.left.1), (&t.right.0, t.right.1)),
                    &mut rooms.scratch.zb,
                    &mut part_mut(&mut t.slab, 0, 3 * at.s * blk),
                )?;
                stage.end([gpu.stream()])?;
            }
        }
        Ok(())
    }

    /// One aux block's X: `[P on A]` reads B's whole block, when B's atom
    /// is in the run; otherwise only the run's rows are read, of
    /// consecutive atoms' blocks joined.
    fn x_block(
        &self,
        gpu: &GpuResources,
        ring: &ForkStream,
        pinned: &mut PinnedBuf<u8>,
        at: &Run,
        block: &WalkBlock,
        rooms: &mut Rooms,
    ) -> Status {
        let (l, recs) = (self.pass.l, self.recs);
        let whole = block.own.is_some();
        let (bk, br) = if whole {
            (self.kept, 0..self.n)
        } else {
            (&at.run_kept[..], at.rows.clone())
        };
        derivative_block(
            gpu,
            ring,
            (self.pass.d, self.call.aux, bk, self.bra_recs),
            (&recs.bra, &recs.aux_dev, &recs.aux_rec, &recs.aux_sph),
            (&block.shells, &block.funcs, br, !whole),
            (pinned, &l.p, l.h_cells),
            &mut rooms.cells_dev,
            &mut rooms.x,
        )
    }

    /// One aux block's X contracted with every density of the group at a
    /// block of the factors' columns, J's and `u^x`'s terms in the run's
    /// first block alone.
    fn contract(
        &self,
        gpu: &GpuResources,
        group: &Group<'_>,
        cols: &Columns<'_>,
        rows: &BlockRows<'_>,
        rooms: &mut Rooms,
    ) -> Status {
        let (n, q, n2, at) = (self.n, self.q, self.n2, cols.at);
        let (slab, gs) = (at.slab, at.gs);
        let run = RunAtoms {
            d: self.pass.d,
            orbital: self.orbital,
            run: &at.run,
            nb_max: self.sizes.nb,
        };
        for (i, ((left, _), [dm, dv, cf])) in group.dens.iter().zip(&group.fitting).enumerate() {
            contract_block(
                gpu,
                &run,
                rows,
                &Factor {
                    x: &rooms.x,
                    cf,
                    c: part(left, n * cols.j0, cols.no),
                    o: cols.o,
                    nr: n,
                },
                &mut rooms.scratch,
                &mut Terms {
                    kh: part_mut(&mut rooms.kh, slab * i, slab),
                    coulomb: cols.first_block.then(|| Coulomb {
                        dv: part(dv, 0, q),
                        jh: part_mut(&mut rooms.jh, slab * i, slab),
                    }),
                    fit: cols.first_block.then(|| FitRows {
                        dm: part(dm, 0, n2),
                        g: part_mut(&mut rooms.g, gs * i, gs),
                    }),
                },
            )?;
        }
        Ok(())
    }

    /// `G = L⁻¹ (u^x − M^x d)` for the group's densities by one trsm, the
    /// last of the run's `walk` stage.
    fn solve_g(&self, gpu: &GpuResources, gn: usize, at: &Run, rooms: &mut Rooms) -> Status {
        let qi = self.qi;
        let stage = scope!("walk");
        fb_recipes::trsm(
            gpu,
            LEFT,
            LOWER,
            OP_N,
            NON_UNIT,
            qi,
            at.gsi,
            1.0,
            self.pass.l_fac,
            qi,
            &mut part_mut(&mut rooms.g, 0, gn * at.gs),
            qi,
        )?;
        stage.end([gpu.stream()])
    }

    /// The `sums` stage: `Σ_Q B_Q G_Q` for the group's densities at once,
    /// every GPU over its share of B's rows, G crossing from gpu0 through
    /// the host, then summed onto gpu0 on the host in GPU order, a run of
    /// whole slabs at a time.
    fn sums(
        &self,
        gpus: &mut [&mut GpuResources],
        state: &mut [GpuState],
        gn: usize,
        at: &Run,
        rooms: &mut Rooms,
    ) -> Status {
        let (n2, qi, n2i, l) = (self.n2, self.qi, self.n2i, self.pass.l);
        let (s, slab, gs, gsi) = (at.s, at.slab, at.gs, at.gsi);
        let pass = &self.pass;
        let several = gpus.len() > 1;
        let stage = scope!("sums");
        if several {
            state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
            let to_g = l.r.span(l.g, gn * gs);
            broadcast(
                state,
                &part(&rooms.g, 0, gn * gs),
                &to_g,
                &l.p.span(l.h_x, gn * gs),
            )?;
        }
        let mut theirs: Vec<[DeviceTenant<f64>; 2]> = (state.iter_mut().skip(1))
            .map(|st| {
                [
                    st.buf.tenant(&l.r.span::<f64>(l.g, gn * gs)),
                    st.buf.tenant(&l.r.span::<f64>(l.jp, gn * slab)),
                ]
            })
            .collect();
        let ins = std::iter::once([&mut rooms.g, &mut rooms.jp])
            .chain(theirs.iter_mut().map(|[a, b]| [a, b]));
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(pass.shares)
            .zip(ins)
            .collect();
        fan_out(work, |(((gpu, st), share), [g, jp])| {
            let g: &DeviceTenant<f64> = g;
            if gpu.gpu() != GPU0 {
                gpu.stream().zero(jp)?;
            }
            pass.over_rows(share, gpu, st, |gpu, p0, r, sq| {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    n2i,
                    gsi,
                    blas_extent("r", r)?,
                    1.0,
                    &sq,
                    n2i,
                    &part(g, p0, gn * gs - p0),
                    qi,
                    1.0,
                    &mut part_mut(&mut *jp, 0, gn * slab),
                    n2i,
                )
            })
        })?;
        drop(theirs);
        if several {
            let slabs = crossing(pass.d, pass.per_run, self.cols, self.group) / n2;
            for x0 in (0..3 * s * gn).step_by(slabs) {
                let len = n2 * slabs.min(3 * s * gn - x0);
                sum_onto_gpu0(
                    gpus,
                    state,
                    (&l.r, &l.p, l.h_x),
                    (l.jp, n2 * x0, len),
                    &mut rooms.jp,
                )?;
            }
        }
        stage.end(gpus.iter().map(|g| g.stream()))
    }

    /// Each slab symmetrized: `K = 2 (S + Sᵀ)`; `J = S + Sᵀ + Σ_Q B_Q
    /// G_Q`, its symmetric part halved into S first, in K's half once K is
    /// formed.
    fn symmetrize(&self, gpu: &GpuResources, gn: usize, at: &Run, rooms: &mut Rooms) -> Status {
        let (n, n2, ni) = (self.n, self.n2, self.ni);
        for xl in 0..3 * at.s * gn {
            let at = xl * n2;
            let khx = part(&rooms.kh, at, n2);
            fb_recipes::symmetrize(
                gpu,
                n,
                (2.0, Parity::Symmetric),
                &khx,
                &mut part_mut(&mut rooms.ko, at, n2),
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ni,
                1.0,
                &part(&rooms.jh, at, n2),
                ni,
                0.5,
                &part(&rooms.jp, at, n2),
                ni,
                &mut part_mut(&mut rooms.kh, at, n2),
                ni,
            )?;
            let khx = part(&rooms.kh, at, n2);
            fb_recipes::symmetrize(
                gpu,
                n,
                (1.0, Parity::Symmetric),
                &khx,
                &mut part_mut(&mut rooms.jh, at, n2),
            )?;
        }
        Ok(())
    }

    /// The rider's `L⁻¹` over the run's blocks (`b solve`), then its carry
    /// (`b carry`).
    fn rider_carry<F>(&self, gpu: &GpuResources, at: &Run, t: &mut Rider<'_, F>) -> Status
    where
        F: FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    {
        let q = self.q;
        let cols = 3 * at.s * q * t.left.1 * t.right.1;
        let stage = scope!("b solve");
        solve(gpu, q, self.pass.l_fac, &mut part_mut(&mut t.slab, 0, cols))?;
        stage.end([gpu.stream()])?;
        let stage = scope!("b carry");
        (t.carry)(gpu, at.run.clone(), part(&t.slab, 0, cols))?;
        stage.end([gpu.stream()])
    }
}
