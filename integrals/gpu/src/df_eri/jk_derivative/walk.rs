//! Runs the derivative J/K's walk, `EriManager::jk_walk`: the fit of each
//! block of the factors' columns, then each run of atoms over every aux
//! atom's block.

use std::ops::Range;
use std::sync::PoisonError;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceTenant, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_recipes::Parity;

use super::blocks::{
    BlockSizes, CELL_FIELDS, Sizing, WalkBlock, atom_blocks, block_sizes, bra_work,
    derivative_block, kept_on, kept_pairs, walk_blocks,
};
use super::contract::{
    BlockRows, BlockScratch, Coulomb, Factor, FitRows, RunAtoms, Terms, contract_block,
};
use super::fit::{BlockFactors, Fitted, Pass, fit_block, sum_onto_gpu0};
use super::plan::{Widths, crossing, derivative_layout, rider_regions, run_fits};
use crate::df_eri::fragments::broadcast;
use crate::df_eri::gradient::{Carved, GpuRecords, ResidentScratch, records};
use crate::df_eri::layout::scratch_layout_past;
use crate::df_eri::transform_derivative::{Rider, metric, solve, w_block};
use crate::df_eri::{EriDims, EriManager, GPU0};

impl EriManager {
    /// [`Self::jk_derivative_densities`], [`Self::jk_derivative`] at one
    /// density, and with `rider` (one density alone) the fitted derivative
    /// transform on its walk ([`Self::jk_derivative_and_transform`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, step for step")]
    #[expect(clippy::type_complexity, reason = "the densities, M¹ and the run")]
    #[track_caller]
    pub(in crate::df_eri) fn jk_walk<F>(
        &self,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (densities, k, m1, most): (
            &[(Part<'_, f64>, Option<Part<'_, f64>>)],
            usize,
            Part<'_, f64>,
            usize,
        ),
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
        let d = dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = bases;
        let m = densities.len();
        // INVARIANT: the rider is jk_derivative_and_transform's, which hands
        // one density.
        debug_assert!(rider.is_none() || m == 1, "the rider rides one density");
        // A block's columns in all: R's pairs, then with two factors L's.
        let two = densities[0].1.is_some();
        let in_all = |kb: usize| if two { 2 * kb } else { kb };
        let (n, q) = (d.n_ao, d.n_aux);
        let n2 = n * n;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let several = n_gpus > 1;
        self.b.fill(&mut state)?;
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let b: &[f64] = &host;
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
        let (lease, past, carved) =
            scratch.parts("jk_derivative", |c| matches!(c, Carved::Transform(_)));
        if matches!(carved, Carved::Nothing) {
            let at = scratch_layout_past(d, past);
            let (bra, (aux_dev, aux_rec, aux_sph)) =
                records(d, bases, self.threshold, gpus[GPU0], lease, at)?;
            *carved = Carved::Transform(Box::new(GpuRecords {
                bra,
                aux_dev,
                aux_rec,
                aux_sph,
            }));
        }
        let Carved::Transform(recs) = carved else {
            unreachable!("the scratch holds the records")
        };
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = &**recs;
        let kept = kept_pairs(d, basis, bra);
        let bra_recs = bra_work(&kept);

        // The widths: the widest block of columns at a run of one atom and
        // one density a group, the widest group beside it, the widest run
        // beside both, then the widest batch beside all three.
        let sizes = BlockSizes::from(block_sizes(aux, &Sizing::Kept(&kept, &bra_recs)));
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        // With the rider, its c too, past the run's D, d and c: its
        // blocks' pairs.
        let ride = rider.as_ref().map(|t| t.left.1 * t.right.1);
        let fits = |rows: usize, s: usize, kb: usize, gn: usize| {
            let w = Widths {
                rows,
                atoms: s,
                cols: in_all(kb),
                dens: gn,
                lefts: None,
            };
            run_fits(d, w, sizes, room.0, room.1)
                && ride.is_none_or(|pairs| {
                    let bare = BlockSizes {
                        cells: 0,
                        h_cells: 0,
                        ..sizes
                    };
                    let l = derivative_layout(d, w, bare);
                    rider_regions(&l, d, pairs).0.bytes() <= room.0
                })
        };
        if !fits(1, 1, 1, 1) {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no derivative J/K run of one atom at one column a factor fits \
                 the ERI buffer; raise it, and make the manager with \
                 EriManager::jk_derivative_least (EriManager::jk_derivative_fits asks the same of \
                 a plan)",
            ));
        }
        let kb = widest_in(1, k, |kb| fits(1, 1, kb, 1)).unwrap_or(1);
        let group = widest_in(1, m, |gn| fits(1, 1, kb, gn)).unwrap_or(1);
        let per_run = widest_in(1, most.min(atoms.len()), |s| fits(1, s, kb, group)).unwrap_or(1);
        let rows = widest_in(1, self.jk_width.max(1), |r| fits(r, per_run, kb, group)).unwrap_or(1);
        let cols = in_all(kb);
        let l = derivative_layout(
            d,
            Widths {
                rows,
                atoms: per_run,
                cols,
                dens: group,
                lefts: None,
            },
            sizes,
        );
        let ride = ride.map(|pairs| (rider_regions(&l, d, pairs), pairs));
        let (side, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
        let (ni, qi, n2i) = (
            blas_extent("n", n)?,
            blas_extent("q", q)?,
            blas_extent("n2", n2)?,
        );
        let l_fac = &self.l[GPU0];
        let pass = Pass {
            l: &l,
            d,
            basis,
            b,
            rows,
            shares: &shares,
            l_fac,
            per_run,
        };
        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();

        for slice in chunk_ranges(0..m, group) {
            let (g0, gn) = (slice.start, slice.len());
            let dens = &densities[g0..g0 + gn];
            // gpu0's tenants of each density's D, d and c, the group's; a
            // run carves the rest, past the rider's fit. Every other GPU
            // carves its own of the passes over B's rows, at the same
            // spans, for the pass alone.
            let buf0 = &mut state[GPU0].buf;
            let mut fitting: Vec<[DeviceTenant<f64>; 3]> = (0..gn)
                .map(|i| {
                    let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
                    [
                        tenant(l.dm[i], n2),
                        tenant(l.dv[i], q),
                        tenant(l.cf[i], q * n * cols),
                    ]
                })
                .collect();

            // 1. Each D = 2 L Rᵀ on gpu0 over every column, and on several
            //    GPUs to the others through the host.
            for (i, ((left, right), [dm, ..])) in dens.iter().zip(&mut fitting).enumerate() {
                gpus[GPU0].gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    blas_extent("k", k)?,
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
                    broadcast(&mut state, &part(dm, 0, n2), &to_dm, &l.p.span(l.h_x, n2))?;
                }
            }

            // The block whose pairs c holds: one block is fitted once a
            // group.
            let mut fitted: Option<usize> = None;
            let mut first = atoms.start;
            while first < atoms.end {
                let run = first..(first + per_run).min(atoms.end);
                let s = run.len();
                // A density's stacks and G's columns in the group's.
                let (slab, gs) = (3 * s * n2, 3 * s * q);
                let gsi = blas_extent("gn * 3 * s", gn * 3 * s)?;
                // The run's orbital rows, and the kept pairs with a shell
                // on them: all an aux atom outside the run reads of X.
                let rows = orbital[run.start].start..orbital[run.end - 1].end;
                let run_kept = kept_on(&kept, &rows);
                // The rider's c = L⁻ᵀ B from the caller's B, and its metric
                // term, first in the run: c's region is the run's own past
                // the call's c, carved below once they are done.
                if let (Some(t), Some(((tr, cf_t), lr))) = (rider.as_deref_mut(), &ride) {
                    let lr = *lr;
                    let mut c = state[GPU0].buf.tenant(&tr.span::<f64>(*cf_t, q * lr));
                    let stage = scope!("b fit");
                    let gpu = &*gpus[GPU0];
                    gpu.stream().copy_device(&mut c, &t.b)?;
                    fb_recipes::trsm(
                        gpu,
                        side,
                        lower,
                        OP_T,
                        non_unit,
                        qi,
                        blas_extent("lr", lr)?,
                        1.0,
                        l_fac,
                        qi,
                        &mut c,
                        qi,
                    )?;
                    stage.end([gpu.stream()])?;
                    let stage = scope!("b metric");
                    let slab = &mut part_mut(&mut t.slab, 0, 3 * s * q * lr);
                    metric(gpus[GPU0], (q, -0.5), &blocks, &run, (&m1, &c), slab)?;
                    stage.end([gpus[GPU0].stream()])?;
                }
                let buf0 = &mut state[GPU0].buf;
                let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
                let mut g = tenant(l.g, gn * gs);
                let mut jh = tenant(l.jh, gn * slab);
                let mut kh = tenant(l.kh, gn * slab);
                let mut ko = tenant(l.ko, gn * slab);
                let mut jp = tenant(l.jp, gn * slab);
                let mut x = tenant(l.x, 3 * n2 * sizes.nb);
                let mut scratch = BlockScratch {
                    e: tenant(l.e, n2 * sizes.nb),
                    zb: tenant(l.zb, sizes.nb * n2),
                    zv: tenant(l.zv, sizes.nb * n2),
                    za: tenant(l.za, sizes.nb * n2),
                    cfb: tenant(l.cfb, sizes.nb * n * kb),
                    fm: tenant(l.fm, sizes.nb * n * kb),
                };
                let mut cells_dev =
                    buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.cells));
                for t in [&mut jh, &mut kh, &mut jp, &mut g] {
                    gpus[GPU0].stream().zero(t)?;
                }
                // 2. The run's terms on gpu0 a block of the factors' columns
                //    at a time, J's and G's in the first, through
                //    G = L⁻¹ (u^x − M^x d).
                for cut in chunk_ranges(0..k, kb) {
                    let (j0, o) = (cut.start, cut.len());
                    let no = n * o;
                    let noi = blas_extent("no", no)?;
                    if fitted != Some(j0) {
                        let stage = scope!("fit");
                        for (i, ((left, right), [dm, dv, cf])) in
                            dens.iter().zip(&mut fitting).enumerate()
                        {
                            let c = part(left, n * j0, no);
                            let rb = right.as_ref().map(|r| part(r, n * j0, no));
                            fit_block(
                                &mut gpus,
                                &mut state,
                                &pass,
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
                                    gamma: fitted.is_none(),
                                },
                            )?;
                        }
                        stage.end(gpus.iter().map(|g| g.stream()))?;
                        fitted = Some(j0);
                    }
                    let stage = scope!("walk");
                    // L's fitted pairs, which the metric term alone reads:
                    // R's with one factor.
                    let lc = if two { q * no } else { 0 };
                    let first_block = j0 == 0;
                    let gpu: &GpuResources = &*gpus[GPU0];
                    let st = &mut state[GPU0];
                    let (ring, pinned) = (&st.ring[0], &mut st.pinned);
                    // −M^x d into g, and K's metric term −c_iᵀ M^x c_i's
                    // half, for each run atom A's aux functions and each
                    // density.
                    for (i, [_, dv, cf]) in fitting.iter().enumerate() {
                        for a in run.clone() {
                            let pa = &blocks[a].1;
                            let qa = pa.len();
                            if qa == 0 {
                                continue;
                            }
                            let qai = blas_extent("qa", qa)?;
                            // L's c's rows on A, packed at p + qa (i + o s).
                            let cs = part(cf, lc + pa.start, q * no - pa.start);
                            gpu.stream()
                                .copy_2d(&mut scratch.cfb, qai, &cs, qi, qai, noi)?;
                            for k in 0..3 {
                                let xl = 3 * (a - run.start) + k;
                                let m1k = part(&m1, k * q * q + pa.start, q * q - pa.start);
                                if first_block {
                                    gpu.gemv(
                                        OP_N,
                                        qai,
                                        qi,
                                        -1.0,
                                        &m1k,
                                        qi,
                                        dv,
                                        1.0,
                                        &mut part_mut(&mut g, gs * i + pa.start + q * xl, qa),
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
                                        &mut part_mut(&mut g, gs * i + q * xl, q),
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
                                    &mut scratch.fm,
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
                                    &scratch.cfb,
                                    qai_oi,
                                    &scratch.fm,
                                    qai_oi,
                                    1.0,
                                    &mut part_mut(&mut kh, slab * i + xl * n2, n2),
                                    ni,
                                )?;
                            }
                        }
                    }

                    // The walk over the aux atoms, each block's X built once
                    // and contracted with every density of the group.
                    // A block outside the run holds the run's rows alone, so
                    // X's room holds `n_ao / rows` times the largest atom's
                    // functions of it.
                    let nb_max = sizes.nb;
                    let outside = BlockSizes {
                        nb: nb_max * n / rows.len().max(1),
                        ..sizes
                    };
                    let walk = walk_blocks(aux, &blocks, &run, &run_kept, &bra_recs, outside);
                    for WalkBlock { own, shells, funcs } in &walk {
                        // [P on A] reads B's whole block, when B's atom is in
                        // the run; otherwise only the run's rows are read, of
                        // consecutive atoms' blocks joined.
                        let whole = own.is_some();
                        let (bk, br) = if whole {
                            (&kept, 0..n)
                        } else {
                            (&run_kept, rows.clone())
                        };
                        // With the rider, X and its W are stages of their own.
                        let riding = first_block && rider.is_some();
                        let stage = riding.then(|| scope!("X"));
                        derivative_block(
                            gpu,
                            ring,
                            (d, aux, bk, &bra_recs),
                            (bra, aux_dev, aux_rec, aux_sph),
                            (shells, funcs, br, !whole),
                            (pinned, &l.p, l.h_cells),
                            &mut cells_dev,
                            &mut x,
                        )?;
                        if let Some(stage) = stage {
                            stage.end([gpu.stream(), ring.stream()])?;
                        }
                        // X's rows: every row of a run atom's block, the run's
                        // alone of a block outside it (the row window).
                        let (r0, n_row) = if whole {
                            (0, n)
                        } else {
                            (rows.start, rows.len())
                        };
                        for (i, ((left, _), [dm, dv, cf])) in dens.iter().zip(&fitting).enumerate()
                        {
                            contract_block(
                                gpu,
                                &RunAtoms {
                                    d,
                                    orbital: &orbital,
                                    run: &run,
                                    nb_max,
                                },
                                &BlockRows {
                                    own: *own,
                                    funcs,
                                    r0,
                                    n_row,
                                },
                                &Factor {
                                    x: &x,
                                    cf,
                                    c: part(left, n * j0, no),
                                    o,
                                    nr: n,
                                },
                                &mut scratch,
                                &mut Terms {
                                    kh: part_mut(&mut kh, slab * i, slab),
                                    coulomb: first_block.then(|| Coulomb {
                                        dv: part(dv, 0, q),
                                        jh: part_mut(&mut jh, slab * i, slab),
                                    }),
                                    fit: first_block.then(|| FitRows {
                                        dm: part(dm, 0, n2),
                                        g: part_mut(&mut g, gs * i, gs),
                                    }),
                                },
                            )?;
                        }
                        // The rider's W from the same X, in the first block of
                        // columns alone, through Z's region.
                        if let (true, Some(t)) = (riding, rider.as_deref_mut()) {
                            let stage = scope!("W");
                            let blk = q * t.left.1 * t.right.1;
                            w_block(
                                gpu,
                                (d, &orbital, &run),
                                (*own, funcs, (r0, n_row)),
                                &x,
                                ((&t.left.0, t.left.1), (&t.right.0, t.right.1)),
                                &mut scratch.zb,
                                &mut part_mut(&mut t.slab, 0, 3 * s * blk),
                            )?;
                            stage.end([gpu.stream()])?;
                        }
                    }
                    stage.end([gpus[GPU0].stream(), ring.stream()])?;
                }
                let stage = scope!("walk");
                fb_recipes::trsm(
                    gpus[GPU0],
                    side,
                    lower,
                    OP_N,
                    non_unit,
                    qi,
                    gsi,
                    1.0,
                    l_fac,
                    qi,
                    &mut part_mut(&mut g, 0, gn * gs),
                    qi,
                )?;
                stage.end([gpus[GPU0].stream()])?;
                // Σ_Q B_Q G_Q for the group's densities at once, every GPU
                // over its share of B's rows, G crossing from gpu0 through
                // the host, then summed onto gpu0 on the host in GPU order,
                // a run of whole slabs at a time.
                let stage = scope!("sums");
                if several {
                    state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
                    let to_g = l.r.span(l.g, gn * gs);
                    broadcast(
                        &mut state,
                        &part(&g, 0, gn * gs),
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
                let ins = std::iter::once([&mut g, &mut jp])
                    .chain(theirs.iter_mut().map(|[a, b]| [a, b]));
                let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                    .zip(&shares)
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
                    let slabs = crossing(d, per_run, cols, group) / n2;
                    for x0 in (0..3 * s * gn).step_by(slabs) {
                        let len = n2 * slabs.min(3 * s * gn - x0);
                        sum_onto_gpu0(
                            &gpus,
                            &mut state,
                            (&l.r, &l.p, l.h_x),
                            (l.jp, n2 * x0, len),
                            &mut jp,
                        )?;
                    }
                }
                stage.end(gpus.iter().map(|g| g.stream()))?;
                let gpu: &GpuResources = &*gpus[GPU0];
                // K = 2 (S + Sᵀ); J = S + Sᵀ + Σ_Q B_Q G_Q, its symmetric
                // part halved into S first, in K's half once K is formed.
                for xl in 0..3 * s * gn {
                    let at = xl * n2;
                    let khx = part(&kh, at, n2);
                    fb_recipes::symmetrize(
                        gpu,
                        n,
                        (2.0, Parity::Symmetric),
                        &khx,
                        &mut part_mut(&mut ko, at, n2),
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        1.0,
                        &part(&jh, at, n2),
                        ni,
                        0.5,
                        &part(&jp, at, n2),
                        ni,
                        &mut part_mut(&mut kh, at, n2),
                        ni,
                    )?;
                    let khx = part(&kh, at, n2);
                    fb_recipes::symmetrize(
                        gpu,
                        n,
                        (1.0, Parity::Symmetric),
                        &khx,
                        &mut part_mut(&mut jh, at, n2),
                    )?;
                }
                carry(
                    gpu,
                    run.clone(),
                    g0..g0 + gn,
                    part(&jh, 0, gn * slab),
                    part(&ko, 0, gn * slab),
                )?;
                // The rider's L⁻¹ over the run's blocks, then its carry.
                if let Some(t) = rider.as_deref_mut() {
                    let cols = 3 * s * q * t.left.1 * t.right.1;
                    let stage = scope!("b solve");
                    solve(gpu, q, l_fac, &mut part_mut(&mut t.slab, 0, cols))?;
                    stage.end([gpu.stream()])?;
                    let stage = scope!("b carry");
                    (t.carry)(gpu, run.clone(), part(&t.slab, 0, cols))?;
                    stage.end([gpu.stream()])?;
                }
                first = run.end;
            }
        }
        drop(host);
        Ok(())
    }
}
