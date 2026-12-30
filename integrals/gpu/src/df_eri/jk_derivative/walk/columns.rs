//! Forms a run's terms at one block of the factors' columns: the block's
//! fit, its metric terms, and its walk over the aux atoms' blocks.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::PinnedBuf;
use fb_core_gpu::device::{ForkStream, GpuResources, OP_N, OP_T, blas_extent, part, part_mut};
use fb_core_gpu::scope;

use super::{Columns, Group, Rooms, Run, Walk};
use crate::df_eri::jk_derivative::blocks::{BlockSizes, WalkBlock, derivative_block, walk_blocks};
use crate::df_eri::jk_derivative::contract::{
    BlockRows, Coulomb, Factor, FitRows, RunAtoms, Terms, contract_block,
};
use crate::df_eri::jk_derivative::fit::{BlockFactors, Fitted, fit_block};
use crate::df_eri::manager::GpuState;
use crate::df_eri::transform_derivative::{Rider, w_block};

impl Walk<'_> {
    /// The `fit` stage: the fit of one block of columns for each density
    /// of the group, γ in the group's first fit alone.
    pub(super) fn fit(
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
    pub(super) fn metric_terms(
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
    pub(super) fn aux_walk<F>(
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
}
