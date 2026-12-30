//! One GPU's share of the cross terms: its tenants of the ERI buffer and the
//! stages of its walk over the aux atoms at a batch of store columns.

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedBuf};
use fb_core_gpu::device::{
    ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, Ring, blas_extent, part,
    part_mut,
};
use fb_integrals_sys::transpose_squares;

use super::cross::{CrossPlan, Factors, Rotation};
#[cfg(doc)]
use super::cross_layout::CrossLayout;
use super::gather::{Gathered, Rotated, Run, Scratch, gather};
use super::resident::OnGpu;
use super::{MAX_PAIRS, System};
use crate::df_eri::GPU0;
use crate::df_eri::jk_derivative::{CELL_FIELDS, atom_blocks, derivative_block};
use crate::df_eri::manager::GpuState;
use crate::stride;

/// One batch of a GPU's share: its run of store columns and its rows.
pub(super) struct Batch {
    /// The batch's place in the GPU's run.
    at: usize,
    /// The first store column and the columns, with their BLAS extent.
    j0: usize,
    pub(super) jb: usize,
    jbi: i32,
    /// Whether the batch's walk builds t: gpu0's first, the first of all.
    coulomb: bool,
    /// The batch's rows, every row or a localized batch's gathered ones,
    /// and their count with its BLAS extent.
    runs: Vec<Run>,
    pub(super) ob: usize,
    obi: i32,
}

/// One aux atom's block of a walk: its atom, its first function and its
/// functions, with their BLAS extents.
#[derive(Clone, Copy)]
struct Block {
    atom: usize,
    p0: usize,
    nb: usize,
    nbi: i32,
    nb_64: i64,
    /// `nb n_ao`.
    nni: i32,
}

/// One GPU's share of the cross terms: what it reads and its tenants of
/// the ERI buffer ([`CrossLayout`]'s regions).
pub(super) struct Walk<'a, 's> {
    plan: &'a CrossPlan<'a>,
    gpu: &'a GpuResources,
    ring: &'a ForkStream,
    pinned: &'a mut PinnedBuf<u8>,
    l_fac: &'a DeviceBuf<f64>,
    on: &'a OnGpu<'s>,
    on0: bool,
    /// Each side's factors and M¹, gpu0's or the GPU's copies.
    lefts: [Part<'a, f64>; 2 * MAX_PAIRS],
    rights: [Part<'a, f64>; 2 * MAX_PAIRS],
    m1: Part<'a, f64>,
    /// A localized batch's left factor over its gathered rows.
    gathered: Option<DeviceTenant<f64>>,
    twos: DeviceTenant<f64>,
    cf: DeviceTenant<f64>,
    x: DeviceTenant<f64>,
    w: DeviceTenant<f64>,
    u: DeviceTenant<f64>,
    v: DeviceTenant<f64>,
    cells_dev: DeviceTenant<i32>,
    r: DeviceTenant<f64>,
    /// Each pair's two Coulomb vectors t and fitted vectors, the second's
    /// in its own regions.
    ts: [Option<DeviceTenant<f64>>; MAX_PAIRS],
    dds: [Option<DeviceTenant<f64>>; MAX_PAIRS],
    gram: DeviceTenant<f64>,
    rot: DeviceTenant<f64>,
    /// Each aux atom's shells and functions, and each atom's orbital
    /// functions.
    pub(super) blocks: Vec<(Range<usize>, Range<usize>)>,
    orbital: Vec<Range<usize>>,
    /// `n_ao`, `n_aux` and `3 n_atom`, with their BLAS extents.
    n: usize,
    q: usize,
    n3: usize,
    ni: i32,
    qi: i32,
    n3i: i32,
}

/// The left factor over a batch's `ob` rows: a localized batch's gathered
/// columns, else the side's own.
fn left_rows<'a>(
    localized: Option<Rotation<'_>>,
    gathered: &'a Option<DeviceTenant<f64>>,
    lf: Part<'a, f64>,
    len: usize,
) -> Part<'a, f64> {
    match (localized, gathered) {
        (Some(_), Some(g)) => part(g, 0, len),
        _ => lf,
    }
}

impl<'a, 's> Walk<'a, 's> {
    /// Carves the GPU's tenants of its ERI buffer beside its `factors`.
    pub(super) fn carve(
        gpu: &'a GpuResources,
        st: &'a mut GpuState,
        l_fac: &'a DeviceBuf<f64>,
        on: &'a OnGpu<'s>,
        plan: &'a CrossPlan<'a>,
        factors: Factors<'a>,
    ) -> Result<Self> {
        let CrossPlan {
            system: System { d, basis, aux },
            l,
            o,
            n_sides,
            columns,
            held,
            nb,
            cells,
            ..
        } = *plan;
        let (n, q) = (d.n_ao, d.n_aux);
        let (n2, n3) = (n * n, 3 * basis.natoms() as usize);
        let ring: &ForkStream = &st.ring[0];
        let (buf, pinned) = (&mut st.buf, &mut st.pinned);
        let twos = buf.tenant(&l.r.span::<f64>(l.twos, n));
        let cf = buf.tenant(&l.r.span::<f64>(l.cf, n_sides * q * o * columns));
        let x = buf.tenant(&l.r.span::<f64>(l.x, 3 * n2 * nb));
        let w = buf.tenant(&l.r.span::<f64>(l.w, n * nb * columns));
        let u_len = if held { n_sides * 3 * n * q } else { n * nb } * o;
        let u = buf.tenant(&l.r.span::<f64>(l.u, u_len));
        let v = buf.tenant(&l.r.span::<f64>(l.v, n_sides * n3 * nb * o * columns));
        let cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * cells));
        let r = buf.tenant(&l.r.span::<f64>(l.blocks, n_sides * n3 * q * o * columns));
        let ts: [_; MAX_PAIRS] = std::array::from_fn(|p| match (p, &l.second) {
            (0, _) => Some(buf.tenant(&l.r.span::<f64>(l.t, 2 * n3 * q))),
            (_, Some(second)) => Some(buf.tenant(&l.r.span::<f64>(second.t, 2 * n3 * q))),
            _ => None,
        });
        let dds: [_; MAX_PAIRS] = std::array::from_fn(|p| match (p, &l.second) {
            (0, _) => Some(buf.tenant(&l.r.span::<f64>(l.dd, 2 * q))),
            (_, Some(second)) => Some(buf.tenant(&l.r.span::<f64>(second.dd, 2 * q))),
            _ => None,
        });
        let gram = buf.tenant(&l.r.span::<f64>(l.gram, n3 * n3));
        let rot = buf.tenant(&l.r.span::<f64>(l.rot, o * o));
        let (ni, qi, n3i) = (
            blas_extent("n", n)?,
            blas_extent("q", q)?,
            blas_extent("n3", n3)?,
        );
        Ok(Walk {
            plan,
            gpu,
            ring,
            pinned,
            l_fac,
            on,
            on0: gpu.gpu() == GPU0,
            lefts: factors.lefts,
            rights: factors.rights,
            m1: factors.m1,
            gathered: factors.gathered,
            twos,
            cf,
            x,
            w,
            u,
            v,
            cells_dev,
            r,
            ts,
            dds,
            gram,
            rot,
            blocks: atom_blocks(aux),
            orbital: atom_blocks(basis).into_iter().map(|(_, f)| f).collect(),
            n,
            q,
            n3,
            ni,
            qi,
            n3i,
        })
    }

    /// Zeroes the GPU's t and Gram matrix and brings the twos up, and a
    /// localized run's U, on the ring stream behind the GPU's work so far.
    pub(super) fn start(&mut self) -> Status {
        let (gpu, ring, l) = (self.gpu, self.ring, self.plan.l);
        let (n, o) = (self.n, self.plan.o);
        for t in self.ts.iter_mut().flatten() {
            gpu.stream().zero(t)?;
        }
        gpu.stream().zero(&mut self.gram)?;
        ring.fork_from(gpu.stream())?;
        let mut h_twos = self.pinned.tenant(&l.p.span::<f64>(l.h_twos, n));
        h_twos.fill(2.0);
        drop(ring_wait!(ring.stream().upload(&mut self.twos, h_twos)?)?);
        if let Some(Rotation { u, .. }) = self.plan.localized {
            let mut h_rot = self.pinned.tenant(&l.p.span::<f64>(l.h_x, o * o));
            h_rot.copy_from_slice(u);
            drop(ring_wait!(ring.stream().upload(&mut self.rot, h_rot)?)?);
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())
    }

    /// Opens the GPU's `at`-th batch, the store columns `js`: each side's
    /// columns up ([`Self::columns_up`]), the batch's rows
    /// ([`Self::rows`]), and the sides' blocks zeroed.
    pub(super) fn open(&mut self, at: usize, js: &Range<usize>) -> Result<Batch> {
        // gpu0's first batch is the first of all: its walk builds t.
        let coulomb = self.on0 && at == 0;
        let stage = fb_core_gpu::scope!(trace, "columns up");
        let (j0, jb) = (js.start, js.len());
        let jbi = blas_extent("jb", jb)?;
        self.columns_up(js, coulomb)?;
        let Gathered { runs, count: ob } = self.rows(js)?;
        // A coordinate's block of a side: n_aux × ob jb, column (i, j0 +
        // jl) at g + ob jl, the batch's gathered row g of i.
        let (obi, qoj) = (blas_extent("ob", ob)?, self.q * ob * jb);
        let blocks = self.plan.n_sides * self.n3 * qoj;
        (self.gpu.stream()).zero(&mut part_mut(&mut self.r, 0, blocks))?;
        stage.end([self.gpu.stream()])?;
        Ok(Batch {
            at,
            j0,
            jb,
            jbi,
            coulomb,
            runs,
            ob,
            obi,
        })
    }

    /// Brings each side's columns `js` up, a column at a time, behind the
    /// GPU's work so far (the last batch's reads of them), and with
    /// `coulomb` the pairs' fitted vectors; localized, the rotated columns
    /// over the batch's gathered rows take their place ([`Self::rows`]).
    fn columns_up(&mut self, js: &Range<usize>, coulomb: bool) -> Status {
        let (gpu, ring, q) = (self.gpu, self.ring, self.q);
        let CrossPlan {
            l,
            o,
            n_sides,
            sides,
            localized,
            ..
        } = *self.plan;
        let (j0, jb) = (js.start, js.len());
        ring.fork_from(gpu.stream())?;
        if localized.is_none() {
            let qoj = q * o * jb;
            let mut h_col = self.pinned.tenant(&l.p.span::<f64>(l.h_pairs, q * o));
            for (s, side) in sides[..n_sides].iter().enumerate() {
                let (from, to) = (&side.slab[q * o * j0..][..qoj], s * qoj);
                let to = &mut part_mut(&mut self.cf, to, qoj);
                h_col = Ring::upload_chunked(gpu.stream(), ring, h_col, from, to, false)?.home()?;
            }
        }
        if coulomb {
            let mut h_d = self.pinned.tenant(&l.p.span::<f64>(l.h_dd, q));
            for (s, side) in sides.iter().enumerate() {
                h_d.copy_from_slice(side.coulomb.0);
                let dd = self.dds[s / 2]
                    .as_mut()
                    .expect("a pair's fitted vectors' region");
                let d_up = (ring.stream()).upload(&mut part_mut(dd, (s % 2) * q, q), h_d)?;
                h_d = ring_wait!(d_up)?;
            }
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())
    }

    /// The batch's rows: every row, or localized the rows [`gather`]
    /// keeps, the factor's columns gathered by the same runs into the free
    /// side's region.
    #[expect(
        clippy::disallowed_macros,
        reason = "small scratch: a batch's runs of rows, at most n_occ of them"
    )]
    fn rows(&mut self, js: &Range<usize>) -> Result<Gathered> {
        let (gpu, n) = (self.gpu, self.n);
        let CrossPlan {
            l,
            o,
            columns,
            sides,
            localized,
            ..
        } = *self.plan;
        let Some(Rotation { tau, .. }) = localized else {
            return Ok(Gathered {
                runs: vec![Run {
                    at: 0,
                    row: 0,
                    len: o,
                }],
                count: o,
            });
        };
        let from = Rotated {
            store: sides[0].slab,
            tau,
            rot: &self.rot,
            l_fac: self.l_fac,
            q: self.q,
            o,
            columns,
        };
        let mut scratch = Scratch {
            pinned: &mut *self.pinned,
            lp: &l.p,
            h_pairs: l.h_pairs,
            h_x: l.h_x,
            cf: &mut self.cf,
            r: &mut self.r,
            x: &mut self.x,
        };
        let rows = gather(gpu, self.ring, &from, &mut scratch, js)?;
        let into = (self.gathered.as_mut()).expect("a localized run is over one side");
        for run in &rows.runs {
            gpu.stream().copy_device(
                &mut part_mut(into, n * run.at, n * run.len),
                &part(&self.lefts[0], n * run.row, n * run.len),
            )?;
        }
        Ok(rows)
    }

    /// Walks aux atom `block_atom`'s block B of a batch: `ssxeri3`'s X of
    /// B's functions, transposed, then for each coordinate, with
    /// `batch.coulomb`, g^x ([`Self::coulomb_vectors`]) and each side's
    /// `X C` and `X L` ([`Self::half_transforms`]) and Y and Z
    /// ([`Self::y_and_z`]), and V into r's blocks on B's rows
    /// ([`Self::land_block`]).
    pub(super) fn block(&mut self, batch: &Batch, block_atom: usize) -> Status {
        let (gpu, ring, plan) = (self.gpu, self.ring, self.plan);
        let System { d, aux, .. } = plan.system;
        let (n, n2) = (self.n, self.n * self.n);
        let (shells, funcs) = self.blocks[block_atom].clone();
        let nb = funcs.len();
        if nb == 0 {
            return Ok(());
        }
        let (p0, nbi) = (funcs.start, blas_extent("nb", nb)?);
        let nb_64 = stride("nb", nb)?;
        let stage = fb_core_gpu::scope!(trace, "X");
        derivative_block(
            gpu,
            ring,
            (d, aux, plan.kept, plan.bra_recs),
            (
                &self.on.bra,
                &self.on.aux_dev,
                &self.on.aux_rec,
                &self.on.aux_sph,
            ),
            (&shells, &funcs, 0..d.n_ao, false),
            (&mut *self.pinned, &plan.l.p, plan.l.h_cells),
            &mut self.cells_dev,
            &mut self.x,
        )?;
        stage.end([gpu.stream(), ring.stream()])?;
        // Each coordinate's X with its contracted index outermost,
        // X[n][m][P] at P + nb (m + n_ao n), so that `X C` is one gemm.
        let stage = fb_core_gpu::scope!(trace, "X^T");
        transpose_squares(
            gpu.stream(),
            (3, n, nb),
            &mut part_mut(&mut self.x, 0, 3 * n2 * nb),
        )?;
        stage.end([gpu.stream()])?;
        let nni = blas_extent("nb * n", nb * n)?;
        let v_len = plan.n_sides * self.n3 * nb * batch.ob * batch.jb;
        (gpu.stream()).zero(&mut part_mut(&mut self.v, 0, v_len))?;
        let blk = Block {
            atom: block_atom,
            p0,
            nb,
            nbi,
            nb_64,
            nni,
        };
        for kx in 0..3 {
            if batch.coulomb {
                self.coulomb_vectors(&blk, kx)?;
            }
            for s in 0..plan.n_sides {
                self.half_transforms(batch, &blk, kx, s)?;
                self.y_and_z(batch, &blk, kx, s)?;
            }
        }
        self.land_block(batch, &blk)
    }

    /// Adds coordinate `kx`'s `g^x = Σ_mn ∂(mn|P)/∂x D_mn` on the block's
    /// rows into each side's t: X contracted with the side's density.
    fn coulomb_vectors(&mut self, blk: &Block, kx: usize) -> Status {
        let gpu = self.gpu;
        let (n, q, n3, ni) = (self.n, self.q, self.n3, self.ni);
        let Block {
            atom: block_atom,
            p0,
            nb,
            nbi,
            nb_64,
            nni,
        } = *blk;
        let xk = part(&self.x, kx * n * n * nb, n * n * nb);
        let stage = fb_core_gpu::scope!(trace, "g^x");
        for (s, side) in self.plan.sides.iter().enumerate() {
            // E(P, m) = Σ_n X[m][n][P] D_nm into W, at P + nb m.
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                nbi,
                1,
                ni,
                1.0,
                &xk,
                nni,
                nb_64,
                &side.coulomb.1,
                ni,
                stride("n", n)?,
                0.0,
                &mut self.w,
                nbi,
                nb_64,
                ni,
            )?;
            let t = self.ts[s / 2]
                .as_mut()
                .expect("a pair's Coulomb vectors' region");
            for (a, ma) in self.orbital.iter().enumerate() {
                let at = (s % 2) * n3 * q + (3 * a + kx) * q + p0;
                let mut out = part_mut(t, at, nb);
                // g^x = −2 Σ_{m on A} E(P, m) + [P on A] 2 Σ_m E(P, m).
                if !ma.is_empty() {
                    gpu.gemv(
                        OP_N,
                        nbi,
                        blas_extent("ma.len()", ma.len())?,
                        -1.0,
                        &part(&self.w, nb * ma.start, nb * ma.len()),
                        nbi,
                        &part(&self.twos, 0, ma.len()),
                        1.0,
                        &mut out,
                    )?;
                }
                if a == block_atom {
                    gpu.gemv(
                        OP_N,
                        nbi,
                        ni,
                        1.0,
                        &part(&self.w, 0, nb * n),
                        nbi,
                        &part(&self.twos, 0, n),
                        1.0,
                        &mut out,
                    )?;
                }
            }
        }
        stage.end([gpu.stream()])
    }

    /// Where side `s`'s U of coordinate `kx` and block `blk` starts in the
    /// U region: its slot of every block's when U is held, else the
    /// region's start.
    fn u_start(&self, blk: &Block, kx: usize, s: usize) -> usize {
        if self.plan.held {
            (s * self.q + blk.p0) * 3 * self.n * self.plan.o + kx * self.n * blk.nb * self.plan.o
        } else {
            0
        }
    }

    /// Forms side `s`'s half-transforms of coordinate `kx`'s X: `X C`,
    /// `W[m](P, jl) = Σ_n X[m][n][P] R_n,j0+jl`, and `X L`, `U[m](P, i) =
    /// Σ_n X[m][n][P] L_ni`.
    ///
    /// U at `P + nb (i + uo m)` is a block's own over the batch's gathered
    /// rows (`uo = ob`) or, held, its slot of every block's over every row
    /// (`uo = n_occ`), formed on the GPU's first batch and read a run of
    /// the rows at a time.
    fn half_transforms(&mut self, batch: &Batch, blk: &Block, kx: usize, s: usize) -> Status {
        let gpu = self.gpu;
        let CrossPlan {
            o,
            k,
            held,
            localized,
            ..
        } = *self.plan;
        let (n, ni) = (self.n, self.ni);
        let Block {
            nb,
            nbi,
            nb_64,
            nni,
            ..
        } = *blk;
        let (j0, jbi, ob) = (batch.j0, batch.jbi, batch.ob);
        let xk = part(&self.x, kx * n * n * nb, n * n * nb);
        let (lf, rf) = (self.lefts[s], self.rights[s]);
        // The left factor over the batch's rows.
        let lr = left_rows(localized, &self.gathered, lf, n * ob);
        let stage = fb_core_gpu::scope!(trace, "X C");
        let cj = part(&rf, n * j0, n * (k - j0));
        // W[m](P, jl) = Σ_n X[m][n][P] R_n,j0+jl, at P + nb (m + n_ao jl).
        gpu.gemm(
            OP_N,
            OP_N,
            nni,
            jbi,
            ni,
            1.0,
            &xk,
            nni,
            &cj,
            ni,
            0.0,
            &mut self.w,
            nni,
        )?;
        stage.end([gpu.stream()])?;
        let u0 = self.u_start(blk, kx, s);
        if !held || batch.at == 0 {
            let stage = fb_core_gpu::scope!(trace, "X L");
            let (lu, cols) = if held { (lf, o) } else { (lr, ob) };
            let cols_i = blas_extent("cols", cols)?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                nbi,
                cols_i,
                ni,
                1.0,
                &xk,
                nni,
                nb_64,
                &part(&lu, 0, n * cols),
                ni,
                0,
                0.0,
                &mut part_mut(&mut self.u, u0, n * nb * cols),
                nbi,
                stride("nb * cols", nb * cols)?,
                ni,
            )?;
            stage.end([gpu.stream()])?;
        }
        Ok(())
    }

    /// Forms side `s`'s `T^x` of coordinate `kx` on B's rows at every
    /// other atom A into V, column (s, A, k, i, p) at `P + nb (i + ob (p +
    /// jb (3 (n_atom s + A) + k)))`: −Y and the swapped half on A's m.
    ///
    /// The atoms' m cover every m, so B's own, [P on A]'s Z and swapped
    /// half on every m less B's m, is the others' negated sum, formed
    /// after the coordinates ([`Self::land_block`]).
    fn y_and_z(&mut self, batch: &Batch, blk: &Block, kx: usize, s: usize) -> Status {
        let gpu = self.gpu;
        let CrossPlan {
            o,
            k,
            held,
            localized,
            ..
        } = *self.plan;
        let (n, n3, ni) = (self.n, self.n3, self.ni);
        let Block {
            atom: block_atom,
            nb,
            nbi,
            nni,
            ..
        } = *blk;
        let (j0, jb, jbi, ob, obi) = (batch.j0, batch.jb, batch.jbi, batch.ob, batch.obi);
        let (lf, rf) = (self.lefts[s], self.rights[s]);
        let lr = left_rows(localized, &self.gathered, lf, n * ob);
        let cj = part(&rf, n * j0, n * (k - j0));
        let uo = if held { o } else { ob };
        let u0 = self.u_start(blk, kx, s);
        let ub = part(&self.u, u0, n * nb * uo);
        let stage = fb_core_gpu::scope!(trace, "Y and Z");
        for (a, ma) in self.orbital.iter().enumerate() {
            if a == block_atom || ma.is_empty() {
                continue;
            }
            let (m0, wa) = (ma.start, ma.len());
            let va = nb * ob * jb * (s * n3 + 3 * a + kx);
            // −Y_ip: −Σ_m L_mi W[m](P, p), a batch over p.
            let wa_i = blas_extent("wa", wa)?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                nbi,
                obi,
                wa_i,
                -1.0,
                &part(&self.w, nb * m0, nb * (n * jb - m0)),
                nbi,
                i64::from(nni),
                &part(&lr, m0, n * ob - m0),
                ni,
                0,
                0.0,
                &mut part_mut(&mut self.v, va, nb * ob * jb),
                nbi,
                stride("nb * ob", nb * ob)?,
                jbi,
            )?;
            // The swapped half: −Σ_m U[m](P, i) R_mp, a run of
            // rows at a time when U is held, else at once.
            let whole = [Run {
                at: 0,
                row: 0,
                len: ob,
            }];
            let reads: &[Run] = if held { &batch.runs } else { &whole };
            for &Run { at: g, row, len } in reads {
                let us = nb * (uo * m0 + row);
                let vg = va + nb * g;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    blas_extent("nb * len", nb * len)?,
                    jbi,
                    wa_i,
                    -1.0,
                    &part(&ub, us, nb * uo * n - us),
                    blas_extent("nb * uo", nb * uo)?,
                    &part(&cj, m0, n * jb - m0),
                    ni,
                    1.0,
                    &mut part_mut(&mut self.v, vg, nb * ob * jb - nb * g),
                    blas_extent("nb * ob", nb * ob)?,
                )?;
            }
        }
        stage.end([gpu.stream()])
    }

    /// Copies V into r's blocks on B's rows, every side's coordinates in
    /// one copy, then forms B's own: −Σ_A of every atom's block (B's own
    /// zero in V), a batch over its columns of each coordinate.
    fn land_block(&mut self, batch: &Batch, blk: &Block) -> Status {
        let gpu = self.gpu;
        let (q, n3, qi) = (self.q, self.n3, self.qi);
        let (n_sides, n_atom) = (self.plan.n_sides, self.n3 / 3);
        let Block {
            atom: block_atom,
            p0,
            nb,
            nbi,
            nb_64,
            ..
        } = *blk;
        let (jb, ob) = (batch.jb, batch.ob);
        let qoj = q * ob * jb;
        let stage = fb_core_gpu::scope!(trace, "Y and Z");
        let cols = n_sides * n3 * ob * jb;
        gpu.stream().copy_2d(
            &mut part_mut(&mut self.r, p0, n_sides * n3 * qoj - p0),
            qi,
            &part(&self.v, 0, nb * cols),
            nbi,
            nbi,
            blas_extent("cols", cols)?,
        )?;
        for s in 0..n_sides {
            let own = s * n3 * qoj + 3 * block_atom * qoj + p0;
            let n_atom_i = blas_extent("n_atom", n_atom)?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                nbi,
                1,
                n_atom_i,
                -0.5,
                &part(&self.v, nb * ob * jb * s * n3, nb * ob * jb * n3),
                blas_extent("3 * nb * ob * jb", 3 * nb * ob * jb)?,
                nb_64,
                &part(&self.twos, 0, n_atom),
                n_atom_i,
                0,
                0.0,
                &mut part_mut(&mut self.r, own, n_sides * n3 * qoj - own),
                qi,
                stride("q", q)?,
                blas_extent("3 * ob * jb", 3 * ob * jb)?,
            )?;
        }
        stage.end([gpu.stream()])
    }

    /// Subtracts `M^x S` from the batch's blocks, and with `batch.coulomb`
    /// `M^x d` from t ([`Self::metric_vectors`]): `M¹[k]`'s rows on A
    /// against the columns, and their transpose against the columns' rows
    /// on A.
    pub(super) fn metric(&mut self, batch: &Batch) -> Status {
        let gpu = self.gpu;
        let (q, n3, qi, m1) = (self.q, self.n3, self.qi, self.m1);
        let n_sides = self.plan.n_sides;
        let (jb, ob) = (batch.jb, batch.ob);
        let qoj = q * ob * jb;
        let stage = fb_core_gpu::scope!(trace, "M^x");
        // The Gram products' extent is asked here, before the terms.
        let (_, owide) = (blas_extent("qoj", qoj)?, blas_extent("ob * jb", ob * jb)?);
        for a in 0..self.blocks.len() {
            let pa = self.blocks[a].1.clone();
            if pa.is_empty() {
                continue;
            }
            let qai = blas_extent("pa.len()", pa.len())?;
            for kx in 0..3 {
                let m1k = part(&m1, kx * q * q + pa.start, q * q - pa.start);
                for s in 0..n_sides {
                    let cs = part(&self.cf, s * qoj, qoj);
                    let slab = s * n3 * qoj + (3 * a + kx) * qoj;
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qai,
                        owide,
                        qi,
                        -1.0,
                        &m1k,
                        qi,
                        &cs,
                        qi,
                        1.0,
                        &mut part_mut(&mut self.r, slab + pa.start, qoj - pa.start),
                        qi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        qi,
                        owide,
                        qai,
                        -1.0,
                        &m1k,
                        qi,
                        &part(&cs, pa.start, qoj - pa.start),
                        qi,
                        1.0,
                        &mut part_mut(&mut self.r, slab, qoj),
                        qi,
                    )?;
                }
                if batch.coulomb {
                    self.metric_vectors(a, &pa, kx)?;
                }
            }
        }
        stage.end([gpu.stream()])
    }

    /// Subtracts coordinate `kx`'s `M^x d` on atom `a`, whose aux
    /// functions are `pa`, from each side's t.
    fn metric_vectors(&mut self, a: usize, pa: &Range<usize>, kx: usize) -> Status {
        let gpu = self.gpu;
        let (q, n3, qi, m1) = (self.q, self.n3, self.qi, self.m1);
        let qai = blas_extent("pa.len()", pa.len())?;
        let m1k = part(&m1, kx * q * q + pa.start, q * q - pa.start);
        for s in 0..2 * self.plan.n_pairs {
            let (t, dd) = (
                self.ts[s / 2]
                    .as_mut()
                    .expect("a pair's Coulomb vectors' region"),
                self.dds[s / 2]
                    .as_ref()
                    .expect("a pair's fitted vectors' region"),
            );
            let slab = (s % 2) * n3 * q + (3 * a + kx) * q;
            let ds = part(dd, (s % 2) * q, q);
            gpu.gemm(
                OP_N,
                OP_N,
                qai,
                1,
                qi,
                -1.0,
                &m1k,
                qi,
                &ds,
                qi,
                1.0,
                &mut part_mut(t, slab + pa.start, q - pa.start),
                qi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                qi,
                1,
                qai,
                -1.0,
                &m1k,
                qi,
                &part(&ds, pa.start, q - pa.start),
                qi,
                1.0,
                &mut part_mut(t, slab, q),
                qi,
            )?;
        }
        Ok(())
    }

    /// Applies `L⁻¹` to the batch's blocks in one trsm, and with
    /// `batch.coulomb` to each pair's t.
    pub(super) fn solve(&mut self, batch: &Batch) -> Status {
        let gpu = self.gpu;
        let (q, n3, qi) = (self.q, self.n3, self.qi);
        let n_sides = self.plan.n_sides;
        let (jb, ob) = (batch.jb, batch.ob);
        let qoj = q * ob * jb;
        let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
        let stage = fb_core_gpu::scope!(trace, "trsm");
        fb_recipes::trsm(
            gpu,
            left,
            lower,
            OP_N,
            non_unit,
            qi,
            blas_extent("n_sides * n3 * ob * jb", n_sides * n3 * ob * jb)?,
            1.0,
            self.l_fac,
            qi,
            &mut part_mut(&mut self.r, 0, n_sides * n3 * qoj),
            qi,
        )?;
        if batch.coulomb {
            for t in self.ts.iter_mut().flatten() {
                fb_recipes::trsm(
                    gpu,
                    left,
                    lower,
                    OP_N,
                    non_unit,
                    qi,
                    blas_extent("2 * n3", 2 * n3)?,
                    1.0,
                    self.l_fac,
                    qi,
                    t,
                    qi,
                )?;
            }
        }
        stage.end([gpu.stream()])
    }

    /// Adds the batch's products into exchange's Gram matrix: `−(r_Sᵀ r_T
    /// + r_Tᵀ r_S)` a pair, `−2 r_Sᵀ r_S` on one side.
    pub(super) fn gram(&mut self, batch: &Batch) -> Status {
        let gpu = self.gpu;
        let (n3, n3i) = (self.n3, self.n3i);
        let qoj = self.q * batch.ob * batch.jb;
        let qoji = blas_extent("qoj", qoj)?;
        let stage = fb_core_gpu::scope!(trace, "Gram");
        let products: &[(usize, usize, f64)] = match self.plan.n_sides {
            1 => &[(0, 0, -2.0)],
            2 => &[(0, 1, -1.0), (1, 0, -1.0)],
            _ => &[(0, 1, -1.0), (1, 0, -1.0), (2, 3, -1.0), (3, 2, -1.0)],
        };
        for &(first, second, alpha) in products {
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                qoji,
                alpha,
                &part(&self.r, first * n3 * qoj, n3 * qoj),
                qoji,
                &part(&self.r, second * n3 * qoj, n3 * qoj),
                qoji,
                1.0,
                &mut self.gram,
                n3i,
            )?;
        }
        stage.end([gpu.stream()])
    }
}
