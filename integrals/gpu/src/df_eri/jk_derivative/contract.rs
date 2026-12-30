//! Contracts one aux block's X into a run's derivative J/K terms.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::DeviceTenant;
use fb_core_gpu::device::{GpuResources, OP_N, OP_T, Part, PartMut, blas_extent, part, part_mut};

#[cfg(doc)]
use super::blocks::walk_blocks;
use crate::df_eri::EriDims;
#[cfg(doc)]
use crate::df_eri::EriManager;

/// The run a block's X is contracted for.
pub(super) struct RunAtoms<'a> {
    pub(super) d: &'a EriDims,
    /// Each atom's orbital functions.
    pub(super) orbital: &'a [Range<usize>],
    /// The run's atoms.
    pub(super) run: &'a Range<usize>,
    /// The largest aux atom's functions, which the packed rows' room
    /// holds.
    pub(super) nb_max: usize,
}

/// One aux block of a run's walk ([`walk_blocks`]) and the rows its X
/// holds.
pub(super) struct BlockRows<'a> {
    /// The block's atom when it is in the run, which reads the block
    /// whole.
    pub(super) own: Option<usize>,
    /// The block's aux functions.
    pub(super) funcs: &'a Range<usize>,
    /// X's first orbital row: 0 of a run atom's block, the run's first of
    /// a block outside it.
    pub(super) r0: usize,
    /// X's orbital rows: every row of a run atom's block, the run's alone
    /// of a block outside it.
    pub(super) n_row: usize,
}

/// What a block's contraction reads at one left factor.
pub(super) struct Factor<'a> {
    /// The block's X.
    pub(super) x: &'a DeviceTenant<f64>,
    /// R's fitted pairs `c_R`, `n_aux × o n_ao` at `P + n_aux (j + o n)`;
    /// with R folded in, `c_R R`, `n_aux × o k` at `P + n_aux (i + o j)`.
    pub(super) cf: &'a DeviceTenant<f64>,
    /// The left factor, `n_ao × o`.
    pub(super) c: Part<'a, f64>,
    /// The left factor's columns.
    pub(super) o: usize,
    /// K's right side's width: `n_ao` for K's own `n_ao²` slabs, or R's
    /// `k` with R folded in.
    pub(super) nr: usize,
}

/// A block's scratch: the layout's regions of these names.
pub(super) struct BlockScratch {
    pub(super) e: DeviceTenant<f64>,
    pub(super) zb: DeviceTenant<f64>,
    pub(super) zv: DeviceTenant<f64>,
    pub(super) za: DeviceTenant<f64>,
    pub(super) cfb: DeviceTenant<f64>,
    pub(super) fm: DeviceTenant<f64>,
}

/// The half `Σ_P d_P ([P on A] X − [m on A] X)` of `T^x d`: the fitted
/// `d` it reads and J's half it adds into, `n_ao²` a coordinate.
pub(super) struct Coulomb<'a> {
    pub(super) dv: Part<'a, f64>,
    pub(super) jh: PartMut<'a, f64>,
}

/// `u^x`'s rows: the density D they read and the rows of `g` they add
/// into, `n_aux` a coordinate.
pub(super) struct FitRows<'a> {
    pub(super) dm: Part<'a, f64>,
    pub(super) g: PartMut<'a, f64>,
}

/// What a block's contraction adds into.
pub(super) struct Terms<'a> {
    /// K's `Σ_j T^x_Lj c_Rjᵀ`, every run coordinate's slab: `n_ao²`, or
    /// with R folded in `n_ao × k`, `K R`, coordinate `xl` at `n_ao k xl`.
    pub(super) kh: PartMut<'a, f64>,
    /// J's half, where the call wants it.
    pub(super) coulomb: Option<Coulomb<'a>>,
    /// `u^x`'s rows, where the call wants them.
    pub(super) fit: Option<FitRows<'a>>,
}

/// What one aux block's X adds to a run's terms at one left factor.
///
/// Through `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on A] X_nm + [P on A] (X_mn
/// + X_nm)`: K's `Σ_j T^x_Lj c_Rjᵀ` into `terms.kh`; with `terms.coulomb`,
/// the half `Σ_P d_P ([P on A] X − [m on A] X)` of `T^x d`; with
/// `terms.fit`, `u^x`'s rows. A block of an atom in the run reads the
/// block whole, a block outside it the run's rows alone
/// ([`walk_blocks`]).
///
/// With R folded in ([`EriManager::jk_derivative_first_order`]), every
/// term is the same gemm with `k` columns where it had `n_ao`. J's half
/// stays `n_ao²` a coordinate.
pub(super) fn contract_block(
    gpu: &GpuResources,
    run: &RunAtoms<'_>,
    block: &BlockRows<'_>,
    reads: &Factor<'_>,
    scratch: &mut BlockScratch,
    terms: &mut Terms<'_>,
) -> Status {
    let (n, q) = (run.d.n_ao, run.d.n_aux);
    let (o, nr) = (reads.o, reads.nr);
    let (p0, nb) = (block.funcs.start, block.funcs.len());
    let onr = o * nr;
    let c = Contraction {
        gpu,
        run,
        block,
        reads,
        n,
        q,
        n2: n * n,
        no: n * o,
        nnr: n * nr,
        onr,
        ni: blas_extent("n", n)?,
        qi: blas_extent("q", q)?,
        n2i: blas_extent("n2", n * n)?,
        oi: blas_extent("o", o)?,
        nri: blas_extent("nr", nr)?,
        p0,
        nb,
        nbi: blas_extent("nb", nb)?,
        cb: part(reads.cf, p0, q * onr - p0),
    };
    if let Some(block_atom) = block.own {
        c.z_rows(scratch)?;
        for k in 0..3 {
            c.own_axis(block_atom, k, scratch, terms)?;
        }
    }
    c.row_terms(scratch, terms)?;
    c.column_terms(scratch, terms)
}

/// One block's contraction: what it reads, and its extents as counts and
/// as BLAS extents.
struct Contraction<'a> {
    gpu: &'a GpuResources,
    run: &'a RunAtoms<'a>,
    block: &'a BlockRows<'a>,
    reads: &'a Factor<'a>,
    n: usize,
    q: usize,
    n2: usize,
    no: usize,
    nnr: usize,
    onr: usize,
    ni: i32,
    qi: i32,
    n2i: i32,
    oi: i32,
    nri: i32,
    /// The block's first aux function.
    p0: usize,
    nb: usize,
    nbi: i32,
    /// The block's rows of the fitted pairs.
    cb: Part<'a, f64>,
}

/// One chunk of a block's aux functions: its first within the block and
/// its count.
struct Chunk {
    c0: usize,
    nc: usize,
    nci: i32,
}

impl Contraction<'_> {
    /// `Zb_P,ln = Σ_i c_P,in C_li` at `p + nb (l + n n')`, and Zv the same
    /// at `l + n (p + nb n')`.
    fn z_rows(&self, scratch: &mut BlockScratch) -> Status {
        let (gpu, c) = (self.gpu, &self.reads.c);
        let (ni, qi, oi, nbi, nri) = (self.ni, self.qi, self.oi, self.nbi, self.nri);
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            nbi,
            ni,
            oi,
            1.0,
            &self.cb,
            qi,
            i64::from(qi) * i64::from(oi),
            c,
            ni,
            0,
            0.0,
            &mut scratch.zb,
            nbi,
            i64::from(nbi) * i64::from(ni),
            nri,
        )?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            ni,
            nbi,
            oi,
            1.0,
            c,
            ni,
            0,
            &self.cb,
            qi,
            i64::from(qi) * i64::from(oi),
            0.0,
            &mut scratch.zv,
            ni,
            i64::from(ni) * i64::from(nbi),
            nri,
        )
    }

    /// `[P on A]` at axis `k`: the block's own atom `block_atom`, in the
    /// run, over X[k] and its transpose E.
    fn own_axis(
        &self,
        block_atom: usize,
        k: usize,
        scratch: &mut BlockScratch,
        terms: &mut Terms<'_>,
    ) -> Status {
        let (gpu, x) = (self.gpu, self.reads.x);
        let (n, q, n2, nnr) = (self.n, self.q, self.n2, self.nnr);
        let (ni, n2i, nri) = (self.ni, self.n2i, self.nri);
        let (p0, nb, nbi) = (self.p0, self.nb, self.nbi);
        let xk = part(x, k * n2 * nb, n2 * nb);
        // E, X[k] transposed: at r + n c + n² p it is
        // X[k][c][r][p], the derivative on the column's centre.
        fb_recipes::transpose(
            gpu,
            (nb, n2, 1),
            &xk,
            &mut part_mut(&mut scratch.e, 0, n2 * nb),
        )?;
        let ek = part(&scratch.e, 0, n2 * nb);
        let xl = 3 * (block_atom - self.run.run.start) + k;
        let (at, atk) = (xl * n2, xl * nnr);
        if let Some(Coulomb { dv, jh }) = terms.coulomb.as_mut() {
            gpu.gemv(
                OP_T,
                nbi,
                n2i,
                1.0,
                &xk,
                nbi,
                &part(&*dv, p0, nb),
                1.0,
                &mut part_mut(&mut *jh, at, n2),
            )?;
        }
        if let Some(FitRows { dm, g }) = terms.fit.as_mut() {
            gpu.gemv(
                OP_N,
                nbi,
                n2i,
                2.0,
                &xk,
                nbi,
                &*dm,
                1.0,
                &mut part_mut(&mut *g, p0 + q * xl, nb),
            )?;
        }
        let nbi_ni = blas_extent("nb * n", nb * n)?;
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            nri,
            nbi_ni,
            1.0,
            &xk,
            nbi_ni,
            &scratch.zb,
            nbi_ni,
            1.0,
            &mut part_mut(&mut terms.kh, atk, nnr),
            ni,
        )?;
        let ni_nbi = blas_extent("n * nb", n * nb)?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            nri,
            ni_nbi,
            1.0,
            &ek,
            ni,
            &scratch.zv,
            ni_nbi,
            1.0,
            &mut part_mut(&mut terms.kh, atk, nnr),
            ni,
        )
    }

    /// `[m on A]`: every run atom's orbital rows of X, the block's
    /// functions `nc` at a time, at most the largest atom's, which the
    /// packed rows' room holds: B's rows of c packed, at `p + nc (i + o
    /// n')`, then each axis's and run atom's terms.
    fn row_terms(&self, scratch: &mut BlockScratch, terms: &mut Terms<'_>) -> Status {
        for cut in chunk_ranges(0..self.nb, self.run.nb_max) {
            let (c0, nc) = (cut.start, cut.len());
            let chunk = Chunk {
                c0,
                nc,
                nci: blas_extent("nc", nc)?,
            };
            let cc = part(
                self.reads.cf,
                self.p0 + c0,
                self.q * self.onr - self.p0 - c0,
            );
            let onri = blas_extent("onr", self.onr)?;
            self.gpu.stream().copy_2d(
                &mut scratch.cfb,
                chunk.nci,
                &cc,
                self.qi,
                chunk.nci,
                onri,
            )?;
            for k in 0..3 {
                for a in self.run.run.clone() {
                    self.row_term(&chunk, k, a, scratch, terms)?;
                }
            }
        }
        Ok(())
    }

    /// `[m on A]` at axis `k` and run atom `a` on one chunk of the block's
    /// functions: J's and `u^x`'s over A's rows of X, and K's through
    /// `Y_m,(P,i) = Σ_l X_ml,P C_li` at `p + nc (i + o (m − m0))`, then
    /// `−Σ_(P,i) Y c_P,in` against the chunk's packed rows of c.
    fn row_term(
        &self,
        chunk: &Chunk,
        k: usize,
        a: usize,
        scratch: &mut BlockScratch,
        terms: &mut Terms<'_>,
    ) -> Status {
        let (gpu, x, c) = (self.gpu, self.reads.x, &self.reads.c);
        let (n, q, n2, nnr, o) = (self.n, self.q, self.n2, self.nnr, self.reads.o);
        let (ni, oi, nri) = (self.ni, self.oi, self.nri);
        let (p0, nb, nbi) = (self.p0, self.nb, self.nbi);
        let (c0, nc, nci) = (chunk.c0, chunk.nc, chunk.nci);
        let ma = &self.run.orbital[a];
        let w = ma.len();
        if w == 0 {
            return Ok(());
        }
        let (m0, wi) = (ma.start, blas_extent("w", w)?);
        let xl = 3 * (a - self.run.run.start) + k;
        let (at, atk) = (xl * n2, xl * nnr);
        let at_x = nb * (k * self.block.n_row * n + n * (m0 - self.block.r0)) + c0;
        let xa = part(x, at_x, nb * n * w - c0);
        if let Some(Coulomb { dv, jh }) = terms.coulomb.as_mut() {
            let ni_wi = blas_extent("n * w", n * w)?;
            gpu.gemv(
                OP_T,
                nci,
                ni_wi,
                -1.0,
                &xa,
                nbi,
                &part(&*dv, p0 + c0, nc),
                1.0,
                &mut part_mut(&mut *jh, at + n * m0, n * w),
            )?;
        }
        if let Some(FitRows { dm, g }) = terms.fit.as_mut() {
            gpu.gemv(
                OP_N,
                nci,
                blas_extent("n * w", n * w)?,
                -2.0,
                &xa,
                nbi,
                &part(&*dm, n * m0, n * w),
                1.0,
                &mut part_mut(&mut *g, p0 + c0 + q * xl, nc),
            )?;
        }
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            nci,
            oi,
            ni,
            1.0,
            &xa,
            nbi,
            i64::from(nbi) * i64::from(ni),
            c,
            ni,
            0,
            0.0,
            &mut scratch.fm,
            nci,
            i64::from(nci) * i64::from(oi),
            wi,
        )?;
        let nci_oi = blas_extent("nc * o", nc * o)?;
        gpu.gemm(
            OP_T,
            OP_N,
            wi,
            nri,
            nci_oi,
            -1.0,
            &part(&scratch.fm, 0, nc * o * w),
            nci_oi,
            &scratch.cfb,
            nci_oi,
            1.0,
            &mut part_mut(&mut terms.kh, atk + m0, nnr - m0),
            ni,
        )
    }

    /// `[l on A]`: every run atom's K term over l on A alone,
    /// `−Σ_(l on A, P) X_lm,P Z_P,ln`, by one gemm of contraction `w nb`:
    /// `Za_(l,P),n = Σ_i C_li c_P,in` over A's rows l, at `(l − m0) + w (p
    /// + nb n')`, once for the three k, and X[k]'s rows on A transposed
    /// into E, at `m + n ((l − m0) + w p)`.
    fn column_terms(&self, scratch: &mut BlockScratch, terms: &mut Terms<'_>) -> Status {
        let (gpu, x, c) = (self.gpu, self.reads.x, &self.reads.c);
        let (n, nnr, nr) = (self.n, self.nnr, self.reads.nr);
        let (ni, qi, oi, nri) = (self.ni, self.qi, self.oi, self.nri);
        let (nb, nbi) = (self.nb, self.nbi);
        let (r0, n_row) = (self.block.r0, self.block.n_row);
        for a in self.run.run.clone() {
            let ma = &self.run.orbital[a];
            let w = ma.len();
            if w == 0 {
                continue;
            }
            let (m0, wi) = (ma.start, blas_extent("w", w)?);
            let wb = blas_extent("w * nb", w * nb)?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                wi,
                nbi,
                oi,
                1.0,
                &part(c, m0, self.no - m0),
                ni,
                0,
                &self.cb,
                qi,
                i64::from(qi) * i64::from(oi),
                0.0,
                &mut scratch.za,
                wi,
                i64::from(wb),
                nri,
            )?;
            for k in 0..3 {
                let atk = (3 * (a - self.run.run.start) + k) * nnr;
                let xa = part(x, nb * (k * n_row * n + n * (m0 - r0)), nb * n * w);
                fb_recipes::transpose(
                    gpu,
                    (nb, n * w, 1),
                    &xa,
                    &mut part_mut(&mut scratch.e, 0, n * w * nb),
                )?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    nri,
                    wb,
                    -1.0,
                    &part(&scratch.e, 0, n * w * nb),
                    ni,
                    &part(&scratch.za, 0, w * nb * nr),
                    wb,
                    1.0,
                    &mut part_mut(&mut terms.kh, atk, nnr),
                    ni,
                )?;
            }
        }
        Ok(())
    }
}
