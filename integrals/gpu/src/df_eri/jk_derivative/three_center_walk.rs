//! Forms the gradient's three-center term at pairs of a left factor and a
//! store by the derivative J/K's walk, [`EriManager::three_center_walk`],
//! with its layout and its plan's question.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{LockId, ManagerId, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;

use super::blocks::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_pairs,
};
use crate::df_eri::gradient::{Carved, GpuRecords, ResidentScratch, records};
use crate::df_eri::layout::{Regions, scratch_layout_past};
use crate::df_eri::{EriDims, EriManager, GPU0};
use crate::stride;

/// The ERI buffer and its staging during [`EriManager::three_center_walk`]
/// at blocks of `lefts` left factors and `stores` stores and chunks of
/// `chunk` aux functions, factors of `k` columns, the largest aux atom `nb`
/// functions: the gather weights' region (the J/K call's first, written by
/// the build and left as it is); one aux atom's X and the cells of its
/// largest launch; the block's left factors transposed, `k lefts × n_ao`;
/// ones, `n_ao`, then the `k × k` identity; U, `X_k R` an orbital row at a
/// time on the chunk; V, `X_k L` each left factor on the chunk; the
/// block's stores transposed on the chunk's aux rows and Y, `S Rᵀ`; Z,
/// `S U`; and the rows h, `lefts × stores` an orbital row, a coordinate's
/// axis each. Pinned: a block's cells and the constants' host end.
struct WalkLayout {
    r: Regions,
    p: Regions,
    x: usize,
    cells: usize,
    lr: usize,
    consts: usize,
    u: usize,
    v: usize,
    st: usize,
    y: usize,
    z: usize,
    h: usize,
    h_cells: usize,
    h_consts: usize,
}

/// The layout at blocks of `lefts` left factors and `stores` stores and
/// chunks of `chunk` aux functions, factors of `k` columns, the largest aux
/// atom `nb` functions, the largest launch `cells` cells and a block's
/// cells `h_cells` bytes.
fn walk_layout(
    d: &EriDims,
    (k, lefts, stores, chunk): (usize, usize, usize, usize),
    (nb, cells, h_cells): (usize, usize, usize),
) -> WalkLayout {
    let (n, kk) = (d.n_ao, k * k);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    // The gather weights: the build wrote them, and they stay.
    let _ = r.add::<f64>(d.n_col);
    WalkLayout {
        x: r.add::<f64>(3 * n * n * nb),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        lr: r.add::<f64>(k * lefts * n),
        consts: r.add::<f64>(n + kk),
        u: r.add::<f64>(k * chunk * n),
        v: r.add::<f64>(k * chunk * lefts * n),
        st: r.add::<f64>(kk * chunk * stores),
        y: r.add::<f64>(k * chunk * stores * n),
        z: r.add::<f64>(k * n * stores),
        h: r.add::<f64>(3 * lefts * stores * n),
        h_cells: p.add::<u8>(h_cells),
        h_consts: p.add::<f64>(n + kk),
        r,
        p,
    }
}

/// One store's elements, `k² n_aux`, at a right factor of `len` elements
/// (`k` columns of `n_ao`); 1 for no column.
fn walk_store(d: &EriDims, len: usize) -> usize {
    let k = len / d.n_ao.max(1);
    (k * k * d.n_aux).max(1)
}

/// Whether [`EriManager::three_center_walk`] at blocks of `lefts` left
/// factors and `stores` stores and chunks of `chunk` aux functions, factors
/// of `k` columns, fits an ERI buffer of `buf` bytes and a pinned staging
/// of `pinned`, and every BLAS and kernel extent is an i32.
fn walk_fits(
    d: &EriDims,
    (k, sizes): (usize, (usize, usize, usize)),
    (buf, pinned): (usize, usize),
    (lefts, stores, chunk): (usize, usize, usize),
) -> bool {
    let (n, nb) = (d.n_ao, sizes.0);
    let l = walk_layout(d, (k, lefts, stores, chunk), sizes);
    let extents = [
        3 * n * n * nb,
        k * chunk * lefts * n,
        k * chunk * stores * n,
        k * n * stores,
        3 * lefts * stores * n,
    ];
    extents.iter().all(|&e| e <= i32::MAX as usize) && l.r.bytes() <= buf && l.p.bytes() <= pinned
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::three_center_walk`] at
    /// factors of `k` columns, one left factor and one store a block and the
    /// largest aux atom's functions a chunk, every shell pair of `dims`
    /// kept: what a plan that calls it hands [`Self::new`] as its `least`,
    /// so the ERI buffer and its staging hold a walk. Wider blocks take
    /// what the buffer holds past it.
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
    /// let least = |k| EriManager::three_center_walk_least(&dims, &aux, k);
    /// // X, `3 n_ao² n_aux` at oxygen's one aux atom, holds most of it.
    /// let x = 8 * 3 * dims.n_ao * dims.n_ao * dims.n_aux;
    /// assert!(x < least(5).0 && least(5).0 < least(6).0);
    /// ```
    #[must_use]
    pub fn three_center_walk_least(dims: &EriDims, aux: &BasisSet, k: usize) -> (usize, usize) {
        let sizes = block_sizes(aux, &Sizing::Plan(dims));
        let l = walk_layout(dims, (k, 1, 1, sizes.0), sizes);
        (l.r.bytes(), l.p.bytes())
    }

    /// The gradient's three-center term at every pair of a left factor and
    /// a store against one right factor, by the derivative J/K's walk:
    /// for each left factor `L_c` and store `S_s`,
    ///
    /// ```text
    /// A[c][x][s] = Σ_P Σ_mn ∂(mn|P)/∂x Γ^cs_P,mn,   Γ^cs_P,mn = Σ_ij S_s,P,ij L_c,mi R_nj
    /// ```
    ///
    /// for every nuclear coordinate `x = 3 A + k` of the molecule, into
    /// `into` on gpu0 at `c + n_c (s + n_s x)`, hartree/bohr:
    /// [`Self::three_center`]'s term at the store `S_s` between `L_c` and
    /// R at `s = ½` and no Coulomb pair, for every c and s at once.
    /// `factors` is `(lefts, R)` on gpu0, column-major, the left factors
    /// side by side, `n_ao × k n_c`, and R `n_ao × k`; `stores` are on gpu0,
    /// each `k² n_aux` with a pair of the factors' columns fastest, element
    /// `(P, i, j)` at `i + k (j + k P)`, i L's column and j R's. `scratch`,
    /// `held`, `dims` and `bases` are as for [`Self::jk_derivative`],
    /// whose records either call's scratch holds.
    ///
    /// **The walk.** `ssxeri3`'s block `X = (∇_k m n|P)` once an aux atom B
    /// (`docs/hessian.md`, "The passes"), whole on every orbital row, and
    /// from it, through `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on A] X_nm +
    /// [P on A] (X_mn + X_nm)`, each orbital row's
    ///
    /// ```text
    /// h_k[m] = Σ_(n, P ∈ B) X_k,mnP (Γ_P,mn + Γ_P,nm)
    ///        = Σ_i L_mi Σ_jP S_P,ij (X_k R)_m,jP + Σ_iP (X_k L)_m,iP Σ_j S_P,ij R_mj
    /// ```
    ///
    /// by gemms on gpu0 for every pair (c, s) of a block at once, then
    /// `−Σ_(m on A) h_k[m]` added into each atom A's coordinate k and
    /// `Σ_m h_k[m]` into B's. The aux atom is outermost, so X is formed
    /// once a walk; inside it, the widest square blocks of left factors and
    /// stores the ERI buffer holds at one aux function a chunk, then the
    /// widest chunk of the atom's aux functions beside them, h summed over
    /// the chunks. A chunk costs no flop, every gemm being linear in the
    /// aux functions; at `N_c × N_s` blocks the gemms' flops are about
    /// `2 k n_ao n_aux (3 n_ao N_s (N_c + n_c) + 3 n_c n_s + 4 k n_s N_c)` a
    /// walk, the U, V and the store side formed again a block. The
    /// sums are the gradient pass's up to the order of the adds.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// block of one left factor and one store fits the ERI buffer: raise
    /// `[eri] mem_per_gpu`, and make the manager with
    /// [`Self::three_center_walk_least`]. `Unsupported`, before anything is
    /// launched, for an orbital shell past g or an aux shell past l = 8
    /// ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the walk, step for step")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(dims.n_ao, factors.1.len())
            && eq!(factors.1.len() % dims.n_ao, 0)
            && le!(factors.1.len(), dims.n_ao * dims.n_ao),
        "R is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        lt!(0, factors.0.len()) && eq!(factors.0.len() % factors.1.len().max(1), 0),
        "the left factors are one or more of R's shape"
    )]
    #[debug_requires(
        lt!(0, stores.len()) && eq!(stores.len() % walk_store(dims, factors.1.len()), 0),
        "the stores are one or more of k² n_aux"
    )]
    #[debug_requires(
        eq!(
            into.len() * factors.1.len() * walk_store(dims, factors.1.len()),
            3 * bases.0.natoms() as usize * factors.0.len() * stores.len()
        ),
        "the term is n_c × n_s a coordinate"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::three_center_walk_least(dims, bases.1, factors.1.len() / dims.n_ao)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::three_center_walk_least(dims, bases.1, factors.1.len() / dims.n_ao)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn three_center_walk(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        factors: (Part<'_, f64>, Part<'_, f64>),
        stores: Part<'_, f64>,
        into: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = bases;
        let (lefts, right) = factors;
        let (n, q) = (d.n_ao, d.n_aux);
        let k = right.len() / n;
        let (nk, kk) = (n * k, k * k);
        let blk = kk * q;
        let (nc, ns) = (lefts.len() / nk, stores.len() / blk);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let gpus = held.all_gpus();

        // The records, as the derivative J/K forms them.
        let (lease, past, carved) =
            scratch.parts("three_center_walk", |c| matches!(c, Carved::Transform(_)));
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

        // The widest square block of left factors and stores at a chunk of
        // one aux function, then the widest chunk beside it.
        let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let fits = |lefts: usize, stores: usize, chunk: usize| {
            walk_fits(d, (k, sizes), room, (lefts, stores, chunk))
        };
        if !fits(1, 1, 1) {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no three-center walk of one left factor and one store fits \
                 the ERI buffer; raise it, and make the manager with \
                 EriManager::three_center_walk_least",
            ));
        }
        let side = widest_in(1, nc.max(ns), |b| fits(b.min(nc), b.min(ns), 1)).unwrap_or(1);
        let (cb, sb) = (side.min(nc), side.min(ns));
        let pb = widest_in(1, sizes.0, |p| fits(cb, sb, p)).unwrap_or(1);
        let l = walk_layout(d, (k, cb, sb, pb), sizes);

        let buf0 = &mut state[GPU0].buf;
        let mut tenant = |at: usize, len: usize| buf0.tenant(&l.r.span::<f64>(at, len));
        let mut x = tenant(l.x, 3 * n * n * sizes.0);
        let mut lr = tenant(l.lr, k * cb * n);
        let mut consts = tenant(l.consts, n + kk);
        let mut u = tenant(l.u, k * pb * n);
        let mut v = tenant(l.v, k * pb * cb * n);
        let mut st = tenant(l.st, kk * pb * sb);
        let mut y = tenant(l.y, k * pb * sb * n);
        let mut z = tenant(l.z, k * n * sb);
        let mut h = tenant(l.h, 3 * cb * sb * n);
        let mut cells_dev = buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
        let gpu: &GpuResources = &*gpus[GPU0];
        let gs = &mut state[GPU0];
        let (ring, pinned) = (&gs.ring[0], &mut gs.pinned);
        // In range: `walk_fits` held every extent to an i32.
        let (ni, ki) = (blas_extent("n", n)?, blas_extent("k", k)?);

        // Ones, then the k × k identity, up behind the caller's work.
        {
            let mut c = pinned.tenant(&l.p.span::<f64>(l.h_consts, n + kk));
            c.fill(0.0);
            c[..n].fill(1.0);
            for i in 0..k {
                c[n + i + k * i] = 1.0;
            }
            ring.fork_from(gpu.stream())?;
            drop(ring_wait!(ring.stream().upload(&mut consts, c)?)?);
            ring.record_join()?;
            ring.join_into(gpu.stream())?;
        }
        let ones = part(&consts, 0, n);
        let eye = part(&consts, n, kk);
        // Each block's sums land in the caller's term, a coordinate at a
        // time, over every aux atom.
        gpu.stream().zero(into)?;

        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        for (b, (shells, funcs)) in blocks.iter().enumerate() {
            if funcs.is_empty() {
                continue;
            }
            let (p0, nb) = (funcs.start, funcs.len());
            let nbi = blas_extent("nb", nb)?;
            // X, once an aux atom.
            derivative_block(
                gpu,
                ring,
                (d, aux, &kept, &bra_recs),
                (bra, aux_dev, aux_rec, aux_sph),
                (shells, funcs, 0..n, false),
                (pinned, &l.p, l.h_cells),
                &mut cells_dev,
                &mut x,
            )?;
            for columns in chunk_ranges(0..nc, cb) {
                let (c0, kc) = (columns.start, columns.len());
                let kci = blas_extent("kc", kc)?;
                // Lr, the block's left factors transposed: L_c,mi at
                // i + k (c + kc m).
                let lb = part(&lefts, nk * c0, nk * kc);
                fb_recipes::transpose(gpu, (n, k * kc, 1), &lb, &mut lr)?;
                for slice in chunk_ranges(0..ns, sb) {
                    let (s0, ks) = (slice.start, slice.len());
                    let (ksi, cs) = (blas_extent("ks", ks)?, kc * ks);
                    // The atom's aux functions a chunk at a time, h summed
                    // over the chunks: every gemm below is linear in them.
                    for cut in chunk_ranges(0..nb, pb) {
                        let (q0, pq) = (cut.start, cut.len());
                        let (kpq, kpqi) = (k * pq, blas_extent("k * pq", k * pq)?);
                        let pqi = blas_extent("pq", pq)?;
                        let at = p0 + q0;
                        let beta = if q0 == 0 { 0.0 } else { 1.0 };
                        // Each store's chunk transposed, S_P,ij at j + k (i +
                        // k P), then Y_s = S Rᵀ, Σ_j S_P,ij R_mj at (i + k P)
                        // + k pq (s + ks m).
                        for sl in 0..ks {
                            let from = part(&stores, blk * (s0 + sl) + kk * at, kk * pq);
                            let kk_64 = stride("kk", kk)?;
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_N,
                                ki,
                                ki,
                                ki,
                                1.0,
                                &from,
                                ki,
                                kk_64,
                                &eye,
                                ki,
                                0,
                                0.0,
                                &mut part_mut(&mut st, kk * pq * sl, kk * pq),
                                ki,
                                kk_64,
                                pqi,
                            )?;
                            gpu.gemm(
                                OP_T,
                                OP_T,
                                kpqi,
                                ni,
                                ki,
                                1.0,
                                &part(&st, kk * pq * sl, kk * pq),
                                ki,
                                &right,
                                ni,
                                0.0,
                                &mut part_mut(&mut y, kpq * sl, kpq * (ks * n - sl)),
                                blas_extent("k * pq * ks", k * pq * ks)?,
                            )?;
                        }
                        for axis in 0..3 {
                            // X_k on the chunk's aux rows: P + nb (n + n_ao m).
                            let xk = part(&x, axis * n * n * nb + q0, n * n * nb - q0);
                            let mut ha = part_mut(&mut h, axis * cs * n, cs * n);
                            // U = X_k R: Σ_n X_k,mnP R_nj at (j + k P) + k pq m.
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_T,
                                ki,
                                pqi,
                                ni,
                                1.0,
                                &right,
                                ni,
                                0,
                                &xk,
                                nbi,
                                stride("nb * n", nb * n)?,
                                0.0,
                                &mut u,
                                ki,
                                stride("kpq", kpq)?,
                                ni,
                            )?;
                            // Z_s = S_s U: Σ_jP S_P,ij U_m,jP at i + k (m + n s).
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                ki,
                                ni,
                                kpqi,
                                1.0,
                                &part(&stores, blk * s0 + kk * at, blk * (ks - 1) + kk * pq),
                                ki,
                                stride("blk", blk)?,
                                &u,
                                kpqi,
                                0,
                                0.0,
                                &mut z,
                                ki,
                                stride("k * n", k * n)?,
                                ksi,
                            )?;
                            // h_m (+)= Lrᵀ Z_m: the first half, (c, s) at
                            // c + kc (s + ks m).
                            let cs_64 = stride("cs", cs)?;
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_N,
                                kci,
                                ksi,
                                ki,
                                1.0,
                                &lr,
                                ki,
                                stride("k * kc", k * kc)?,
                                &z,
                                blas_extent("k * n", k * n)?,
                                stride("k", k)?,
                                beta,
                                &mut ha,
                                kci,
                                cs_64,
                                ni,
                            )?;
                            // V = X_k L_c, Σ_n X_k,mnP L_c,ni at (i + k P) +
                            // k pq (c + kc m), then h_m += V_mᵀ Y_m.
                            for cl in 0..kc {
                                gpu.gemm_strided_batched(
                                    OP_T,
                                    OP_T,
                                    ki,
                                    pqi,
                                    ni,
                                    1.0,
                                    &part(&lefts, nk * (c0 + cl), nk),
                                    ni,
                                    0,
                                    &xk,
                                    nbi,
                                    stride("nb * n", nb * n)?,
                                    0.0,
                                    &mut part_mut(&mut v, kpq * cl, kpq * (kc * n - cl)),
                                    ki,
                                    stride("kpq * kc", kpq * kc)?,
                                    ni,
                                )?;
                            }
                            gpu.gemm_strided_batched(
                                OP_T,
                                OP_N,
                                kci,
                                ksi,
                                kpqi,
                                1.0,
                                &v,
                                kpqi,
                                stride("kpq * kc", kpq * kc)?,
                                &y,
                                kpqi,
                                stride("kpq * ks", kpq * ks)?,
                                1.0,
                                &mut ha,
                                kci,
                                cs_64,
                                ni,
                            )?;
                        }
                    }
                    // [P on B]: Σ_m h into B's coordinate; [m on A]:
                    // −Σ_(m on A) h into each A's; each store's column of
                    // the block, (c, s) at c + n_c (s + n_s x).
                    let rows = std::iter::once((b, 1.0, 0..n)).chain(
                        orbital
                            .iter()
                            .cloned()
                            .enumerate()
                            .map(|(a, r)| (a, -1.0, r)),
                    );
                    for (atom, sign, rows) in rows {
                        if rows.is_empty() {
                            continue;
                        }
                        let ri = blas_extent("rows.len()", rows.len())?;
                        for axis in 0..3 {
                            let at = c0 + nc * (s0 + ns * (3 * atom + axis));
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                kci,
                                1,
                                ri,
                                sign,
                                &part(&h, cs * (axis * n + rows.start), cs * rows.len()),
                                blas_extent("cs", cs)?,
                                stride("kc", kc)?,
                                &part(&ones, 0, rows.len()),
                                ri,
                                0,
                                1.0,
                                &mut part_mut(into, at, nc * (ks - 1) + kc),
                                blas_extent("nc", nc)?,
                                stride("nc", nc)?,
                                ksi,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
