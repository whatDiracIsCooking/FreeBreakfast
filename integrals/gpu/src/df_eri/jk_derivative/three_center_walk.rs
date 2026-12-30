//! Forms the gradient's three-center term at pairs of a left factor and a
//! store by the derivative J/K's walk, [`EriManager::three_center_walk`],
//! with its layout and its plan's question.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, LockId, ManagerId, PinnedBuf, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, OP_N, OP_T, Part, blas_extent, part,
    part_mut,
};
use fb_core_gpu::flow::Held;

use super::blocks::{
    BlockSizes, CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block,
    kept_pairs, walk_records,
};
use crate::df_eri::gradient::{Bases, ResidentScratch};
use crate::df_eri::layout::Regions;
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

/// The widths [`EriManager::three_center_walk`] is laid out at.
#[derive(Clone, Copy)]
struct Widths {
    /// The factors' columns.
    k: usize,
    /// The left factors a block.
    lefts: usize,
    /// The stores a block.
    stores: usize,
    /// The aux functions a chunk.
    chunk: usize,
}

/// The layout at the widths `w`, the largest aux atom `sizes.nb`
/// functions, the largest launch `sizes.cells` cells and a block's cells
/// `sizes.h_cells` bytes.
fn walk_layout(d: &EriDims, w: Widths, sizes: BlockSizes) -> WalkLayout {
    let (k, lefts, stores, chunk) = (w.k, w.lefts, w.stores, w.chunk);
    let (n, kk) = (d.n_ao, k * k);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    // The gather weights: the build wrote them, and they stay.
    let _ = r.add::<f64>(d.n_col);
    WalkLayout {
        x: r.add::<f64>(3 * n * n * sizes.nb),
        cells: r.add::<i32>(CELL_FIELDS * sizes.cells),
        lr: r.add::<f64>(k * lefts * n),
        consts: r.add::<f64>(n + kk),
        u: r.add::<f64>(k * chunk * n),
        v: r.add::<f64>(k * chunk * lefts * n),
        st: r.add::<f64>(kk * chunk * stores),
        y: r.add::<f64>(k * chunk * stores * n),
        z: r.add::<f64>(k * n * stores),
        h: r.add::<f64>(3 * lefts * stores * n),
        h_cells: p.add::<u8>(sizes.h_cells),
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

/// Whether [`EriManager::three_center_walk`] at the widths `w` fits an ERI
/// buffer of `buf` bytes and a pinned staging of `pinned`, and every BLAS
/// and kernel extent is an i32.
fn walk_fits(d: &EriDims, w: Widths, sizes: BlockSizes, buf: usize, pinned: usize) -> bool {
    let (k, lefts, stores, chunk) = (w.k, w.lefts, w.stores, w.chunk);
    let (n, nb) = (d.n_ao, sizes.nb);
    let l = walk_layout(d, w, sizes);
    let extents = [
        3 * n * n * nb,
        k * chunk * lefts * n,
        k * chunk * stores * n,
        k * n * stores,
        3 * lefts * stores * n,
    ];
    extents.iter().all(|&e| e <= i32::MAX as usize) && l.r.bytes() <= buf && l.p.bytes() <= pinned
}

/// The widths of a walk over `nc` left factors and `ns` stores of `k`
/// columns: the widest square block of left factors and stores at a chunk
/// of one aux function, then the widest chunk beside it, in an ERI buffer
/// of `buf` bytes and a pinned staging of `pinned`; `Unsupported` when no
/// block of one of each fits.
fn widest(
    d: &EriDims,
    k: usize,
    nc: usize,
    ns: usize,
    sizes: BlockSizes,
    buf: usize,
    pinned: usize,
) -> Result<Widths> {
    let at = |lefts: usize, stores: usize, chunk: usize| Widths {
        k,
        lefts,
        stores,
        chunk,
    };
    let fits = |w: Widths| walk_fits(d, w, sizes, buf, pinned);
    if !fits(at(1, 1, 1)) {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no three-center walk of one left factor and one store fits \
             the ERI buffer; raise it, and make the manager with \
             EriManager::three_center_walk_least",
        ));
    }
    let side = widest_in(1, nc.max(ns), |b| fits(at(b.min(nc), b.min(ns), 1))).unwrap_or(1);
    let (cb, sb) = (side.min(nc), side.min(ns));
    let pb = widest_in(1, sizes.nb, |p| fits(at(cb, sb, p))).unwrap_or(1);
    Ok(at(cb, sb, pb))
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
        let sizes = BlockSizes::from(block_sizes(aux, &Sizing::Plan(dims)));
        let one = Widths {
            k,
            lefts: 1,
            stores: 1,
            chunk: sizes.nb,
        };
        let l = walk_layout(dims, one, sizes);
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
        reason = "its callers are outside this file group"
    )]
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
            3 * bases.basis.natoms() as usize * factors.0.len() * stores.len()
        ),
        "the term is n_c × n_s a coordinate"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::three_center_walk_least(dims, bases.aux, factors.1.len() / dims.n_ao)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::three_center_walk_least(dims, bases.aux, factors.1.len() / dims.n_ao)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn three_center_walk(
        &self,
        dims: &EriDims,
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        factors: (Part<'_, f64>, Part<'_, f64>),
        stores: Part<'_, f64>,
        into: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let Bases { basis, aux } = bases;
        let (lefts, right) = factors;
        let (n, q) = (d.n_ao, d.n_aux);
        let k = right.len() / n;
        let (nc, ns) = (lefts.len() / (n * k), stores.len() / (k * k * q));
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let gpus = held.all_gpus();

        // The records, as the derivative J/K forms them.
        let recs = walk_records(
            "three_center_walk",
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
        let gs = &mut state[GPU0];
        let w = widest(d, k, nc, ns, sizes, gs.buf.len(), gs.pinned.len())?;
        let l = walk_layout(d, w, sizes);
        let mut rooms = Rooms::carve(&mut gs.buf, &l, n, w, sizes);
        let gpu: &GpuResources = &*gpus[GPU0];
        let (ring, pinned) = (&gs.ring[0], &mut gs.pinned);
        // In range: `walk_fits` held every extent to an i32.
        let (ni, ki) = (blas_extent("n", n)?, blas_extent("k", k)?);
        let walk = Walk {
            gpu,
            lefts,
            right,
            stores,
            n,
            q,
            nc,
            ns,
            ni,
            ki,
            w,
        };
        walk.constants(ring, pinned, &l, &mut rooms.consts)?;
        // Each block's sums land in the caller's term, a coordinate at a
        // time, over every aux atom.
        gpu.stream().zero(into)?;

        let blocks = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        for (b, (shells, funcs)) in blocks.iter().enumerate() {
            if funcs.is_empty() {
                continue;
            }
            let atom = AuxAtom {
                b,
                p0: funcs.start,
                nb: funcs.len(),
                nbi: blas_extent("nb", funcs.len())?,
            };
            // X, once an aux atom.
            derivative_block(
                gpu,
                ring,
                (d, aux, &kept, &bra_recs),
                (&recs.bra, &recs.aux_dev, &recs.aux_rec, &recs.aux_sph),
                (shells, funcs, 0..n, false),
                (pinned, &l.p, l.h_cells),
                &mut rooms.cells_dev,
                &mut rooms.x,
            )?;
            walk.atom(&atom, &orbital, &mut rooms, into)?;
        }
        Ok(())
    }
}

/// gpu0's tenants of a walk's regions, [`WalkLayout`]'s of the same names.
struct Rooms {
    x: DeviceTenant<f64>,
    lr: DeviceTenant<f64>,
    consts: DeviceTenant<f64>,
    u: DeviceTenant<f64>,
    v: DeviceTenant<f64>,
    st: DeviceTenant<f64>,
    y: DeviceTenant<f64>,
    z: DeviceTenant<f64>,
    h: DeviceTenant<f64>,
    cells_dev: DeviceTenant<i32>,
}

impl Rooms {
    /// The tenants of `l`'s regions in `buf`, gpu0's ERI buffer, at the
    /// widths `w` and the block sizes `sizes` the layout was made at.
    fn carve(
        buf: &mut DeviceBuf<u8>,
        l: &WalkLayout,
        n: usize,
        w: Widths,
        sizes: BlockSizes,
    ) -> Self {
        let (k, cb, sb, pb) = (w.k, w.lefts, w.stores, w.chunk);
        let kk = k * k;
        let mut tenant = |at: usize, len: usize| buf.tenant(&l.r.span::<f64>(at, len));
        let x = tenant(l.x, 3 * n * n * sizes.nb);
        let lr = tenant(l.lr, k * cb * n);
        let consts = tenant(l.consts, n + kk);
        let u = tenant(l.u, k * pb * n);
        let v = tenant(l.v, k * pb * cb * n);
        let st = tenant(l.st, kk * pb * sb);
        let y = tenant(l.y, k * pb * sb * n);
        let z = tenant(l.z, k * n * sb);
        let h = tenant(l.h, 3 * cb * sb * n);
        let cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.cells));
        Self {
            x,
            lr,
            consts,
            u,
            v,
            st,
            y,
            z,
            h,
            cells_dev,
        }
    }
}

/// One aux atom of the walk: its index, its first function and its
/// functions, as a count and as a BLAS extent.
struct AuxAtom {
    b: usize,
    p0: usize,
    nb: usize,
    nbi: i32,
}

/// One block of left factors against one block of stores: each block's
/// first and its count, as a count and as a BLAS extent.
struct Pair {
    c0: usize,
    kc: usize,
    kci: i32,
    s0: usize,
    ks: usize,
    ksi: i32,
}

/// One chunk of an aux atom's functions: its first within the atom and
/// among every aux function, its count, and `k` times the count.
struct Chunk {
    q0: usize,
    at: usize,
    pq: usize,
    pqi: i32,
    kpq: usize,
    kpqi: i32,
}

/// What every stage of one walk reads: gpu0, the factors and the stores,
/// their counts and the widths the walk was laid out at.
struct Walk<'a> {
    gpu: &'a GpuResources,
    lefts: Part<'a, f64>,
    right: Part<'a, f64>,
    stores: Part<'a, f64>,
    n: usize,
    q: usize,
    nc: usize,
    ns: usize,
    ni: i32,
    ki: i32,
    w: Widths,
}

impl Walk<'_> {
    /// Ones, then the `k × k` identity, into `consts`: staged in `pinned`
    /// and up on `ring`'s stream behind the caller's work.
    fn constants(
        &self,
        ring: &ForkStream,
        pinned: &mut PinnedBuf<u8>,
        l: &WalkLayout,
        consts: &mut DeviceTenant<f64>,
    ) -> Status {
        let (n, k) = (self.n, self.w.k);
        let mut c = pinned.tenant(&l.p.span::<f64>(l.h_consts, n + k * k));
        c.fill(0.0);
        c[..n].fill(1.0);
        for i in 0..k {
            c[n + i + k * i] = 1.0;
        }
        ring.fork_from(self.gpu.stream())?;
        drop(ring_wait!(ring.stream().upload(consts, c)?)?);
        ring.record_join()?;
        ring.join_into(self.gpu.stream())
    }

    /// One aux atom's X into the caller's term: every block of left
    /// factors against every block of stores, the atom's functions a chunk
    /// at a time.
    fn atom(
        &self,
        atom: &AuxAtom,
        orbital: &[Range<usize>],
        rooms: &mut Rooms,
        into: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (n, k) = (self.n, self.w.k);
        let nk = n * k;
        for columns in chunk_ranges(0..self.nc, self.w.lefts) {
            let (c0, kc) = (columns.start, columns.len());
            let kci = blas_extent("kc", kc)?;
            // Lr, the block's left factors transposed: L_c,mi at
            // i + k (c + kc m).
            let lb = part(&self.lefts, nk * c0, nk * kc);
            fb_recipes::transpose(self.gpu, (n, k * kc, 1), &lb, &mut rooms.lr)?;
            for slice in chunk_ranges(0..self.ns, self.w.stores) {
                let (s0, ks) = (slice.start, slice.len());
                let ksi = blas_extent("ks", ks)?;
                let pair = Pair {
                    c0,
                    kc,
                    kci,
                    s0,
                    ks,
                    ksi,
                };
                // The atom's aux functions a chunk at a time, h summed
                // over the chunks: every gemm below is linear in them.
                for cut in chunk_ranges(0..atom.nb, self.w.chunk) {
                    let (q0, pq) = (cut.start, cut.len());
                    let chunk = Chunk {
                        q0,
                        at: atom.p0 + q0,
                        pq,
                        kpq: k * pq,
                        kpqi: blas_extent("k * pq", k * pq)?,
                        pqi: blas_extent("pq", pq)?,
                    };
                    self.store_side(&pair, &chunk, rooms)?;
                    for axis in 0..3 {
                        self.store_half(atom, &pair, &chunk, axis, rooms)?;
                        self.factor_half(atom, &pair, &chunk, axis, rooms)?;
                    }
                }
                self.land(atom.b, &pair, orbital, rooms, into)?;
            }
        }
        Ok(())
    }

    /// Each store's chunk transposed, `S_P,ij` at `j + k (i + k P)`, then
    /// `Y_s = S Rᵀ`, `Σ_j S_P,ij R_mj` at `(i + k P) + k pq (s + ks m)`.
    fn store_side(&self, pair: &Pair, chunk: &Chunk, rooms: &mut Rooms) -> Status {
        let (gpu, n, k) = (self.gpu, self.n, self.w.k);
        let (ni, ki) = (self.ni, self.ki);
        let kk = k * k;
        let blk = kk * self.q;
        let (pq, kpq) = (chunk.pq, chunk.kpq);
        let eye = part(&rooms.consts, n, kk);
        for sl in 0..pair.ks {
            let from = part(&self.stores, blk * (pair.s0 + sl) + kk * chunk.at, kk * pq);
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
                &mut part_mut(&mut rooms.st, kk * pq * sl, kk * pq),
                ki,
                kk_64,
                chunk.pqi,
            )?;
            gpu.gemm(
                OP_T,
                OP_T,
                chunk.kpqi,
                ni,
                ki,
                1.0,
                &part(&rooms.st, kk * pq * sl, kk * pq),
                ki,
                &self.right,
                ni,
                0.0,
                &mut part_mut(&mut rooms.y, kpq * sl, kpq * (pair.ks * n - sl)),
                blas_extent("k * pq * ks", k * pq * pair.ks)?,
            )?;
        }
        Ok(())
    }

    /// The first half of one axis's rows h on a chunk, through the stores:
    /// `U = X_k R`, `Z_s = S_s U` and `h_m (+)= Lrᵀ Z_m`, set by the atom's
    /// first chunk and added to by the rest.
    fn store_half(
        &self,
        atom: &AuxAtom,
        pair: &Pair,
        chunk: &Chunk,
        axis: usize,
        rooms: &mut Rooms,
    ) -> Status {
        let (gpu, n, k) = (self.gpu, self.n, self.w.k);
        let (ni, ki) = (self.ni, self.ki);
        let (kk, nb) = (k * k, atom.nb);
        let blk = kk * self.q;
        let cs = pair.kc * pair.ks;
        let beta = if chunk.q0 == 0 { 0.0 } else { 1.0 };
        // X_k on the chunk's aux rows: P + nb (n + n_ao m).
        let xk = part(
            &rooms.x,
            axis * n * n * nb + chunk.q0,
            n * n * nb - chunk.q0,
        );
        let mut ha = part_mut(&mut rooms.h, axis * cs * n, cs * n);
        // U = X_k R: Σ_n X_k,mnP R_nj at (j + k P) + k pq m.
        gpu.gemm_strided_batched(
            OP_T,
            OP_T,
            ki,
            chunk.pqi,
            ni,
            1.0,
            &self.right,
            ni,
            0,
            &xk,
            atom.nbi,
            stride("nb * n", nb * n)?,
            0.0,
            &mut rooms.u,
            ki,
            stride("kpq", chunk.kpq)?,
            ni,
        )?;
        // Z_s = S_s U: Σ_jP S_P,ij U_m,jP at i + k (m + n s).
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            ki,
            ni,
            chunk.kpqi,
            1.0,
            &part(
                &self.stores,
                blk * pair.s0 + kk * chunk.at,
                blk * (pair.ks - 1) + kk * chunk.pq,
            ),
            ki,
            stride("blk", blk)?,
            &rooms.u,
            chunk.kpqi,
            0,
            0.0,
            &mut rooms.z,
            ki,
            stride("k * n", k * n)?,
            pair.ksi,
        )?;
        // h_m (+)= Lrᵀ Z_m: the first half, (c, s) at
        // c + kc (s + ks m).
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            pair.kci,
            pair.ksi,
            ki,
            1.0,
            &rooms.lr,
            ki,
            stride("k * kc", k * pair.kc)?,
            &rooms.z,
            blas_extent("k * n", k * n)?,
            stride("k", k)?,
            beta,
            &mut ha,
            pair.kci,
            stride("cs", cs)?,
            ni,
        )
    }

    /// The second half of one axis's rows h on a chunk, through the left
    /// factors: `V = X_k L_c`, `Σ_n X_k,mnP L_c,ni` at `(i + k P) + k pq (c
    /// + kc m)`, then `h_m += V_mᵀ Y_m`.
    fn factor_half(
        &self,
        atom: &AuxAtom,
        pair: &Pair,
        chunk: &Chunk,
        axis: usize,
        rooms: &mut Rooms,
    ) -> Status {
        let (gpu, n, k) = (self.gpu, self.n, self.w.k);
        let (ni, ki) = (self.ni, self.ki);
        let (nk, nb, kpq) = (n * k, atom.nb, chunk.kpq);
        let (kc, ks) = (pair.kc, pair.ks);
        let cs = kc * ks;
        let xk = part(
            &rooms.x,
            axis * n * n * nb + chunk.q0,
            n * n * nb - chunk.q0,
        );
        let mut ha = part_mut(&mut rooms.h, axis * cs * n, cs * n);
        let cs_64 = stride("cs", cs)?;
        for cl in 0..kc {
            gpu.gemm_strided_batched(
                OP_T,
                OP_T,
                ki,
                chunk.pqi,
                ni,
                1.0,
                &part(&self.lefts, nk * (pair.c0 + cl), nk),
                ni,
                0,
                &xk,
                atom.nbi,
                stride("nb * n", nb * n)?,
                0.0,
                &mut part_mut(&mut rooms.v, kpq * cl, kpq * (kc * n - cl)),
                ki,
                stride("kpq * kc", kpq * kc)?,
                ni,
            )?;
        }
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            pair.kci,
            pair.ksi,
            chunk.kpqi,
            1.0,
            &rooms.v,
            chunk.kpqi,
            stride("kpq * kc", kpq * kc)?,
            &rooms.y,
            chunk.kpqi,
            stride("kpq * ks", kpq * ks)?,
            1.0,
            &mut ha,
            pair.kci,
            cs_64,
            ni,
        )
    }

    /// A block's rows h into the caller's term: `[P on B]`, `Σ_m h` into
    /// aux atom `b`'s coordinate; `[m on A]`, `−Σ_(m on A) h` into each
    /// A's; each store's column of the block, `(c, s)` at
    /// `c + n_c (s + n_s x)`.
    fn land(
        &self,
        b: usize,
        pair: &Pair,
        orbital: &[Range<usize>],
        rooms: &Rooms,
        into: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (n, nc, ns) = (self.n, self.nc, self.ns);
        let (kc, ks) = (pair.kc, pair.ks);
        let cs = kc * ks;
        let ones = part(&rooms.consts, 0, n);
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
                let at = pair.c0 + nc * (pair.s0 + ns * (3 * atom + axis));
                self.gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    pair.kci,
                    1,
                    ri,
                    sign,
                    &part(&rooms.h, cs * (axis * n + rows.start), cs * rows.len()),
                    blas_extent("cs", cs)?,
                    stride("kc", kc)?,
                    &part(&ones, 0, rows.len()),
                    ri,
                    0,
                    1.0,
                    &mut part_mut(into, at, nc * (ks - 1) + kc),
                    blas_extent("nc", nc)?,
                    stride("nc", nc)?,
                    pair.ksi,
                )?;
            }
        }
        Ok(())
    }
}
