//! Orbitals carried into this run's overlap S (`docs/step_files.md`, "The
//! guess's paths", "The CASSCF's start"): an earlier run's orbitals,
//! orthonormalized in S block by block, the port of
//! `cpp-final:src/pipeline/active_space/active_space.cpp`'s
//! `carried_orbitals` over a caller's three blocks. The CASSCF's start
//! carries its core, active and virtual orbitals; the guess from orbitals
//! its doubly occupied, singly occupied and virtual ones. One routine for
//! both, so a file from another geometry is carried the same way into
//! either.
//!
//! Each block B, the first, then the second, then the rest, has the
//! blocks before it, P, projected out, B − P (Pᵀ S B), and is then
//! orthonormalized by Löwdin, B (Bᵀ S B)^(-1/2) (the symmetric root,
//! [`Orthogonalizer`]'s): the orthonormal set nearest the file's in each
//! block, so each block spans what it spanned: the CASSCF's CI vectors
//! over the active orbitals stay the first CI's guess, and the guess's
//! density is the projector onto the carried occupied space. At the
//! geometry the file was converged at, Bᵀ S B is the identity to rounding
//! and the orbitals are unchanged.
//!
//! [`Extrapolation`] is the CASSCF's start from the last steps' files,
//! C = orth(Σ_j w_j C_j′) in this run's S at [`fit::weights`]' w, the
//! last's first (`docs/step_files.md`, "The CASSCF's start").

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, blas_extent, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_scf::Orthogonalizer;

use crate::steps::GPU0;

pub(crate) mod fit;

/// The carry's tenants of gpu0's step scratch: S B, the products' small
/// matrix and its inverse root, `n_ao²` each, and one [`Orthogonalizer`]
/// a nonempty block, at its order.
pub(crate) struct Carry {
    n: usize,
    blocks: Vec<(usize, usize, Orthogonalizer)>,
    sb: Span<f64>,
    m: Span<f64>,
    x: Span<f64>,
}

impl Carry {
    /// The tenants at `n` AOs split into blocks of `n_first` and
    /// `n_second` columns and the rest, appended to the step's `device` and `pinned`
    /// layouts; `lwork` is syevd's work at an order on gpu0.
    ///
    /// # Errors
    /// `lwork`'s.
    pub(crate) fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (n, n_first, n_second): (usize, usize, usize),
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let mut blocks = Vec::new();
        for (first, m) in [
            (0, n_first),
            (n_first, n_second),
            (n_first + n_second, n - n_first - n_second),
        ] {
            if m > 0 {
                let work = syevd_lwork([m], &mut lwork)?;
                blocks.push((first, m, Orthogonalizer::new(device, pinned, (m, work))));
            }
        }
        Ok(Self {
            n,
            blocks,
            sb: device.span(n * n),
            m: device.span(n * n),
            x: device.span(n * n),
        })
    }

    /// The orbitals `c`, `n_ao × n_ao` in the blocks' order, carried into
    /// the overlap `s` on `gpu`, gpu0, block by block (the module doc),
    /// the tenants carved from `scratch`.
    ///
    /// # Errors
    /// `Unsupported` past an i32 extent; `Numerical` for a block's
    /// eigensolve that fails ([`Orthogonalizer::run`]); an enqueue's
    /// failure.
    pub(crate) fn run(
        self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        s: &impl DeviceSlice<f64>,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.n;
        let ni = blas_extent("the carry's n_ao", n)?;
        let mut sb = scratch.device(GPU0, self.sb);
        let mut m = scratch.device(GPU0, self.m);
        let mut x = scratch.device(GPU0, self.x);
        for (first, width, root) in self.blocks {
            let (p, mut rest) = split_at_mut(c, first * n);
            let mut b = split_at_mut(&mut rest, width * n).0;
            let (f, w) = (
                blas_extent("a carried block's start", first)?,
                blas_extent("a carried block's width", width)?,
            );
            // B ← B − P (Pᵀ S B).
            if first > 0 {
                gpu.gemm(OP_N, OP_N, ni, w, ni, 1.0, s, ni, &b, ni, 0.0, &mut sb, ni)?;
                gpu.gemm(OP_T, OP_N, f, w, ni, 1.0, &p, ni, &sb, ni, 0.0, &mut m, f)?;
                gpu.gemm(OP_N, OP_N, ni, w, f, -1.0, &p, ni, &m, f, 1.0, &mut b, ni)?;
            }
            // B ← B (Bᵀ S B)^(-1/2); `Eigensolver::lowdin`'s (B V D) Vᵀ rounds otherwise.
            gpu.gemm(OP_N, OP_N, ni, w, ni, 1.0, s, ni, &b, ni, 0.0, &mut sb, ni)?;
            gpu.gemm(OP_T, OP_N, w, w, ni, 1.0, &b, ni, &sb, ni, 0.0, &mut m, w)?;
            let square = width * width;
            root.run(
                gpu,
                scratch,
                &part(&m, 0, square),
                &mut split_at_mut(&mut x, square).0,
            )?;
            gpu.gemm(OP_N, OP_N, ni, w, w, 1.0, &b, ni, &x, w, 0.0, &mut sb, ni)?;
            gpu.stream().copy_device(&mut b, &part(&sb, 0, width * n))?;
        }
        Ok(())
    }
}

/// The extrapolated start's tenants of gpu0's step scratch: S F, the MO
/// overlap U and two work matrices, `n_ao²` each; a [`File`] a point; the
/// turn's two reads of the active overlap, `ncas²` each; and the [`Carry`]
/// of the sum.
pub(crate) struct Extrapolation {
    shape: (usize, usize, usize),
    sf: Span<f64>,
    u: Span<f64>,
    work: [Span<f64>; 2],
    files: Vec<File>,
    /// Laid from [`fit::TURNED_FROM`] points.
    turn: Option<[Span<f64>; 2]>,
    carry: Carry,
}

/// One point's tenants: the active block's host end, and the core's and
/// the virtuals' polar roots, `None` for an empty block.
struct File {
    active: Span<f64>,
    roots: [Option<Orthogonalizer>; 2],
}

impl Extrapolation {
    /// The tenants at `n` AOs, `n_core` core and `n_act` active orbitals
    /// over `points` files, appended to the step's `device` and `pinned`
    /// layouts; `lwork` is syevd's work at an order on gpu0.
    ///
    /// # Errors
    /// `lwork`'s.
    pub(crate) fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (n, n_core, n_act): (usize, usize, usize),
        points: usize,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let mut files = Vec::new();
        for _ in 0..points {
            let mut root = |m: usize| -> Result<Option<Orthogonalizer>> {
                if m == 0 {
                    return Ok(None);
                }
                let work = syevd_lwork([m], &mut lwork)?;
                Ok(Some(Orthogonalizer::new(device, pinned, (m, work))))
            };
            let roots = [root(n_core)?, root(n - n_core - n_act)?];
            let active = pinned.span(n_act * n_act);
            files.push(File { active, roots });
        }
        let mut read = || pinned.span(n_act * n_act);
        let turn = (points >= fit::TURNED_FROM).then(|| [read(), read()]);
        let sf = device.span(n * n);
        let u = device.span(n * n);
        let work = [device.span(n * n), device.span(n * n)];
        let carry = Carry::new((device, pinned), (n, n_core, n_act), lwork)?;
        Ok(Self {
            shape: (n, n_core, n_act),
            sf,
            u,
            work,
            files,
            turn,
            carry,
        })
    }

    /// C = orth(Σ_j w_j C_j′) into `f` on `gpu`, gpu0, the tenants carved
    /// from `scratch`. On entry `f` is F, the last file's orbitals carried
    /// into the overlap `s` ([`Carry::run`]); `read` puts the j-th file's,
    /// the last's first, in F's order into `c`. C_j′ is C_j in F's frame
    /// ([`Frame::add`]), and the sum is carried into `s` as F was. From
    /// [`fit::TURNED_FROM`] points its active orbitals are then turned
    /// among themselves back to F's ([`Frame::turn`]).
    ///
    /// Returns whether every file's active orbitals are F's in order and
    /// sign, so that their CI vectors are over one another's determinants.
    ///
    /// # Errors
    /// `read`'s; `Unsupported` past an i32 extent; `Numerical` for two of
    /// F's active orbitals that match one of a file's, for a turn that is
    /// not determined or not undone, and for a block's eigensolve that
    /// fails ([`Orthogonalizer::run`]); an enqueue's failure.
    pub(crate) fn run<C: DeviceSliceMut<f64>>(
        self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        s: &impl DeviceSlice<f64>,
        c: &mut C,
        f: &mut impl DeviceSliceMut<f64>,
        mut read: impl FnMut(usize, &mut C) -> Status,
    ) -> Result<bool> {
        let ni = blas_extent("the carry's n_ao", self.shape.0)?;
        let [t0, t1] = self.work.map(|t| scratch.device(GPU0, t));
        let mut frame = Frame {
            gpu,
            scratch,
            shape: self.shape,
            sf: scratch.device(GPU0, self.sf),
            u: scratch.device(GPU0, self.u),
            t0,
            t1,
        };
        let sf = &mut frame.sf;
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, s, ni, f, ni, 0.0, sf, ni)?;
        let weights = fit::weights(self.files.len());
        let mut own = true;
        for (j, (w, file)) in weights.zip(self.files).enumerate() {
            read(j, c)?;
            own &= frame.add(file, &*c, w, if j == 0 { 0.0 } else { 1.0 }, f)?;
        }
        self.carry.run(gpu, scratch, s, f)?;
        if let Some(reads) = self.turn {
            frame.turn(reads, f)?;
        }
        Ok(own)
    }
}

/// F's frame on gpu0: S F, and the work of a turn into it.
struct Frame<'a> {
    gpu: &'a GpuResources,
    scratch: &'a Lease<'a>,
    /// `n_ao`, the core and the active orbitals.
    shape: (usize, usize, usize),
    sf: DeviceScratch<'a, f64>,
    u: DeviceScratch<'a, f64>,
    t0: DeviceScratch<'a, f64>,
    t1: DeviceScratch<'a, f64>,
}

impl<'a> Frame<'a> {
    /// `x` ← `onto` `x` + `w` C′, C′ the orbitals `c`, `n_ao × n_ao` in
    /// F's order, each block rotated by its block of U = Cᵀ S F: the core
    /// and the virtuals by its polar factor (a rotation within either is
    /// redundant, so the one nearest F is taken), the active orbitals by
    /// the permutation and the signs of F's each orbital's largest |U| (so
    /// a CI in F's order still holds). Returns whether that permutation is
    /// the identity, every sign +.
    ///
    /// # Errors
    /// [`Extrapolation::run`]'s.
    fn add(
        &mut self,
        file: File,
        c: &impl DeviceSlice<f64>,
        w: f64,
        onto: f64,
        x: &mut impl DeviceSliceMut<f64>,
    ) -> Result<bool> {
        let (gpu, (n, nc, na)) = (self.gpu, self.shape);
        let (u, t0, t1) = (&mut self.u, &mut self.t0, &mut self.t1);
        let ni = blas_extent("the carry's n_ao", n)?;
        gpu.gemm(OP_T, OP_N, ni, ni, ni, 1.0, c, ni, &self.sf, ni, 0.0, u, ni)?;
        // The core and the virtuals: C_b U_bb (U_bbᵀ U_bb)^(-1/2).
        let outer = [(0, nc), (nc + na, n - nc - na)];
        for ((first, m), root) in outer.into_iter().zip(file.roots) {
            let Some(root) = root else { continue };
            let mi = blas_extent("a carried polar block's order", m)?;
            let square = m * m;
            let at = first * (n + 1);
            let block = part(&*u, at, n * n - at);
            gpu.gemm(
                OP_T, OP_N, mi, mi, mi, 1.0, &block, ni, &block, ni, 0.0, t0, mi,
            )?;
            root.run(
                gpu,
                self.scratch,
                &part(&*t0, 0, square),
                &mut part_mut(t1, 0, square),
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &block, ni, &*t1, mi, 0.0, t0, mi,
            )?;
            let cb = part(c, first * n, m * n);
            let mut xb = part_mut(x, first * n, m * n);
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, w, &cb, ni, &*t0, mi, onto, &mut xb, ni,
            )?;
        }
        if na == 0 {
            return Ok(true);
        }
        // The active block: F's orbital i is σ_i times C's π(i), π(i) the
        // row of column i's largest |U_aa|.
        let ai = blas_extent("the carry's n_act", na)?;
        let at = nc * (n + 1);
        let block = part(&*u, at, n * n - at);
        gpu.geam(OP_N, OP_N, ai, ai, 1.0, &block, ni, 0.0, &block, ni, t0, ai)?;
        let stream = gpu.stream();
        let h_active = self.scratch.pinned(GPU0, file.active);
        let mut p = turn_read!(stream.download(h_active, &part(&*t0, 0, na * na))?)?;
        let own = fit::signed_permutation(&mut p, na)?;
        // The upload's host end is a tenant of the lease, and what reads it
        // is on the same stream.
        drop(stream.upload(&mut part_mut(t1, 0, na * na), p)?);
        let ca = part(c, nc * n, na * n);
        let mut xa = part_mut(x, nc * n, na * n);
        gpu.gemm(
            OP_N, OP_N, ni, ai, ai, w, &ca, ni, &*t1, ai, onto, &mut xa, ni,
        )?;
        Ok(own)
    }

    /// `x`'s active orbitals turned among themselves nearest F's, by the
    /// polar factor of X_aᵀ S F_a ([`fit::polar`]), and their overlap read
    /// again: a macro iteration has no such rotation, so a turn left here
    /// is in every later start, and grows. One line of the turn undone and
    /// the turn left.
    ///
    /// # Errors
    /// [`fit::polar`]'s; `Numerical` for a turn left past
    /// [`fit::TURN_MOST`]; an enqueue's failure.
    fn turn(&mut self, [first, again]: [Span<f64>; 2], x: &mut impl DeviceSliceMut<f64>) -> Status {
        let (gpu, (n, nc, na)) = (self.gpu, self.shape);
        if na == 0 {
            return Ok(());
        }
        let ni = blas_extent("the carry's n_ao", n)?;
        let ai = blas_extent("the carry's n_act", na)?;
        let mut overlap = self.active_overlap(first, &*x)?;
        let undone = fit::asymmetry(&overlap[..na * na], na);
        let q = fit::polar(&overlap[..na * na], na)?;
        overlap[..na * na].copy_from_slice(&q);
        let stream = gpu.stream();
        let (t0, t1) = (&mut self.t0, &mut self.t1);
        drop(stream.upload(&mut part_mut(t1, 0, na * na), overlap)?);
        let mut xa = part_mut(x, nc * n, na * n);
        gpu.gemm(OP_N, OP_N, ni, ai, ai, 1.0, &xa, ni, &*t1, ai, 0.0, t0, ni)?;
        stream.copy_device(&mut xa, &part(&*t0, 0, na * n))?;
        let overlap = self.active_overlap(again, &*x)?;
        let left = fit::asymmetry(&overlap[..na * na], na);
        log::info!(
            "the extrapolated start: its active orbitals turned back {undone:.1e} radians to the \
             last step's, {left:.1e} left"
        );
        if left.is_nan() || left > fit::TURN_MOST {
            return Err(Error::numerical(format!(
                "the extrapolated start: its active orbitals are {left:.1e} radians from the last \
                 step's once turned back, over {:.0e}",
                fit::TURN_MOST
            )));
        }
        Ok(())
    }

    /// X_aᵀ S F_a of the orbitals `x`, `n_act × n_act`, read into `into`.
    ///
    /// # Errors
    /// `Unsupported` past an i32 extent; an enqueue's or the read's failure.
    fn active_overlap(
        &mut self,
        into: Span<f64>,
        x: &impl DeviceSlice<f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, nc, na) = self.shape;
        let ni = blas_extent("the carry's n_ao", n)?;
        let ai = blas_extent("the carry's n_act", na)?;
        let (xa, sf) = (part(x, nc * n, na * n), part(&self.sf, nc * n, na * n));
        let t0 = &mut self.t0;
        self.gpu
            .gemm(OP_T, OP_N, ai, ai, ni, 1.0, &xa, ni, &sf, ni, 0.0, t0, ai)?;
        let into = self.scratch.pinned(GPU0, into);
        turn_read!(self.gpu.stream().download(into, &part(&*t0, 0, na * na))?)
    }
}
