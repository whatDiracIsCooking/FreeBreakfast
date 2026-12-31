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
//! [`Symmetric`]'s): the orthonormal set nearest the file's in each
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
use fb_mcscf::home;
use fb_recipes::symmetric::{Cut, Eigensolver, Symmetric};
use fb_scf::EIGENVALUE_FLOOR;

use crate::steps::GPU0;

pub(crate) mod fit;

/// The carry's tenants of gpu0's step scratch: S B, the products' small
/// matrix and its inverse root, `n_ao²` each, and one [`Symmetric`] a
/// nonempty block, at its order and the orthogonalizer's floor.
pub(crate) struct Carry {
    n: usize,
    blocks: [(usize, usize, Option<Symmetric>); 3],
    work: [Span<f64>; 3],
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
        let mut block = |first: usize, m: usize| -> Result<_> {
            if m == 0 {
                return Ok((first, m, None));
            }
            let at = (m, syevd_lwork([m], &mut lwork)?);
            let root = Symmetric::new(device, pinned, at, Cut::Floor(EIGENVALUE_FLOOR));
            Ok((first, m, Some(root)))
        };
        let second = n_first + n_second;
        let blocks = [
            block(0, n_first)?,
            block(n_first, n_second)?,
            block(second, n - second)?,
        ];
        Ok(Self {
            n,
            blocks,
            work: [(); 3].map(|()| device.span(n * n)),
        })
    }

    /// The tenants carved from `scratch`, the body's lease of the layouts
    /// [`Carry::new`] appended to.
    pub(crate) fn carve<'l>(self, scratch: &'l Lease<'_>) -> Carrier<'l> {
        Carrier {
            n: self.n,
            blocks: (self.blocks)
                .map(|(first, m, root)| (first, m, root.map(|r| r.carve(scratch)))),
            work: self.work.map(|t| scratch.device(GPU0, t)),
        }
    }
}

/// [`Carry`]'s tenants, carved: any number of carries at its blocks.
pub(crate) struct Carrier<'l> {
    n: usize,
    /// Each block's first column, its width and its root, none of an
    /// empty block.
    blocks: [(usize, usize, Option<Eigensolver<'l>>); 3],
    work: [DeviceScratch<'l, f64>; 3],
}

impl Carrier<'_> {
    /// The orbitals `c`, `n_ao × n_ao` in the blocks' order, carried into
    /// the overlap `s` on `gpu`, gpu0, block by block (the module doc).
    ///
    /// # Errors
    /// `Unsupported` past an i32 extent; `Numerical` for a block's
    /// eigensolve that fails ([`Eigensolver::inverse_root`]); an enqueue's
    /// failure.
    pub(crate) fn run(
        &mut self,
        gpu: &GpuResources,
        s: &impl DeviceSlice<f64>,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.n;
        let ni = blas_extent("the carry's n_ao", n)?;
        let [sb, m, x] = &mut self.work;
        for (first, width, root) in &mut self.blocks {
            let (first, width) = (*first, *width);
            let Some(root) = root else { continue };
            let (p, mut rest) = split_at_mut(c, first * n);
            let mut b = split_at_mut(&mut rest, width * n).0;
            let (f, w) = (
                blas_extent("a carried block's start", first)?,
                blas_extent("a carried block's width", width)?,
            );
            // B ← B − P (Pᵀ S B).
            if first > 0 {
                gpu.gemm(OP_N, OP_N, ni, w, ni, 1.0, s, ni, &b, ni, 0.0, sb, ni)?;
                gpu.gemm(OP_T, OP_N, f, w, ni, 1.0, &p, ni, &*sb, ni, 0.0, m, f)?;
                gpu.gemm(OP_N, OP_N, ni, w, f, -1.0, &p, ni, &*m, f, 1.0, &mut b, ni)?;
            }
            // B ← B (Bᵀ S B)^(-1/2); `Eigensolver::lowdin`'s (B V D) Vᵀ rounds otherwise.
            gpu.gemm(OP_N, OP_N, ni, w, ni, 1.0, s, ni, &b, ni, 0.0, sb, ni)?;
            gpu.gemm(OP_T, OP_N, w, w, ni, 1.0, &b, ni, &*sb, ni, 0.0, m, w)?;
            let square = width * width;
            root.inverse_root(gpu, &part(&*m, 0, square), &mut part_mut(x, 0, square))?;
            gpu.gemm(OP_N, OP_N, ni, w, w, 1.0, &b, ni, &*x, w, 0.0, sb, ni)?;
            gpu.stream()
                .copy_device(&mut b, &part(&*sb, 0, width * n))?;
        }
        Ok(())
    }
}

/// The extrapolated start's tenants of gpu0's step scratch beside a
/// [`Carrier`]'s: S F and the points' sum, `n_ao²` each, and the active
/// overlap's host end, `ncas²`.
pub(crate) struct Extrapolation {
    points: usize,
    sf: Span<f64>,
    sum: Span<f64>,
    active: Span<f64>,
}

impl Extrapolation {
    /// The tenants at `n` AOs and `n_act` active orbitals over `points`
    /// files, appended to the step's `device` and `pinned` layouts.
    pub(crate) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        n: usize,
        n_act: usize,
        points: usize,
    ) -> Self {
        Self {
            points,
            sf: device.span(n * n),
            sum: device.span(n * n),
            active: pinned.span(n_act * n_act),
        }
    }

    /// C = orth(Σ_j w_j C_j′) into `f` on `gpu`, gpu0, the tenants carved
    /// from `scratch`. On entry `f` is F, the last file's orbitals carried
    /// into the overlap `s` by `carrier`, whose blocks are the core, the
    /// active orbitals and the virtuals; `read` puts the j-th file's,
    /// the last's first, in F's order into `c`. C_j′ is C_j in F's frame
    /// ([`Frame::add`]), and the sum is carried into `s` as F was. From
    /// [`fit::TURNED_FROM`] points its active orbitals are then turned
    /// among themselves back to F's ([`Frame::turn`]).
    ///
    /// A file the fit cannot use is left out with every older one
    /// ([`fit::over_usable`]), each time by one call of `dropped` with its
    /// j and why; with none left but the last's, `f` stays F.
    ///
    /// Returns the files fitted, and whether every one's active orbitals
    /// are F's in order and sign, so that their CI vectors are over one
    /// another's determinants.
    ///
    /// # Errors
    /// `read`'s; `Unsupported` past an i32 extent; `Numerical` for the
    /// last file's own block's eigensolve that fails
    /// ([`Eigensolver::inverse_root`]); an enqueue's failure.
    pub(crate) fn run<C: DeviceSliceMut<f64>>(
        self,
        (gpu, scratch): (&GpuResources, &Lease<'_>),
        carrier: &mut Carrier<'_>,
        s: &impl DeviceSlice<f64>,
        (c, f): (&mut C, &mut impl DeviceSliceMut<f64>),
        mut read: impl FnMut(usize, &mut C) -> Status,
        dropped: impl FnMut(usize, &Error),
    ) -> Result<(usize, bool)> {
        let n = carrier.n;
        let ni = blas_extent("the carry's n_ao", n)?;
        let mut sum = scratch.device(GPU0, self.sum);
        let mut frame = Frame {
            gpu,
            carrier,
            sf: scratch.device(GPU0, self.sf),
            active: Some(scratch.pinned(GPU0, self.active)),
        };
        let sf = &mut frame.sf;
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, s, ni, f, ni, 0.0, sf, ni)?;
        let fitted = fit::over_usable(
            self.points,
            |points| {
                let mut own = true;
                for (j, w) in fit::weights(points).enumerate() {
                    let onto = if j == 0 { 0.0 } else { 1.0 };
                    own &= read(j, c)
                        .and_then(|()| frame.add(&*c, w, onto, &mut sum))
                        .map_err(|e| (j, e))?;
                }
                // What the sum fails on is no one point's: the oldest goes.
                let summed = frame.carrier.run(gpu, s, &mut sum);
                (summed.and_then(|()| match points >= fit::TURNED_FROM {
                    true => frame.turn(&mut sum),
                    false => Ok(()),
                }))
                .map_err(|e| (points - 1, e))?;
                Ok((points, own))
            },
            dropped,
        )?;
        let Some(fitted) = fitted else {
            return Ok((1, true));
        };
        gpu.stream().copy_device(f, &part(&sum, 0, n * n))?;
        Ok(fitted)
    }
}

/// F's frame on gpu0: S F, and the work of a turn into it.
struct Frame<'a, 'l> {
    gpu: &'a GpuResources,
    /// Its blocks' roots and its work.
    carrier: &'a mut Carrier<'l>,
    sf: DeviceScratch<'a, f64>,
    active: Option<PinnedScratch<'a, f64>>,
}

impl Frame<'_, '_> {
    /// `x` ← `onto` `x` + `w` C′, C′ the orbitals `c`, `n_ao × n_ao` in
    /// F's order, each block rotated by its block of U = Cᵀ S F: the core
    /// and the virtuals by its polar factor (a rotation within either is
    /// redundant, so the one nearest F is taken), the active orbitals by
    /// the permutation and the signs of F's each orbital's largest |U| (so
    /// a CI in F's order still holds). Returns whether that permutation is
    /// the identity, every sign +.
    ///
    /// # Errors
    /// [`fit::signed_permutation`]'s; `Unsupported` past an i32 extent; a
    /// block's eigensolve's ([`Eigensolver::inverse_root`]) or an
    /// enqueue's failure.
    fn add(
        &mut self,
        c: &impl DeviceSlice<f64>,
        w: f64,
        onto: f64,
        x: &mut impl DeviceSliceMut<f64>,
    ) -> Result<bool> {
        let (gpu, n) = (self.gpu, self.carrier.n);
        let ni = blas_extent("the carry's n_ao", n)?;
        let [u, t0, t1] = &mut self.carrier.work;
        gpu.gemm(OP_T, OP_N, ni, ni, ni, 1.0, c, ni, &self.sf, ni, 0.0, u, ni)?;
        let [core, (nc, na, _), virtuals] = &mut self.carrier.blocks;
        let (nc, na) = (*nc, *na);
        // The core and the virtuals: C_b U_bb (U_bbᵀ U_bb)^(-1/2).
        for (first, m, root) in [core, virtuals] {
            let (first, m) = (*first, *m);
            let Some(root) = root else { continue };
            let mi = blas_extent("a carried polar block's order", m)?;
            let square = m * m;
            let at = first * (n + 1);
            let block = part(&*u, at, n * n - at);
            gpu.gemm(
                OP_T, OP_N, mi, mi, mi, 1.0, &block, ni, &block, ni, 0.0, t0, mi,
            )?;
            root.inverse_root(gpu, &part(&*t0, 0, square), &mut part_mut(t1, 0, square))?;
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
        let host = home(&mut self.active, "active overlap");
        let mut p = turn_read!(stream.download(host, &part(&*t0, 0, na * na))?)?;
        let own = fit::signed_permutation(&mut p, na);
        let p = turn_read!(stream.upload(&mut part_mut(t1, 0, na * na), p)?)?;
        self.active = Some(p);
        let own = own?;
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
    fn turn(&mut self, x: &mut impl DeviceSliceMut<f64>) -> Status {
        let (nc, na, _) = self.carrier.blocks[1];
        if na == 0 {
            return Ok(());
        }
        let (gpu, n) = (self.gpu, self.carrier.n);
        let ni = blas_extent("the carry's n_ao", n)?;
        let ai = blas_extent("the carry's n_act", na)?;
        let overlap = self.active_overlap(&*x)?;
        let undone = fit::asymmetry(overlap, na);
        let q = fit::polar(overlap, na)?;
        overlap.copy_from_slice(&q);
        let stream = gpu.stream();
        let [_, t0, t1] = &mut self.carrier.work;
        let host = home(&mut self.active, "active overlap");
        let host = turn_read!(stream.upload(&mut part_mut(t1, 0, na * na), host)?)?;
        self.active = Some(host);
        let mut xa = part_mut(x, nc * n, na * n);
        gpu.gemm(OP_N, OP_N, ni, ai, ai, 1.0, &xa, ni, &*t1, ai, 0.0, t0, ni)?;
        stream.copy_device(&mut xa, &part(&*t0, 0, na * n))?;
        let left = fit::asymmetry(self.active_overlap(&*x)?, na);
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

    /// X_aᵀ S F_a of the orbitals `x`, `n_act × n_act`, read into its host
    /// end.
    ///
    /// # Errors
    /// `Unsupported` past an i32 extent; an enqueue's or the read's failure.
    fn active_overlap(&mut self, x: &impl DeviceSlice<f64>) -> Result<&mut [f64]> {
        let (nc, na, _) = self.carrier.blocks[1];
        let n = self.carrier.n;
        let ni = blas_extent("the carry's n_ao", n)?;
        let ai = blas_extent("the carry's n_act", na)?;
        let (xa, sf) = (part(x, nc * n, na * n), part(&self.sf, nc * n, na * n));
        let [_, t0, _] = &mut self.carrier.work;
        self.gpu
            .gemm(OP_T, OP_N, ai, ai, ni, 1.0, &xa, ni, &sf, ni, 0.0, t0, ai)?;
        let host = home(&mut self.active, "active overlap");
        let host = turn_read!(self.gpu.stream().download(host, &part(&*t0, 0, na * na))?)?;
        Ok(&mut self.active.insert(host)[..na * na])
    }
}
