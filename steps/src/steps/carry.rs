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

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::syevd_lwork;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, split_at_mut};
use fb_scf::Orthogonalizer;

use crate::steps::{GPU0, OP_N, OP_T};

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
    ) -> Result<Carry> {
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
        Ok(Carry {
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
        let int = |k: usize| {
            i32::try_from(k).map_err(|_| Error::unsupported(format!("the carry: {k} past an i32")))
        };
        let ni = int(n)?;
        let mut sb = scratch.device(GPU0, self.sb);
        let mut m = scratch.device(GPU0, self.m);
        let mut x = scratch.device(GPU0, self.x);
        for (first, width, root) in self.blocks {
            let (p, mut rest) = split_at_mut(c, first * n);
            let mut b = split_at_mut(&mut rest, width * n).0;
            let (f, w) = (int(first)?, int(width)?);
            // B ← B − P (Pᵀ S B).
            if first > 0 {
                gpu.gemm(OP_N, OP_N, ni, w, ni, 1.0, s, ni, &b, ni, 0.0, &mut sb, ni)?;
                gpu.gemm(OP_T, OP_N, f, w, ni, 1.0, &p, ni, &sb, ni, 0.0, &mut m, f)?;
                gpu.gemm(OP_N, OP_N, ni, w, f, -1.0, &p, ni, &m, f, 1.0, &mut b, ni)?;
            }
            // B ← B (Bᵀ S B)^(-1/2).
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
