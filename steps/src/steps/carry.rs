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
//! [`Extrapolation`] is the CASSCF's start from two files, the last
//! step's C₁ and the one's before it, C₀: C = orth(2 C₁′ − C₀′) in this
//! run's S, the port of `experimental/zvector_solves`' `extrapolate`
//! (`docs/step_files.md`, "The CASSCF's start").

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, blas_extent, part, split_at_mut,
    syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_scf::Orthogonalizer;

use crate::steps::GPU0;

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
/// overlap U, three work matrices, `n_ao²` each; the active block's host
/// end, `ncas²`, and the core's and the virtuals' polar roots, one each a
/// file; and the [`Carry`] of the difference.
pub(crate) struct Extrapolation {
    n: usize,
    core: usize,
    active: usize,
    sf: Span<f64>,
    u: Span<f64>,
    work: [Span<f64>; 3],
    /// For C₀, then C₁: the active block's host end, and the core's and
    /// the virtuals' roots, `None` for an empty block.
    files: [(Span<f64>, [Option<Orthogonalizer>; 2]); 2],
    carry: Carry,
}

impl Extrapolation {
    /// The tenants at `n` AOs, `n_core` core and `n_act` active orbitals,
    /// appended to the step's `device` and `pinned` layouts; `lwork` is
    /// syevd's work at an order on gpu0.
    ///
    /// # Errors
    /// `lwork`'s.
    pub(crate) fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (n, n_core, n_act): (usize, usize, usize),
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Extrapolation> {
        let mut file = |device: &mut Layout, pinned: &mut Layout| -> Result<_> {
            let mut root = |m: usize| -> Result<Option<Orthogonalizer>> {
                if m == 0 {
                    return Ok(None);
                }
                let work = syevd_lwork([m], &mut lwork)?;
                Ok(Some(Orthogonalizer::new(device, pinned, (m, work))))
            };
            let roots = [root(n_core)?, root(n - n_core - n_act)?];
            Ok((pinned.span(n_act * n_act), roots))
        };
        let files = [file(device, pinned)?, file(device, pinned)?];
        let sf = device.span(n * n);
        let u = device.span(n * n);
        let work = [device.span(n * n), device.span(n * n), device.span(n * n)];
        let carry = Carry::new((device, pinned), (n, n_core, n_act), lwork)?;
        Ok(Extrapolation {
            n,
            core: n_core,
            active: n_act,
            sf,
            u,
            work,
            files,
            carry,
        })
    }

    /// C = orth(2 C₁′ − C₀′) into `f` on `gpu`, gpu0, the tenants carved
    /// from `scratch`. On entry `f` is F, the last file's orbitals carried
    /// into the overlap `s` ([`Carry::run`]), and `c1` and `c0` the two
    /// files' orbitals in F's order, which are left as C₁′ and C₀′: each
    /// C_k rotated into F's frame by its MO overlap U_k = C_kᵀ S F, the
    /// core and the virtuals by the polar factor of their block of U_k (a
    /// rotation within either is redundant, so the one nearest F is
    /// taken), the active orbitals by the permutation and the signs of F's
    /// each orbital's largest |U_k| (so the CI, in F's order, still
    /// holds). The difference is carried into `s` as F was.
    ///
    /// # Errors
    /// `Unsupported` past an i32 extent; `Numerical` for two of F's
    /// active orbitals that match one of a file's, and for a block's
    /// eigensolve that fails ([`Orthogonalizer::run`]); an enqueue's
    /// failure.
    pub(crate) fn run<C: DeviceSliceMut<f64>>(
        self,
        gpu: &GpuResources,
        scratch: &Lease<'_>,
        s: &impl DeviceSlice<f64>,
        (c1, c0): (&mut C, &mut C),
        f: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let ni = blas_extent("the carry's n_ao", self.n)?;
        let mut sf = scratch.device(GPU0, self.sf);
        let [t0, t1, t2] = self.work;
        let mut u = scratch.device(GPU0, self.u);
        let mut t = [
            scratch.device(GPU0, t0),
            scratch.device(GPU0, t1),
            scratch.device(GPU0, t2),
        ];
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, s, ni, f, ni, 0.0, &mut sf, ni)?;
        let shape = (self.n, self.core, self.active);
        let [earlier, last] = self.files;
        for (c, (h_active, roots)) in [(&mut *c0, earlier), (&mut *c1, last)] {
            let h_active = scratch.pinned(GPU0, h_active);
            frame(
                gpu,
                scratch,
                shape,
                (&sf, &mut u, &mut t),
                (h_active, roots),
                c,
            )?;
        }
        // X = 2 C₁′ − C₀′, carried into S as F was.
        gpu.geam(OP_N, OP_N, ni, ni, 2.0, &*c1, ni, -1.0, &*c0, ni, f, ni)?;
        self.carry.run(gpu, scratch, s, f)
    }
}

/// `c`, `n_ao × n_ao` in F's order, rotated into F's frame in place
/// ([`Extrapolation::run`]), `sf` S F, `u` and `t` work, `n_ao²` each;
/// `h_active` the active block's host end, `roots` the core's and the
/// virtuals' inverse roots.
///
/// # Errors
/// [`Extrapolation::run`]'s.
fn frame<D: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    scratch: &Lease<'_>,
    (n, nc, na): (usize, usize, usize),
    (sf, u, [t0, t1, t2]): (&impl DeviceSlice<f64>, &mut D, &mut [D; 3]),
    (h_active, roots): (PinnedScratch<'_, f64>, [Option<Orthogonalizer>; 2]),
    c: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let ni = blas_extent("the carry's n_ao", n)?;
    // U = Cᵀ S F.
    gpu.gemm(OP_T, OP_N, ni, ni, ni, 1.0, &*c, ni, sf, ni, 0.0, u, ni)?;
    // The core and the virtuals: C_b ← C_b U_bb (U_bbᵀ U_bb)^(-1/2).
    for ((first, m), root) in [(0, nc), (nc + na, n - nc - na)].into_iter().zip(roots) {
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
            scratch,
            &part(&*t0, 0, square),
            &mut split_at_mut(t1, square).0,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, &block, ni, &*t1, mi, 0.0, t0, mi,
        )?;
        let mut rest = split_at_mut(c, first * n).1;
        let mut cb = split_at_mut(&mut rest, m * n).0;
        gpu.gemm(OP_N, OP_N, ni, mi, mi, 1.0, &cb, ni, &*t0, mi, 0.0, t2, ni)?;
        gpu.stream().copy_device(&mut cb, &part(&*t2, 0, m * n))?;
    }
    if na == 0 {
        return Ok(());
    }
    // The active block: F's orbital i is σ_i times C's π(i), π(i) the row
    // of column i's largest |U_aa|.
    let ai = blas_extent("the carry's n_act", na)?;
    let at = nc * (n + 1);
    let block = part(&*u, at, n * n - at);
    gpu.geam(OP_N, OP_N, ai, ai, 1.0, &block, ni, 0.0, &block, ni, t0, ai)?;
    let stream = gpu.stream();
    let mut p = turn_read!(stream.download(h_active, &part(&*t0, 0, na * na))?)?;
    // Each column, in place, becomes σ_i at row π(i).
    for column in p.chunks_mut(na) {
        let Some((j, x)) =
            (column.iter().copied().enumerate()).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        else {
            continue;
        };
        column.fill(0.0);
        column[j] = x.signum();
    }
    if let Some(j) = (0..na).find(|&j| (0..na).filter(|&i| p[j + na * i] != 0.0).count() > 1) {
        return Err(Error::numerical(format!(
            "the extrapolated start: two of the carried active orbitals match the file's active \
             orbital {j}"
        )));
    }
    // The upload's host end is a tenant of the lease, and what reads it is
    // on the same stream.
    drop(stream.upload(&mut split_at_mut(t1, na * na).0, p)?);
    let mut rest = split_at_mut(c, nc * n).1;
    let mut ca = split_at_mut(&mut rest, na * n).0;
    gpu.gemm(OP_N, OP_N, ni, ai, ai, 1.0, &ca, ni, &*t1, ai, 0.0, t2, ni)?;
    stream.copy_device(&mut ca, &part(&*t2, 0, na * n))
}
