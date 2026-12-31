//! Computes the overlaps of two CASSCF solutions whose orbitals follow the
//! nuclei, and the term that makes a coupling their derivative, on gpu0.
//!
//! ```text
//! O_IJ = the determinants' overlap at  C_aᵀ S_a^½ D(w)ᵀ S_b^½ C_b
//! d^F_IJ = h_IJ / (E_J − E_I) + Σ_μν W_μν ∂S_μν − Σ_k ∂w_k τ_k
//! ```
//!
//! The derivation and the conventions are `docs/casscf_gradient.md`'s, "The
//! overlaps of orbitals that follow the nuclei".
//!
//! | Piece | Where |
//! |---|---|
//! | w, the rotation vector of the best fit of one geometry's nuclei onto another's | [`best_fit`] |
//! | A point's S diagonalized, `S = u r² uᵀ` | [`LowdinSpans::diagonalize`] |
//! | `S^½ C`, the orbitals over the point's own Löwdin-orthonormal AOs, which a caller keeps one a point | [`Lowdin::orbitals`] |
//! | O, from two points' of those | [`Tenants::followed_overlaps`] |
//! | W and τ from the coupling's CSF matrix, then the term on the host | [`Lowdin::frame_matrix`], [`frame_term`] |
//!
//! The rotation is an argument of [`Tenants::followed_overlaps`]: a caller
//! that compares with another evaluation reads [`best_fit`]'s and hands it
//! to both, or passes zeros to leave the shells' axes the laboratory's, and
//! the term is the derivative at the best fit.
//!
//! **Its scratch is the caller's step scratch**, laid out by the spans and
//! carved once a call.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, Shell, rotate_aos, rotation_derivative};
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, LEFT, OP_N, OP_T, Part,
};
use fb_core_gpu::turn_read;
use fb_integrals_host::s_overlap::overlap_mixed_into;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;

use crate::state_overlap::{DeterminantSpans, DeterminantTenants, Space};
use crate::{as_i32, home};

mod best_fit;

pub use best_fit::best_fit;
use best_fit::subtract_turn;

/// The GPU the overlaps run on: the privileged one.
const GPU0: usize = 0;

/// The tenants of the caller's scratch one point's [`Lowdin`] runs in: the
/// one layout `mem_budget` declares and the body carves.
pub struct LowdinSpans {
    n_ao: usize,
    vectors: Span<f64>,
    roots: Span<f64>,
    half: Span<f64>,
    block: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    h_block: Span<f64>,
    h_scaled: Span<f64>,
    h_roots: Span<f64>,
    h_info: Span<i32>,
}

impl LowdinSpans {
    /// The tenants after what `device` and `pinned` already hold, at `n_ao`
    /// AOs and syevd's work `lwork` (`fb_core_gpu::device::syevd_lwork` at
    /// `n_ao`). On gpu0: u and two matrices of its size, r, the work and the
    /// flag; pinned, two matrices, r and the flag.
    #[must_use]
    pub fn new(device: &mut Layout, pinned: &mut Layout, n_ao: usize, lwork: usize) -> Self {
        let square = n_ao * n_ao;
        Self {
            n_ao,
            vectors: device.span(square),
            roots: device.span(n_ao),
            half: device.span(square),
            block: device.span(square),
            work: device.span(lwork),
            info: device.span(1),
            h_block: pinned.span(square),
            h_scaled: pinned.span(square),
            h_roots: pinned.span(n_ao),
            h_info: pinned.span(1),
        }
    }

    /// The overlap of `basis`'s AOs diagonalized, `S = u r² uᵀ`, in the
    /// tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Errors
    /// `Numerical` where the solver's flag is not 0 or S has an eigenvalue
    /// that is not positive, the AOs dependent to working precision;
    /// otherwise the failure of an enqueue, the solver or a read.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[debug_requires(
        eq!(self.n_ao, basis.nao_sphe() as usize),
        "the basis is the one the spans were laid out over"
    )]
    pub fn diagonalize<'a>(
        self,
        gpu: &GpuResources,
        scratch: &'a Lease<'_>,
        basis: &'a BasisSet,
    ) -> Result<Lowdin<'a>> {
        let dev = |span| scratch.device(GPU0, span);
        let mut vectors = dev(self.vectors);
        let mut roots = dev(self.roots);
        let mut info = scratch.device(GPU0, self.info);
        let mut h_block = scratch.pinned(GPU0, self.h_block);
        let stream = gpu.stream();
        overlap_mixed_into(basis, basis, &mut h_block);
        let copy = stream.upload(&mut vectors, h_block)?;
        gpu.syevd(
            self.n_ao,
            &mut vectors,
            &mut roots,
            &mut dev(self.work),
            &mut info,
        )?;
        let h_info = stream.download(scratch.pinned(GPU0, self.h_info), &info)?;
        let h_roots = stream.download(scratch.pinned(GPU0, self.h_roots), &roots)?;
        let (h_info, mut h_roots) = turn_read!(h_info.join(h_roots)?)?;
        if h_info[0] != 0 {
            return Err(Error::numerical(format!(
                "the AO overlap's syevd returned {}",
                h_info[0]
            )));
        }
        let least = h_roots[0];
        if least.is_nan() || least <= 0.0 {
            return Err(Error::numerical(format!(
                "the AO overlap's least eigenvalue is {least:.3e}: the AOs are dependent"
            )));
        }
        h_roots.iter_mut().for_each(|w| *w = w.sqrt());
        let h_roots = turn_read!(stream.upload(&mut roots, h_roots)?)?;
        Ok(Lowdin {
            basis,
            vectors,
            roots,
            half: dev(self.half),
            block: dev(self.block),
            // Waited for by the reads above: the same stream's.
            h_block: Some(turn_read!(copy)?),
            h_scaled: Some(scratch.pinned(GPU0, self.h_scaled)),
            h_roots,
        })
    }
}

/// One point's AO overlap diagonalized, `S = u r² uᵀ`
/// ([`LowdinSpans::diagonalize`]).
pub struct Lowdin<'a> {
    basis: &'a BasisSet,
    /// u, column-major.
    vectors: DeviceScratch<'a, f64>,
    /// r, ascending.
    roots: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    block: DeviceScratch<'a, f64>,
    h_block: Option<PinnedScratch<'a, f64>>,
    h_scaled: Option<PinnedScratch<'a, f64>>,
    h_roots: PinnedScratch<'a, f64>,
}

impl Lowdin<'_> {
    /// `S^½ C` into `into`, the orbitals `c` over the Löwdin-orthonormal
    /// AOs: both `n_ao × n` column-major, n at most `n_ao`.
    ///
    /// # Errors
    /// The failure of an enqueue, the `dgmm` or a gemm.
    #[debug_requires(
        eq!(c.len(), into.len()) && c.len().is_multiple_of(self.basis.nao_sphe() as usize),
        "c and into are n_ao rows by the same columns"
    )]
    pub fn orbitals(
        &mut self,
        gpu: &GpuResources,
        c: &impl DeviceSlice<f64>,
        into: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n_ao = self.basis.nao_sphe() as usize;
        let (n, m) = (as_i32(n_ao)?, as_i32(c.len() / n_ao)?);
        let (u, half, block) = (&self.vectors, &mut self.half, &mut self.block);
        gpu.gemm(OP_T, OP_N, n, m, n, 1.0, u, n, c, n, 0.0, half, n)?;
        gpu.dgmm(LEFT, n, m, half, n, &self.roots, block, n)?;
        gpu.gemm(OP_N, OP_N, n, m, n, 1.0, u, n, block, n, 0.0, into, n)
    }

    /// Writes W into `w` and returns τ, what [`frame_term`] contracts for
    /// the pair whose CSF matrix ([`crate::nac::csf_matrix`]) is `csf`.
    ///
    /// ```text
    /// m = uᵀ C_a (γᵀ − γ) C_aᵀ u
    /// W = −¼ u (f ∘ m) uᵀ,     f_ab = (r_a − r_b) / (r_a + r_b)
    /// τ_k = Σ_pq γ_pq (C_aᵀ S^½ G_k S^½ C_a)_pq = −½ Σ_μν G_k,μν (u (r_a r_b m_ab) uᵀ)_μν
    /// ```
    ///
    /// W is symmetric, `n_ao × n_ao`; G_k is the derivative of the shells'
    /// turn (`fb_basis::rotation_derivative`).
    ///
    /// # Errors
    /// The failure of an enqueue, a gemm or a read.
    #[debug_requires(
        eq!(csf.len(), (self.basis.nao_sphe() as usize).pow(2)) && eq!(w.len(), csf.len()),
        "the CSF matrix and W are n_ao × n_ao"
    )]
    pub fn frame_matrix(
        &mut self,
        gpu: &GpuResources,
        csf: &impl DeviceSlice<f64>,
        w: &mut [f64],
    ) -> Result<[f64; 3]> {
        let n = as_i32(self.basis.nao_sphe() as usize)?;
        let (u, half, block) = (&self.vectors, &mut self.half, &mut self.block);
        gpu.gemm(OP_N, OP_N, n, n, n, 1.0, csf, n, u, n, 0.0, half, n)?;
        gpu.gemm(OP_T, OP_N, n, n, n, 1.0, u, n, half, n, 0.0, block, n)?;
        let host = home(&mut self.h_block, "eigenvectors' block");
        let m = turn_read!(gpu.stream().download(host, &*block)?)?;
        let io = home(&mut self.h_scaled, "scaled block");
        let io = self.scaled_back(gpu, &m, io, |a, b| -0.25 * (a - b) / (a + b))?;
        w.copy_from_slice(&io);
        let io = self.scaled_back(gpu, &m, io, |a, b| a * b)?;
        let tau = rotation_derivative(self.basis, &io).map(|x| -0.5 * x);
        (self.h_block, self.h_scaled) = (Some(m), Some(io));
        Ok(tau)
    }

    /// `u (scale(r_a, r_b) m_ab) uᵀ` into `io`, which is handed back.
    fn scaled_back<H: HostSlice<f64> + HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        gpu: &GpuResources,
        m: &[f64],
        mut io: H,
        scale: impl Fn(f64, f64) -> f64,
    ) -> Result<H> {
        let r = &self.h_roots;
        let n = as_i32(r.len())?;
        let columns = io.chunks_exact_mut(r.len()).zip(m.chunks_exact(r.len()));
        for ((io, m), rb) in columns.zip(r.iter()) {
            for ((io, m), ra) in io.iter_mut().zip(m).zip(r.iter()) {
                *io = scale(*ra, *rb) * m;
            }
        }
        let stream = gpu.stream();
        let (u, half, block) = (&self.vectors, &mut self.half, &mut self.block);
        let io = turn_read!(stream.upload(block, io)?)?;
        gpu.gemm(OP_N, OP_N, n, n, n, 1.0, u, n, &*block, n, 0.0, half, n)?;
        gpu.gemm(OP_N, OP_T, n, n, n, 1.0, &*half, n, u, n, 0.0, block, n)?;
        turn_read!(stream.download(io, &*block)?)
    }
}

/// Writes into `out` what the followed overlap's derivative has beside the
/// coupling with its translation factors on (`use_etfs = true`).
///
/// It is `Σ_μν W_μν ∂S_μν/∂R − Σ_k ∂w_k/∂R τ_k`, `n_atom × 3` at `3 A + k`,
/// at [`Lowdin::frame_matrix`]'s W and τ over `molecule`'s `basis`: host
/// work, in place of [`crate::nac::csf_term`]'s array in
/// [`crate::nac::combine`]. It sums to zero over the atoms.
#[debug_requires(
    eq!(out.len(), 3 * molecule.atoms().len()) && eq!(molecule.natoms(), basis.natoms()),
    "the basis is placed on the molecule, and out is n_atom × 3"
)]
pub fn frame_term(
    molecule: &Molecule,
    basis: &BasisSet,
    w: &[f64],
    tau: [f64; 3],
    out: &mut [f64],
) {
    out.copy_from_slice(&overlap_gradient(basis, w));
    subtract_turn(molecule, tau, out);
}

/// One solution's orbitals over its own Löwdin-orthonormal AOs, and its
/// roots.
#[derive(Clone, Copy)]
pub struct Followed<'a> {
    /// The basis, placed at the solution's geometry.
    pub basis: &'a BasisSet,
    /// `S^½ C` ([`Lowdin::orbitals`]) of the core orbitals, then the active
    /// ones: `n_ao × (n_core + n_act)`.
    pub orbitals: Part<'a, f64>,
    /// The CI vectors in the full layout, one root after another.
    pub roots: Part<'a, f64>,
}

/// The tenants of the caller's scratch [`Tenants::followed_overlaps`] runs
/// in: the one layout `mem_budget` declares and the body carves.
pub struct Spans {
    n_ao: usize,
    turned: Span<f64>,
    s_mo: Span<f64>,
    h_ket: Span<f64>,
    h_turned: Span<f64>,
    h_mo: Span<f64>,
    determinants: DeterminantSpans,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for
    /// `n_ao` AOs and `roots`, the bra's count and the ket's, over `space`.
    /// On gpu0: the ket's orbitals turned and the orbitals' overlap; pinned,
    /// the ket's orbitals before and after the turn and the overlap; then
    /// [`DeterminantSpans::new`]'s.
    #[must_use]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        space: &Space<'_>,
        n_ao: usize,
        roots: [usize; 2],
    ) -> Self {
        let m = space.occupied();
        Self {
            n_ao,
            turned: device.span(n_ao * m),
            s_mo: device.span(m * m),
            h_ket: pinned.span(n_ao * m),
            h_turned: pinned.span(n_ao * m),
            h_mo: pinned.span(m * m),
            determinants: DeterminantSpans::new(device, pinned, space, roots),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the call.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            n_ao: self.n_ao,
            turned: scratch.device(GPU0, self.turned),
            s_mo: scratch.device(GPU0, self.s_mo),
            h_ket: scratch.pinned(GPU0, self.h_ket),
            h_turned: scratch.pinned(GPU0, self.h_turned),
            h_mo: scratch.pinned(GPU0, self.h_mo),
            determinants: self.determinants.carve(scratch),
        }
    }
}

/// [`Spans`] carved for one call.
pub struct Tenants<'a> {
    n_ao: usize,
    turned: DeviceScratch<'a, f64>,
    s_mo: DeviceScratch<'a, f64>,
    h_ket: PinnedScratch<'a, f64>,
    h_turned: PinnedScratch<'a, f64>,
    h_mo: PinnedScratch<'a, f64>,
    determinants: DeterminantTenants<'a>,
}

impl Tenants<'_> {
    /// O_IJ into `out`, at `I + n_bra J`: the overlap of the bra's roots
    /// and the ket's with each AO of the one taken for the same AO of the
    /// other, the bra's axes turned by the rotation vector `turn`.
    ///
    /// `turn` is [`best_fit`]`(bra's molecule, ket's)`, or zeros to compare
    /// the shells along the laboratory's axes. At the best fit O is the
    /// identity at one point, O(ket, bra) its transpose, and neither
    /// point's rigid motion changes it.
    ///
    /// # Errors
    /// [`DeterminantTenants::determinant_overlaps`]'s, or the failure of an
    /// enqueue, a gemm or a read.
    #[debug_requires(
        bra.basis.shells().iter().map(Shell::angular_momentum)
            .eq(ket.basis.shells().iter().map(Shell::angular_momentum))
            && eq!(self.n_ao, bra.basis.nao_sphe() as usize),
        "the two are one basis at two geometries, the one the spans were laid out over"
    )]
    #[debug_requires(
        eq!(bra.orbitals.len(), self.n_ao * space.occupied())
            && eq!(ket.orbitals.len(), self.n_ao * space.occupied()),
        "each side's orbitals are its core and active ones"
    )]
    pub fn followed_overlaps(
        mut self,
        gpu: &GpuResources,
        space: &Space<'_>,
        turn: [f64; 3],
        bra: &Followed<'_>,
        ket: &Followed<'_>,
        out: &mut [f64],
    ) -> Status {
        let stream = gpu.stream();
        // D(w)ᵀ = D(−w), on the ket.
        let ket_orbitals = turn_read!(stream.download(self.h_ket, &ket.orbitals)?)?;
        let back = turn.map(|x| -x);
        rotate_aos(ket.basis, back, &ket_orbitals, &mut self.h_turned);
        // Not waited for: the host end is the lease's, and stays so until
        // the read below, which follows the copy on the stream.
        drop(stream.upload(&mut self.turned, self.h_turned)?);
        let (n, m) = (as_i32(self.n_ao)?, as_i32(space.occupied())?);
        let (turned, s_mo) = (&self.turned, &mut self.s_mo);
        gpu.gemm(
            OP_T,
            OP_N,
            m,
            m,
            n,
            1.0,
            &bra.orbitals,
            n,
            turned,
            n,
            0.0,
            s_mo,
            m,
        )?;
        let s_mo = turn_read!(stream.download(self.h_mo, &self.s_mo)?)?;
        self.determinants
            .determinant_overlaps(gpu, space, &s_mo, [bra.roots, ket.roots], out)
    }
}
