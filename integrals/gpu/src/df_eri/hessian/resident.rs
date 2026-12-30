//! The explicit pass's resident scratch: its layout past another tenant's
//! bytes, and each GPU's records and tenants of it, carved by the first pass.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::GpuResources;

use super::{MAX_DENSITIES, System};
#[cfg(doc)]
use crate::df_eri::gradient::ResidentScratch;
use crate::df_eri::gradient::{Bases, CoulombPair, GpuRecords, Kernel, records};
use crate::df_eri::layout::{ScratchLayout, scratch_layout_past};
use crate::df_eri::{EriDims, EriManager};
use crate::records::BraRecords;

/// The explicit pass's resident scratch on each GPU, in the caller's
/// lease past another tenant's bytes: the records the build's scratch
/// holds (`scratch_layout_past`), then
/// each Coulomb pair's fitted vector for each of a launch's densities, the
/// accumulators, the Hessian's two terms for each of them and the
/// gradient's two, and the cross terms' two Gram matrices,
/// each with its host end, and their Coulomb vectors, the store's and the
/// partner's, summed over the GPUs (read on gpu0 alone).
pub(super) struct HessianScratch {
    base: ScratchLayout,
    dv: Span<f64>,
    h: Span<f64>,
    g: Span<f64>,
    gram: Span<f64>,
    t: Span<f64>,
    h_dv: Span<f64>,
    h_h: Span<f64>,
    h_g: Span<f64>,
    h_gram: Span<f64>,
}

pub(super) fn hessian_scratch(
    d: &EriDims,
    n_atom: usize,
    pairs: usize,
    past: (usize, usize),
) -> HessianScratch {
    let mut base = scratch_layout_past(d, past);
    let q = d.n_aux;
    let (hl, gl) = (
        2 * Kernel::Hessian.len(n_atom),
        2 * Kernel::Gradient.len(n_atom),
    );
    let (dv, h, g, gram, t) = (
        base.device.span(pairs * q * MAX_DENSITIES),
        base.device.span(hl * MAX_DENSITIES),
        base.device.span(gl),
        base.device.span(hl),
        base.device.span(2 * 3 * n_atom * q),
    );
    let (h_dv, h_h, h_g, h_gram) = (
        base.pinned.span(pairs * q * MAX_DENSITIES),
        base.pinned.span(hl * MAX_DENSITIES),
        base.pinned.span(gl),
        base.pinned.span(hl),
    );
    HessianScratch {
        base,
        dv,
        h,
        g,
        gram,
        t,
        h_dv,
        h_h,
        h_g,
        h_gram,
    }
}

/// One GPU's part of the explicit pass: its records, formed once on its
/// stream, and its tenants of the caller's scratch, carved by the first
/// pass.
pub(in crate::df_eri) struct OnGpu<'s> {
    /// The Coulomb pairs a density takes, the count the tenants were
    /// carved at.
    pub(super) pairs: usize,
    pub(super) bra: BraRecords<'s>,
    pub(super) aux_dev: DeviceScratch<'s, f64>,
    pub(super) aux_rec: Vec<i32>,
    pub(super) aux_sph: Vec<i32>,
    pub(super) dv: DeviceScratch<'s, f64>,
    pub(super) h: DeviceScratch<'s, f64>,
    pub(super) g: DeviceScratch<'s, f64>,
    pub(super) gram: DeviceScratch<'s, f64>,
    pub(super) t: DeviceScratch<'s, f64>,
    pub(super) h_dv: Option<PinnedScratch<'s, f64>>,
    pub(super) h_h: Option<PinnedScratch<'s, f64>>,
    pub(super) h_g: Option<PinnedScratch<'s, f64>>,
    pub(super) h_gram: Option<PinnedScratch<'s, f64>>,
}

/// What carves a GPU's tenants ([`OnGpu::carve`]), the same on every GPU.
pub(super) struct Carve<'a, 's> {
    pub(super) system: System<'a>,
    /// The screen's threshold, `[eri] schwarz_threshold`.
    pub(super) threshold: f64,
    /// The caller's lease, whose regions hold the tenants.
    pub(super) lease: &'s Lease<'s>,
    /// The `(device, pinned)` bytes at the regions' start that are another
    /// tenant's.
    pub(super) past: (usize, usize),
    /// The Coulomb pairs a density takes.
    pub(super) pairs: usize,
}

impl<'s> OnGpu<'s> {
    /// GPU `gpu`'s records, on its stream, and its tenants, in the lease's
    /// regions of it past `carve.past`, at `carve.pairs` Coulomb pairs.
    pub(super) fn carve(gpu: &GpuResources, carve: &Carve<'_, 's>) -> Result<Self> {
        let Carve {
            system: System { d, basis, aux },
            threshold,
            lease: scratch,
            past,
            pairs,
        } = *carve;
        let g = gpu.gpu();
        let sl = hessian_scratch(d, basis.natoms() as usize, pairs, past);
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = records(d, Bases { basis, aux }, threshold, gpu, scratch, sl.base)?;
        Ok(OnGpu {
            pairs,
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            dv: scratch.device(g, sl.dv),
            h: scratch.device(g, sl.h),
            g: scratch.device(g, sl.g),
            gram: scratch.device(g, sl.gram),
            t: scratch.device(g, sl.t),
            h_dv: Some(scratch.pinned(g, sl.h_dv)),
            h_h: Some(scratch.pinned(g, sl.h_h)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
            h_gram: Some(scratch.pinned(g, sl.h_gram)),
        })
    }

    /// A pass's start on GPU `gpu`: its accumulators zeroed, and each of
    /// `coulomb`'s fitted vectors, `n_aux` each, in the host end they go
    /// up from: the carved count of pairs for each of up to
    /// `MAX_DENSITIES` densities.
    ///
    /// # Panics
    /// If the tenants were carved at another count of Coulomb pairs.
    #[expect(
        clippy::panic_in_result_fn,
        reason = "scratch carved at another count is a caller's bug, named under Panics, and no outcome of the pass"
    )]
    pub(super) fn prepare(
        &mut self,
        gpu: &GpuResources,
        coulomb: &[CoulombPair<'_>],
        q: usize,
    ) -> Status {
        let pairs = self.pairs;
        let h_dv = self
            .h_dv
            .as_mut()
            .expect("the fitted vectors' host end is home");
        assert!(
            coulomb.len().is_multiple_of(pairs) && coulomb.len() <= pairs * MAX_DENSITIES,
            "the resident scratch was carved by a pass at another count of Coulomb pairs"
        );
        for (to, (from, _)) in h_dv.chunks_mut(q).zip(coulomb) {
            to.copy_from_slice(from);
        }
        gpu.stream().zero(&mut self.h)?;
        gpu.stream().zero(&mut self.g)
    }
}

impl EriManager {
    /// The bytes of a step's scratch on each GPU, `(device, pinned)`, that
    /// ends with the explicit pass's resident scratch, for a molecule of
    /// `n_atom` atoms and `pairs` Coulomb pairs: what the caller's
    /// `mem_budget` declares on every GPU of the run, and hands
    /// [`Self::hessian`] a [`ResidentScratch`] of at the same `past`, the
    /// `(device, pinned)` bytes at the start of the region that are
    /// another tenant's (`(0, 0)` with none; a step that fits too lays
    /// [`Self::fit_scratch`]'s first), as [`Self::three_center_scratch`]
    /// takes it. The first pass carves it and every later one reuses it.
    /// It holds the bra and aux records
    /// (the build's scratch, formed again), each pair's fitted vector and
    /// the accumulators, `2 (3 n_atom)²`, for each of the densities an
    /// `ssd2eri3` launch takes (`FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`,
    /// which [`Self::hessian_run`] shares a launch
    /// among), the gradient's `6 n_atom`, and the cross terms'
    /// Gram matrices, `2 (3 n_atom)²`, each with its host end, and their
    /// Coulomb vectors summed, the store's and the partner's, `2 · 3 n_atom
    /// n_aux`: nothing that grows with the store's k columns, whose rows
    /// are tenants of the ERI buffer, as [`Self::three_center_scratch`]'s
    /// are.
    #[must_use]
    pub fn hessian_scratch(
        dims: &EriDims,
        n_atom: usize,
        pairs: usize,
        past: (usize, usize),
    ) -> (usize, usize) {
        let s = hessian_scratch(dims, n_atom, pairs, past);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }
}
