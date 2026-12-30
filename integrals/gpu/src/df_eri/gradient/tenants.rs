//! Holds one GPU's part of a pass: its records, its tenants of the
//! caller's scratch, and its copies of gpu0's inputs.

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, DeviceTenant, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part};

use super::plan::{Bases, GradientLayout, gradient_scratch, store_scratch};
use super::{CoulombPair, ExchangeFactor};
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::builder::upload_aux;
use crate::df_eri::fragments::broadcast;
use crate::df_eri::layout::ScratchLayout;
use crate::df_eri::manager::GpuState;
use crate::df_eri::{EriDims, GPU0};
use crate::records::BraRecords;

/// One GPU's part of a gradient pass: its records, formed again on its
/// stream, and its tenants of the caller's scratch, each carved once.
pub(super) struct OnGpu<'s> {
    pub(super) bra: BraRecords<'s>,
    pub(super) aux_dev: DeviceScratch<'s, f64>,
    pub(super) aux_rec: Vec<i32>,
    pub(super) aux_sph: Vec<i32>,
    pub(super) wk: DeviceScratch<'s, f64>,
    /// u, then d.
    pub(super) fitted: DeviceScratch<'s, f64>,
    pub(super) g: DeviceScratch<'s, f64>,
    pub(super) h_wk: Option<PinnedScratch<'s, f64>>,
    pub(super) h_d: Option<PinnedScratch<'s, f64>>,
    pub(super) h_g: Option<PinnedScratch<'s, f64>>,
}

impl<'s> OnGpu<'s> {
    /// GPU `g`'s records and scratch, on its stream, in `scratch`'s
    /// regions of `g`, its accumulators zeroed.
    pub(super) fn form(
        d: &EriDims,
        bases: Bases<'_>,
        threshold: f64,
        gpu: &GpuResources,
        scratch: &'s Lease<'_>,
    ) -> Result<Self> {
        let Bases { basis, aux } = bases;
        let g = gpu.gpu();
        let sl = gradient_scratch(d, basis.natoms() as usize);
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, (basis, aux), threshold, gpu, scratch, sl.base)?;
        let mut on = OnGpu {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            wk: scratch.device(g, sl.wk),
            fitted: scratch.device(g, sl.d),
            g: scratch.device(g, sl.g),
            h_wk: Some(scratch.pinned(g, sl.h_wk)),
            h_d: Some(scratch.pinned(g, sl.h_d)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
        };
        gpu.stream().zero(&mut on.wk)?;
        gpu.stream().zero(&mut on.fitted)?;
        gpu.stream().zero(&mut on.g)?;
        Ok(on)
    }
}

/// One GPU's part of a pass over a caller's store
/// ([`EriManager::three_center`]): its records, formed once on its stream,
/// and its tenants of the caller's scratch, carved by the first pass.
pub(in crate::df_eri) struct StoreOnGpu<'s> {
    pub(super) bra: BraRecords<'s>,
    pub(super) aux_dev: DeviceScratch<'s, f64>,
    pub(super) aux_rec: Vec<i32>,
    pub(super) aux_sph: Vec<i32>,
    /// Each Coulomb pair's fitted vector, `n_aux` each.
    pub(super) fitted: DeviceScratch<'s, f64>,
    pub(super) g: DeviceScratch<'s, f64>,
    pub(super) h_d: Option<PinnedScratch<'s, f64>>,
    pub(super) h_g: Option<PinnedScratch<'s, f64>>,
}

impl<'s> StoreOnGpu<'s> {
    /// GPU `g`'s records, on its stream, and its tenants, in `scratch`'s
    /// regions of `g` past `past`, at `pairs` Coulomb pairs.
    pub(super) fn carve(
        d: &EriDims,
        bases: Bases<'_>,
        threshold: f64,
        gpu: &GpuResources,
        scratch: &'s Lease<'_>,
        past: (usize, usize),
        pairs: usize,
    ) -> Result<Self> {
        let Bases { basis, aux } = bases;
        let g = gpu.gpu();
        let sl = store_scratch(d, basis.natoms() as usize, pairs, past);
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, (basis, aux), threshold, gpu, scratch, sl.base)?;
        Ok(StoreOnGpu {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            fitted: scratch.device(g, sl.d),
            g: scratch.device(g, sl.g),
            h_d: Some(scratch.pinned(g, sl.h_d)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
        })
    }

    /// A pass's start on GPU `gpu`: its accumulators zeroed, and each of
    /// `coulomb`'s fitted vectors, `n_aux` each, in the host end they go
    /// up from.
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
        let h_d = self
            .h_d
            .as_mut()
            .expect("the fitted vectors' host end is home");
        assert_eq!(
            h_d.len(),
            q * coulomb.len(),
            "the resident scratch was carved by a pass at another count of Coulomb pairs"
        );
        for (to, (from, _)) in h_d.chunks_mut(q).zip(coulomb) {
            to.copy_from_slice(from);
        }
        gpu.stream().zero(&mut self.g)
    }
}

/// GPU `gpu`'s bra and aux records, formed again on its stream in `base`'s
/// spans of the caller's `scratch`, the screen at `threshold` with them:
/// the bra records, then the aux records with each aux shell's record
/// prefix and first function.
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
pub(in crate::df_eri) fn records<'s>(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    threshold: f64,
    gpu: &GpuResources,
    scratch: &'s Lease<'_>,
    base: ScratchLayout,
) -> Result<(BraRecords<'s>, (DeviceScratch<'s, f64>, Vec<i32>, Vec<i32>))> {
    let g = gpu.gpu();
    let (aux_dev, aux_rec, aux_sph, _) = upload_aux(
        d,
        aux,
        gpu.stream(),
        scratch.device(g, base.aux),
        scratch.pinned(g, base.h_aux),
    )?;
    let bra = BraRecords::form(
        basis,
        (d.n_shell, d.n_prim),
        &d.classes,
        threshold,
        gpu.stream(),
        scratch,
        g,
        base.records,
    )?;
    Ok((bra, (aux_dev, aux_rec, aux_sph)))
}

/// The densities a gradient pass reads on one GPU: D and each exchange
/// factor.
pub(super) struct Inputs<'a> {
    pub(super) coulomb: Part<'a, f64>,
    pub(super) exchange: Vec<ExchangeFactor<'a>>,
}

/// A GPU's D and factors: gpu0's the caller's, every other GPU's its
/// copies in `copies`, D's then each factor's.
pub(super) fn inputs<'a>(
    copies: &'a [DeviceTenant<f64>],
    coulomb: Part<'a, f64>,
    exchange: &[ExchangeFactor<'a>],
) -> Inputs<'a> {
    match copies.split_first() {
        None => Inputs {
            coulomb,
            exchange: exchange.to_vec(),
        },
        Some((dc, cs)) => Inputs {
            coulomb: part(dc, 0, coulomb.len()),
            exchange: (exchange.iter().zip(cs))
                .map(|(&(c, k, s), cc)| (part(cc, 0, c.len()), k, s))
                .collect(),
        },
    }
}

/// On several GPUs, gpu0's D and each factor to every other GPU through
/// the host, into the copies of `gl`, behind the work on `gpu0`'s stream
/// so far; nothing on one GPU.
pub(super) fn copy_out(
    state: &mut [GpuState],
    gpu0: &GpuResources,
    gl: &GradientLayout,
    coulomb: Part<'_, f64>,
    exchange: &[ExchangeFactor<'_>],
) -> Status {
    let srcs: Vec<_> = std::iter::once(coulomb)
        .chain(exchange.iter().map(|f| f.0))
        .collect();
    copy_parts(state, gpu0, gl, &srcs)
}

/// On several GPUs, gpu0's `srcs` to every other GPU through the host,
/// into the copies of `gl` in their order, behind the work on `gpu0`'s
/// stream so far; nothing on one GPU.
pub(in crate::df_eri) fn copy_parts(
    state: &mut [GpuState],
    gpu0: &GpuResources,
    gl: &GradientLayout,
    srcs: &[Part<'_, f64>],
) -> Status {
    let Some(h_copy) = gl.h_copy else {
        return Ok(());
    };
    state[GPU0].ring[0].fork_from(gpu0.stream())?;
    for (src, &(at, len)) in srcs.iter().zip(&gl.copies) {
        broadcast(state, src, &gl.r.span(at, len), &gl.p.span(h_copy, len))?;
    }
    Ok(())
}

/// GPU `st`'s copies of D and the factors, tenants of its ERI buffer:
/// none on gpu0.
pub(in crate::df_eri) fn copies_of(
    gpu: usize,
    st: &mut GpuState,
    gl: &GradientLayout,
) -> Vec<DeviceTenant<f64>> {
    if gpu == GPU0 {
        return Vec::new();
    }
    (gl.copies.iter())
        .map(|&(at, len)| st.buf.tenant(&gl.r.span::<f64>(at, len)))
        .collect()
}
