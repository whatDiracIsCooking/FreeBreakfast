//! Projects the classes' B onto its natural auxiliary functions
//! (`docs/nevpt2.md`, "Natural auxiliary functions").
//!
//! [`NafSpans`] lays its tenants out and [`Naf::project`] runs it: W, its
//! eigensolve, then each block `VᵀB` over the kept functions in the head of
//! the tenant it was built in. h2e is built before it, over the whole set.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, LOWER, OP_N, OP_T, Part, PartMut, blas_extent, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::{scope, turn_read};

use super::GPU0;
use super::body::Body;
use crate::integrals::Counts;

/// The projection's threshold and its tenants, laid out.
pub(super) struct NafSpans {
    /// The least eigenvalue of W kept, hartree.
    threshold: f64,
    /// W, `n_aux²`, then its eigenvectors in place.
    w: Span<f64>,
    values: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    h_values: Span<f64>,
    h_info: Span<i32>,
}

impl NafSpans {
    /// W over `q` functions, its eigensolve's work, and the host ends of
    /// its eigenvalues and flag.
    ///
    /// # Errors
    /// `Unsupported` where `q²` is past the solver's 32 bits, and
    /// `lwork`'s.
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        q: usize,
        threshold: f64,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        blas_extent("nevpt2 naf_threshold: n_aux²", q.saturating_mul(q))?;
        Ok(Self {
            threshold,
            w: device.span(q * q),
            values: device.span(q),
            work: device.span(lwork(q)?),
            info: device.span(1),
            h_values: pinned.span(q),
            h_info: pinned.span(1),
        })
    }

    /// The tenants of `scratch` on gpu0.
    pub(super) fn carve<'l>(self, scratch: &'l Lease<'l>) -> Naf<'l> {
        Naf {
            threshold: self.threshold,
            w: scratch.device(GPU0, self.w),
            values: scratch.device(GPU0, self.values),
            work: scratch.device(GPU0, self.work),
            info: scratch.device(GPU0, self.info),
            h_values: Some(scratch.pinned(GPU0, self.h_values)),
            h_info: Some(scratch.pinned(GPU0, self.h_info)),
        }
    }
}

/// [`NafSpans`] carved.
pub(super) struct Naf<'l> {
    threshold: f64,
    w: DeviceScratch<'l, f64>,
    values: DeviceScratch<'l, f64>,
    work: DeviceScratch<'l, f64>,
    info: DeviceScratch<'l, i32>,
    h_values: Option<PinnedScratch<'l, f64>>,
    h_info: Option<PinnedScratch<'l, i32>>,
}

impl Naf<'_> {
    /// Projects `body`'s B_aa, B_ca, B_va and B_cv, laid out over `counts`,
    /// and returns the counts they are then laid out over, `aux` the
    /// functions kept.
    ///
    /// The transforms' scratch and the streamed source's host end are its
    /// staging, both free between the blocks' build and the walks.
    ///
    /// # Errors
    /// An enqueue's or a read's failure, `Numerical` for the eigensolve's
    /// flag, and `InvalidConfig` naming `naf_threshold` where it keeps no
    /// function.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    pub(super) fn project(
        &mut self,
        gpu: &GpuResources,
        body: &mut Body<'_>,
        counts: &Counts,
    ) -> Result<Counts> {
        let stage = scope!(info, "naf");
        self.gram(gpu, body, counts)?;
        let dropped = self.eigen(gpu, counts.aux)?;
        self.apply(gpu, body, counts, dropped)?;
        stage.end([gpu.stream()])?;
        Ok(Counts {
            aux: counts.aux - dropped,
            ..*counts
        })
    }

    /// W's lower triangle: B_aa's pairs once, as they are stored in both
    /// orders, and B_ca's, B_va's and B_cv's twice.
    fn gram(&mut self, gpu: &GpuResources, body: &mut Body<'_>, counts: &Counts) -> Status {
        let stage = scope!(info, "naf w");
        let (q, w) = (counts.aux, &mut self.w);
        let ld = blas_extent("nevpt2 naf: n_aux", q)?;
        gpu.stream().zero(w)?;
        for (block, weight) in body.resident.iter().zip([1.0, 2.0, 2.0]) {
            let k = pairs(block.len(), q)?;
            gpu.syrk(LOWER, OP_N, ld, k, weight, block, ld, 1.0, w, ld)?;
        }
        for run in chunk_ranges(0..counts.core * counts.virt, body.mo.len() / q) {
            let mut up = part_mut(&mut body.mo, 0, run.len() * q);
            let k = pairs(up.len(), q)?;
            upload_run(gpu, &mut up, &mut body.h_mo, &run, q)?;
            gpu.syrk(LOWER, OP_N, ld, k, 2.0, &up, ld, 1.0, w, ld)?;
        }
        stage.end([gpu.stream()])
    }

    /// W's eigenvectors over it, the eigenvalues ascending, and how many of
    /// its `q` are under the threshold: the leading columns, dropped.
    fn eigen(&mut self, gpu: &GpuResources, q: usize) -> Result<usize> {
        let _stage = scope!(info, "naf eigensolve");
        gpu.syevd(
            q,
            &mut self.w,
            &mut self.values,
            &mut self.work,
            &mut self.info,
        )?;
        let on = gpu.stream();
        let values = fb_mcscf::home(&mut self.h_values, "nevpt2 naf's eigenvalues'");
        let flag = fb_mcscf::home(&mut self.h_info, "nevpt2 naf's flag's");
        let read = on
            .download(values, &self.values)?
            .join(on.download(flag, &self.info)?)?;
        let (values, flag) = turn_read!(read)?;
        let code = flag[0];
        // W is positive semidefinite, so an eigenvalue under zero is
        // rounding, and a threshold of 0 keeps its function too.
        let dropped = match self.threshold > 0.0 {
            true => values.partition_point(|&x| x < self.threshold),
            false => 0,
        };
        let discarded: f64 = values[..dropped].iter().sum();
        let whole: f64 = values.iter().sum();
        (self.h_values, self.h_info) = (Some(values), Some(flag));
        if code != 0 {
            return Err(Error::numerical(format!(
                "nevpt2: the eigensolve of the auxiliary functions' W returned flag {code}"
            )));
        }
        if dropped == q {
            return Err(Error::config(format!(
                "[nevpt2] naf_threshold = {:e} keeps none of the {q} auxiliary functions, whose \
                 eigenvalues sum to {whole:e} Eh",
                self.threshold
            )));
        }
        log::info!(
            "nevpt2: natural auxiliary functions: {} of {q} kept at {:e} Eh, the discarded \
             weight {discarded:e} of {whole:e} Eh",
            q - dropped,
            self.threshold
        );
        Ok(dropped)
    }

    /// Each block `VᵀB`, V the eigenvectors past the first `dropped`: the
    /// resident ones through the transforms' scratch, which holds any of
    /// them whole, and B_cv a run of pairs at a time on the host.
    fn apply(
        &self,
        gpu: &GpuResources,
        body: &mut Body<'_>,
        counts: &Counts,
        dropped: usize,
    ) -> Status {
        let stage = scope!(info, "naf project");
        let (q, kept, on) = (counts.aux, counts.aux - dropped, gpu.stream());
        let ld = blas_extent("nevpt2 naf: n_aux", q)?;
        let ld_kept = blas_extent("nevpt2 naf: the kept functions", kept)?;
        let v = part(&self.w, dropped * q, kept * q);
        let project = |b: &Part<'_, f64>, to: &mut PartMut<'_, f64>| {
            let n = pairs(b.len(), q)?;
            gpu.gemm(
                OP_T, OP_N, ld_kept, n, ld, 1.0, &v, ld, b, ld, 0.0, to, ld_kept,
            )
        };
        for block in &mut body.resident {
            let len = block.len() / q * kept;
            let mut to = part_mut(&mut body.mo, 0, len);
            project(&part(block, 0, block.len()), &mut to)?;
            on.copy_device(&mut part_mut(block, 0, len), &to)?;
        }
        // A run comes down over the head of B_cv's own host end: it ends at
        // or before where the next run, still to go up, begins, since a
        // kept row is no longer than a whole one.
        let staged = body.h_stage.as_ref().map_or(0, |h| h.len());
        let width = (body.mo.len() / (2 * q)).min(staged / kept);
        for run in chunk_ranges(0..counts.core * counts.virt, width.max(1)) {
            let (mut up, mut rest) = split_at_mut(&mut body.mo, run.len() * q);
            let mut down = part_mut(&mut rest, 0, run.len() * kept);
            upload_run(gpu, &mut up, &mut body.h_mo, &run, q)?;
            project(&part(&up, 0, run.len() * q), &mut down)?;
            let end = fb_mcscf::home(&mut body.h_stage, "nevpt2 streamed blocks'");
            let end = turn_read!(on.download(end, &down)?)?;
            let mut host = fb_mcscf::home(&mut body.h_mo, "transform's");
            host[run.start * kept..run.end * kept].copy_from_slice(&end[..down.len()]);
            (body.h_mo, body.h_stage) = (Some(host), Some(end));
        }
        stage.end([on])
    }
}

/// The pairs of `len` doubles of a block over `q` functions, a BLAS extent.
fn pairs(len: usize, q: usize) -> Result<i32> {
    blas_extent("nevpt2 naf: a run of orbital pairs", len / q)
}

/// B_cv's pairs `run`, `q` doubles each, from the host end up into `to`,
/// waited on so the host end comes home.
fn upload_run(
    gpu: &GpuResources,
    to: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<PinnedScratch<'_, f64>>,
    run: &Range<usize>,
    q: usize,
) -> Status {
    let width = blas_extent("nevpt2 naf: n_aux", q)?;
    let count = pairs(run.len() * q, q)?;
    let end = fb_mcscf::home(host, "transform's");
    let from = (end, run.start * q);
    let copy = gpu
        .stream()
        .upload_2d(to, width, from, width, (width, count))?;
    *host = Some(turn_read!(copy)?);
    Ok(())
}
