//! What a [`Step::write`](crate::flow::Step::write) is lent of its step's
//! scratch: the pinned staging of its downloads, and no slice of it before a
//! download has been waited for.

use fb_core::error_handling::{Error, Result};

use crate::budget::{Lease, PinnedScratch, Plain, Span};
use crate::device::{DeviceSlice, Stream};
use crate::flow::{GpuStreams, Held, StepStreams};

/// A step's scratch for its `write`: the pinned staging of its downloads,
/// reached only through [`WriteScratch::end`].
///
/// The body's lease ended with the body, before the step-end sync, so a
/// copy whose `Pending` the body dropped may still be reading these bytes
/// (`docs/step.md`, "compute, load and write"). So a `write` carves no
/// slice of them, as a body carves one from its [`Lease`]:
///
/// ```compile_fail,E0599
/// use fb_core_gpu::budget::Layout;
/// use fb_core_gpu::flow::WriteScratch;
///
/// fn write(scratch: &WriteScratch<'_>) {
///     let mut staged = scratch.pinned(0, Layout::new().span::<f64>(4));
///     staged[0] = 1.0; // the body's upload may still be reading it
/// }
/// ```
///
/// It joins the step's streams, downloads and waits, and has the slice
/// then, for the host to read and to write:
///
/// ```no_run
/// use fb_core::error_handling::Status;
/// use fb_core_gpu::budget::Layout;
/// use fb_core_gpu::device::DeviceSlice;
/// use fb_core_gpu::flow::{Held, StepStreams, WriteScratch};
///
/// fn write(
///     (a, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
///     held: &Held<'_>,
///     streams: &StepStreams,
///     scratch: &WriteScratch<'_>,
/// ) -> Status {
///     let end = scratch.end(held, streams, 0)?;
///     let staging = end.staging(Layout::new().span::<f64>(4));
///     let mut staged = end.read(staging, a)?;
///     staged[0] = 1.0;
///     let _staged = end.read(staged.into(), b)?; // the next piece
///     Ok(())
/// }
/// ```
pub struct WriteScratch<'a> {
    /// The step's region leased again for the write, nothing carved.
    pub(super) lease: &'a Lease<'a>,
}

impl WriteScratch<'_> {
    /// The stream the step's work on `gpu` ends on, `gpu`'s own where the
    /// step holds its lock, else the step's first there, with every other
    /// stream that work may be on joined into it: the step's on every GPU,
    /// and the own stream of every GPU it holds, since a copy of `gpu`'s
    /// staging may be on any of them. No host wait.
    ///
    /// # Errors
    /// A fork's or a join's failure; `InvalidConfig` with no stream of the
    /// step on `gpu`, or on another GPU it holds, whose own stream is joined
    /// through the step's first there.
    pub fn end<'e>(
        &'e self,
        held: &'e Held<'_>,
        streams: &'e StepStreams,
        gpu: usize,
    ) -> Result<WriteEnd<'e>> {
        let sides = |gpu: usize| {
            (streams.gpus().iter())
                .find(|g| g.gpu() == gpu)
                .map_or(&[][..], |g| g.streams())
        };
        let none = |gpu: usize| {
            Error::config(format!(
                "step '{}' reads device memory in its write with no stream of its own on gpu {gpu}",
                self.lease.step
            ))
        };
        let end = match held.own_streams().find(|&(g, _)| g == gpu) {
            Some((_, own)) => own,
            None => sides(gpu).first().ok_or_else(|| none(gpu))?.stream(),
        };
        for (g, own) in held.own_streams().filter(|&(g, _)| g != gpu) {
            let first = sides(g).first().ok_or_else(|| none(g))?;
            first.fork_from(own)?;
        }
        for side in streams.gpus().iter().flat_map(GpuStreams::streams) {
            if !std::ptr::eq(side.stream(), end) {
                side.record_join()?;
                side.join_into(end)?;
            }
        }
        Ok(WriteEnd {
            lease: self.lease,
            gpu,
            end,
        })
    }
}

/// The stream a step's `write` downloads on: what is enqueued on it runs
/// after all the step enqueued before [`WriteScratch::end`] made it.
pub struct WriteEnd<'e> {
    lease: &'e Lease<'e>,
    gpu: usize,
    end: &'e Stream,
}

impl<'e> WriteEnd<'e> {
    /// The staging `span` of the step's pinned region on the end's GPU.
    ///
    /// # Panics
    /// If the span is past what the step's `mem_budget` declared, or meets
    /// staging already carved for this write.
    #[track_caller]
    #[must_use]
    pub fn staging<T: Plain>(&self, span: Span<T>) -> Staging<'e, T> {
        Staging(self.lease.pinned(self.gpu, span))
    }

    /// Device `src` downloaded into the head of `staging`, its first
    /// `src.len()` elements, and waited for: the write's named host wait
    /// (`docs/programming_model.md`, "Granularity"). The step's earlier
    /// copies of these bytes have run when it returns, whatever `src`'s
    /// length.
    ///
    /// # Errors
    /// The download's failure, or a fault of the step's work the wait
    /// surfaces.
    ///
    /// # Panics
    /// If `src` is longer than `staging`, or on another device than the
    /// end's.
    #[track_caller]
    pub fn read<T: Plain>(
        &self,
        staging: Staging<'e, T>,
        src: &impl DeviceSlice<T>,
    ) -> Result<PinnedScratch<'e, T>> {
        let read = self.end.download(staging.0, src)?;
        #[expect(
            clippy::disallowed_methods,
            reason = "a step's write reads a device array for its file after the step's last enqueue (docs/programming_model.md, \"Granularity\")"
        )]
        read.sync()
    }
}

/// The host end of a `write`'s download: pinned scratch the step's work may
/// still be reading, so no slice, until [`WriteEnd::read`] returns it as
/// one.
///
/// ```compile_fail,E0608
/// use fb_core_gpu::flow::Staging;
///
/// fn write(staging: &Staging<'_, f64>) -> f64 {
///     staging[0] // read it through `WriteEnd::read`
/// }
/// ```
pub struct Staging<'a, T>(PinnedScratch<'a, T>);

impl<T: Plain> Staging<'_, T> {
    /// The elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether it holds no element.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The staging of the next piece, its slice given up.
impl<'a, T> From<PinnedScratch<'a, T>> for Staging<'a, T> {
    fn from(staged: PinnedScratch<'a, T>) -> Self {
        Self(staged)
    }
}
