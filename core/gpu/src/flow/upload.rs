//! A host step's uploads: its staged bytes copied to each GPU its `Output`
//! is on, on the step's streams, or straight into a host-backed plan's
//! buffers; and a packed triangle's, written out as the full matrix.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core::primitives::{triangle_len, unpack_lower};

use crate::budget::{DeviceBuf, Layout, Lease, PinnedScratch, Span};
use crate::device::{ForkStream, upload_each};
use crate::flow::StepStreams;
use crate::launch;

/// A host step's staging, one layout for `mem_budget`'s declaration and
/// the body's carving: `len` doubles, the host end of its upload
/// ([`upload`]), or a packed triangle's device end ([`upload_triangle`]).
#[must_use]
pub fn staging(len: usize) -> (Layout, Span<f64>) {
    let mut l = Layout::new();
    let span = l.span(len);
    (l, span)
}

/// `dsts` split by where the bytes go: the leading GPUs with no stream of
/// the step's, whose buffers must be host-backed, as their host memory;
/// then each later GPU, its index, its first stream and its buffer.
///
/// # Errors
/// `InvalidConfig` for a GPU the step has no stream on whose buffer is not
/// host-backed, or one with no stream after one with a stream.
#[expect(clippy::type_complexity, reason = "one split, named by its doc")]
fn by_stream<'s, 'd>(
    streams: &'s StepStreams,
    dsts: &'d mut [DeviceBuf<f64>],
) -> Result<(
    Vec<&'d mut [f64]>,
    Vec<(usize, &'s ForkStream, &'d mut DeviceBuf<f64>)>,
)> {
    let stream_of = |gpu: usize| {
        streams
            .gpus()
            .iter()
            .find(|g| g.gpu() == gpu)
            .and_then(|g| g.streams().first())
    };
    let lead = (0..dsts.len())
        .take_while(|&gpu| stream_of(gpu).is_none())
        .count();
    let (host_backed, on_streams) = dsts.split_at_mut(lead);
    let hosts = host_backed
        .iter_mut()
        .enumerate()
        .map(|(gpu, dst)| {
            dst.host().ok_or_else(|| {
                Error::config(format!(
                    "a host step uploads to gpu {gpu}, which it has no stream on"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let devices = on_streams
        .iter_mut()
        .enumerate()
        .map(|(i, dst)| {
            let gpu = lead + i;
            stream_of(gpu).map(|s| (gpu, s, dst)).ok_or_else(|| {
                Error::config(format!(
                    "a host step uploads to gpu {gpu}, which it has no stream on, after a GPU it has one on"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((hosts, devices))
}

/// A host step's copies: its staged bytes into `dsts[gpu]` on each `gpu`
/// in turn, on the step's stream there, under one `Pending` ([`upload_each`]),
/// so one staging serves every GPU.
///
/// The `Pending` is dropped: the staged bytes are scratch of the step's
/// lease, carved until the body returns, and no other step's until the
/// wrapper's step-end sync, so its leak costs nothing; the step's own
/// `write` waits for the copy before the host writes there
/// ([`PinnedScratch`]). On a host-backed
/// plan, with no device behind the GPUs, the bytes go straight into each
/// buffer's host memory.
///
/// # Errors
/// An enqueue's failure; `InvalidConfig` for a GPU of `dsts`
/// the step has no stream on whose buffer is not host-backed, or one with
/// no stream after one with a stream.
pub fn upload(
    streams: &StepStreams,
    dsts: &mut [DeviceBuf<f64>],
    staged: PinnedScratch<'_, f64>,
) -> Status {
    let (hosts, devices) = by_stream(streams, dsts)?;
    for host in hosts {
        let n = host.len().min(staged.len());
        host[..n].copy_from_slice(&staged[..n]);
    }
    drop(upload_each(
        staged,
        devices.into_iter().map(|(_, s, dst)| (s, dst)),
    )?);
    Ok(())
}

/// A host step's packed copies: the packed lower triangle of order `n` at
/// the front of `staged` uploaded, then written out as the full symmetric
/// matrix into `dsts[gpu]` on each GPU.
///
/// The upload is half the square's bytes, into each GPU's
/// triangle in the step's device scratch (a [`staging`] of
/// [`triangle_len`]`(n)` on each GPU) under one `Pending`, as [`upload`]'s;
/// the unpack runs on the same stream there ([`launch::unpack_lower`]), so
/// no host unpack is on the path.
/// On a host-backed plan each buffer's host memory takes the triangle and
/// unpacks it in place ([`unpack_lower`]).
///
/// # Errors
/// An enqueue's failure, the unpack's launch's; `InvalidConfig` for a GPU of `dsts`
/// the step has no stream on whose buffer is not host-backed, or one with
/// no stream after one with a stream.
#[debug_requires(le!(triangle_len(n), staged.len()), "staged holds the triangle")]
pub fn upload_triangle(
    streams: &StepStreams,
    scratch: &Lease<'_>,
    n: usize,
    dsts: &mut [DeviceBuf<f64>],
    staged: PinnedScratch<'_, f64>,
) -> Status {
    let len = triangle_len(n);
    let (hosts, devices) = by_stream(streams, dsts)?;
    for host in hosts {
        host[..len].copy_from_slice(&staged[..len]);
        unpack_lower(n, host);
    }
    let mut triangles = devices
        .into_iter()
        .map(|(gpu, s, dst)| (s, scratch.device(gpu, staging(len).1), dst))
        .collect::<Vec<_>>();
    drop(upload_each(
        staged,
        triangles.iter_mut().map(|(s, tri, _)| (*s, tri)),
    )?);
    for (s, tri, dst) in &mut triangles {
        launch::unpack_lower(s.stream(), n, tri, *dst)?;
    }
    Ok(())
}
