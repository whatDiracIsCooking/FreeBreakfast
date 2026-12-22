//! A host step's uploads: its staged bytes copied to each GPU its `Output`
//! is on, on the step's streams, or straight into a host-backed plan's
//! buffers; and a packed triangle's, written out as the full matrix.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;

use crate::budget::{DeviceBuf, DeviceScratch, Layout, Lease, PinnedScratch, Span};
use crate::device::{ForkStream, Stream, upload_each};
use crate::flow::StepStreams;

/// A host step's staging, one layout for `mem_budget`'s declaration and
/// the body's carving: `len` doubles, the host end of its upload
/// ([`upload`]), or a packed triangle's device end ([`upload_triangle`]).
#[must_use]
pub fn staging(len: usize) -> (Layout, Span<f64>) {
    let mut l = Layout::new();
    let span = l.span(len);
    (l, span)
}

/// The length of the packed lower triangle of order `n`, `n (n + 1) / 2`.
#[must_use]
pub fn triangle_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The packed lower triangle at the front of `full` (`(p, q)`, `q <= p`,
/// at `p (p + 1) / 2 + q`) written out over it as the full symmetric
/// `n × n` matrix, in place: a host-backed GPU's copy, and a host copy.
#[debug_requires(le!(n * n, full.len()), "full holds the n × n matrix")]
pub fn unpack_lower_in_place(n: usize, full: &mut [f64]) {
    // Row p of the triangle moves from p (p + 1) / 2 to n p, the last row
    // first: its new place is at or past its old one and past every
    // earlier row's old place, so each row moves before it is overwritten.
    for p in (0..n).rev() {
        let from = p * (p + 1) / 2;
        full.copy_within(from..=from + p, n * p);
    }
    for p in 0..n {
        for q in 0..p {
            full[q * n + p] = full[p * n + q];
        }
    }
}

/// `dsts` split by where the bytes go: the leading GPUs with no stream of
/// the step's, whose buffers must be host-backed, as their host memory;
/// then each later GPU, its index, its first stream and its buffer.
///
/// # Errors
/// `InvalidConfig` for a GPU the step has no stream on whose buffer is not
/// host-backed, or one with no stream after one with a stream.
#[allow(clippy::type_complexity, reason = "one split, named by its doc")]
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
/// so one staging serves every GPU. The `Pending` is dropped: the staged bytes are a
/// tenant of the step's lease, carved until the lease drops after the
/// wrapper's step-end sync, so its leak costs nothing. On a host-backed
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
/// the front of `staged` uploaded, half the square's bytes, into each GPU's
/// triangle in the step's device scratch (a [`staging`] of
/// [`triangle_len`]`(n)` on each GPU) under one `Pending`, as [`upload`]'s,
/// then written out as the full symmetric matrix into `dsts[gpu]` on the
/// same stream there by `unpack`, the kernel a caller launches
/// (`fb_integrals_sys::unpack_lower`), so no host unpack is on the path.
/// On a host-backed plan each buffer's host memory takes the triangle and
/// unpacks it in place ([`unpack_lower_in_place`]).
///
/// # Errors
/// An enqueue's failure, `unpack`'s; `InvalidConfig` for a GPU of `dsts`
/// the step has no stream on whose buffer is not host-backed, or one with
/// no stream after one with a stream.
#[debug_requires(le!(triangle_len(n), staged.len()), "staged holds the triangle")]
pub fn upload_triangle(
    streams: &StepStreams,
    scratch: &Lease<'_>,
    n: usize,
    dsts: &mut [DeviceBuf<f64>],
    staged: PinnedScratch<'_, f64>,
    unpack: impl Fn(&Stream, usize, &DeviceScratch<'_, f64>, &mut DeviceBuf<f64>) -> Status,
) -> Status {
    let len = triangle_len(n);
    let (hosts, devices) = by_stream(streams, dsts)?;
    for host in hosts {
        host[..len].copy_from_slice(&staged[..len]);
        unpack_lower_in_place(n, host);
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
        unpack(s.stream(), n, tri, dst)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::unpack_lower_in_place;

    /// The triangle at the front, written out in place, is the symmetric
    /// matrix element for element, for every order through 9, and with a
    /// tail past `n²`, which is left alone.
    #[test]
    #[allow(
        clippy::disallowed_macros,
        reason = "a test's matrices, outside any step's body"
    )]
    fn the_triangle_unpacks_in_place() {
        let entry = |p: usize, q: usize| (p.max(q) * 100 + p.min(q)) as f64;
        for n in 0..10 {
            let mut full = vec![-1.0; n * n + 3];
            let mut at = 0;
            for p in 0..n {
                for q in 0..=p {
                    full[at] = entry(p, q);
                    at += 1;
                }
            }
            unpack_lower_in_place(n, &mut full);
            for p in 0..n {
                for q in 0..n {
                    assert_eq!(full[p * n + q], entry(p, q), "n {n}, ({p}, {q})");
                }
            }
            assert_eq!(full[n * n..], [-1.0; 3], "n {n}: the tail");
        }
    }
}
