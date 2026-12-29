//! A ring of one: a pinned buffer's host end on a [`ForkStream`] of its
//! own, home or held by the copy that last used it, and the one wait a
//! phase's ring makes before it reads or rewrites that host end
//! (`docs/gpu_layer.md`, "The runtime"); and a host slice longer than the
//! host end copied through it a piece of the end's length at a time.

#![forbid(unsafe_code)]

use std::ops::{Deref, DerefMut};

use contracts::requires;
use fb_core::error_handling::Result;
use fb_core::{le, lt};

use crate::device::fork::ForkStream;
use crate::device::slice::{DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, part, part_mut};
use crate::device::stream::{Pending, Stream};

/// A ring of one's buffer, its host end: home, or held by the copy that
/// last used it, an upload's (`UPLOAD`, the default) or a download's.
///
/// The buffer's copies go through one [`ForkStream`] of its own, so the wait
/// [`home`](Ring::home) makes is for that buffer's copies and no other
/// work's: never a GPU's stream or the device.
///
/// A phase's staging is one, uploaded a block at a time; its landing a
/// second, on the same fork stream:
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::device::{DeviceSliceMut, ForkStream, HostSlice, Ring, Stream};
/// use std::ops::DerefMut;
///
/// fn blocks<'s, H: HostSlice<f64> + DerefMut<Target = [f64]>>(
///     gpu: &Stream,
///     ring: &'s ForkStream,
///     staging: H,
///     host: &[f64],
///     dst: &mut impl DeviceSliceMut<f64>,
/// ) -> Result<H> {
///     let mut staging = Ring::Home(staging);
///     for block in host.chunks(dst.len()) {
///         // The last copy waited for, the block in, up behind what last read `dst`.
///         staging = Ring::upload(gpu, ring, staging.fill(block)?, dst, true)?;
///         // ... the GPU's stream reads `dst` here ...
///     }
///     staging.home()
/// }
/// ```
pub enum Ring<'s, H, const UPLOAD: bool = true> {
    /// No copy holds the host end.
    Home(H),
    /// The copy that last used the host end holds it until its wait.
    Copy(Pending<'s, H, UPLOAD>),
}

impl<'s, H, const UPLOAD: bool> Ring<'s, H, UPLOAD> {
    /// The host end, once the copy that last used it has run, its bytes as
    /// that copy left them.
    ///
    /// # Errors
    /// A fault of the enqueued work, surfaced by the wait; the host end is
    /// then leaked ([`Pending::sync`]).
    #[track_caller]
    pub fn home(self) -> Result<H> {
        match self {
            Ring::Home(host) => Ok(host),
            #[expect(
                clippy::disallowed_methods,
                reason = "a ring waits on one ring buffer's copy before it reads or rewrites that ring buffer's host end, on the buffer's own stream (docs/gpu_layer.md, \"The runtime\")"
            )]
            Ring::Copy(copy) => copy.sync(),
        }
    }

    /// The host end, once home ([`home`](Ring::home)), with `src` copied
    /// into its head.
    ///
    /// # Errors
    /// [`home`](Ring::home)'s.
    ///
    /// # Panics
    /// When `src` is longer than the host end.
    #[track_caller]
    pub fn fill<T: Copy>(self, src: &[T]) -> Result<H>
    where
        H: DerefMut<Target = [T]>,
    {
        let mut host = self.home()?;
        host[..src.len()].copy_from_slice(src);
        Ok(host)
    }

    /// The host end, once home ([`home`](Ring::home)), with its head
    /// copied out into `task`, the host's end the copy was for.
    ///
    /// # Errors
    /// [`home`](Ring::home)'s.
    ///
    /// # Panics
    /// When `task` is longer than the host end.
    #[track_caller]
    pub fn land<T: Copy>(self, task: &mut [T]) -> Result<H>
    where
        H: Deref<Target = [T]>,
    {
        let host = self.home()?;
        task.copy_from_slice(&host[..task.len()]);
        Ok(host)
    }
}

impl<'s, H> Ring<'s, H> {
    /// `host`'s head uploaded into device `dst` on `side`, and `side`
    /// joined back into `parent`, so what is enqueued on `parent` next
    /// waits for the copy. With `fork`, `side` is first forked from
    /// `parent`, behind whatever last read or wrote `dst`; without, the
    /// copy runs beside what `parent` holds, which must not touch `dst`.
    ///
    /// # Errors
    /// The failure of the fork, the enqueue or a join's record or wait
    /// ([`Stream::upload`], [`ForkStream`]).
    #[track_caller]
    pub fn upload<T: Copy>(
        parent: &Stream,
        side: &'s ForkStream,
        host: H,
        dst: &mut impl DeviceSliceMut<T>,
        fork: bool,
    ) -> Result<Self>
    where
        H: HostSlice<T>,
    {
        if fork {
            side.fork_from(parent)?;
        }
        let copy = side.stream().upload(dst, host)?;
        side.record_join()?;
        side.join_into(parent)?;
        Ok(Ring::Copy(copy))
    }

    /// `src` uploaded into the head of device `dst` through `host`, a piece
    /// of the host end's length at a time, each piece as
    /// [`upload`](Ring::upload) with `fork` the first piece's, and each
    /// rewrite of the host end after [`home`](Ring::home)'s wait. The last
    /// piece's copy holds the host end, so the caller enqueues what reads
    /// `dst` before it waits. Several runs are one call a run, the ring
    /// handed from each to the next ([`home`](Ring::home) gives the host
    /// end) and `fork` the first run's:
    ///
    /// ```no_run
    /// use fb_core::error_handling::Result;
    /// use fb_core_gpu::device::{DeviceSliceMut, ForkStream, HostSlice, Ring, Stream, part_mut};
    /// use std::ops::DerefMut;
    ///
    /// fn two_runs<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
    ///     gpu: &Stream,
    ///     ring: &ForkStream,
    ///     end: H,
    ///     (a, b): (&[f64], &[f64]),
    ///     dst: &mut impl DeviceSliceMut<f64>,
    /// ) -> Result<H> {
    ///     let up = Ring::upload_chunked(gpu, ring, end, a, dst, true)?;
    ///     let up = Ring::upload_chunked(gpu, ring, up.home()?, b, &mut part_mut(dst, a.len(), b.len()), false)?;
    ///     // ... the GPU's stream reads `dst` here ...
    ///     up.home()
    /// }
    /// ```
    ///
    /// # Errors
    /// [`upload`](Ring::upload)'s and [`home`](Ring::home)'s; the host end
    /// is then leaked.
    #[requires(le!(src.len(), dst.len()), "the device end holds the host slice")]
    #[debug_requires(lt!(0, HostSlice::len(&host)), "the host end holds an element")]
    #[track_caller]
    pub fn upload_chunked<T: Copy>(
        parent: &Stream,
        side: &'s ForkStream,
        host: H,
        src: &[T],
        dst: &mut impl DeviceSliceMut<T>,
        fork: bool,
    ) -> Result<Self>
    where
        H: HostSlice<T> + DerefMut<Target = [T]>,
    {
        let len = HostSlice::len(&host);
        let mut ring = Ring::Home(host);
        for (p, piece) in src.chunks(len).enumerate() {
            let to = &mut part_mut(dst, p * len, piece.len());
            ring = Ring::upload(parent, side, ring.fill(piece)?, to, fork && p == 0)?;
        }
        Ok(ring)
    }
}

impl<'s, H> Ring<'s, H, false> {
    /// Device `src` downloaded into `host`'s head on `side`, forked from
    /// `parent` behind `src`'s last write and joined back into it.
    ///
    /// # Errors
    /// The failure of the fork, the enqueue or a join's record or wait
    /// ([`Stream::download`], [`ForkStream`]).
    #[track_caller]
    pub fn download<T: Copy>(
        parent: &Stream,
        side: &'s ForkStream,
        host: H,
        src: &impl DeviceSlice<T>,
    ) -> Result<Self>
    where
        H: HostSliceMut<T>,
    {
        side.fork_from(parent)?;
        let copy = side.stream().download(host, src)?;
        side.record_join()?;
        side.join_into(parent)?;
        Ok(Ring::Copy(copy))
    }

    /// The head of device `src` downloaded into `dst` through `host`, a
    /// piece of the host end's length at a time, each piece as
    /// [`download`](Ring::download) and landed in `dst` after
    /// [`home`](Ring::home)'s wait; the host end once the last piece has
    /// landed. Several runs are one call a run.
    ///
    /// ```no_run
    /// use fb_core::error_handling::Result;
    /// use fb_core_gpu::device::{DeviceSlice, ForkStream, HostSliceMut, Ring, Stream};
    /// use std::ops::Deref;
    ///
    /// fn back<H: HostSliceMut<f64> + Deref<Target = [f64]>>(
    ///     gpu: &Stream,
    ///     ring: &ForkStream,
    ///     end: H,
    ///     src: &impl DeviceSlice<f64>,
    ///     dst: &mut [f64],
    /// ) -> Result<H> {
    ///     Ring::download_chunked(gpu, ring, end, src, dst)
    /// }
    /// ```
    ///
    /// # Errors
    /// [`download`](Ring::download)'s and [`home`](Ring::home)'s; the host
    /// end is then leaked.
    #[requires(le!(dst.len(), src.len()), "the device end holds the host slice")]
    #[debug_requires(lt!(0, HostSlice::len(&host)), "the host end holds an element")]
    #[track_caller]
    pub fn download_chunked<T: Copy>(
        parent: &Stream,
        side: &'s ForkStream,
        host: H,
        src: &impl DeviceSlice<T>,
        dst: &mut [T],
    ) -> Result<H>
    where
        H: HostSliceMut<T> + Deref<Target = [T]>,
    {
        let len = HostSlice::len(&host);
        let mut host = host;
        for (p, piece) in dst.chunks_mut(len).enumerate() {
            let from = part(src, p * len, piece.len());
            host = Ring::download(parent, side, host, &from)?.land(piece)?;
        }
        Ok(host)
    }
}

#[cfg(test)]
mod tests;
