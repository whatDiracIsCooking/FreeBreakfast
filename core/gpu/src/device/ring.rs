//! A ring of one: a pinned buffer's host end on a [`ForkStream`] of its
//! own, home or held by the copy that last used it, and the one wait a
//! phase's ring makes before it reads or rewrites that host end
//! (`docs/gpu_layer.md`, "The runtime").

#![forbid(unsafe_code)]

use std::ops::{Deref, DerefMut};

use fb_core::error_handling::Result;

use crate::device::fork::ForkStream;
use crate::device::slice::{DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut};
use crate::device::stream::{Pending, Stream};

/// A ring of one's buffer, its host end: home, or held by the copy that
/// last used it, an upload's (`UPLOAD`, the default) or a download's. The
/// buffer's copies go through one [`ForkStream`] of its own, so the wait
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
            #[allow(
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
}
