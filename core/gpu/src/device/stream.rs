//! A stream on one device, its copies and fills, and an event.

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use contracts::requires;
use fb_core::error_handling::{Result, Status, check_or_abort};
use fb_core::{eq, le};
use wwr_sys::{wwr_event, wwr_memcpy_kind, wwr_stream};

use crate::device::fork::ForkStream;
use crate::device::slice::{
    DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, device_of, write_address,
};
use crate::device::{ScopedDevice, extent, log_destroy, runtime_status};

/// `cudaStreamNonBlocking` / `hipStreamNonBlocking`: the stream does not
/// synchronize with the legacy default stream.
const NON_BLOCKING: u32 = 0x1;

/// `cudaEventDisableTiming` / `hipEventDisableTiming`: the event records
/// no time, which nothing here reads, so its record and its wait are the
/// cheaper kind.
const DISABLE_TIMING: u32 = 0x2;

/// The host waits of the process so far, and the nanoseconds blocked in
/// them.
static SYNCS: AtomicU64 = AtomicU64::new(0);
static SYNC_NANOS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// This thread's host waits, for a test's exact count beside other
    /// tests' threads.
    pub(crate) static THREAD_WAITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The count of host waits so far, by any thread, and the time their callers spent blocked in them.
///
/// The waits are each [`Stream::sync`] and each [`Event::sync`], so each [`Pending::sync`], which
/// is its event's. A measurement, read as a difference over a span in which one step runs.
pub fn sync_meter() -> (u64, Duration) {
    (
        SYNCS.load(Ordering::Relaxed),
        Duration::from_nanos(SYNC_NANOS.load(Ordering::Relaxed)),
    )
}

/// Count one host wait begun at `start` in [`sync_meter`].
fn waited(start: Instant) {
    SYNCS.fetch_add(1, Ordering::Relaxed);
    let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    SYNC_NANOS.fetch_add(nanos, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_WAITS.with(|w| w.set(w.get() + 1));
}

/// A non-blocking stream on one device, destroyed on drop.
///
/// `Send` and `Sync`: a step runs on whichever worker picks it up, and its
/// streams move with it.
pub struct Stream {
    raw: wwr_stream,
    physical: i32,
}

/// A copy between host and device in flight on a stream, holding its host
/// end, and an event recorded on the stream after the copy: what
/// [`Stream::upload`] and [`Stream::download`] return.
///
/// **Its scope.** Only the host end of a host↔device copy has a
/// `Pending`, and only for that copy. Device buffers never do: a kernel,
/// [`Stream::copy_device`] and [`Stream::fill`] take them by `&` or
/// `&mut`, and the step-end sync keeps them alive. Order between streams
/// is a [`ForkStream`]'s fork or join, never a `Pending`.
///
/// **Why the host end moves in.** An asynchronous copy keeps a raw pointer
/// into host memory after the call returns, so a borrow that ended with
/// the call would let safe code rewrite or free memory the copy still
/// reads or writes. An event cannot help: it orders the GPU, not the host.
/// So the host end is the `Pending`'s, and nothing can reach it while the
/// copy may still run:
///
/// ```compile_fail,E0382
/// use fb_core_gpu::device::{DeviceSliceMut, HostSliceMut, Stream};
///
/// fn rewrite(
///     stream: &Stream,
///     dst: &mut impl DeviceSliceMut<f64>,
///     mut staged: impl HostSliceMut<f64>,
/// ) {
///     let copy = stream.upload(dst, staged).unwrap();
///     let _ = staged.as_mut_ptr(); // the host end is the copy's `Pending`'s
///     let _ = copy.sync();
/// }
/// ```
///
/// **The wait.** [`Pending::sync`] waits on the event, so for the copy and
/// what the stream held before it, never for work enqueued after, and
/// hands the host end back. Several copies on one stream read together
/// are one wait: [`Pending::join`] makes one `Pending` of two, holding both
/// host ends, and [`Pending::join_all`] one of a first and any number
/// more, each with an event recorded after them all:
///
/// ```no_run
/// use fb_core_gpu::device::{DeviceSlice, HostSliceMut, Stream};
/// use fb_core::error_handling::Result;
///
/// fn both<H: HostSliceMut<f64>>(
///     stream: &Stream,
///     (a, b): (H, H),
///     (d_a, d_b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
/// ) -> Result<(H, H)> {
///     let a = stream.download(a, d_a)?;
///     let b = stream.download(b, d_b)?;
///     a.join(b)?.sync() // the one wait
/// }
/// ```
///
/// One host end goes to several streams in one `Pending`, the same bytes
/// to each GPU: [`Pending::and_upload`] enqueues a second upload of it and
/// joins that copy to the `Pending`'s stream through the second stream's
/// [`ForkStream`] join, so its one wait covers both:
///
/// ```no_run
/// use fb_core_gpu::device::{DeviceSliceMut, ForkStream, HostSlice, Stream};
/// use fb_core::error_handling::Status;
///
/// fn broadcast(
///     (gpu0, gpu1): (&Stream, &ForkStream),
///     (d0, d1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
///     staged: impl HostSlice<f64>,
/// ) -> Status {
///     let staged = gpu0.upload(d0, staged)?.and_upload(gpu1, d1)?.sync()?;
///     drop(staged); // both copies have run
///     Ok(())
/// }
/// ```
///
/// Only an upload's `Pending` takes a second copy: a download writes its
/// host end, so nothing may read it until the download has run. A
/// download's is a `Pending<'_, H, false>`, which has no
/// [`and_upload`](Pending::and_upload):
///
/// ```compile_fail,E0599
/// use fb_core_gpu::device::{
///     DeviceSlice, DeviceSliceMut, ForkStream, HostSlice, HostSliceMut, Stream,
/// };
///
/// fn read_while_written<H: HostSlice<f64> + HostSliceMut<f64>>(
///     stream: &Stream,
///     side: &ForkStream,
///     back: H,
///     src: &impl DeviceSlice<f64>,
///     dst: &mut impl DeviceSliceMut<f64>,
/// ) {
///     let copy = stream.download(back, src).unwrap();
///     let _ = copy.and_upload(side, dst); // the download may be writing it
/// }
/// ```
///
/// A ring rewrites a buffer's host end once the copy that read it has run:
/// each buffer goes through a stream of its own, so the wait on its
/// `Pending` is for that buffer's copies and no other's.
///
/// A `Pending` dropped unsynced leaks its host end, never freeing or
/// handing back memory a copy may still use. A lease's tenant costs
/// nothing that way (its bytes are the step's until the step-end sync); an
/// owned buffer stays allocated, so sync it to have it back.
///
/// `UPLOAD` says the copies only read the host end: true for an upload's,
/// false for a download's and for a join's.
#[must_use = "dropped unsynced, the `Pending` leaks its host end; `sync` hands it back"]
pub struct Pending<'s, H, const UPLOAD: bool = true> {
    stream: &'s Stream,
    /// Recorded on `stream` after every copy of the host end.
    done: Event,
    host: ManuallyDrop<H>,
}

/// A loop's turn read: the downloads' joined [`Pending`] synced, after the
/// turn's last enqueue; the host copies, or the sync's failure.
///
/// The one spelling of that read, its `allow` the expansion's, so a caller's crate carries none
/// (`docs/gpu_layer.md`, "The runtime").
#[macro_export]
macro_rules! turn_read {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "a loop deciding on the host reads its turn's results through their downloads' joined `Pending`, after the turn's last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

impl<H> Pending<'_, H> {
    /// Enqueue on `side`'s stream the upload of the head of the host end,
    /// its first `dst.len()` elements, into device `dst`, and join it to
    /// the `Pending`'s stream: `side`'s join event recorded after the copy
    /// ([`ForkStream::record_join`]), which the `Pending`'s stream waits
    /// for ([`ForkStream::join_into`]). The `Pending` returned covers both
    /// copies, and every copy this one covered, so its wait, or a sync of
    /// its stream begun after this, waits for them all. `side` may be on
    /// another device; the `Pending`'s stream then waits for that device's
    /// copy before anything enqueued on it after this call.
    ///
    /// # Errors
    /// The failure of the enqueue, an event's record or the wait; the
    /// host end is then leaked, since a copy of it may still run.
    #[requires(le!(dst.len(), self.host.len()), "the host end holds the device end")]
    #[requires(
        eq!(device_of(dst, side.stream().physical), Some(side.stream().physical)),
        "dst is on side's device"
    )]
    #[track_caller]
    pub fn and_upload<T: Copy>(
        self,
        side: &ForkStream,
        dst: &mut impl DeviceSliceMut<T>,
    ) -> Result<Self>
    where
        H: HostSlice<T>,
    {
        // No overflow: the device slice promises `len()` elements of memory.
        let bytes = dst.len() * size_of::<T>();
        // SAFETY: the host end holds at least `bytes` of host memory that only
        // the value reaches (`HostSlice`'s promise); every copy the `Pending`
        // covers only reads it (`UPLOAD`), and the `Pending` returned keeps
        // it, unread and unwritten, until its wait covers this copy too, or
        // leaks it, as does every error return here (the `Pending` has no
        // drop); `dst` is `bytes` of device memory with no other user until
        // the work enqueued here finishes (`DeviceSliceMut`'s).
        unsafe {
            side.stream().copy(
                write_address(dst, side.stream()).cast(),
                self.host.as_ptr().cast(),
                bytes,
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
            )
        }?;
        side.record_join()?;
        side.join_into(self.stream)?;
        // Recorded after the wait, so after both copies.
        self.stream.pending(self.host)
    }
}

impl<'s, H, const UPLOAD: bool> Pending<'s, H, UPLOAD> {
    /// One `Pending` of this copy and `other`'s, on one stream, holding
    /// both host ends: its event is recorded after both copies, so its
    /// [`sync`](Pending::sync) is one wait for both. The two events are
    /// destroyed.
    ///
    /// # Errors
    /// The failure of the event's record; both host ends are then leaked,
    /// since the copies may still run.
    #[requires(eq!(self.stream.raw(), other.stream.raw()), "both copies are on one stream")]
    #[track_caller]
    pub fn join<B, const OTHER: bool>(
        self,
        other: Pending<'s, B, OTHER>,
    ) -> Result<Pending<'s, (H, B), false>> {
        let host = ManuallyDrop::new((
            ManuallyDrop::into_inner(self.host),
            ManuallyDrop::into_inner(other.host),
        ));
        self.stream.pending(host)
    }

    /// One `Pending` of this copy and every copy of `rest`, all on one
    /// stream, holding every host end, `rest`'s in order: [`join`]'s form
    /// for a list.
    ///
    /// # Errors
    /// The failure of the event's record; every host end is then leaked,
    /// since the copies may still run.
    ///
    /// [`join`]: Pending::join
    #[requires(
        rest.iter().all(|p| std::ptr::eq(p.stream, self.stream)),
        "every copy is on one stream"
    )]
    #[track_caller]
    pub fn join_all<B, const OTHER: bool>(
        self,
        rest: Vec<Pending<'s, B, OTHER>>,
    ) -> Result<Pending<'s, (H, Vec<B>), false>> {
        let rest = rest
            .into_iter()
            .map(|p| ManuallyDrop::into_inner(p.host))
            .collect();
        let host = ManuallyDrop::new((ManuallyDrop::into_inner(self.host), rest));
        self.stream.pending(host)
    }

    /// The host end, once its copies have run: a wait on the event
    /// recorded after them, counted and timed in [`sync_meter`].
    ///
    /// # Errors
    /// A fault of the enqueued work, surfaced by the wait; the host end is
    /// then leaked, since the copy may not have run.
    #[track_caller]
    pub fn sync(self) -> Result<H> {
        let Pending { done, host, .. } = self;
        #[expect(
            clippy::disallowed_methods,
            reason = "the wrapper the lint names: a `Pending`'s wait is its event's, and its callers carry the allow"
        )]
        done.sync()?;
        Ok(ManuallyDrop::into_inner(host))
    }
}

// SAFETY: the raw stream is a runtime object, not tied to the thread that
// made it, and the runtime API is thread-safe: every call names the stream,
// and each method here makes its device current first. Moving the owner
// moves the pointer alone, destroyed once, by its drop.
unsafe impl Send for Stream {}
// SAFETY: as above. Every `&self` method is one enqueue, a wait or a sync
// on the live stream, which the runtime allows from several threads at
// once; the order of work two threads enqueue meanwhile is the callers' to
// keep, not memory safety. The drop takes the stream by value.
unsafe impl Sync for Stream {}

/// An event on one device, destroyed on drop: a point on a stream that something waits for.
///
/// The host waits for it ([`Event::sync`]), or, inside the module, another stream (a
/// [`ForkStream`]'s fork and join, a [`Pending`]'s). `Send` and `Sync`, as [`Stream`] is.
pub struct Event {
    raw: wwr_event,
    physical: i32,
}

// SAFETY: as `Stream`'s: a runtime object any thread may name, each method
// making its device current first.
unsafe impl Send for Event {}
// SAFETY: as `Stream`'s: a record, a wait on it or a sync is one runtime
// call, which the runtime allows from several threads at once.
unsafe impl Sync for Event {}

// The four above, checked at every build.
const _: () = {
    const fn shared_across_threads<T: Send + Sync>() {}
    shared_across_threads::<Stream>();
    shared_across_threads::<Event>();
};

impl Stream {
    /// A non-blocking stream on device `physical`, aborting at the caller's
    /// line if the runtime refuses.
    #[track_caller]
    pub fn new(physical: i32) -> Self {
        let _current = ScopedDevice::new(physical);
        let mut raw: wwr_stream = std::ptr::null_mut();
        // SAFETY: writes one handle through a valid local, with the device
        // current.
        check_or_abort(runtime_status("wwr_stream_create_with_flags", || unsafe {
            wwr_sys::wwr_stream_create_with_flags(&mut raw, NON_BLOCKING)
        }));
        Self { raw, physical }
    }

    /// The handle, for a launch wrapper's `extern "C"` call.
    pub fn raw(&self) -> wwr_stream {
        self.raw
    }

    /// The device the stream is on.
    pub fn physical(&self) -> i32 {
        self.physical
    }

    /// Block until everything enqueued has run, counted and timed in
    /// [`sync_meter`].
    ///
    /// # Errors
    /// A fault of the enqueued work, surfaced here.
    #[track_caller]
    pub fn sync(&self) -> Status {
        let _current = ScopedDevice::new(self.physical);
        let start = Instant::now();
        #[expect(
            clippy::disallowed_methods,
            reason = "the step wrapper's sync after the body and `write`, the step layer's edge (docs/gpu_layer.md, \"The runtime\")"
        )]
        // SAFETY: a live stream.
        let status = runtime_status("wwr_stream_synchronize", || unsafe {
            wwr_sys::wwr_stream_synchronize(self.raw)
        });
        waited(start);
        status
    }

    /// Make everything enqueued after this wait for `event`'s recorded
    /// point, which may be another device's. Crate-private: outside the
    /// module, order between streams is a [`ForkStream`]'s.
    ///
    /// # Errors
    /// The runtime's failure.
    #[track_caller]
    pub(crate) fn wait(&self, event: &Event) -> Status {
        let _current = ScopedDevice::new(self.physical);
        // SAFETY: a live stream and a live event.
        runtime_status("wwr_stream_wait_event", || unsafe {
            wwr_sys::wwr_stream_wait_event(self.raw, event.raw, 0)
        })
    }

    /// Enqueue the zeroing of `dst`.
    ///
    /// # Errors
    /// The enqueue's failure.
    #[track_caller]
    pub fn zero<T>(&self, dst: &mut impl DeviceSliceMut<T>) -> Status {
        self.fill(dst, 0)
    }

    /// Enqueue the setting of every byte of `dst` to `byte` (`0xFF` is a NaN
    /// in every double).
    ///
    /// # Errors
    /// The enqueue's failure.
    #[requires(
        eq!(device_of(dst, self.physical), Some(self.physical)),
        "dst is on the stream's device"
    )]
    #[track_caller]
    pub fn fill<T>(&self, dst: &mut impl DeviceSliceMut<T>, byte: u8) -> Status {
        if dst.is_empty() {
            return Ok(());
        }
        // Taken here, not in the closure, which is not `#[track_caller]`.
        let ptr = write_address(dst, self).cast();
        let _current = ScopedDevice::new(self.physical);
        // No overflow: the slice promises `len()` elements of memory.
        let bytes = dst.len() * size_of::<T>();
        // SAFETY: `dst` is `bytes` of device memory with no other user
        // until the work enqueued during its borrow finishes
        // (`DeviceSliceMut`'s promise); the stream is live.
        runtime_status("wwr_memset_async", || unsafe {
            wwr_sys::wwr_memset_async(ptr, i32::from(byte), bytes, self.raw)
        })
    }

    /// Enqueue the copy of the head of `src`, its first `dst.len()`
    /// elements, into device `dst`. The [`Pending`] holds `src` until its
    /// wait.
    ///
    /// # Errors
    /// The enqueue's failure, when nothing was enqueued and `src` is
    /// dropped; or the failure of the event's record after the copy, when
    /// `src` is leaked, since the copy may still run.
    #[requires(le!(dst.len(), src.len()), "the host end holds the device end")]
    #[requires(
        eq!(device_of(dst, self.physical), Some(self.physical)),
        "dst is on the stream's device"
    )]
    #[track_caller]
    pub fn upload<T: Copy, H: HostSlice<T>>(
        &self,
        dst: &mut impl DeviceSliceMut<T>,
        src: H,
    ) -> Result<Pending<'_, H>> {
        // No overflow: the device slice promises `len()` elements of memory.
        let bytes = dst.len() * size_of::<T>();
        // SAFETY: `src` holds at least `bytes` of host memory that only the
        // value reaches, and the `Pending` keeps the value, unread and
        // unwritten, until its wait covers the copy, or leaks it, as an
        // error return does (`HostSlice`'s promise);
        // `dst` is `bytes` of device memory with no other user until the
        // work enqueued here finishes (`DeviceSliceMut`'s).
        unsafe {
            self.copy(
                write_address(dst, self).cast(),
                src.as_ptr().cast(),
                bytes,
                wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
            )
        }?;
        self.pending(ManuallyDrop::new(src))
    }

    /// Enqueue the copy of device `src` into the head of `dst`, its first
    /// `src.len()` elements; the rest of `dst` is left as it is. The
    /// [`Pending`] holds `dst` until its wait, and hands it back to be
    /// read.
    ///
    /// # Errors
    /// The enqueue's failure, when nothing was enqueued and `dst` is
    /// dropped; or the failure of the event's record after the copy, when
    /// `dst` is leaked, since the copy may still run.
    #[requires(le!(src.len(), dst.len()), "the host end holds the device end")]
    #[requires(
        eq!(device_of(src, self.physical), Some(self.physical)),
        "src is on the stream's device"
    )]
    #[track_caller]
    pub fn download<T: Copy, H: HostSliceMut<T>>(
        &self,
        mut dst: H,
        src: &impl DeviceSlice<T>,
    ) -> Result<Pending<'_, H, false>> {
        // No overflow: the device slice promises `len()` elements of memory.
        let bytes = src.len() * size_of::<T>();
        // SAFETY: `dst` holds at least `bytes` of host memory that only the
        // value reaches, and the `Pending` keeps the value, unread and
        // unwritten, until its wait covers the copy, or leaks it, as an
        // error return does (`HostSliceMut`'s promise); `src` is `bytes` of device memory nothing writes until
        // the work enqueued here finishes (`DeviceSlice`'s).
        unsafe {
            self.copy(
                dst.as_mut_ptr().cast(),
                src.as_ptr().on(self).cast(),
                bytes,
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_HOST,
            )
        }?;
        self.pending(ManuallyDrop::new(dst))
    }

    /// The [`Pending`] of the copies of `host` enqueued on the stream so
    /// far: an event recorded now. On the record's failure `host` is
    /// leaked, as it is held.
    #[track_caller]
    fn pending<H, const UPLOAD: bool>(
        &self,
        host: ManuallyDrop<H>,
    ) -> Result<Pending<'_, H, UPLOAD>> {
        let done = Event::new(self.physical);
        done.record(self)?;
        Ok(Pending {
            stream: self,
            done,
            host,
        })
    }

    /// Enqueue the copy of device `src` into the head of device `dst`, its
    /// first `src.len()` elements. Two parts of one slice are apart, so a
    /// copy between them is too.
    ///
    /// # Errors
    /// The enqueue's failure.
    #[requires(le!(src.len(), dst.len()), "the destination holds the source")]
    #[requires(
        eq!(device_of(dst, self.physical), Some(self.physical))
            && eq!(device_of(src, self.physical), Some(self.physical)),
        "both ends are on the stream's device"
    )]
    #[track_caller]
    pub fn copy_device<T: Copy>(
        &self,
        dst: &mut impl DeviceSliceMut<T>,
        src: &impl DeviceSlice<T>,
    ) -> Status {
        // No overflow: the slice promises `len()` elements of memory.
        let bytes = src.len() * size_of::<T>();
        // SAFETY: `src` is `bytes` of device memory nothing writes, and
        // `dst` at least as many with no other user, so apart from `src`,
        // both until the work enqueued here finishes (the traits' promises).
        unsafe {
            self.copy(
                write_address(dst, self).cast(),
                src.as_ptr().on(self).cast(),
                bytes,
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_DEVICE,
            )
        }
    }

    /// Enqueue the copy of the column-major `rows × cols` matrix at
    /// leading dimension `ld_src` at the head of device `src` into the
    /// one at `ld_dst` at the head of device `dst`: `cols` columns of
    /// `rows` contiguous elements, the elements between them left as they
    /// are. The block of a matrix is the matrix at the block's first
    /// element, at the whole one's leading dimension:
    ///
    /// ```no_run
    /// use fb_core::error_handling::Status;
    /// use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Stream, part};
    ///
    /// /// Rows [2, 5) of columns [1, 3) of an n × n `full`, packed.
    /// fn block(
    ///     stream: &Stream,
    ///     n: i32,
    ///     full: &impl DeviceSlice<f64>,
    ///     packed: &mut impl DeviceSliceMut<f64>,
    /// ) -> Status {
    ///     let from = 2 + n as usize;
    ///     let lower = part(full, from, full.len() - from);
    ///     stream.copy_2d(packed, 3, &lower, n, 3, 2)
    /// }
    /// ```
    ///
    /// # Errors
    /// The enqueue's failure.
    #[requires(le!(0, rows) && le!(0, cols), "a matrix's sizes are not negative")]
    #[requires(
        le!(rows.max(1), ld_dst) && le!(rows.max(1), ld_src),
        "each leading dimension is at least max(1, rows)"
    )]
    #[requires(
        le!(extent(rows, cols, ld_dst), dst.len() as u64),
        "dst holds the matrix at ld_dst"
    )]
    #[requires(
        le!(extent(rows, cols, ld_src), src.len() as u64),
        "src holds the matrix at ld_src"
    )]
    #[requires(
        eq!(device_of(dst, self.physical), Some(self.physical))
            && eq!(device_of(src, self.physical), Some(self.physical)),
        "both ends are on the stream's device"
    )]
    #[track_caller]
    pub fn copy_2d<T: Copy>(
        &self,
        dst: &mut impl DeviceSliceMut<T>,
        ld_dst: i32,
        src: &impl DeviceSlice<T>,
        ld_src: i32,
        rows: i32,
        cols: i32,
    ) -> Status {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        // Taken here, not in the closure, which is not `#[track_caller]`.
        let to = write_address(dst, self).cast();
        let from = src.as_ptr().on(self).cast();
        let _current = ScopedDevice::new(self.physical);
        // No overflow: each is an `i32` times an element's size, and the
        // width's bytes are within the slices' memory.
        let (size, u) = (size_of::<T>(), |x: i32| x.unsigned_abs() as usize);
        let (width, height) = (u(rows) * size, u(cols));
        let (pitch_dst, pitch_src) = (u(ld_dst) * size, u(ld_src) * size);
        // SAFETY: `src` holds the matrix's extent of device memory nothing
        // writes, and `dst` the extent at its own leading dimension with no
        // other user, so apart from `src`, both until the work enqueued
        // here finishes (the contracts and the traits' promises); the
        // stream is live.
        runtime_status("wwr_memcpy2_d_async", || unsafe {
            wwr_sys::wwr_memcpy2_d_async(
                to,
                pitch_dst,
                from,
                pitch_src,
                width,
                height,
                wwr_memcpy_kind::WWR_MEMCPY_DEVICE_TO_DEVICE,
                self.raw,
            )
        })
    }

    /// Enqueue the copy of the column-major `rows × cols` matrix at leading
    /// dimension `ld_src` from element `at` of host `src` into the one at
    /// `ld_dst` at the head of device `dst`: `cols` columns of `rows`
    /// contiguous elements in one copy, with no gather into a staging
    /// end, the elements between them left as they are. The [`Pending`]
    /// holds `src` until its wait, as [`Self::upload`]'s does.
    ///
    /// ```no_run
    /// use fb_core::error_handling::Result;
    /// use fb_core_gpu::budget::PinnedBuf;
    /// use fb_core_gpu::device::{DeviceSliceMut, Stream};
    ///
    /// /// Rows [3, 5) of an n × 4 row-major `host`, packed, the host end back.
    /// fn rows(stream: &Stream, host: PinnedBuf<f64>, packed: &mut impl DeviceSliceMut<f64>) -> Result<PinnedBuf<f64>> {
    ///     stream.upload_2d(packed, 4, (host, 3 * 4), 4, (4, 2))?.sync()
    /// }
    /// ```
    ///
    /// # Errors
    /// The enqueue's failure, when nothing was enqueued and `src` is
    /// dropped; or the failure of the event's record after the copy, when
    /// `src` is leaked, since the copy may still run.
    #[requires(le!(0, rows) && le!(0, cols), "a matrix's sizes are not negative")]
    #[requires(
        le!(rows.max(1), ld_dst) && le!(rows.max(1), ld_src),
        "each leading dimension is at least max(1, rows)"
    )]
    #[requires(
        le!(extent(rows, cols, ld_dst), dst.len() as u64),
        "dst holds the matrix at ld_dst"
    )]
    #[requires(
        le!(extent(rows, cols, ld_src).saturating_add(at as u64), src.len() as u64),
        "src holds the matrix at ld_src from at"
    )]
    #[requires(
        eq!(device_of(dst, self.physical), Some(self.physical)),
        "dst is on the stream's device"
    )]
    #[track_caller]
    pub fn upload_2d<T: Copy, H: HostSlice<T>>(
        &self,
        dst: &mut impl DeviceSliceMut<T>,
        ld_dst: i32,
        (src, at): (H, usize),
        ld_src: i32,
        (rows, cols): (i32, i32),
    ) -> Result<Pending<'_, H>> {
        if rows > 0 && cols > 0 {
            // Taken here, not in the closure, which is not `#[track_caller]`.
            let to = write_address(dst, self).cast();
            let _current = ScopedDevice::new(self.physical);
            // No overflow: each is an `i32` times an element's size, and the
            // width's bytes are within the slices' memory.
            let (size, u) = (size_of::<T>(), |x: i32| x.unsigned_abs() as usize);
            let (width, height) = (u(rows) * size, u(cols));
            let (pitch_dst, pitch_src) = (u(ld_dst) * size, u(ld_src) * size);
            // In bounds: `at` is within `src` (the contract).
            let from = src.as_ptr().wrapping_add(at).cast();
            // SAFETY: `src` holds the matrix's extent from `at` of host memory
            // that only the value reaches, and the `Pending` keeps the value,
            // unread and unwritten, until its wait covers the copy, or leaks
            // it, as an error return after the enqueue does (`HostSlice`'s
            // promise); `dst` holds the extent at its own leading dimension
            // with no other user until the work enqueued here finishes (the
            // contracts and `DeviceSliceMut`'s); the stream is live.
            runtime_status("wwr_memcpy2_d_async", || unsafe {
                wwr_sys::wwr_memcpy2_d_async(
                    to,
                    pitch_dst,
                    from,
                    pitch_src,
                    width,
                    height,
                    wwr_memcpy_kind::WWR_MEMCPY_HOST_TO_DEVICE,
                    self.raw,
                )
            })?;
        }
        self.pending(ManuallyDrop::new(src))
    }

    /// The copies' one `wwr_memcpy_async`; no bytes enqueue nothing.
    ///
    /// # Safety
    /// `src` and `dst` each hold `bytes` of memory of the side `kind` names,
    /// valid until the work enqueued here finishes; nothing writes `src`
    /// meanwhile, and nothing but the copy uses `dst`.
    #[track_caller]
    unsafe fn copy(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: wwr_memcpy_kind,
    ) -> Status {
        if bytes == 0 {
            return Ok(());
        }
        let _current = ScopedDevice::new(self.physical);
        // SAFETY: the caller's promise for both ends; the stream is live.
        runtime_status("wwr_memcpy_async", || unsafe {
            wwr_sys::wwr_memcpy_async(dst, src, bytes, kind, self.raw)
        })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let location = Location::caller();
        let current = ScopedDevice::try_new(self.physical);
        log_destroy("stream destroy", &current, location);
        // SAFETY: created by `wwr_stream_create_with_flags` in `new`, and
        // destroyed once, here; work still enqueued completes first.
        let status = runtime_status("wwr_stream_destroy", || unsafe {
            wwr_sys::wwr_stream_destroy(self.raw)
        });
        log_destroy("stream destroy", &status, location);
    }
}

impl Event {
    /// An event on device `physical`, timing disabled, aborting at the
    /// caller's line if the runtime refuses.
    #[track_caller]
    pub fn new(physical: i32) -> Self {
        let _current = ScopedDevice::new(physical);
        let mut raw: wwr_event = std::ptr::null_mut();
        // SAFETY: writes one handle through a valid local, with the device
        // current.
        check_or_abort(runtime_status("wwr_event_create_with_flags", || unsafe {
            wwr_sys::wwr_event_create_with_flags(&mut raw, DISABLE_TIMING)
        }));
        Self { raw, physical }
    }

    /// Mark the end of what `stream`, a stream of the event's device, holds
    /// now.
    ///
    /// # Errors
    /// The runtime's failure, a stream of another device among them.
    #[track_caller]
    pub fn record(&self, stream: &Stream) -> Status {
        let _current = ScopedDevice::new(self.physical);
        // SAFETY: a live event and a live stream.
        runtime_status("wwr_event_record", || unsafe {
            wwr_sys::wwr_event_record(self.raw, stream.raw)
        })
    }

    /// Block the host until the recorded point has run, counted and timed
    /// in [`sync_meter`].
    ///
    /// # Errors
    /// A fault of the work before it, surfaced here.
    #[track_caller]
    pub fn sync(&self) -> Status {
        let _current = ScopedDevice::new(self.physical);
        let start = Instant::now();
        #[expect(
            clippy::disallowed_methods,
            reason = "the host's wait on one point of a stream, not all of it (docs/gpu_layer.md, \"The runtime\")"
        )]
        // SAFETY: a live event.
        let status = runtime_status("wwr_event_synchronize", || unsafe {
            wwr_sys::wwr_event_synchronize(self.raw)
        });
        waited(start);
        status
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        let location = Location::caller();
        let current = ScopedDevice::try_new(self.physical);
        log_destroy("event destroy", &current, location);
        // SAFETY: created by `wwr_event_create_with_flags` in `new`, and destroyed
        // once, here.
        let status = runtime_status("wwr_event_destroy", || unsafe {
            wwr_sys::wwr_event_destroy(self.raw)
        });
        log_destroy("event destroy", &status, location);
    }
}

/// A stream's enqueues held back from the device.
///
/// From [`Stream::capture`] on, each is recorded into a graph instead of run, and none reaches the
/// device until [`Capture::launch`] puts them all on the stream at once, in their order, behind
/// what it held before the capture. Dropped without a launch, the recorded work is thrown away. For
/// the step-end sync's negative control alone (`flow::controls`, feature `test-support`): an order
/// between the host and the device that no delay could promise.
///
/// The capture is the runtime's relaxed mode, so other threads' calls
/// meanwhile are unrestricted; on the captured stream a host wait, an
/// event query and a wait on an event recorded off the capture are
/// refused, and the enqueue that tried returns the runtime's error.
#[cfg(feature = "test-support")]
pub struct Capture<'s> {
    stream: &'s Stream,
}

/// A captured graph launched, kept until its work has run: dropping it
/// waits for that work, then frees the graph's executable.
#[cfg(feature = "test-support")]
pub struct Launched {
    exec: wwr_sys::wwr_graph_exec,
    done: Event,
}

// SAFETY: the executable is a runtime object any thread may name, as a
// stream is; the drop takes it by value, after its event's wait.
#[cfg(feature = "test-support")]
unsafe impl Send for Launched {}

#[cfg(feature = "test-support")]
impl Stream {
    /// Begin holding this stream's enqueues back from the device, until
    /// [`Capture::launch`].
    ///
    /// # Errors
    /// The runtime's refusal, a stream already capturing among them.
    #[track_caller]
    pub fn capture(&self) -> Result<Capture<'_>> {
        let _current = ScopedDevice::new(self.physical);
        // SAFETY: a live stream, with its device current.
        runtime_status("wwr_stream_begin_capture", || unsafe {
            wwr_sys::wwr_stream_begin_capture(
                self.raw,
                wwr_sys::wwr_stream_capture_mode::WWR_STREAM_CAPTURE_MODE_RELAXED,
            )
        })?;
        Ok(Capture { stream: self })
    }
}

#[cfg(feature = "test-support")]
impl Capture<'_> {
    /// The capture ended and the stream's recorded work put on it, behind
    /// what it held before the capture.
    ///
    /// # Errors
    /// The runtime's failure to end the capture, a capture an enqueue
    /// invalidated among them, to make the graph's executable, or to launch
    /// it; the recorded work then never runs.
    #[track_caller]
    pub fn launch(self) -> Result<Launched> {
        let stream = self.stream;
        std::mem::forget(self);
        let _current = ScopedDevice::new(stream.physical);
        let graph = end_capture(stream)?;
        let mut exec: wwr_sys::wwr_graph_exec = std::ptr::null_mut();
        // SAFETY: writes one handle through a valid local, from a live
        // graph, with its device current.
        let made = runtime_status("wwr_graph_instantiate", || unsafe {
            wwr_sys::wwr_graph_instantiate(&mut exec, graph, 0)
        });
        // SAFETY: the graph `end_capture` made, destroyed once, here; the
        // executable made from it does not need it.
        let freed = runtime_status("wwr_graph_destroy", || unsafe {
            wwr_sys::wwr_graph_destroy(graph)
        });
        made?;
        freed?;
        let done = Event::new(stream.physical);
        let launched = Launched { exec, done };
        // SAFETY: a live executable and a live stream, of one device.
        runtime_status("wwr_graph_launch", || unsafe {
            wwr_sys::wwr_graph_launch(launched.exec, stream.raw)
        })?;
        launched.done.record(stream)?;
        Ok(launched)
    }
}

/// The graph of `stream`'s capture, ended; its device is current.
///
/// # Errors
/// The runtime's failure to end the capture.
#[cfg(feature = "test-support")]
#[track_caller]
fn end_capture(stream: &Stream) -> Result<wwr_sys::wwr_graph> {
    let mut graph: wwr_sys::wwr_graph = std::ptr::null_mut();
    // SAFETY: a capturing stream, writing one handle through a valid local.
    let ended = runtime_status("wwr_stream_end_capture", || unsafe {
        wwr_sys::wwr_stream_end_capture(stream.raw, &mut graph)
    });
    match ended {
        Err(e) => {
            if !graph.is_null() {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "the failed end is the error returned; a failed destroy adds nothing to it"
                )]
                // SAFETY: the graph the failed end wrote, destroyed once.
                let _ = runtime_status("wwr_graph_destroy", || unsafe {
                    wwr_sys::wwr_graph_destroy(graph)
                });
            }
            Err(e)
        }
        Ok(()) => Ok(graph),
    }
}

#[cfg(feature = "test-support")]
impl Drop for Capture<'_> {
    fn drop(&mut self) {
        let location = Location::caller();
        let current = ScopedDevice::try_new(self.stream.physical);
        log_destroy("capture end", &current, location);
        let ended = end_capture(self.stream);
        if let Ok(graph) = &ended {
            // SAFETY: the graph the end made, destroyed once, unlaunched.
            let freed = runtime_status("wwr_graph_destroy", || unsafe {
                wwr_sys::wwr_graph_destroy(*graph)
            });
            log_destroy("graph destroy", &freed, location);
        }
        log_destroy("capture end", &ended, location);
    }
}

#[cfg(feature = "test-support")]
impl Drop for Launched {
    fn drop(&mut self) {
        let location = Location::caller();
        #[expect(
            clippy::disallowed_methods,
            reason = "a test-only graph's executable freed after its work, when a test turns its hold off, between runs"
        )]
        let waited = self.done.sync();
        log_destroy("graph wait", &waited, location);
        let current = ScopedDevice::try_new(self.done.physical);
        log_destroy("graph exec destroy", &current, location);
        // SAFETY: made by `wwr_graph_instantiate` in `Capture::launch`,
        // destroyed once, here, after its launch's work has run.
        let status = runtime_status("wwr_graph_exec_destroy", || unsafe {
            wwr_sys::wwr_graph_exec_destroy(self.exec)
        });
        log_destroy("graph exec destroy", &status, location);
    }
}
