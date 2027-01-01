//! A stream forked from, and joined back into, another: the one path by
//! which work on one stream is ordered against another's.

use fb_core::error_handling::{Result, Status};

use crate::device::slice::{DeviceSliceMut, HostSlice};
use crate::device::stream::{Event, Pending, Stream};

/// A [`Stream`] and two events on its device, timing disabled: the fork event,
/// recorded on a parent stream and waited on here, and the join event, recorded
/// here and waited on by a parent.
///
/// The C++ tree's `ForkStream`
/// (`cpp-final:src/core/wwr/fork_stream.cppm`), whose protocol it keeps:
///
/// - [`fork_from`](ForkStream::fork_from)`(parent)`: the fork event
///   recorded on `parent`, and this stream made to wait on it, so what is
///   enqueued here afterwards runs after everything `parent` held.
/// - [`record_join`](ForkStream::record_join)`()`: the join event recorded
///   on this stream, after the work a parent should wait for.
/// - [`join_into`](ForkStream::join_into)`(parent)`: `parent` made to wait
///   on the join event, so what is enqueued on it afterwards runs after
///   everything this stream held at the record.
///
/// A wait keeps the point the event was recorded at when the wait was
/// enqueued, so recording an event again, for the next fork or join, moves
/// no wait already enqueued. A parent may be any stream, of this device or
/// another; one stream may be forked from several parents in turn.
///
/// ```no_run
/// use fb_core_gpu::device::{DeviceSliceMut, ForkStream, Stream};
/// use fb_core::error_handling::Status;
///
/// fn beside(
///     parent: &Stream,
///     side: &ForkStream,
///     (a, b): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
/// ) -> Status {
///     parent.zero(a)?;
///     side.fork_from(parent)?; // the side's work after the parent's
///     side.stream().zero(b)?;
///     side.record_join()?;
///     side.join_into(parent)?; // the parent's later work after the side's
///     parent.fill(a, 0xFF)
/// }
/// ```
///
/// **Order between two streams goes through it.** A [`Stream`] has no
/// public wait: outside this module, one stream waits for another only as
/// a `ForkStream` forked from or joined into it (and a
/// [`Pending::and_upload`](crate::device::Pending::and_upload), which
/// joins its copy through one):
///
/// ```compile_fail,E0624
/// use fb_core_gpu::device::{Event, Stream};
///
/// fn by_hand(first: &Stream, second: &Stream, event: &Event) {
///     event.record(first).unwrap();
///     second.wait(event).unwrap(); // private: fork or join a `ForkStream`
/// }
/// ```
///
/// **Graph capture.** Nothing in the layer captures a graph today, but the
/// protocol is the one a capture needs: a side stream joins the capture of
/// its parent by waiting on an event recorded in it (`fork_from`), and
/// leaves it when the parent waits on one recorded in the side
/// (`record_join`, `join_into`). Inside a capture both events are
/// dependency markers, not records, and the runtime refuses a sync or a
/// query of them until they are recorded again outside it; the C++
/// `ForkStream` records both on its own stream again before it destroys
/// them, and this type will need the same once a capture uses it.
///
/// `Send` and `Sync`, as its stream and events are.
pub struct ForkStream {
    stream: Stream,
    fork: Event,
    join: Event,
}

impl ForkStream {
    /// A non-blocking stream and its two events on device `physical`,
    /// aborting at the caller's line if the runtime refuses.
    #[track_caller]
    #[must_use]
    pub fn new(physical: i32) -> Self {
        Self {
            stream: Stream::new(physical),
            fork: Event::new(physical),
            join: Event::new(physical),
        }
    }

    /// The stream: its copies, fills and launches go on it.
    #[must_use]
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Record the fork event on `parent`, then make this stream wait on
    /// it: what is enqueued here afterwards runs after everything already
    /// on `parent`.
    ///
    /// # Errors
    /// The runtime's failure of the record or the wait.
    #[track_caller]
    pub fn fork_from(&self, parent: &Stream) -> Status {
        self.fork.record(parent)?;
        self.stream.wait(&self.fork)
    }

    /// Record the join event on this stream, after the work a parent
    /// should wait for.
    ///
    /// # Errors
    /// The runtime's failure.
    #[track_caller]
    pub fn record_join(&self) -> Status {
        self.join.record(&self.stream)
    }

    /// Make `parent` wait on the join event: what is enqueued on `parent`
    /// afterwards runs after everything this stream held at the last
    /// [`record_join`](ForkStream::record_join).
    ///
    /// # Errors
    /// The runtime's failure.
    #[track_caller]
    pub fn join_into(&self, parent: &Stream) -> Status {
        parent.wait(&self.join)
    }
}

/// One host end broadcast: `host` uploaded into each device end of
/// `dsts`, each on its own stream, under one [`Pending`] on the first's.
///
/// The first copy is a [`Stream::upload`], each later one joined to it ([`Pending::and_upload`]),
/// so one staging serves every GPU and one wait covers every copy. `None`, with `host` dropped,
/// when `dsts` is empty.
///
/// # Errors
/// The failure of an enqueue, an event's record or a wait; the host end
/// is then leaked, since a copy of it may still run.
///
/// # Panics
/// If a device end is longer than the host end (the copies' contract).
#[track_caller]
pub fn upload_each<'s, 'd, T: Copy, H: HostSlice<T>, D: DeviceSliceMut<T> + 'd>(
    host: H,
    dsts: impl IntoIterator<Item = (&'s ForkStream, &'d mut D)>,
) -> Result<Option<Pending<'s, H>>> {
    let mut dsts = dsts.into_iter();
    let Some((first, dst)) = dsts.next() else {
        return Ok(None);
    };
    let mut copies = first.stream().upload(dst, host)?;
    for (side, dst) in dsts {
        copies = copies.and_upload(side, dst)?;
    }
    Ok(Some(copies))
}
