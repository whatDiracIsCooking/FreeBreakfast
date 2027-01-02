//! The collectives between the run's GPUs, over the C ABI's `wwr_ccl_*`:
//! NCCL on CUDA, RCCL on HIP. The run's clique, a [`Rank`] on each GPU,
//! and [`reduce`], a sum of every GPU's buffer onto one of them.
//!
//! **One process, every rank, one thread.** A run is one process holding
//! all its devices, so its clique is made at once over them
//! (`wwr_ccl_comm_init_all`), rank `r` on GPU `r`, and each rank is kept
//! in its GPU's [`GpuResources`], reached under that GPU's lock. A
//! collective completes only when every rank has issued it, so a call here
//! takes every GPU's guard and issues every rank's half itself, in one
//! group (`wwr_ccl_group_start`, `wwr_ccl_group_end`): no caller can issue
//! one rank's half and leave the others' kernels waiting. The group's end
//! enqueues each rank's kernel on that rank's stream and returns; nothing
//! here waits on the host.
//!
//! **f64 sums alone.** Every row a collective moves in this tree is `f64`
//! and every reduction a sum.

use std::ops::Deref;
use std::panic::Location;
use std::sync::Mutex;

use contracts::requires;
use fb_core::error_handling::{Error, Status, check_or_abort};
use fb_core::{eq, fits_i32, lt};
use wwr_sys::{wwr_ccl_comm, wwr_ccl_data_type, wwr_ccl_red_op, wwr_ccl_result};

use crate::device::gpu::GpuResources;
use crate::device::slice::{DeviceSlice, DeviceSliceMut, device_of, write_address};
use crate::device::stream::Stream;
use crate::device::{ScopedDevice, fault, log_destroy};

/// A collective call's status as a [`Status`] naming `what`. A system
/// error names `/dev/shm`: between two cards with no peer path the library
/// will take, a collective goes through a shared-memory segment, which a
/// container's default 64 MiB cannot hold (`docs/build.md`, "Build
/// and test"). In a test build a fault injected for `what` stands in for
/// it, `make` never called (`fault`).
#[track_caller]
fn ccl_status(what: &str, make: impl FnOnce() -> wwr_ccl_result) -> Status {
    let code = fault::status(what, make);
    match code {
        wwr_ccl_result::WWR_CCL_RESULT_SUCCESS => Ok(()),
        wwr_ccl_result::WWR_CCL_RESULT_SYSTEM_ERROR => Err(Error::gpu(format!(
            "{what}: {code:?} (between cards with no peer path a collective goes through \
             /dev/shm: is it under 512 MiB?)"
        ))),
        _ => Err(Error::gpu(format!("{what}: {code:?}"))),
    }
}

/// One GPU's rank of the run's clique: its communicator, its rank and the
/// clique's size. Made by [`join_clique`] alone, kept in the GPU's
/// [`GpuResources`] and destroyed with it.
pub(crate) struct Rank {
    raw: wwr_ccl_comm,
    rank: usize,
    ranks: usize,
}

impl Rank {
    /// Destroy the communicator, a failure logged at `location`: what
    /// [`GpuResources`]' drop does with it, once its stream has drained.
    pub(crate) fn destroy(self, location: &Location<'_>) {
        // SAFETY: a live communicator from `join_clique`, destroyed once,
        // by value, with nothing of it in flight.
        let call = || unsafe { wwr_sys::wwr_ccl_comm_destroy(self.raw) };
        log_destroy(
            "ccl comm destroy",
            &ccl_status("ccl comm destroy", call),
            location,
        );
    }
}

/// Make the run's clique over `gpus`, rank `r` on GPU `r`, and hand each
/// GPU its [`Rank`]: once per run, by the run's locks, before any step.
/// Nothing is made for one GPU, which has no peer, nor where two GPUs
/// share a device (logical GPUs, a test facility): the library refuses a
/// device listed twice, and [`GpuResources::in_clique`] is then false.
/// Aborts at the caller's line if the library refuses the clique, as every
/// create does.
#[requires(fits_i32!(gpus.len()), "the ranks are counted in an i32")]
#[track_caller]
pub(crate) fn join_clique(gpus: &mut [Mutex<GpuResources>]) {
    let mut gpus: Vec<&mut GpuResources> = gpus
        .iter_mut()
        .map(|g| g.get_mut().unwrap_or_else(|e| e.into_inner()))
        .collect();
    let devices: Vec<i32> = gpus.iter().map(|g| g.physical()).collect();
    let distinct = (devices.iter().enumerate()).all(|(i, d)| !devices[..i].contains(d));
    if devices.len() < 2 || !distinct {
        return;
    }
    let ranks = devices.len();
    let mut raw: Vec<wwr_ccl_comm> = vec![std::ptr::null_mut(); ranks];
    // Fits: the contract.
    let ndev = i32::try_from(ranks).unwrap_or(i32::MAX);
    // SAFETY: `raw` has room for `ndev` handles and `devices` holds `ndev`
    // device indices, both live locals for the call.
    let call =
        || unsafe { wwr_sys::wwr_ccl_comm_init_all(raw.as_mut_ptr(), ndev, devices.as_ptr()) };
    check_or_abort(ccl_status("ccl comm init_all", call));
    for (rank, (gpu, raw)) in gpus.iter_mut().zip(raw).enumerate() {
        gpu.set_rank(Rank { raw, rank, ranks });
    }
}

/// Sum every GPU's `sends[r]` into `recv` on GPU `root`:
/// `recv = Σ_r sends[r]`, the root's own send included.
///
/// Each rank's half is enqueued on its GPU's stream
/// ([`GpuResources::stream`]), so behind what that stream already holds
/// and ahead of what is enqueued on it next. Each GPU comes
/// under its lock.
///
/// The sum's order is the library's, fixed by its algorithm and the
/// clique's size, so it differs from a sum in rank order by rounding, at
/// most `gpus.len() × ε × Σ_r |sends[r]|` an element: an unordered reduce
/// (`docs/programming_model.md`, "Reproducibility across placements").
///
/// Nothing waits on the host: the buffers are borrowed for the call and
/// read and written by the enqueued work, as a kernel's are.
///
/// Each guard is only read, for its rank and its stream, so `gpus` is any
/// slice that derefs to them: a fan-out's `&mut` guards, the locks'
/// `MutexGuard`s, or `&GpuResources`. That `&GpuResources` is not `Send`
/// is no bar: every rank's half is enqueued from the caller's thread, in
/// one group.
///
/// # Errors
/// The library's refusal, naming the status; a system error names
/// `/dev/shm`.
#[requires(lt!(root, gpus.len()), "the root is a GPU of the run")]
#[requires(eq!(sends.len(), gpus.len()), "one send per GPU")]
#[requires(
    sends.iter().all(|s| s.len() == recv.len()),
    "every send is recv's length"
)]
#[requires(
    gpus.iter().enumerate().all(|(r, g)| g.rank().is_some_and(|k| k.rank == r && k.ranks == gpus.len())),
    "the GPUs are the run's clique, whole and in rank order"
)]
#[requires(
    sends.iter().zip(gpus).all(|(s, g)| device_of(s, g.physical()) == Some(g.physical())),
    "each send is on its GPU's device"
)]
#[requires(
    eq!(device_of(recv, gpus[root].physical()), Some(gpus[root].physical())),
    "recv is on the root's device"
)]
#[track_caller]
pub fn reduce(
    gpus: &[impl Deref<Target = GpuResources>],
    sends: &[impl DeviceSlice<f64>],
    recv: &mut impl DeviceSliceMut<f64>,
    root: usize,
) -> Status {
    let ranks: Vec<(&Rank, &Stream)> = gpus
        .iter()
        .filter_map(|g| g.rank().map(|k| (k, g.stream())))
        .collect();
    reduce_on(&ranks, sends, recv, root)
}

/// [`reduce`] with each rank's stream given: rank `r`'s half on
/// `ranks[r].1`, a stream of its device.
#[requires(lt!(root, ranks.len()), "the root is a rank")]
#[requires(eq!(sends.len(), ranks.len()), "one send per rank")]
#[requires(
    sends.iter().all(|s| s.len() == recv.len()),
    "every send is recv's length"
)]
#[requires(
    ranks.iter().enumerate().all(|(r, (k, _))| k.rank == r && k.ranks == ranks.len()),
    "the ranks are a clique, whole and in order"
)]
#[requires(
    sends.iter().zip(ranks).all(|(s, (_, on))| device_of(s, on.physical()) == Some(on.physical())),
    "each send is on its rank's device"
)]
#[requires(
    eq!(device_of(recv, ranks[root].1.physical()), Some(ranks[root].1.physical())),
    "recv is on the root's device"
)]
#[track_caller]
fn reduce_on(
    ranks: &[(&Rank, &Stream)],
    sends: &[impl DeviceSlice<f64>],
    recv: &mut impl DeviceSliceMut<f64>,
    root: usize,
) -> Status {
    // Fits: a rank is under the clique's size, which `join_clique` held
    // to an i32.
    let root_i32 = i32::try_from(root).unwrap_or(i32::MAX);
    let (count, recv) = (recv.len(), write_address(recv, ranks[root].1));
    in_group(ranks, |r, rank, stream| {
        // Only the root is handed the receive buffer.
        let recv = if r == root {
            recv
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: `sends[r]` is `count` elements of device memory nothing
        // writes, checked one length with `recv` above, and `recv`, the
        // root's alone, `count` elements with no other user, both until
        // the enqueued work finishes (the traits' promises); a rank that
        // is not the root writes no receive buffer; the communicator and
        // the stream are live, on one device.
        let call = || unsafe {
            wwr_sys::wwr_ccl_reduce(
                sends[r].as_ptr().on(stream).cast(),
                recv.cast(),
                count,
                wwr_ccl_data_type::WWR_CCL_FLOAT64,
                wwr_ccl_red_op::WWR_CCL_SUM,
                root_i32,
                rank.raw,
                stream.raw(),
            )
        };
        ccl_status("ccl reduce", call)
    })
}

/// One collective: `issue(r, rank, stream)` once per rank, its device
/// current, inside one group, ended whatever a rank's call returns.
#[track_caller]
fn in_group(ranks: &[(&Rank, &Stream)], issue: impl Fn(usize, &Rank, &Stream) -> Status) -> Status {
    // SAFETY: a plain library call.
    let started = || unsafe { wwr_sys::wwr_ccl_group_start() };
    ccl_status("ccl group_start", started)?;
    let mut issued = Ok(());
    for (r, (rank, stream)) in ranks.iter().enumerate() {
        let _current = ScopedDevice::new(stream.physical());
        issued = issued.and(issue(r, rank, stream));
    }
    // SAFETY: a plain library call, ending the group started above.
    let ended = || unsafe { wwr_sys::wwr_ccl_group_end() };
    issued.and(ccl_status("ccl group_end", ended))
}

#[cfg(test)]
mod tests;
