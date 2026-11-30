//! The collectives between the run's GPUs, over the C ABI's `wwr_ccl_*`:
//! NCCL on CUDA, RCCL on HIP. The run's clique, a [`Rank`] on each GPU,
//! [`reduce`], a sum of every GPU's buffer onto one of them, and
//! [`all_reduce`], the same sum onto every one of them.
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

use contracts::requires;
use fb_core::error_handling::{Error, Status, check_or_abort};
use fb_core::{eq, fits_i32, lt};
use std::panic::Location;
use std::sync::Mutex;
use wwr_sys::{wwr_ccl_comm, wwr_ccl_data_type, wwr_ccl_red_op, wwr_ccl_result};

use crate::device::gpu::GpuResources;
use crate::device::slice::{DeviceSlice, DeviceSliceMut};
use crate::device::stream::Stream;
use crate::device::{ScopedDevice, log_destroy};

/// A collective call's status as a [`Status`] naming `what`. A system
/// error names `/dev/shm`: between two cards with no peer path the library
/// will take, a collective goes through a shared-memory segment, which a
/// container's default 64 MiB cannot hold (`README.md`, "Build and
/// test").
#[track_caller]
fn ccl_status(what: &str, code: wwr_ccl_result) -> Status {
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
        let status = unsafe { wwr_sys::wwr_ccl_comm_destroy(self.raw) };
        log_destroy(
            "ccl comm destroy",
            &ccl_status("ccl comm destroy", status),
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
    let status =
        unsafe { wwr_sys::wwr_ccl_comm_init_all(raw.as_mut_ptr(), ndev, devices.as_ptr()) };
    check_or_abort(ccl_status("ccl comm init_all", status));
    for (rank, (gpu, raw)) in gpus.iter_mut().zip(raw).enumerate() {
        gpu.set_rank(Rank { raw, rank, ranks });
    }
}

/// Sum every GPU's `sends[r]` into `recv` on GPU `root`, each rank's half
/// enqueued on its GPU's stream ([`GpuResources::stream`]), so behind what
/// that stream already holds and ahead of what is enqueued on it next:
/// `recv = Σ_r sends[r]`, the root's own send included. Each GPU comes
/// under its lock; `sends[r]` is on GPU `r` and `recv` on GPU `root`.
///
/// The sum's order is the library's, fixed by its algorithm and the
/// clique's size, so it differs from a sum in rank order by rounding, at
/// most `gpus.len() × ε × Σ_r |sends[r]|` an element: an unordered reduce
/// (`docs/programming_model.md`, "Reproducibility across placements").
///
/// Nothing waits on the host: the buffers are borrowed for the call and
/// read and written by the enqueued work, as a kernel's are.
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
#[track_caller]
pub fn reduce(
    gpus: &mut [&mut GpuResources],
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
    let (count, recv) = (recv.len(), recv.as_mut_ptr());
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
        let status = unsafe {
            wwr_sys::wwr_ccl_reduce(
                sends[r].as_ptr().cast(),
                recv.cast(),
                count,
                wwr_ccl_data_type::WWR_CCL_FLOAT64,
                wwr_ccl_red_op::WWR_CCL_SUM,
                root_i32,
                rank.raw,
                stream.raw(),
            )
        };
        ccl_status("ccl reduce", status)
    })
}

/// Sum every GPU's `sends[r]` into every GPU's `recvs[r]`, each rank's
/// half enqueued on its GPU's stream as [`reduce`]'s is:
/// `recvs[r] = Σ_q sends[q]` on every GPU `r`. Each GPU comes under its
/// lock; `sends[r]` and `recvs[r]` are on GPU `r`.
///
/// The sum's order is the library's, as [`reduce`]'s, and every rank is
/// handed the same bits (asserted on every element by this module's
/// tier 5 test): what a step replicated on every GPU rests on
/// (`docs/programming_model.md`, "The EriManager").
///
/// # Errors
/// The library's refusal, naming the status; a system error names
/// `/dev/shm`.
#[requires(
    eq!(sends.len(), gpus.len()) && eq!(recvs.len(), gpus.len()),
    "one send and one receive per GPU"
)]
#[requires(
    sends.iter().zip(recvs.iter()).all(|(s, r)| s.len() == recvs[0].len() && r.len() == recvs[0].len()),
    "every send and every receive is one length"
)]
#[requires(
    gpus.iter().enumerate().all(|(r, g)| g.rank().is_some_and(|k| k.rank == r && k.ranks == gpus.len())),
    "the GPUs are the run's clique, whole and in rank order"
)]
#[track_caller]
pub fn all_reduce(
    gpus: &mut [&mut GpuResources],
    sends: &[impl DeviceSlice<f64>],
    recvs: &mut [impl DeviceSliceMut<f64>],
) -> Status {
    let ranks: Vec<(&Rank, &Stream)> = gpus
        .iter()
        .filter_map(|g| g.rank().map(|k| (k, g.stream())))
        .collect();
    let count = recvs[0].len();
    let recvs: Vec<*mut f64> = recvs.iter_mut().map(|r| r.as_mut_ptr()).collect();
    in_group(&ranks, |r, rank, stream| {
        // SAFETY: `sends[r]` is `count` elements of device memory nothing
        // writes and `recvs[r]` `count` elements with no other user, both
        // on this rank's device, checked one length above and distinct
        // (one borrowed shared, one exclusively), until the enqueued work
        // finishes (the traits' promises); the communicator and the
        // stream are live, on one device.
        let status = unsafe {
            wwr_sys::wwr_ccl_all_reduce(
                sends[r].as_ptr().cast(),
                recvs[r].cast(),
                count,
                wwr_ccl_data_type::WWR_CCL_FLOAT64,
                wwr_ccl_red_op::WWR_CCL_SUM,
                rank.raw,
                stream.raw(),
            )
        };
        ccl_status("ccl all_reduce", status)
    })
}

/// One collective: `issue(r, rank, stream)` once per rank, its device
/// current, inside one group, ended whatever a rank's call returns.
#[track_caller]
fn in_group(ranks: &[(&Rank, &Stream)], issue: impl Fn(usize, &Rank, &Stream) -> Status) -> Status {
    // SAFETY: a plain library call.
    let started = unsafe { wwr_sys::wwr_ccl_group_start() };
    ccl_status("ccl group_start", started)?;
    let mut issued = Ok(());
    for (r, (rank, stream)) in ranks.iter().enumerate() {
        let _current = ScopedDevice::new(stream.physical());
        issued = issued.and(issue(r, rank, stream));
    }
    // SAFETY: a plain library call, ending the group started above.
    let ended = unsafe { wwr_sys::wwr_ccl_group_end() };
    issued.and(ccl_status("ccl group_end", ended))
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its result back on the host: the harness waits, not a task"
    )]

    use super::*;
    use crate::device::device_count;
    use crate::device::tests::{DeviceBuf, Pinned};

    /// Rank `r`'s piece: `n` doubles with no short binary form, so a sum
    /// of three or more rounds differently in a different order.
    fn piece(r: usize, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((r + 1) as f64).sqrt() / (i as f64 + 3.0))
            .collect()
    }

    /// `values` on device `physical`, through `stream`, synced.
    fn device(stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
        let mut buf = DeviceBuf::on(stream.physical(), values.len());
        let staged = stream.upload(&mut buf, Pinned::from(values)).unwrap();
        drop(staged.sync().unwrap());
        buf
    }

    /// `buf`, read on `stream` behind what it holds.
    fn host(stream: &Stream, buf: &DeviceBuf<f64>, len: usize) -> Vec<f64> {
        let out = Pinned::from(&vec![0.0; len]);
        stream.download(out, buf).unwrap().sync().unwrap().read()
    }

    /// `got` against the pieces' sum in rank order, each element within
    /// `ranks × ε × Σ_r |piece|`: the bound of a sum of `ranks` terms in
    /// any order against any other.
    fn check_sum(got: &[f64], ranks: usize, what: &str) {
        let pieces: Vec<Vec<f64>> = (0..ranks).map(|r| piece(r, got.len())).collect();
        for (i, g) in got.iter().enumerate() {
            let terms = pieces.iter().map(|p| p[i]);
            let (want, scale): (f64, f64) = (terms.clone().sum(), terms.map(f64::abs).sum());
            let bar = ranks as f64 * f64::EPSILON * scale;
            assert!(
                (g - want).abs() <= bar,
                "{what}, element {i}: {g} against {want}"
            );
        }
    }

    #[test]
    fn a_system_error_names_dev_shm() {
        let error = ccl_status("ccl reduce", wwr_ccl_result::WWR_CCL_RESULT_SYSTEM_ERROR)
            .expect_err("an error");
        assert!(error.message.contains("WWR_CCL_RESULT_SYSTEM_ERROR"));
        assert!(error.message.contains("/dev/shm"), "{}", error.message);
        let error = ccl_status("ccl reduce", wwr_ccl_result::WWR_CCL_RESULT_INVALID_USAGE)
            .expect_err("an error");
        assert_eq!(error.message, "ccl reduce: WWR_CCL_RESULT_INVALID_USAGE");
    }

    /// Needs a GPU. One GPU, and two logical GPUs on one device, have no
    /// clique: no communicator is made.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn one_device_has_no_clique() {
        for devices in [&[0][..], &[0, 0]] {
            let mut gpus: Vec<_> = (devices.iter().enumerate())
                .map(|(g, &p)| GpuResources::new(g, p))
                .collect();
            join_clique(&mut gpus);
            assert!(gpus.iter().all(|g| !g.lock().unwrap().in_clique()));
        }
    }

    /// Needs two GPUs, and runs on every device visible. The device memory
    /// the clique takes on each rank, at its init and through its first
    /// `reduce` and `all_reduce` of J and K at gly30's 2154 AOs, is under a
    /// quarter of the device margin's 2 GiB floor
    /// (`docs/memory.md`, "Caps and margins"): the margin is what holds the
    /// library's buffers past the free reading, beside the context and the
    /// kernels' stack. Each reading is the device's used memory, every
    /// other process's included, so the case's own buffers are made before
    /// the reading the collectives are measured from.
    #[test]
    #[ignore = "tier 5: needs two GPUs"]
    fn tier5_the_cliques_device_memory_is_a_small_part_of_the_margin() {
        let n = usize::try_from(device_count().unwrap()).unwrap();
        assert!(n >= 2, "{n} devices");
        let used = || -> Vec<u64> {
            (0..n)
                .map(|d| {
                    let (free, total) = crate::device::memory(d as i32).unwrap();
                    total - free
                })
                .collect()
        };
        let len = 2154 * 2154;
        let mut gpus: Vec<_> = (0..n).map(|g| GpuResources::new(g, g as i32)).collect();
        let before = used();
        join_clique(&mut gpus);
        let init = used();
        let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
        let mut held: Vec<&mut GpuResources> = held.iter_mut().map(|g| &mut **g).collect();
        let sends: Vec<Vec<_>> = (0..2)
            .map(|_| (0..n).map(|r| DeviceBuf::on(r as i32, len)).collect())
            .collect();
        let mut recv: Vec<_> = (0..2).map(|_| DeviceBuf::on(0, len)).collect();
        let mut recvs: Vec<Vec<_>> = (0..2)
            .map(|_| (0..n).map(|r| DeviceBuf::on(r as i32, len)).collect())
            .collect();
        let buffers = used();
        for (s, r) in sends.iter().zip(&mut recv) {
            reduce(&mut held, s, r, 0).unwrap();
        }
        for (s, r) in sends.iter().zip(&mut recvs) {
            all_reduce(&mut held, s, r).unwrap();
        }
        for g in &held {
            g.stream().sync().unwrap();
        }
        let after = used();
        let bar = (2u64 << 30) / 4;
        for r in 0..n {
            let at_init = init[r].saturating_sub(before[r]);
            let first = after[r].saturating_sub(buffers[r]);
            println!(
                "rank {r} of {n}: {} MiB at init, {} MiB more at the first reduce and all_reduce",
                at_init >> 20,
                first >> 20
            );
            assert!(
                at_init + first <= bar,
                "rank {r}: {at_init} + {first} bytes against {bar}"
            );
        }
    }

    /// Needs two GPUs, and runs on every device visible. Each rank's piece
    /// summed onto GPU 0 and then onto the last GPU, on the GPUs' streams;
    /// then the same ranks on streams made for the one collective, two
    /// rounds of fresh streams, and on the GPUs' streams again: a rank
    /// moves between streams from one collective to the next, each sum
    /// held to the bar (`docs/programming_model.md`, "The EriManager").
    #[test]
    #[ignore = "tier 5: needs two GPUs"]
    fn tier5_a_reduce_sums_every_rank_and_a_rank_moves_between_streams() {
        let n = usize::try_from(device_count().unwrap()).unwrap();
        assert!(n >= 2, "{n} devices");
        let len = 1 << 16;
        let mut gpus: Vec<_> = (0..n).map(|g| GpuResources::new(g, g as i32)).collect();
        join_clique(&mut gpus);
        let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
        let mut held: Vec<&mut GpuResources> = held.iter_mut().map(|g| &mut **g).collect();
        assert!(held.iter().all(|g| g.in_clique()));
        let sends: Vec<_> = (held.iter().enumerate())
            .map(|(r, g)| device(g.stream(), &piece(r, len)))
            .collect();

        for root in [0, n - 1] {
            let mut recv = DeviceBuf::on(held[root].physical(), len);
            reduce(&mut held, &sends, &mut recv, root).unwrap();
            let got = host(held[root].stream(), &recv, len);
            check_sum(&got, n, &format!("onto gpu {root}, the GPUs' streams"));
        }

        // The same ranks, each collective on streams of its own.
        for round in 0..2 {
            let streams: Vec<Stream> = held.iter().map(|g| Stream::new(g.physical())).collect();
            let ranks: Vec<(&Rank, &Stream)> = (held.iter().zip(&streams))
                .map(|(g, s)| (g.rank().unwrap(), s))
                .collect();
            let mut recv = DeviceBuf::on(held[0].physical(), len);
            reduce_on(&ranks, &sends, &mut recv, 0).unwrap();
            let got = host(&streams[0], &recv, len);
            check_sum(&got, n, &format!("fresh streams, round {round}"));
            for s in &streams {
                s.sync().unwrap();
            }
        }

        let mut recv = DeviceBuf::on(held[0].physical(), len);
        reduce(&mut held, &sends, &mut recv, 0).unwrap();
        let got = host(held[0].stream(), &recv, len);
        check_sum(&got, n, "back on the GPUs' streams");
        for g in &held {
            g.stream().sync().unwrap();
        }
    }

    /// Needs two GPUs, and runs on every device visible. Every rank's
    /// receive holds the pieces' sum, to [`reduce`]'s bar, and every rank
    /// holds the same bits as rank 0, element for element. Equality is
    /// what a replicated step assumes (`docs/programming_model.md`, "The
    /// EriManager"); were it to fail, the GPUs' J and K would differ by
    /// rounding and their densities would drift apart turn after turn.
    #[test]
    #[ignore = "tier 5: needs two GPUs"]
    fn tier5_an_all_reduce_hands_every_rank_the_same_bits() {
        let n = usize::try_from(device_count().unwrap()).unwrap();
        assert!(n >= 2, "{n} devices");
        let len = 1 << 16;
        let mut gpus: Vec<_> = (0..n).map(|g| GpuResources::new(g, g as i32)).collect();
        join_clique(&mut gpus);
        let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
        let mut held: Vec<&mut GpuResources> = held.iter_mut().map(|g| &mut **g).collect();
        let sends: Vec<_> = (held.iter().enumerate())
            .map(|(r, g)| device(g.stream(), &piece(r, len)))
            .collect();
        for round in 0..2 {
            let mut recvs: Vec<_> = (held.iter())
                .map(|g| DeviceBuf::on(g.physical(), len))
                .collect();
            all_reduce(&mut held, &sends, &mut recvs).unwrap();
            let got: Vec<Vec<f64>> = (held.iter().zip(&recvs))
                .map(|(g, recv)| host(g.stream(), recv, len))
                .collect();
            check_sum(&got[0], n, &format!("rank 0, round {round}"));
            for (r, other) in got.iter().enumerate().skip(1) {
                let same = (other.iter().zip(&got[0])).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "rank {r} against rank 0, round {round}");
            }
        }
    }
}
