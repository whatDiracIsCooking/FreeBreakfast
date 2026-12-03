//! The collectives' tests: a clique of the run's GPUs, and a sum over it
//! against the pieces' sum in rank order.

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
    let error = ccl_status("ccl reduce", || wwr_ccl_result::WWR_CCL_RESULT_SYSTEM_ERROR)
        .expect_err("an error");
    assert!(error.message.contains("WWR_CCL_RESULT_SYSTEM_ERROR"));
    assert!(error.message.contains("/dev/shm"), "{}", error.message);
    let error = ccl_status("ccl reduce", || {
        wwr_ccl_result::WWR_CCL_RESULT_INVALID_USAGE
    })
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
/// a run's clique takes on each rank, at its init and through its first
/// `reduce` of J and K at gly30's 2154 AOs, is under a
/// quarter of the device margin's 2 GiB floor
/// (`docs/memory.md`, "Caps and margins"): the margin is what holds the
/// library's buffers past the free reading, beside the context and the
/// kernels' stack.
///
/// A run makes one clique, in a fresh process, and the library loads
/// its kernels into each device at the first clique of a process and
/// keeps them, so a later clique's init and first `reduce` read less
/// (`docs/memory.md`, "Caps and margins"). The case therefore measures
/// in a child process of its own, this case run alone (`--exact`),
/// where its clique is the first, whatever ran before it in the test
/// process. Each reading is the device's used memory, every other
/// process's included, so the case's own buffers are made before the
/// reading the collectives are measured from.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_the_cliques_device_memory_is_a_small_part_of_the_margin() {
    if std::env::var_os("FB_CLIQUE_CHILD").is_none() {
        let name =
            "device::ccl::tests::tier5_the_cliques_device_memory_is_a_small_part_of_the_margin";
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                name,
                "--nocapture",
                "--test-threads=1",
                "--include-ignored",
            ])
            .env("FB_CLIQUE_CHILD", "1")
            .output()
            .unwrap();
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        print!("{stdout}");
        // A name that matches nothing runs no test and exits 0.
        assert!(
            stdout.contains("running 1 test"),
            "{name} ran no test:\n{stdout}"
        );
        assert!(out.status.success(), "{:?}\n{stderr}", out.status);
        return;
    }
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
    let buffers = used();
    for (s, r) in sends.iter().zip(&mut recv) {
        reduce(&mut held, s, r, 0).unwrap();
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
            "rank {r} of {n}: {} MiB at init, {} MiB more at the first reduce",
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

/// A collective the seam refuses is the caller's `Err` naming it, and
/// nothing of the group is issued: a group whose start was refused
/// issues no rank's half. Catches a collective whose status the seam
/// does not reach (`ccl_status`), or a group that goes on past a
/// refused start.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_refused_group_start_is_the_callers_result() {
    use crate::device::fault::inject;
    inject(
        "ccl group_start",
        wwr_ccl_result::WWR_CCL_RESULT_INTERNAL_ERROR,
    );
    let stream = Stream::new(0);
    let raw = std::ptr::null_mut();
    let rank = Rank {
        raw,
        rank: 0,
        ranks: 1,
    };
    let error = in_group(&[(&rank, &stream)], |_, _, _| {
        panic!("a rank's half issued after a refused start")
    })
    .expect_err("the injected start succeeded");
    assert_eq!(
        error.message,
        "ccl group_start: WWR_CCL_RESULT_INTERNAL_ERROR"
    );
}
