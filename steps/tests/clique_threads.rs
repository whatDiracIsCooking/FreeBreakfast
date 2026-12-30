//! A run with a clique uses its config's threads and the collectives
//! library's, and no more (tier 5, `docs/programming_model.md`, "CPU
//! workers"): beside `steps_threads.rs`, which counts a device-free run,
//! water's chain over every visible device holds the executor's
//! `host_task_threads` and one per GPU, the host integrals' `host_compute_threads` and two
//! service threads per rank, and once the run drops only the one thread
//! the library keeps for the process after its clique.
//!
//! The count is the `Threads:` line of `/proc/self/status`, taken against
//! a baseline: the libtest harness's threads and the GPU runtime's, a few
//! per device context it keeps for the process, are there before the
//! clique and after it. The baseline is taken after a run on each device
//! alone, which makes every context and no clique.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::float_cmp,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's device lists, outside any step's body"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

mod common;

use std::time::{Duration, Instant};

use fb_core_gpu::device::device_count;

/// The process's threads now.
fn threads() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    status
        .lines()
        .find_map(|l| l.strip_prefix("Threads:"))
        .expect("a Threads: line")
        .trim()
        .parse()
        .expect("a thread count")
}

/// The thread count once the kernel has caught up, waiting up to five
/// seconds for it to reach `want`; the last count seen if it never does. A
/// join returns before the exiting thread leaves `Threads:`.
fn settled_threads(want: usize) -> usize {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut now = threads();
    while now != want && Instant::now() < deadline {
        std::thread::yield_now();
        now = threads();
    }
    now
}

/// The thread count once no thread of a dropped run is left: none named
/// as the executor's workers or the host pool's (waiting up to five
/// seconds), so the baseline holds only what outlives a run.
fn threads_without_the_runs() -> usize {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let names: Vec<String> = std::fs::read_dir("/proc/self/task")
            .expect("/proc/self/task")
            .filter_map(|t| std::fs::read_to_string(t.ok()?.path().join("comm")).ok())
            .collect();
        let left =
            (names.iter()).any(|n| n.starts_with("rustflow") || n.starts_with("host-integrals"));
        if !left || Instant::now() > deadline {
            return names.len();
        }
        std::thread::yield_now();
    }
}

/// Water's converged chain on `devices`, on the executor's `THREADS` and
/// one per device, and the host pool's `HOST_THREADS`.
fn water(devices: Vec<i32>) -> fb_steps::Run {
    let mut config = common::chain("h2o.xyz");
    config.resources.devices = devices;
    config.resources.host_task_threads = THREADS;
    config.resources.host_compute_threads = Some(HOST_THREADS);
    common::converged(config)
}

const THREADS: usize = 2;
const HOST_THREADS: usize = 3;
/// The collectives library's service threads per rank while the clique
/// lives (NCCL 2.32.6, on two ranks and on four).
const PER_RANK: usize = 2;
/// The library's threads that outlive the clique, kept for the process.
const KEPT: usize = 1;

/// Needs two GPUs, and runs on every device visible. Twice, so the
/// thread the library keeps is seen not to grow with a second clique.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_a_clique_run_holds_two_threads_a_rank_beside_its_configs() {
    let n = usize::try_from(device_count().unwrap()).unwrap();
    assert!(n >= 2, "{n} devices");
    let all: Vec<i32> = (0..n as i32).collect();
    for &d in &all {
        drop(water(vec![d]));
    }
    let base = threads_without_the_runs();

    for round in 0..2 {
        let run = water(all.clone());
        let want = base + THREADS + n + HOST_THREADS + PER_RANK * n + KEPT;
        assert_eq!(
            settled_threads(want),
            want,
            "round {round}, the run alive on {n} devices ({base} before): the executor's \
             {THREADS} and {n}, the host pool's {HOST_THREADS}, {PER_RANK} per rank and the {KEPT} \
             the library keeps"
        );
        drop(run);
        let want = base + KEPT;
        assert_eq!(
            settled_threads(want),
            want,
            "round {round}, after the run: the {KEPT} the library keeps beside the {base}"
        );
    }
    println!(
        "clique_threads: {base} before, {THREADS} + {n} + {HOST_THREADS} + {PER_RANK} × {n} + {KEPT} \
         in a run on {n} devices, {KEPT} kept after it"
    );
}
