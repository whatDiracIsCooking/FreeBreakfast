//! The fault seam's tests: each kind of call it stands in for, failed.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::cell::Cell;
use std::os::unix::process::ExitStatusExt;

use fb_core::error_handling::{Error, ErrorKind};
use fb_kernel_abi::{FB_LAUNCH_INVALID_ARGUMENT, FB_LAUNCH_SUCCESS, LaunchStatus};
use wwr_sys::{wwr_blas_operation, wwr_blas_status, wwr_solver_status, wwr_status};

use super::inject;
use crate::budget::{Backing, Cap, Caps, Ledger};
use crate::device::tests::{DeviceBuf, Pinned};
use crate::device::{GpuResources, HANDLE_WORKSPACE_BYTES, Stream, launch_status};

/// The child's switch: [`a_failed_allocation_aborts_naming_wwr_malloc`]
/// runs [`allocation_child`] with it set.
const CHILD: &str = "FB_FAULT_CHILD";

/// `error` is a runtime error with `message`, located in this file.
fn names(error: &Error, message: &str) {
    assert_eq!(error.kind, ErrorKind::GpuRuntime);
    assert_eq!(error.message, message);
    assert_eq!(error.origin.file(), file!());
}

/// A failed copy is the caller's `Err`, naming `wwr_memcpy_async` and
/// the status, at the caller's line; nothing was enqueued, so the next
/// copy runs. Catches a copy's failure arm that drops its status, or
/// names neither the call nor the code.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_failed_copy_is_the_callers_result_naming_the_call_and_the_code() {
    let stream = Stream::new(0);
    let mut buf = DeviceBuf::<f64>::new(4);
    inject("wwr_memcpy_async", wwr_status::WWR_STATUS_INVALID_VALUE);
    let Err(error) = stream.upload(&mut buf, Pinned::from(&[1.0; 4][..])) else {
        panic!("the injected copy succeeded");
    };
    names(&error, "wwr_memcpy_async: WWR_STATUS_INVALID_VALUE");
    let staged = stream.upload(&mut buf, Pinned::from(&[2.0; 4][..]));
    drop(staged.unwrap().sync().unwrap());
    let back = stream.download(Pinned::from(&[0.0; 4][..]), &buf).unwrap();
    assert_eq!(back.sync().unwrap().read(), [2.0; 4]);
}

/// A failed BLAS call is the caller's `Err`, naming `gemm` and the
/// library's status. Catches a BLAS wrapper that drops its status.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_failed_gemm_is_the_callers_result_naming_the_call_and_the_code() {
    let n = wwr_blas_operation::WWR_BLAS_OP_N;
    let gpu = GpuResources::new(0, 0);
    let mut held = gpu.lock().unwrap();
    held.bind_workspace(DeviceBuf::<u8>::new(HANDLE_WORKSPACE_BYTES))
        .unwrap();
    let (a, mut c) = (DeviceBuf::<f64>::new(1), DeviceBuf::<f64>::new(1));
    inject("gemm", wwr_blas_status::WWR_BLAS_STATUS_EXECUTION_FAILED);
    let Err(error) = held.gemm(n, n, 1, 1, 1, 1.0, &a, 1, &a, 1, 0.0, &mut c, 1) else {
        panic!("the injected gemm succeeded");
    };
    names(&error, "gemm: WWR_BLAS_STATUS_EXECUTION_FAILED");
}

/// A failed allocation aborts, its critical line naming `wwr_malloc`,
/// the status and the bytes: a create aborts (`docs/diagnostics.md`,
/// "Allocation is a planning-time error"), so it is read from a child. Catches an allocation whose failure is
/// lost, or whose line names neither the call nor the code.
/// Slow (`docs/testing.md`, "Slow cases"): a child process and its card; `a_failed_copy_is_the_callers_result_naming_the_call_and_the_code` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_failed_allocation_aborts_naming_wwr_malloc() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let name = "device::fault::tests::allocation_child";
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--include-ignored", "--nocapture"])
        .args(["--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    assert!(
        text.contains("running 1 test"),
        "the child ran no test:\n{text}"
    );
    assert_eq!(out.status.signal(), Some(libc::SIGABRT), "{text}");
    let line = "wwr_malloc: WWR_STATUS_MEMORY_ALLOCATION [1024 bytes]";
    assert!(
        text.lines()
            .any(|l| l.contains("[critical]") && l.contains(line)),
        "no critical line naming {line}:\n{text}"
    );
}

/// [`a_failed_allocation_aborts_naming_wwr_malloc`]'s child: a real
/// budget's device buffer, its allocation failed. Run alone, it does
/// nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn allocation_child() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let cap = Cap {
        written: None,
        used: u64::MAX,
        reading: None,
    };
    let caps = Caps {
        device: vec![cap],
        host: cap,
    };
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    inject("wwr_malloc", wwr_status::WWR_STATUS_MEMORY_ALLOCATION);
    let _never = ledger.budget("fault").device::<u8>(0, 1024);
    unreachable!("the failed allocation returned");
}

/// A launch the seam refuses is the caller's `Err`, the launch
/// wrapper's refusal naming the kernel, and the launch is never made:
/// the closure that would have enqueued it does not run. The launch is a
/// stand-in, `launch_status` called as a binding crate's safe wrapper
/// calls it, since this crate launches no kernel of its own; no device
/// is touched. Catches a launch whose status the seam does not reach (the
/// `launch_status` every kernel binding calls), or one made although
/// its fault stood in for it.
#[test]
fn a_refused_launch_is_the_callers_result_and_launches_nothing() {
    let launched = Cell::new(false);
    let launch = || {
        launched.set(true);
        FB_LAUNCH_SUCCESS
    };
    inject("fb_refused_stand_in", FB_LAUNCH_INVALID_ARGUMENT);
    let Err(error) = launch_status("fb_refused_stand_in", launch) else {
        panic!("the injected launch succeeded");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    assert_eq!(error.message, "fb_refused_stand_in: refused its arguments");
    assert!(!launched.get(), "the refused launch was made");
    // The fault was taken by that one call: the next is made.
    launch_status("fb_refused_stand_in", launch).unwrap();
    assert!(launched.get());
}

/// A launch that fails in the runtime is the caller's `Err`, a runtime
/// error naming the runtime's status with the launch wrapper as its
/// context, at the caller's line; a positive code the runtime does not
/// know is one naming the code. The launch is a stand-in, as above.
/// Catches `launch_status`'s bridge from a launch's positive range to
/// the runtime's statuses dropping the code, the wrapper or the
/// caller's line, or taking an unknown code for a known one.
#[test]
fn a_failed_launch_is_the_callers_result_naming_the_launch_and_the_code() {
    let launch = || FB_LAUNCH_SUCCESS;
    let code = LaunchStatus::from_code(wwr_status::WWR_STATUS_NOT_READY as i32);
    inject("fb_failed_stand_in", code);
    let Err(error) = launch_status("fb_failed_stand_in", launch) else {
        panic!("the injected launch succeeded");
    };
    names(&error, "WWR_STATUS_NOT_READY");
    assert_eq!(error.context, ["fb_failed_stand_in"]);
    assert_eq!(
        error.to_string(),
        "WWR_STATUS_NOT_READY [fb_failed_stand_in]"
    );
    inject("fb_failed_stand_in", LaunchStatus::from_code(i32::MAX));
    let Err(error) = launch_status("fb_failed_stand_in", launch) else {
        panic!("the injected launch succeeded");
    };
    let unknown = format!("fb_failed_stand_in: unknown launch status {}", i32::MAX);
    assert_eq!(
        (error.kind, error.message),
        (ErrorKind::GpuRuntime, unknown)
    );
}

/// A failed solver call is the caller's `Err`, naming the call and the
/// solver's status. Catches a solver wrapper that drops its status (the
/// dense solver's own `solver_status`, beside BLAS's).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_failed_solver_query_is_the_callers_result_naming_the_call_and_the_code() {
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    inject("syevd_lwork", wwr_solver_status::WWR_SOLVER_STATUS_UNKNOWN);
    let Err(error) = held.syevd_lwork(4) else {
        panic!("the injected query succeeded");
    };
    names(&error, "syevd_lwork: WWR_SOLVER_STATUS_UNKNOWN");
    assert!(held.syevd_lwork(4).unwrap() >= 1, "the next query is made");
}

/// A backend whose BLAS has no fp64 emulation is no error: asked for
/// emulated products, the handle stays native and says so, and any other
/// refusal of the switch is the caller's `Err`. Catches HIP's refusal,
/// which every HIP run meets, made a failure, or another refusal taken
/// for HIP's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_backend_with_no_fp64_emulation_stays_native() {
    let gpu = GpuResources::new(0, 0);
    let mut held = gpu.lock().unwrap();
    let call = "blas set_fp64_emulation";
    inject(call, wwr_blas_status::WWR_BLAS_STATUS_NOT_SUPPORTED);
    assert!(!held.emulate_fp64(40).unwrap(), "a refused switch emulates");
    inject(call, wwr_blas_status::WWR_BLAS_STATUS_NOT_SUPPORTED);
    let Err(error) = held.emulate_fp64(0) else {
        panic!("a refused switch to native succeeded");
    };
    assert_eq!(
        error.message,
        "blas set_fp64_emulation: WWR_BLAS_STATUS_NOT_SUPPORTED"
    );
}
