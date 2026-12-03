//! The fault seam: a test makes a named GPU call fail with a status it
//! chooses, so the failure arm a healthy card never takes runs
//! (`docs/gpu_layer.md`, "The runtime"). It exists in a test build alone:
//! this crate's own tests, and a dependent's through the `test-support`
//! feature its dev-dependency turns on; every other build has the plain
//! call in its place, and no item of this module.
//!
//! A call is named as its error names it: a runtime call by its C ABI
//! function (`wwr_memcpy_async`, `wwr_malloc`, `wwr_event_record`), a
//! BLAS, solver or collective call by the name its wrapper gives it
//! (`gemm`, `syevd`, `ccl reduce`). Every status the crate's wrappers read
//! from the runtime, BLAS, the dense solver and the collectives passes
//! through it; a kernel launch's does not.

use std::any::Any;
use std::sync::{Mutex, PoisonError};

/// The faults injected and not yet taken, oldest first.
static ARMED: Mutex<Vec<(&'static str, Box<dyn Any + Send>)>> = Mutex::new(Vec::new());

/// Make the next call named `call`, on any thread, return `status`
/// without being made: nothing is enqueued, allocated or created, as when
/// the library refuses. Each injection is taken by one call; two of one
/// name are taken in order.
///
/// `status` is the call's own status type (`wwr_status` for a runtime
/// call, `wwr_blas_status` for a BLAS one, …). The faults are the
/// process's, so a test that injects one runs on a card alone, as tier 4
/// does (`--test-threads=1`).
pub fn inject<S: Copy + Send + 'static>(call: &'static str, status: S) {
    let mut armed = ARMED.lock().unwrap_or_else(PoisonError::into_inner);
    armed.push((call, Box::new(status)));
}

/// The status of the call named `call`: an injected one, `make` never
/// called, or `make`'s.
///
/// # Panics
/// If the status injected for `call` is not of `make`'s type: a test
/// named the call with another library's status.
pub(crate) fn status<S: Copy + 'static>(call: &str, make: impl FnOnce() -> S) -> S {
    let injected = {
        let mut armed = ARMED.lock().unwrap_or_else(PoisonError::into_inner);
        let at = armed.iter().position(|(name, _)| *name == call);
        at.map(|i| armed.remove(i).1)
    };
    match injected {
        None => make(),
        Some(status) => match status.downcast::<S>() {
            Ok(status) => *status,
            Err(_) => panic!("the fault injected for {call} is not its status type"),
        },
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its result back on the host: the harness waits, not a task"
    )]

    use std::os::unix::process::ExitStatusExt;

    use fb_core::error_handling::{Error, ErrorKind};
    use wwr_sys::{wwr_blas_operation, wwr_blas_status, wwr_status};

    use super::inject;
    use crate::budget::{Backing, Cap, Caps, Ledger};
    use crate::device::tests::{DeviceBuf, Pinned};
    use crate::device::{GpuResources, HANDLE_WORKSPACE_BYTES, Stream};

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
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn a_failed_allocation_aborts_naming_wwr_malloc() {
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
}
