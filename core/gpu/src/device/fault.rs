//! The fault seam: a test makes a named GPU call fail with a status it
//! chooses, so the failure arm a healthy card never takes runs
//! (`docs/gpu_layer.md`, "The runtime").
//!
//! It exists in a test build alone:
//! this crate's own tests, and a dependent's through the `test-support`
//! feature its dev-dependency turns on; every other build has the plain
//! call in its place, and no item of this module.
//!
//! A call is named as its error names it: a runtime call by its C ABI
//! function (`wwr_memcpy_async`, `wwr_malloc`, `wwr_event_record`), a
//! BLAS, solver or collective call by the name its wrapper gives it
//! (`gemm`, `syevd`, `ccl reduce`), a kernel launch by its wrapper's C ABI
//! function (`fb_inverse_sqrt`). Every status the crate's wrappers read
//! from the runtime, BLAS, the dense solver and the collectives passes
//! through it, and every launch's, through `launch_status`: a launch's
//! fault is a `LaunchStatus`, a header's refusal or, through
//! `fb-kernel-abi`'s `test-support` feature, any code
//! (`LaunchStatus::from_code`).

use std::any::Any;
use std::sync::{Mutex, PoisonError};

/// The faults injected and not yet taken, oldest first.
static ARMED: Mutex<Vec<(&'static str, Box<dyn Any + Send>)>> = Mutex::new(Vec::new());

/// Make the next call named `call`, on any thread, return `status`
/// without being made.
///
/// Nothing is enqueued, allocated or created, as when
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
mod tests;
