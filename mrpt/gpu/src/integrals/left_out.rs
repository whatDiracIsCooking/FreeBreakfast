//! Leaves one wait of a slot's reuse out, in the crate's own tests alone.
//!
//! The waits are `source`'s and `bars`' ("What a slot's reuse waits for").
//! A plant plays out the order a missing wait lets the device take, so its
//! test fails every time and not by a race. Outside `cfg(test)` nothing is
//! left out and nothing is written.

#[cfg(test)]
use std::cell::Cell;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{PartMut, Stream};

/// The wait left out.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Plant {
    /// The side stream's fork from the kernels' stream.
    Fork,
    /// The host's wait for the copy before the slot's next user: the user
    /// runs first.
    Landing,
}

#[cfg(test)]
thread_local! {
    /// What this thread's walks leave out.
    pub(super) static PLANT: Cell<Option<Plant>> = const { Cell::new(None) };
}

/// Whether a copy is not forked from the kernels' stream.
pub(super) fn fork() -> bool {
    #[cfg(test)]
    return PLANT.get() == Some(Plant::Fork);
    #[cfg(not(test))]
    false
}

/// Whether a slot's next user runs before the copy it should wait for.
pub(super) fn landing() -> bool {
    #[cfg(test)]
    return PLANT.get() == Some(Plant::Landing);
    #[cfg(not(test))]
    false
}

/// `slot` set to NaN on `stream` in a test, so a read of what no copy
/// wrote is no plausible number.
#[cfg_attr(
    not(test),
    expect(clippy::unnecessary_wraps, reason = "a test's fill can fail")
)]
pub(super) fn poison(stream: &Stream, slot: &mut PartMut<'_, f64>) -> Status {
    #[cfg(test)]
    stream.fill(slot, 0xFF)?;
    #[cfg(not(test))]
    let _ = (stream, slot);
    Ok(())
}
