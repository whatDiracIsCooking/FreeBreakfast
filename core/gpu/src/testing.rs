//! `core::testing`: what a dependent's device tests build their cases on,
//! a test build's alone (feature `test-support`).
//!
//! It holds a real ledger over the
//! devices a case names, and a host slice's round trip through the device
//! on a stream of the test's own, whole or at an offset through a staging
//! buffer the caller keeps. A test reads its result back on the host, so
//! each copy here waits on its stream: the one place a test's copy does
//! (`docs/programming_model.md`, "Granularity").
//!
//! The kernel libraries' load checks stay with the caller, one per crate
//! its case links.

#![forbid(unsafe_code)]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::le;

use crate::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf};
use crate::device::{DeviceSlice, DeviceSliceMut, Stream, part, part_mut};

/// A ledger over the run's gpus, gpu `i` on device `physical[i]`: real
/// buffers, each device's and the host's cap read from the machine, no
/// NaN fill.
///
/// # Errors
/// A device's or the host's reading ([`Caps::read`]).
pub fn ledger(physical: &[i32]) -> Result<Ledger> {
    let caps = Caps::read(physical, &vec![None; physical.len()], None, Backing::Real)?;
    Ok(Ledger::new(caps, Backing::Real, physical.to_vec(), false))
}

/// `host` on `gpu`, in a device buffer of its length charged to `budget`,
/// staged through a pinned one.
///
/// # Errors
/// The copy's failure.
#[track_caller]
pub fn upload(
    budget: &Budget<'_>,
    gpu: usize,
    stream: &Stream,
    host: &[f64],
) -> Result<DeviceBuf<f64>> {
    let mut device = budget.device::<f64>(gpu, host.len());
    if !host.is_empty() {
        let mut staged = budget.pinned::<f64>(gpu, host.len());
        staged.copy_from_slice(host);
        drop(stream.upload(&mut device, staged)?.sync()?);
    }
    Ok(device)
}

/// `device` read back, through a pinned buffer on `gpu` charged to
/// `budget`.
///
/// # Errors
/// The copy's failure.
#[track_caller]
pub fn download(
    budget: &Budget<'_>,
    gpu: usize,
    stream: &Stream,
    device: &impl DeviceSlice<f64>,
) -> Result<Vec<f64>> {
    if device.len() == 0 {
        return Ok(Vec::new());
    }
    let landed = budget.pinned::<f64>(gpu, device.len());
    Ok(stream.download(landed, device)?.sync()?.to_vec())
}

/// `host` into `device` from element `at`, through the head of
/// `staging`, which comes back for the next copy.
///
/// # Errors
/// The copy's failure, when `staging` is lost with it.
#[debug_requires(le!(host.len(), staging.len()), "the staging holds the host slice")]
#[track_caller]
pub fn upload_at(
    stream: &Stream,
    host: &[f64],
    device: &mut impl DeviceSliceMut<f64>,
    at: usize,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    stream
        .upload(&mut part_mut(device, at, host.len()), staging)?
        .sync()
}

/// The `len` elements of `device` from element `at`, read back through the
/// head of `staging`, which comes back for the next copy.
///
/// # Errors
/// The copy's failure, when `staging` is lost with it.
#[debug_requires(le!(len, staging.len()), "the staging holds the read")]
#[track_caller]
pub fn download_at(
    stream: &Stream,
    device: &impl DeviceSlice<f64>,
    (at, len): (usize, usize),
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let staging = stream.download(staging, &part(device, at, len))?.sync()?;
    Ok((staging[..len].to_vec(), staging))
}
