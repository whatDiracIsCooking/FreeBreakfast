//! What the recipes' device cases share: GPU 0's guard behind the load
//! checks, a real ledger for the buffers, a copy each way, and the cases'
//! random numbers.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![allow(dead_code, reason = "each test binary uses its own part")]

use std::sync::Mutex;

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part};

/// A real ledger on device 0, for the buffers.
pub fn ledger() -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// GPU 0's resources, the runtime's own library and the recipes' checked
/// first.
pub fn gpu0() -> Mutex<GpuResources> {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    GpuResources::new(0, 0)
}

/// `values` on the device, through `stream`, synced.
pub fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, values: &[T]) -> DeviceBuf<T> {
    let mut buf = budget.device::<T>(0, values.len());
    let mut staged = budget.pinned::<T>(0, values.len());
    staged.copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The first `len` elements of `buf`, read after `stream` drains.
pub fn host<T: Plain>(
    budget: &Budget<'_>,
    stream: &Stream,
    buf: &impl DeviceSlice<T>,
    len: usize,
) -> Vec<T> {
    let out = budget.pinned::<T>(0, len);
    let out = stream.download(out, &part(buf, 0, len)).unwrap();
    out.sync().unwrap().to_vec()
}

/// Uniform in [-1, 1): splitmix64, so each case's numbers are its own.
pub fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}
