//! What the crate's test binaries share: a ledger on device 0 and its
//! buffers, a refused call's message, and a class view over host-chosen
//! field pointers. Each binary uses a subset.

#![expect(dead_code, reason = "each test binary uses a subset of these")]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null;

use fb_core_gpu::budget::{Budget, DeviceBuf, PinnedBuf, Plain};
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals_sys::fb_primitive_pair_class_view;

/// The byte a writable buffer is filled with, to see whether anything
/// wrote it.
pub(crate) const SENTINEL: u8 = 0xA5;

/// `data` in pinned memory, the host end of a call.
pub(crate) fn pinned<T: Plain>(budget: &Budget<'_>, data: &[T]) -> PinnedBuf<T> {
    let mut p = budget.pinned::<T>(0, data.len());
    p.copy_from_slice(data);
    p
}

/// `data` uploaded into a device buffer.
pub(crate) fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, data: &[T]) -> DeviceBuf<T> {
    // Over any `Plain`, the i32 tables too: `fb_core_gpu::testing::upload` is f64 alone.
    let mut d = budget.device::<T>(0, data.len());
    drop(
        stream
            .upload(&mut d, pinned(budget, data))
            .unwrap()
            .sync()
            .unwrap(),
    );
    d
}

/// A device buffer of `len` elements, every byte [`SENTINEL`].
pub(crate) fn filled<T: Plain>(budget: &Budget<'_>, stream: &Stream, len: usize) -> DeviceBuf<T> {
    let mut d = budget.device::<T>(0, len);
    stream.fill(&mut d, SENTINEL).unwrap();
    d
}

/// `d` downloaded.
pub(crate) fn read<T: Plain>(budget: &Budget<'_>, stream: &Stream, d: &DeviceBuf<T>) -> Vec<T> {
    // Over any `Plain`, as `device` is: `fb_core_gpu::testing::download` is f64 alone.
    let host = budget.pinned::<T>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// The panic message of `f`, which must panic.
pub(crate) fn refusal(f: impl FnOnce()) -> String {
    let payload = catch_unwind(AssertUnwindSafe(f)).expect_err("the call is refused");
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Class `(la, lb)`'s view of `n_rec` records, its eleven record fields at
/// `f` in their order (ζ, P, P − A, P − B, `s`) and every other pointer
/// null: what the crate's own `class_view` builds, with the pointers a
/// test's choice, so a refusal can be reached with null or dangling ones.
pub(crate) fn class_view(
    la: i32,
    lb: i32,
    n_rec: i32,
    f: [*const f64; 11],
) -> fb_primitive_pair_class_view {
    fb_primitive_pair_class_view {
        la,
        lb,
        n_rec,
        zeta: f[0],
        p_x: f[1],
        p_y: f[2],
        p_z: f[3],
        pa_x: f[4],
        pa_y: f[5],
        pa_z: f[6],
        pb_x: f[7],
        pb_y: f[8],
        pb_z: f[9],
        s: f[10],
        ea: null(),
        eb: null(),
        bound: null(),
        bound_ab: null(),
        bound_ba: null(),
        off_a: null(),
        off_b: null(),
        rank_a: null(),
        rank_b: null(),
    }
}
