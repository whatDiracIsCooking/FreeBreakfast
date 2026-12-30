//! The weekly memcheck leg's self-check (`docs/testing.md`, "Sanitizers"):
//! one out-of-bounds device write, planted on purpose. `devtools/test.py
//! weekly` runs this case under its `compute-sanitizer` runner before the
//! leg and requires it to fail with memcheck's error count, though the
//! case itself passes: a runner or an `--error-exitcode=1` that is
//! silently ignored lets it pass, and the leg is refused.
//!
//! Built only with the `planted-oob` feature, which no gate passes, so no
//! gate builds or runs it. Without memcheck the write lands in the
//! allocation's padding and the case passes, which is why only the
//! weekly's self-check selects it.

use std::ffi::c_void;
use std::ptr::null_mut;

use fb_recipes::{FB_LAUNCH_SUCCESS, fb_cast_f32_f64};
use wwr_sys::wwr_status::WWR_STATUS_SUCCESS;

/// The elements the cast is told to write.
const COUNT: usize = 64;

/// A cast of `COUNT` floats into a destination one double short: the last
/// thread writes 8 bytes past the end of its allocation.
#[test]
#[expect(
    clippy::allow_attributes,
    reason = "fires only under the `planted-oob` feature, which no gate's clippy builds"
)]
#[allow(
    clippy::disallowed_methods,
    reason = "a test's own buffers, the raw allocation short on purpose, and the \
              sync that makes the launch land before memcheck's report"
)]
fn planted_out_of_bounds_device_write() {
    let mut src: *mut c_void = null_mut();
    let mut dst: *mut c_void = null_mut();
    // SAFETY: writes one pointer through a valid local.
    let made = unsafe { wwr_sys::wwr_malloc(&mut src, COUNT * size_of::<f32>()) };
    assert_eq!(made, WWR_STATUS_SUCCESS);
    // SAFETY: as above; one double short of the cast's count, on purpose.
    let made = unsafe { wwr_sys::wwr_malloc(&mut dst, (COUNT - 1) * size_of::<f64>()) };
    assert_eq!(made, WWR_STATUS_SUCCESS);
    // SAFETY: src holds COUNT floats; dst is short by one double, which is
    // the planted error memcheck must report.
    let launched = unsafe { fb_cast_f32_f64(null_mut(), COUNT as u32, src.cast(), dst.cast()) };
    assert_eq!(launched, FB_LAUNCH_SUCCESS);
    // Not checked from here on: under memcheck the faulting kernel is
    // stopped and the sync and frees report it, and the case must pass
    // by itself, so that only `--error-exitcode=1` fails it.
    // SAFETY: no arguments; waits for the launch above.
    let _ = unsafe { wwr_sys::wwr_device_synchronize() };
    for p in [src, dst] {
        // SAFETY: frees an allocation made above, nothing in flight on it.
        let _ = unsafe { wwr_sys::wwr_free(p) };
    }
}
