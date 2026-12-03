//! The weekly ASan leg's second self-check (`docs/testing.md`,
//! "Sanitizers"): one host leak, planted on purpose. `devtools/test.py
//! weekly` runs this case in the leg's own build with leak detection on,
//! and requires LeakSanitizer to report the leak at the process's exit,
//! though the case itself passes: a run without leak detection, or a
//! suppressions file that hides the tree's own leaks, lets it pass, and the
//! leg is refused.
//!
//! Built only with the `planted-asan` feature, which no gate passes, so no
//! gate builds or runs it. Without LSan nothing looks at the leak and the
//! case passes, which is why only the weekly's self-check selects it.

use std::hint::black_box;

/// Bytes the case leaks: a size no driver allocation shares, so the report
/// is plainly this one.
const LEAKED: usize = 4_242;

/// Leaks one allocation, its only pointer dropped with this frame.
#[inline(never)]
fn leak() {
    let v: Vec<u8> = black_box(vec![7; LEAKED]);
    std::mem::forget(v);
}

/// One allocation forgotten: unreachable at exit, the leak LSan must report.
#[test]
fn planted_host_leak() {
    leak();
    // Another frame over the one that held the pointer, so no stale copy
    // of it on the stack keeps the block reachable.
    black_box([0_u64; 64]);
}
