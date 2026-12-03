//! The weekly ASan leg's first self-check (`docs/testing.md`,
//! "Sanitizers"): one host heap overflow, planted on purpose.
//! `devtools/test.py weekly` runs this case in the leg's own build (the
//! nightly toolchain's `-Zsanitizer=address`, the libraries from
//! `build-cuda-asan`) before the leg, and requires AddressSanitizer to
//! report a heap-buffer-overflow and the run to fail: a build that is not
//! instrumented lets it pass, and the leg is refused.
//!
//! Built only with the `planted-asan` feature, which no gate passes, so no
//! gate builds or runs it. Without ASan the read lands in the allocator's
//! slack past the vector and the case passes, which is why only the
//! weekly's self-check selects it.

use std::hint::black_box;

/// A vector of eight bytes, read one past its end.
#[test]
fn planted_host_heap_overflow() {
    let v: Vec<u8> = black_box(vec![1; 8]);
    let past = black_box(v.as_ptr()).wrapping_add(8);
    // SAFETY: none, on purpose. The address is one byte past the
    // allocation: reading it is the heap-buffer-overflow ASan must report.
    let byte = unsafe { past.read_volatile() };
    black_box(byte);
}
