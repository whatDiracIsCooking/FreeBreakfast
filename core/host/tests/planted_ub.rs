//! The weekly Miri leg's self-check (`docs/testing.md`, "Sanitizers"): one
//! read of uninitialised memory, planted on purpose. `devtools/test.py
//! weekly` runs this case under `cargo miri test` before the leg and
//! requires Miri to report it as undefined behaviour: a run that did not go
//! through the interpreter, or an interpreter that no longer catches it,
//! lets it pass, and the leg is refused.
//!
//! Built only with the `planted-ub` feature, which no gate passes, so no
//! gate builds or runs it. Without Miri the read lands inside the
//! vector's own allocation and the case passes, which is why only the
//! weekly's self-check selects it.

use std::hint::black_box;

/// A vector with room for eight bytes and four of them written: reading
/// the sixth reads memory the allocation holds but nothing initialised.
#[test]
fn planted_uninitialised_read() {
    let mut v: Vec<u8> = Vec::with_capacity(8);
    v.extend_from_slice(&[1, 2, 3, 4]);
    let sixth = black_box(v.as_ptr()).wrapping_add(5);
    // SAFETY: none, on purpose. The address is inside the allocation (its
    // capacity is 8), but the byte was never written: reading it as a `u8`
    // is the undefined behaviour Miri must report.
    let byte = unsafe { sixth.read() };
    black_box(byte);
}
