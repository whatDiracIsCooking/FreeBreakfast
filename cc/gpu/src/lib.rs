//! The coupled-cluster methods on the GPU, one module a method, and the
//! kernels only they launch: `libfb_cc_kernels.so`'s C ABI as raw FFI
//! (`docs/gpu_layer.md`, "Layering"), the library's load check, and the
//! safe launches of its kernels on a GPU's guard. The equations are
//! written in `fb_recipes::einsum`'s pairwise contraction and permute-add,
//! and the Jacobi step divides by `fb_recipes`' `divide_t1` and
//! `divide_t2`: hoisted from here, so NEVPT2 shares them.
//!
//! - **The unpack** ([`unpack`]): packed lower triangles of symmetric
//!   matrices, the MO store's `(ij|Q)` and `(ab|Q)` rows, into both
//!   triangles of a block, so the store crosses the link packed.
//! - **The dressing** ([`dress`]): a batch of rows `B_Q` carried to
//!   `(1 − t) B_Q (1 + t)` by its blocks, a row's arithmetic the same in
//!   any batch.
//!
//! The methods: `ccsd`, the closed-shell DF-CCSD energy's phases and its
//! gradient's; `eom`, EOM-CCSD's over them (`docs/eom_ccsd.md`).
//!
//! Like `fb-mp2` it takes its inputs as buffers and slices and knows
//! nothing of steps: every call runs on the caller's `GpuResources` and its
//! stream, over `fb_core_gpu::budget`'s buffers or slices cut from them; it
//! allocates nothing, calls no `wwr-sys` function but through those, and
//! only enqueues.
//!
//! The bindings are generated from `cc/kernels/fb_cc.h` by
//! `devtools/rust-bindings.py` and committed; `fb-device-check` regenerates
//! and diffs them. One crate, not a `-sys` crate and a safe one, as
//! `fb-mp2` is: it declares the library's `links` key, so a change under
//! `cc/kernels/` selects it and the crates above it and no other
//! (`docs/testing.md`, "Selection: the workspace graph is the selection
//! graph"). `bindings` and `launch` are the two modules that hold `unsafe`
//! (`docs/programming_model.md`, "Capabilities are enforced by lints");
//! `ccsd` and `eom` forbid it. One crate for the family: a later
//! coupled-cluster method is a further module of it, not a crate.
//!
//! The kernel library has no C++ ancestor: it is written for this tree,
//! beside the CCSD prototype's `experimental/ccsd/ccsd.cu`, whose permute
//! and denominators, and its `Gpu::einsum` and `Gpu::add_permuted`
//! (`experimental/ccsd/src/gpu.rs`), are `fb-recipes`' now.

#![allow(non_camel_case_types, reason = "the C header's names, kept as written")]

#[rustfmt::skip]
mod bindings;
pub mod ccsd;
pub mod eom;
mod launch;

pub use bindings::*;
pub use launch::{dress, unpack};

use fb_kernel_abi::Backend;

/// Checks that the `libfb_cc_kernels.so` this process loaded is the one
/// these bindings describe, [`fb_kernel_abi::check_library`] over its
/// [`fb_cc_abi_version`] and [`fb_cc_backend`]: call it once, before the
/// first launch. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "cc",
        (fb_cc_abi_version(), fb_cc_backend()),
        (
            FB_CC_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}
