//! The coupled-cluster methods on the GPU, one module a method, and the
//! two operations their equations are written in:
//! `libfb_cc_kernels.so`'s C ABI as raw FFI (`docs/gpu_layer.md`,
//! "Layering"), the library's load check, the safe launches of its
//! kernels on a GPU's guard, and the contraction over them.
//!
//! - **The permute-add** ([`permute`]): `out = alpha · input + beta · out`
//!   element by element over two [`Block`]s of one shape, each a dense
//!   row-major tensor of rank at most four, a block of a larger one, or
//!   either with its axes in another order ([`Block::permuted`]). It is how
//!   an operand is laid out for a gemm, how a product is added into a
//!   target in another index order, and how a tensor is assembled from its
//!   occupied and virtual blocks.
//! - **The contraction** ([`contract`]): `out = alpha · Σ a·b + beta · out`
//!   for a pairwise contraction spelled as numpy's einsum spells it,
//!   `"kcld,ilcd->ki"`: each operand laid out `[M, K]` and `[K, N]` by the
//!   permute unless it already lies so, one gemm, and the product added
//!   into the target in the target's order, by the gemm itself when that
//!   order is the product's. Its scratch is the caller's, sized by
//!   [`contract_bytes`] at budgeting.
//! - **The denominators** ([`divide_t1`], [`divide_t2`]): the Jacobi step's
//!   division of the new amplitudes by `ε_i − ε_a` and
//!   `ε_i + ε_j − ε_a − ε_b`, over the active orbitals' energies.
//! - **The unpack** ([`unpack`]): packed lower triangles of symmetric
//!   matrices, the MO store's `(ij|Q)` and `(ab|Q)` rows, into both
//!   triangles of a block, so the store crosses the link packed.
//! - **The dressing** ([`dress`]): a batch of rows `B_Q` carried to
//!   `(1 − t) B_Q (1 + t)` by its blocks, a row's arithmetic the same in
//!   any batch.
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
//! `block` and `contraction` forbid it. One crate for the family: a later
//! coupled-cluster method is a further module of it, not a crate.
//!
//! The kernel library has no C++ ancestor: it is the CCSD prototype's,
//! `experimental/ccsd/ccsd.cu`, and the contraction its `Gpu::einsum` and
//! `Gpu::add_permuted` (`experimental/ccsd/src/gpu.rs`), over the
//! workspace's guard and budget in place of the prototype's own stream,
//! handle and stream-ordered allocations.

#![allow(non_camel_case_types, reason = "the C header's names, kept as written")]

#[rustfmt::skip]
mod bindings;
mod block;
pub mod ccsd;
mod contraction;
mod launch;

pub use bindings::*;
pub use block::Block;
pub use contraction::{contract, contract_bytes};
pub use launch::{divide_t1, divide_t2, dress, permute, unpack};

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
