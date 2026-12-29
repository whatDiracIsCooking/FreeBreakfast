//! The recipes on the GPU: `libfb_recipes_kernels.so`'s C ABI, the launch
//! wrappers the workspace has forked from `cpp-final:src/recipes`, as raw
//! FFI (`docs/gpu_layer.md`, "Layering"), the library's load check, and
//! the safe calls over them on a GPU's guard ([`fb_core_gpu::device::GpuResources`]):
//! the kernel launches [`inverse_sqrt`], [`mirror_triangle`], [`cast`],
//! [`axpy`], [`axpby`], [`dot`], [`column_dots`], [`identity`], [`jacobi`],
//! [`hessenberg_qr`], [`orient_columns`], and
//! [`divide_t1`] and [`divide_t2`], amplitudes divided by their
//! orbital-energy denominators,
//! and the tree's blocked [`trsm`] and [`cholesky`] over its
//! diagonal kernels and the guard's BLAS (`docs/gpu_layer.md`, "The
//! runtime"). Beside them, [`congruence`] and [`congruence_strided`],
//! the triple product `α op(L) A op(R) + β out` of one matrix or of a
//! strided stack by two of the guard's gemms through the caller's scratch;
//! [`symmetrize`] and [`symmetrize_in_place`], `α (A ± Aᵀ)` by the
//! [`Parity`] of its sign, and [`transpose`], each matrix of a stack
//! transposed, over the guard's `geam`;
//! [`davidson`]: the block Davidson on gpu0, the
//! lowest eigenpairs of a symmetric operator known only as the caller's
//! function, and the lowest real ones of a nonsymmetric operator by its
//! projected problem on [`hessenberg_qr`], written from the safe wrappers
//! alone; [`harmonic`], the
//! harmonic analysis of a Cartesian Hessian on gpu0, written from them
//! too; [`pcg`], the lockstep preconditioned conjugate gradient on gpu0
//! over a block of right-hand sides, likewise; and [`LinearOperator`],
//! the product an iterative solver on gpu0 is handed, which a closure of
//! its signature already is; and [`symmetric`], the symmetric matrix
//! functions over the guard's eigensolver, the inverse square root with
//! its floor-or-drop [`Cut`](symmetric::Cut), Löwdin's orthonormalization
//! and the generalized eigenproblem, likewise.
//!
//! Forked: [`inverse_sqrt`] from `cpp-final:src/recipes/orthogonalize`,
//! [`mirror_triangle`] from `cpp-final:src/recipes/symmetrize`, and
//! [`cholesky`]'s diagonal-tile kernel from `cpp-final:src/recipes/cholesky`.
//!
//! The bindings are generated from `recipes/kernels/fb_recipes.h` by
//! `devtools/rust-bindings.py` and committed; `fb-device-check` regenerates
//! and diffs them. Every function is `unsafe`: the C side trusts its device
//! pointers and lengths. A launch wrapper only enqueues on the stream it is
//! given.
//!
//! One crate, not a `-sys` crate and a safe one: it declares the library's
//! `links` key, so a change under `recipes/kernels/` selects it and the
//! crates above it, and no other crate over `fb-core-gpu`
//! (`docs/testing.md`, "Selection: the workspace graph is the selection
//! graph"). A recipe is a function that takes the guard first,
//! `fb_recipes::trsm(gpu, …)`, and a new one lands in `launch`, the one
//! module beside the bindings that holds `unsafe`
//! (`docs/programming_model.md`, "Capabilities are enforced by lints").
//! An algorithm over the launches is a module of its own that forbids
//! `unsafe`, its launches in a submodule of `launch`: [`diis`], the DIIS
//! cursor and ring, over `launch::diis`'s two solves, and [`einsum`], the
//! tensor [`Block`](einsum::Block) and the pairwise contraction over
//! `launch::einsum`'s permute-add, hoisted from `fb-cc` so the
//! coupled-cluster methods and NEVPT2 share one.


#[rustfmt::skip]
#[expect(clippy::too_long_first_doc_paragraph, reason = "generated from the header's comments")]
mod bindings;
mod congruence;
pub mod davidson;
pub mod diis;
pub mod einsum;
pub mod harmonic;
mod launch;
mod operator;
pub mod pcg;
pub mod symmetric;
mod transpose;

pub use bindings::*;
pub use congruence::{congruence, congruence_strided};
pub use launch::denominators::{divide_t1, divide_t2};
pub use launch::{
    Axpby, CHOLESKY_TILE, Cast, JACOBI_MAX_ORDER, axpby, axpy, cast, cholesky, column_dots, dot,
    hessenberg_qr, hessenberg_qr_workspace_bytes, identity, inverse_sqrt, jacobi, mirror_triangle,
    orient_columns, trsm,
};
pub use operator::LinearOperator;
pub use transpose::{Parity, symmetrize, symmetrize_in_place, transpose};

use fb_kernel_abi::Backend;

/// Checks that the `libfb_recipes_kernels.so` this process loaded is the one
/// these bindings describe.
///
/// It is [`fb_kernel_abi::check_library`] over its
/// [`fb_recipes_abi_version`] and [`fb_recipes_backend`]: call it once, before the
/// first launch. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "recipes",
        (fb_recipes_abi_version(), fb_recipes_backend()),
        (
            FB_RECIPES_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}
