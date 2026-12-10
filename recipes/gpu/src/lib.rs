//! The recipes on the GPU: `libfb_recipes_kernels.so`'s C ABI, the launch
//! wrappers the workspace has forked from `cpp-final:src/recipes`, as raw
//! FFI (`docs/gpu_layer.md`, "Layering"), the library's load check, and
//! the safe calls over them on a GPU's guard ([`fb_core_gpu::device::GpuResources`]):
//! the kernel launches [`inverse_sqrt`], [`mirror_triangle`], [`cast`],
//! [`axpy`], [`jacobi`], [`hessenberg_qr`], [`orient_columns`], and
//! [`divide_t1`] and [`divide_t2`], amplitudes divided by their
//! orbital-energy denominators,
//! and the tree's blocked [`trsm`] and [`cholesky`] over its
//! diagonal kernels and the guard's BLAS (`docs/gpu_layer.md`, "The
//! runtime"). Beside them, [`davidson`]: the block Davidson on gpu0, the
//! lowest eigenpairs of a symmetric operator known only as the caller's
//! function, and the lowest real ones of a nonsymmetric operator by its
//! projected problem on [`hessenberg_qr`], written from the safe wrappers
//! alone; [`harmonic`], the
//! harmonic analysis of a Cartesian Hessian on gpu0, written from them
//! too; [`pcg`], the lockstep preconditioned conjugate gradient on gpu0
//! over a block of right-hand sides, likewise; and [`LinearOperator`],
//! the product an iterative solver on gpu0 is handed, which a closure of
//! its signature already is.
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
//!
//! | C++ (`cpp-final:src/recipes`) | Here |
//! |---|---|
//! | `inverse_sqrt<T>(stream, count, data, floor)` (`cpp-final:src/recipes/orthogonalize`), through wwr's `parallel_for` | [`fb_inverse_sqrt`]`(stream, count, data, floor, floor_scale)`, `f64` only, its index-per-thread launch written out, and the floor optionally scaled by a value on the device; the safe call is [`inverse_sqrt`] |
//! | `mirror_triangle(stream, from_lower, n, a, lda)` (`cpp-final:src/recipes/symmetrize`), `lda` an `int64_t` | [`fb_mirror_triangle`], `lda` the module's `int32_t`, the module's argument checks moved in as refusals; the safe call is [`mirror_triangle`] |
//! | `symmetrize(stream, n, a, lda)`, the average `(A + Aᵀ)/2` | nothing: no Rust caller wanted it, and its launcher and kernel are not carried |
//! | `cholesky_diagonal_block(stream, jb, first, a, lda, info)` (the C++ `cpp-final:src/recipes`), `lda` an `int64_t`, `kCholeskyBlock` | [`fb_cholesky_diagonal`]`(stream, jb, first, a, lda, l11, info)`, `lda` the module's `int32_t`, the factored tile also written packed into `l11` for the panel's trsm, null pointers refused too; [`FB_CHOLESKY_TILE`]; the blocked driver over it is [`cholesky`], its tile's order [`CHOLESKY_TILE`] |
//! | `diis_solve(stream, m, ld, newest, gram, coeff, singular_out)` (`cpp-final:src/recipes/diis`) | [`fb_diis_solve`] and, new here, [`fb_ediis_solve`]; the safe calls, the cursor and the ring are the module [`diis`], which has its own table |
//! | `trsm_diagonal_block(stream, jb, ncols, s, a, lda, a_trans, upper, unit, b, ldb, b_trans)` (`cpp-final:src/recipes/trsm`), overloaded on `float` and `double`, `lda` and `ldb` `int64_t`s, `kTrsmBlock` | [`fb_trsm_diagonal_f64`], `double` alone, the one element type a caller solves in, `lda` and `ldb` the module's `int32_t`, a leading dimension under its column and null pointers refused too; [`FB_TRSM_TILE`]; the blocked driver over it is [`trsm`] |
//! | nothing: the C++ tree has no precision cast (its `complex_cast` splits and joins complex planes) | [`fb_cast_f64_f32`], [`fb_cast_f32_f64`], [`fb_cast_f64_f16`] and [`fb_cast_f16_f64`], one kernel template's four instantiations, a half `wwr-sys`'s [`wwr_half`]; the safe call is [`cast`], over the pairs of [`Cast`] |
//! | nothing: the C++ tree diagonalizes a small matrix on the host or with the vendor's solver | [`fb_jacobi`], the eigenpairs of a symmetric matrix of order at most [`FB_JACOBI_MAX_ORDER`] by cyclic Jacobi in one block of one warp, the matrix in shared memory; the safe call is [`jacobi`], with [`JACOBI_MAX_ORDER`] |
//! | nothing: the C++ tree has no nonsymmetric eigensolve | [`fb_hessenberg_qr`], the eigenpairs of least real part of a real matrix of order at most [`FB_HESSENBERG_QR_MAX_ORDER`] by EISPACK's Householder reduction and double-shift QR in one block, its working matrices the caller's workspace of [`fb_hessenberg_qr_workspace_bytes`]; the safe calls are [`hessenberg_qr`] and [`hessenberg_qr_workspace_bytes`] |
//! | nothing: the C++ tree's eigenvectors take the solver's signs | [`fb_orient_columns`], each column negated where its first element within `10⁻⁶` of its largest magnitude is negative, so an SCF's orbitals take one sign on every run (#1144); the safe call is [`orient_columns`] |
//! | nothing: the C++ tree has no mixed-precision axpy | [`fb_axpy_f32_f64`], `y ← alpha x + y` with `x` a `float`, one fma an element, from `experimental/mixed_precision_axpy`; the safe call is [`axpy`] |
//! | nothing: the C++ tree has no tensor contraction; `fb-cc`'s, from the CCSD prototype's `experimental/ccsd` | [`fb_recipes_permute`], [`fb_recipes_divide_t1`] and [`fb_recipes_divide_t2`], and [`FB_RECIPES_PERMUTE_MAX_RANK`]; the safe calls are [`einsum::permute`], under the module [`einsum`] with its own table, and [`divide_t1`] and [`divide_t2`] |
//! | `wwrError_t` | [`fb_launch_status`]: 0, a positive `wwr_status`, or a negative refusal ([`FB_LAUNCH_INVALID_ARGUMENT`]) |
//! | nothing: the C++ tree compiles its kernels into the binary | [`check_library`], the library's [`fb_recipes_abi_version`] and [`fb_recipes_backend`] against the bindings' |
//! | `gather_columns` and every other recipe | not forked yet |
//!

#![allow(non_camel_case_types, reason = "the C header's names, kept as written")]

#[rustfmt::skip]
mod bindings;
pub mod davidson;
pub mod diis;
pub mod einsum;
pub mod harmonic;
mod launch;
mod operator;
pub mod pcg;

pub use bindings::*;
pub use launch::{
    CHOLESKY_TILE, Cast, JACOBI_MAX_ORDER, axpy, cast, cholesky, divide_t1, divide_t2,
    hessenberg_qr, hessenberg_qr_workspace_bytes, inverse_sqrt, jacobi, mirror_triangle,
    orient_columns, trsm,
};
pub use operator::LinearOperator;

use fb_kernel_abi::Backend;

/// Checks that the `libfb_recipes_kernels.so` this process loaded is the one
/// these bindings describe, [`fb_kernel_abi::check_library`] over its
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
