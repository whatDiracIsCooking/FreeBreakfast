//! `libfb_recipes_kernels.so`'s C ABI: the launch wrappers the workspace has forked
//! from `cpp-final:src/recipes`, as raw FFI (`docs/gpu_layer.md`, "Layering"),
//! and the library's load check.
//!
//! The bindings are generated from `recipes/kernels/fb_recipes.h` by
//! `devtools/rust-bindings.py` and committed; `fb-device-check` regenerates
//! and diffs them. Every function is `unsafe`: the C side trusts its device
//! pointers and lengths. A launch wrapper only enqueues on the stream it is
//! given.
//!
//! **The raw half alone.** The safe calls over these bindings are
//! `fb_core_gpu::device`'s `GpuResources` methods, which call the bindings here
//! directly, over its own slices (`docs/gpu_layer.md`, "The
//! runtime"). This crate is the one that declares the library's
//! `links` key, so a change under `recipes/kernels/` selects it and
//! every crate above it.
//!
//! | C++ (`cpp-final:src/recipes`) | Here |
//! |---|---|
//! | `inverse_sqrt<T>(stream, count, data, floor)` (`cpp-final:src/recipes/orthogonalize`), through wwr's `parallel_for` | [`fb_inverse_sqrt`]`(stream, count, data, floor, floor_scale)`, `f64` only, its index-per-thread launch written out, and the floor optionally scaled by a value on the device |
//! | `mirror_triangle(stream, from_lower, n, a, lda)` (`cpp-final:src/recipes/symmetrize`), `lda` an `int64_t` | [`fb_mirror_triangle`], `lda` the module's `int32_t`, the module's argument checks moved in as refusals |
//! | `symmetrize(stream, n, a, lda)`, the average `(A + Aᵀ)/2` | nothing: no Rust caller wanted it, and its launcher and kernel are not carried |
//! | `cholesky_diagonal_block(stream, jb, first, a, lda, info)` (the C++ `cpp-final:src/recipes`), `lda` an `int64_t`, `kCholeskyBlock` | [`fb_cholesky_diagonal`]`(stream, jb, first, a, lda, l11, info)`, `lda` the module's `int32_t`, the factored tile also written packed into `l11` for the panel's trsm, null pointers refused too; [`FB_CHOLESKY_TILE`] |
//! | `diis_solve(stream, m, ld, newest, gram, coeff, singular_out)` (`cpp-final:src/recipes/diis`), `kDiisSolveMaxDim` | [`fb_diis_solve`], the C++ doc comment's bounds and null pointers refused; [`FB_DIIS_SOLVE_MAX_DIM`] |
//! | `trsm_diagonal_block(stream, jb, ncols, s, a, lda, a_trans, upper, unit, b, ldb, b_trans)` (`cpp-final:src/recipes/trsm`), overloaded on `float` and `double`, `lda` and `ldb` `int64_t`s, `kTrsmBlock` | [`fb_trsm_diagonal_f64`], `double` alone, the one element type a caller solves in, `lda` and `ldb` the module's `int32_t`, a leading dimension under its column and null pointers refused too; [`FB_TRSM_TILE`] |
//! | nothing: the C++ tree has no precision cast (its `complex_cast` splits and joins complex planes) | [`fb_cast_f64_f32`], [`fb_cast_f32_f64`], [`fb_cast_f64_f16`] and [`fb_cast_f16_f64`], one kernel template's four instantiations, a half `wwr-sys`'s [`wwr_half`] |
//! | nothing: the C++ tree has no mixed-precision axpy | [`fb_axpy_f32_f64`], `y ← alpha x + y` with `x` a `float`, one fma an element, from `experimental/mixed_precision_axpy` |
//! | nothing: the C++ tree never set rocBLAS's environment | [`fb_recipes_hipblaslt_off`]: a HIP build sets `ROCBLAS_USE_HIPBLASLT=0` at load unless the process names a value (`docs/gpu_layer.md`, "The runtime"); the query says whether it did |
//! | `wwrError_t` | [`fb_launch_status`]: 0, a positive `wwr_status`, or a negative refusal ([`FB_LAUNCH_INVALID_ARGUMENT`]) |
//! | nothing: the C++ tree compiles its kernels into the binary | [`check_library`], the library's [`fb_recipes_abi_version`] and [`fb_recipes_backend`] against the bindings' |
//! | `gather_columns` and every other recipe | not forked yet |
//!

#![allow(non_camel_case_types, reason = "the C header's names, kept as written")]

#[rustfmt::skip]
mod bindings;

pub use bindings::*;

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
