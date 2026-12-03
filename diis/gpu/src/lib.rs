//! DIIS on the GPU: `libfb_diis_kernels.so`'s C ABI as raw FFI
//! (`docs/gpu_layer.md`, "Layering"), its load check, the bordered
//! coefficient solve's safe launch, and the cursor and ring an SCF loop
//! extrapolates its Fock matrix over.
//!
//! The bindings are generated from `diis/kernels/fb_diis.h` by
//! `devtools/rust-bindings.py` and committed; `fb-device-check`
//! regenerates and diffs them. Every function is `unsafe`: the C side
//! trusts its device pointers and lengths.
//!
//! One crate, not a `-sys` crate and a safe one: it declares the library's
//! `links` key, so a change under `diis/kernels/` selects it and the crates
//! above it, `fb-steps` among them, and no other crate over `fb-core-gpu`
//! (`docs/testing.md`, "Selection: the workspace graph is the selection
//! graph"). Its methods are solves over one history: [`DiisRing`] holds the
//! pairs, [`Diis`] the cursor over them, and a solve is a function of the
//! ring's Gram, not a type of its own.
//!
//! | C++ (`cpp-final:src/recipes/diis`, `cpp-final:src/scf`) | Here |
//! |---|---|
//! | `diis_solve(stream, m, ld, newest, gram, coeff, singular_out)`, `kDiisSolveMaxDim` | [`fb_diis_solve`], the C++ doc comment's bounds and null pointers refused; [`FB_DIIS_SOLVE_MAX_DIM`]; the safe call is [`diis_solve`] |
//! | the SCF driver's DIIS history and its extrapolation | [`Diis`], the host cursor, and [`DiisRing`], the device ring of a step's scratch, whose [`DiisRing::extrapolate`] is one turn's step |
//! | nothing: the C++ SCF had CDIIS alone | [`fb_ediis_solve`] and [`FB_EDIIS_SOLVE_MAX_HISTORY`], the EDIIS solve and its blend with the CDIIS coefficients; the safe call is [`ediis_solve`], [`EnergyRing`] the ring's half it solves over, and [`Spins`] what a turn files in it, a closed shell's D or an open shell's spin densities and Fock matrices |
//! | `wwrError_t` | [`fb_launch_status`]: 0, a positive `wwr_status`, or a negative refusal ([`FB_LAUNCH_INVALID_ARGUMENT`]) |
//! | nothing: the C++ tree compiles its kernels into the binary | [`check_library`], the library's [`fb_diis_abi_version`] and [`fb_diis_backend`] against the bindings' |

#![allow(non_camel_case_types, reason = "the C header's names, kept as written")]

#[rustfmt::skip]
mod bindings;
mod ring;
mod solve;

pub use bindings::*;
pub use ring::{Diis, DiisRing, DiisTurn, EnergyRing, Spins};
pub use solve::{diis_solve, ediis_solve};

use fb_kernel_abi::Backend;

/// Checks that the `libfb_diis_kernels.so` this process loaded is the one
/// these bindings describe, [`fb_kernel_abi::check_library`] over its
/// [`fb_diis_abi_version`] and [`fb_diis_backend`]: call it once, before the
/// first launch. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "diis",
        (fb_diis_abi_version(), fb_diis_backend()),
        (
            FB_DIIS_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}
