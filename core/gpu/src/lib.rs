//! `core/gpu`: the core that links the wwr library, the step layer's
//! three parts, each a module, each on the one before it. `fb-core` is the
//! core that links nothing, and depends on no part of this crate
//! (`docs/testing.md`, "Selection: the workspace graph is the selection
//! graph").
//!
//! - [`device`]: the runtime over the C ABI: the current device, streams,
//!   events, copies, device slices, and a GPU's guarded BLAS and solver
//!   handles, which the recipes (`fb-recipes`) are functions over.
//! - [`budget`]: the memory budget: the ledger, the caps, the buffers, step
//!   scratch and finish.
//! - [`flow`]: the steps, their slots and declared Views, and the one step
//!   DAG built twice on rustflow, budget mode and execute mode, inside the
//!   step wrapper. This crate is the one member that names rustflow.
//!
//! A test build has a fourth, `testing` (feature `test-support`): the
//! ledger and the device round trips a dependent's cases are built on.
//!
//! The runtime has a kernel library of its own, `libfb_core_kernels.so`
//! (`core/kernels/`): on a HIP build its load-time constructor turns off
//! rocBLAS's hipBLASLt routing (`docs/gpu_layer.md`, "The runtime"), and
//! it holds the kernels with no chemistry the runtime launches itself,
//! [`launch`]'s. This crate declares its `links` key; its bindings are
//! generated from `core/kernels/fb_core.h` by `devtools/rust-bindings.py`
//! and committed: [`fb_hipblaslt_off`], the constructor's query, which
//! [`device::GpuResources::new`] calls, the two ABI entries
//! [`check_library`], its load check, reads, and the launchers [`launch`]
//! wraps.
//!
//! `device` and `budget` are the crate's modules allowed `unsafe`, the FFI
//! and the raw allocations, with `bindings`, the library's `extern "C"`
//! declarations, and `launch`, its safe calls; `flow` forbids it
//! (`docs/programming_model.md`, "Capabilities are enforced by lints"), and
//! so does `testing`.
//!
//! The budget is not split out into a link-free crate for Miri (decided
//! 2026-12-03): `RawBuf` holds the device, pinned and host arms in
//! one type and the buffers implement `device`'s slice traits, so the seam
//! is not clean, and Miri never links, so it runs the budget's host-only
//! cases in this crate (`docs/testing.md`, "Sanitizers").

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]

#[expect(
    unused_imports,
    reason = "the generated file re-exports the whole shared launch vocabulary, of which \
              the runtime's launches use a part"
)]
#[rustfmt::skip]
mod bindings;
pub mod budget;
pub mod device;
pub mod flow;
pub mod launch;
#[cfg(feature = "test-support")]
pub mod testing;

pub use bindings::{FB_CORE_ABI_VERSION, fb_core_abi_version, fb_core_backend, fb_hipblaslt_off};

use fb_kernel_abi::Backend;

/// Checks that the `libfb_core_kernels.so` this process loaded is the one
/// this crate's bindings describe, [`fb_kernel_abi::check_library`] over
/// its [`fb_core_abi_version`] and [`fb_core_backend`]: call it once,
/// before the first [`device::GpuResources::new`]. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "core",
        (fb_core_abi_version(), fb_core_backend()),
        (
            FB_CORE_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}
