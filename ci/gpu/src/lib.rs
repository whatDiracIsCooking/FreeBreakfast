//! The determinant CI over an active space, from plain arrays: a number of
//! orbitals and the electrons of each spin, and the integrals over them.
//! [`strings`] is the occupation strings of one spin, their addresses and
//! their single-replacement lists, on the host and as the one device copy
//! the GPU consumers read; [`sigma`] is σ = Hc, diag(H) and the 1-RDM over
//! two such copies, from E_core, h_eff and (tu|vw) set per call; [`solver`]
//! is the lowest roots of one spin over the sigma, through `fb-recipes`'
//! Davidson, and S² on a vector; [`rdm`] is the state-averaged γ and Γ of a
//! block of vectors at given weights, `make_rdm12`'s, and one vector's
//! 3-RDM with its contracted 4-RDMs, `make_dm123`'s and `_contract4pdm`'s;
//! [`srsi`] is PC-NEVPT2's Srsi reverse walk's two batch loops on the device.
//! It ports `cpp-final:src/ci`, one module at a time.
//!
//! **It knows nothing of a basis, the integrals' crates or a step**: it
//! never depends on `fb-integrals`, `fb-basis` or `fb-io`, and a method
//! that runs a CI hands it arrays. **One crate, not a module of a
//! neighbour** (`docs/testing.md`, "Selection: the workspace graph is the
//! selection graph"): it declares its kernel library's `links` key, so a
//! change under `ci/kernels/` selects it and the crates above it and no
//! other.
//!
//! `libfb_ci_kernels.so`'s C ABI is bound as raw FFI (`docs/gpu_layer.md`,
//! "Layering"), generated from `ci/kernels/fb_ci.h` by
//! `devtools/rust-bindings.py` and committed; `fb-device-check` regenerates
//! and diffs it. The header includes one header a kernel family
//! (`rdm/rdm.h`, `sigma/sigma.h`, `solver/solver.h`, `srsi/srsi.h`), and the safe
//! launches are one file a family under `launch`. `bindings` and `launch`
//! are the two modules that hold `unsafe` (`docs/programming_model.md`,
//! "Capabilities are enforced by lints"); every other forbids it.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]


#[rustfmt::skip]
#[expect(clippy::too_long_first_doc_paragraph, reason = "generated from the header's comments")]
mod bindings;
mod launch;
pub mod rdm;
pub mod sigma;
pub mod solver;
pub mod srsi;
pub mod strings;

pub use bindings::*;

use fb_kernel_abi::Backend;

/// Checks that the `libfb_ci_kernels.so` this process loaded is the one
/// these bindings describe.
///
/// It is [`fb_kernel_abi::check_library`] over its
/// [`fb_ci_abi_version`] and [`fb_ci_backend`]: call it once, before the
/// first launch. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "ci",
        (fb_ci_abi_version(), fb_ci_backend()),
        (
            FB_CI_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}
