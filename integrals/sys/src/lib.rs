//! `libfb_integrals_kernels.so`'s C ABI: the launch wrappers the workspace has forked
//! from `cpp-final:src/integrals`, as raw FFI (`docs/gpu_layer.md`, "Layering").
//!
//! The bindings are generated from `integrals/kernels/fb_integrals.h` by
//! `devtools/rust-bindings.py` and committed; `fb-device-check` regenerates
//! and diffs them. Every function is `unsafe`: the C side trusts its device
//! pointers and lengths. A launch wrapper only enqueues on the stream it is
//! given; the workspace query is a plain host function, which needs no
//! device. A struct crosses by address, from host memory; the arrays it
//! points at are device memory.
//!
//! **The safe layer.** What a caller uses (`docs/gpu_layer.md`, "The safe
//! wrapper"), beside the generated bindings rather than in a crate of its
//! own, since this crate is already where the library's `unsafe` lives.
//! Each call is the step layer's, over `fb_core_gpu::device`'s stream and
//! slices, every length a contract, and every index a kernel follows
//! handed in on the host, checked inside what it indexes and uploaded by
//! the call itself before the launch, or by the call that makes the one
//! type a launch reads it through, so no device table a caller could fill
//! reaches a kernel. Each safe call's page names its launcher and what it
//! checks.
//!
//! Every launcher here has a safe call; `tests/host/mmd.rs` also holds the mmd
//! launchers' refusals raw.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]
#![expect(
    clippy::too_long_first_doc_paragraph,
    reason = "style milestone: not yet converted"
)]


#[rustfmt::skip]
mod bindings;
mod conventional;
mod mmd_records;
mod pack_lower;
mod packed_gather;
mod three_center_cubic;
mod three_center_derivative;
mod three_center_gradient;
mod three_center_hessian;
mod three_center_spherical;
mod transpose_squares;

pub use bindings::*;
pub use conventional::{
    G_PASSES, PairIndex, Pass, Term, X_PASSES, conventional_eri_class, conventional_eri_pass,
    pair_index, pass_tasks, row_tasks,
};
pub use mmd_records::{
    RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, ket_at, mmd_records,
    rank_at, rec_begin_at, record_bound, shells_len, tables_len,
};
pub use pack_lower::pack_lower;
pub use packed_gather::{GatherTables, Gathered, gather_tables, packed_gather};
pub use three_center_cubic::{three_center_cubic_class, three_center_cubic_stack};
pub use three_center_derivative::{three_center_derivative_class, three_center_derivative_stack};
pub use three_center_gradient::{three_center_gradient_class, three_center_gradient_stack};
pub use three_center_hessian::{three_center_hessian_class, three_center_hessian_stack};
pub use three_center_spherical::three_center_spherical_class;
pub use transpose_squares::transpose_squares;

use fb_kernel_abi::Backend;

/// Checks that the `libfb_integrals_kernels.so` this process loaded is the one
/// these bindings describe, [`fb_kernel_abi::check_library`] over its
/// [`fb_integrals_abi_version`] and [`fb_integrals_backend`]: call it once, before the
/// first launch. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "integrals",
        (fb_integrals_abi_version(), fb_integrals_backend()),
        (
            FB_INTEGRALS_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}

// The structs' layout, which mmd_launch.cu static_asserts with the same numbers: both sides follow the C rule over the same fields, and these catch
// a field added on one side only.
const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<fb_primitive_pair_source>() == 96);
    assert!(offset_of!(fb_primitive_pair_source, bra) == 8);
    assert!(offset_of!(fb_primitive_pair_source, rank) == 88);
    assert!(size_of::<fb_primitive_pair_records>() == 136);
    assert!(offset_of!(fb_primitive_pair_records, rank_b) == 128);
    assert!(size_of::<fb_primitive_pair_class_view>() == 176);
    assert!(offset_of!(fb_primitive_pair_class_view, zeta) == 16);
    assert!(offset_of!(fb_primitive_pair_class_view, rank_b) == 168);
};
