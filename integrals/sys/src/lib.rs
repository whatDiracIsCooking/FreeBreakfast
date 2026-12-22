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
//! reaches a kernel:
//!
//! - [`mmd_records`], one class's primitive-pair records through
//!   [`fb_mmd_records`], its shell and pair tables in one table, laid out
//!   by [`shells_len`], [`centre_at`], [`tables_len`], [`ao_offset_at`],
//!   [`rank_at`], [`rec_begin_at`], [`bra_at`] and [`ket_at`], which the
//!   writers of those tables and the sizers of their scratch share.
//! - [`record_bound`], each record's dressed Schwarz bound through
//!   [`fb_ordered_pair_bound`] from the records [`mmd_records`] wrote,
//!   which the eri step's screen sums per shell pair.
//! - [`three_center_spherical_class`], one class of the fully spherical
//!   packed (μν\|Q) through [`fb_three_center_spherical_class`]
//!   (`ssperi3<la, lb, lP>`), every cell checked inside the slices it
//!   indexes.
//! - [`three_center_gradient_class`], one class's share of
//!   `Σ Γ d(mn|P)/dR` through [`fb_three_center_gradient_class`]
//!   (`ssgeri3<la, lb, lP>`), every cell checked inside the records, Γ and
//!   the accumulator it indexes.
//! - [`three_center_derivative_class`], one class's blocks of
//!   `(∇_k m n|P)` through [`fb_three_center_derivative_class`]
//!   (`ssxeri3<la, lb, lP>`), every cell checked inside the records and the
//!   block it indexes.
//! - [`three_center_hessian_class`], one class's share of
//!   `Σ Γ d²(mn|P)/dR dR` through [`fb_three_center_hessian_class`]
//!   (`ssd2eri3<la, lb, lP>`), its cells checked as the gradient's are.
//! - [`three_center_cubic_class`], one class's share of
//!   `Σ Γ d³(mn|P)/dR dR dR` through [`fb_three_center_cubic_class`]
//!   (`ssd3eri3<la, lb, lP>`), its cells checked as the Hessian's are.
//! - [`packed_gather`], a packed batch gathered into square matrices
//!   through [`fb_packed_gather`], over the [`GatherTables`] that
//!   [`gather_tables`] made: each column's row and column checked inside
//!   the matrix and uploaded once, for every batch gathered through them.
//! - [`conventional_eri_class`], one class of the packed (mn\|ls) into a
//!   row batch through [`fb_conventional_eri_class`] (`seri<la, lb, lc,
//!   ld>`), every pair and task checked inside what it indexes, over the
//!   [`PairIndex`] that [`pair_index`] wrote and uploaded, and the tasks
//!   of a batch of whole shell row blocks staged by [`row_tasks`];
//!   [`conventional_eri_pass`], one class of a [`Pass`] of `G` or `X`
//!   ([`G_PASSES`], [`X_PASSES`]) into one through
//!   [`fb_conventional_eri_pass`] (`sxeri<la, lb, lc, ld>`), on the tasks
//!   and roles [`pass_tasks`] stages for its [`Term`], one per target
//!   block.
//! - [`unpack_lower`], a packed lower triangle written out as the full
//!   symmetric matrix through [`fb_unpack_lower`], and [`pack_lower`], a
//!   square packed into one, each pair summed, through [`fb_pack_lower`];
//!   neither follows an index from device memory.
//! - [`transpose_squares`], square matrices of short vectors transposed
//!   in place through [`fb_transpose_squares`], following no index from
//!   device memory.
//!
//! Every launcher here has a safe call; `tests/host/mmd.rs` also holds the mmd
//! launchers' refusals raw.

#![allow(non_camel_case_types, reason = "the C header's names, kept as written")]

#[rustfmt::skip]
mod bindings;
mod conventional;
mod mmd_records;
mod packed_gather;
mod three_center_cubic;
mod three_center_derivative;
mod three_center_gradient;
mod three_center_hessian;
mod three_center_spherical;
mod transpose_squares;
mod unpack_lower;

pub use bindings::*;
pub use conventional::{
    G_PASSES, PairIndex, Pass, Term, X_PASSES, conventional_eri_class, conventional_eri_pass,
    pair_index, pass_tasks, row_tasks,
};
pub use mmd_records::{
    RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, ket_at, mmd_records,
    rank_at, rec_begin_at, record_bound, shells_len, tables_len,
};
pub use packed_gather::{GatherTables, Gathered, gather_tables, packed_gather};
pub use three_center_cubic::three_center_cubic_class;
pub use three_center_derivative::three_center_derivative_class;
pub use three_center_gradient::three_center_gradient_class;
pub use three_center_hessian::three_center_hessian_class;
pub use three_center_spherical::three_center_spherical_class;
pub use transpose_squares::transpose_squares;
pub use unpack_lower::{pack_lower, unpack_lower};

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
