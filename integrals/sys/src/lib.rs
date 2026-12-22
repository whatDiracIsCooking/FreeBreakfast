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
//! | C++ (`cpp-final:src/integrals`) | Here |
//! |---|---|
//! | `PrimitivePairClassView`, `PrimitivePairSource`, `PrimitivePairRecords` | [`fb_primitive_pair_class_view`], [`fb_primitive_pair_source`], [`fb_primitive_pair_records`], `#[repr(C)]`, by pointer |
//! | `mmd_order(stream, n_rec, src, key, key_alt, perm, perm_alt)`, each class sorted into descending ζ | nothing: the records stay in enumeration order, which no reader here needs changed |
//! | `mmd_records(stream, n_rec, src, perm, out)` | [`fb_mmd_records`]`(stream, n_rec, src, out)`, record r the host's record r; the safe call is [`mmd_records`] |
//! | `mmd_bound`, the undressed Schwarz bound | nothing: no reader here wanted it, and its launcher and `pair_bound` units are not carried |
//! | `ordered_pair_bound` | [`fb_ordered_pair_bound`]; the safe call is [`record_bound`] |
//! | `overlap_class`, `kinetic_class`, `potential_en_class` and `NucleiView` (`cpp-final:src/molecule`) | nothing: the step layer forms S, T and V on the host (`fb-integrals-host`), and the forked launchers nothing called are not carried |
//! | `kRecordBoundMaxMomentum` (f) | [`FB_RECORD_BOUND_MAX_MOMENTUM`], raised to g with the energy's orbital limit |
//! | `metric_class` (`cpp-final:src/integrals/eri/density_fitting/metric`), `kMetricMaxMomentum`, `kMetricRecordFields`, `kMetricPairFields` | nothing: the step layer forms the metric on the host (`fb-integrals-host`), and its launcher and units are not carried |
//! | `three_center_class(stream, la, lb, lp, n_bra_rec, bra, …)`, `three_center_symmetrize` (`.../three_center`) | nothing: the square tensor is not built (#1721), and its kernels and launchers are not carried (#1725) |
//! | nothing: the C++ (mn\|P) is square and Cartesian in the bra | [`fb_three_center_spherical_class`], the workspace's own launcher over FelizJueves's packed, fully spherical `ssperi3<la, lb, lP>` (#745), each cell's (μν\|Q) block added at its destination column, spherical in all three indices, and [`FB_THREE_CENTER_PACKED_CELL_FIELDS`], with [`FB_THREE_CENTER_PACKED_CELL_TARGET`], the sub-cells a launch is cut toward; the safe call is [`three_center_spherical_class`] |
//! | `three_center_gradient_class(stream, la, lb, lp, n_bra_rec, bra, …)` (`.../gradient`), Γ Cartesian in the bra | [`fb_three_center_gradient_class`], the launcher over the workspace's fully spherical `ssgeri3<la, lb, lP>`, the bra records a class view, Γ spherical in all three indices, and [`FB_THREE_CENTER_GRADIENT_CELL_FIELDS`], with [`FB_THREE_CENTER_GRADIENT_CELL_TARGET`], the sub-cells a launch is cut toward; the safe call is [`three_center_gradient_class`] |
//! | `three_center_derivative_class(stream, la, lb, lp, n_bra_rec, bra, …, n_blk, aux0, x)` (`.../gradient`), `X` Cartesian, the cells the gradient's | [`fb_three_center_derivative_class`], the launcher over the workspace's fully spherical, uncontracted `ssxeri3<la, lb, lP>`, `X` spherical in all three indices, each cell's aux offset relative to the block (no `aux0`), over a row window of `X` (`row0`, `n_row`), and [`FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS`], the gradient cell's first seven, with [`FB_THREE_CENTER_DERIVATIVE_CELL_TARGET`], the sub-cells a launch is cut toward; the safe call is [`three_center_derivative_class`] |
//! | `three_center_hessian_class(stream, la, lb, lp, n_bra_rec, bra, …)` (`.../hessian`), Γ Cartesian in the bra | [`fb_three_center_hessian_class`], the launcher over the workspace's fully spherical `ssd2eri3<la, lb, lP>`, one warp a cell, its arguments and cells the gradient's, the accumulator `3 n_atom × 3 n_atom` a density for each of `n_dens` up to [`FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`] (past one the several-density `ssd2eri3_d6<la, lb, lP>`), and [`FB_THREE_CENTER_HESSIAN_CELL_TARGET`], the sub-cells a launch is cut toward; the safe call is [`three_center_hessian_class`] |
//! | nothing: the C++ tree has no third derivative | [`fb_three_center_cubic_class`], the launcher over the workspace's fully spherical `ssd3eri3<la, lb, lP>`, its arguments and cells the Hessian's, the accumulator `(3 n_atom)³`, and [`FB_THREE_CENTER_CUBIC_MAX_MOMENTUM`], [`FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM`], its limits, g and l = 8; the safe call is [`three_center_cubic_class`] |
//! | `kThreeCenterMaxMomentum`, `kThreeCenterAuxMaxMomentum` (f and i) | [`FB_THREE_CENTER_MAX_MOMENTUM`], [`FB_THREE_CENTER_AUX_MAX_MOMENTUM`], the energy's, raised to g and l = 8; [`FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM`], [`FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM`], the gradient's and the Hessian's, raised with them |
//! | `kThreeCenterAuxFields` | [`FB_THREE_CENTER_AUX_FIELDS`], for the safe layer to size its segments by; `kThreeCenterCellFields`, the square cell's, has nothing (#1725) |
//! | `kThreeCenterBraFields`, the packed bra records' segment count | nothing: the bra records cross as a class view, a field per pointer |
//! | `wwrErrorInvalidValue` for a refusal | [`FB_LAUNCH_INVALID_ARGUMENT`] (a count, a null pointer, a short workspace) or [`FB_LAUNCH_UNSUPPORTED`] (no kernel for the class) |
//! | nothing: the C++ tree compiles its kernels into the binary | [`check_library`], the library's [`fb_integrals_abi_version`] and [`fb_integrals_backend`] against the bindings' |
//! | nothing: the C++ B is square and resident | [`fb_packed_gather`], the workspace's own gather of packed columns of density fitting's packed shell-pair map back into the square, and [`fb_packed_gather_f32`], the same over floats; the safe call is [`packed_gather`], either element ([`Gathered`]), over [`gather_tables`]' [`GatherTables`] |
//! | nothing: the C++ tree builds S, T, V and the metric square on the device | [`fb_unpack_lower`], the workspace's own unpack of the host integrals' packed lower triangle into the full symmetric matrix; the safe call is [`unpack_lower`] |
//! | nothing: the C++ tree contracts X as a strided batch | [`fb_transpose_squares`], the workspace's own in-place transpose of square matrices of short vectors, the Hessian's X put with its contracted index outermost; the safe call is [`transpose_squares`] |
//! | nothing: the C++ tree has no conventional mode | [`fb_pack_lower`], the workspace's own pack of a square into a packed lower triangle, each pair's two elements summed, the conventional ERI's packed density; the safe call is [`pack_lower`] |
//! | nothing: the C++ tree has no conventional mode | [`fb_conventional_eri_class`], the workspace's own launcher over FelizJueves's `seri<la, lb, lc, ld>` (#768, #770), one class of the full (mn\|ls), spherical on all four indices, into a row batch of the packed lower triangle, and [`fb_conventional_eri_pass`] over its `sxeri<la, lb, lc, ld>` (#772), one class of a scatter pass of `G` or `X` into one, [`FB_CONVENTIONAL_MAX_MOMENTUM`] (g), [`FB_CONVENTIONAL_PAIR_FIELDS`], [`FB_CONVENTIONAL_TASK_FIELDS`] and [`FB_CONVENTIONAL_ROLE_FIELDS`]; the safe calls are [`conventional_eri_class`] and [`conventional_eri_pass`] |
//! | the one-electron families (the overlap, the kinetic energy and the nuclear attraction, formed on the host; the dipole, the mixed overlap, the derivatives), J, K, density fitting past the metric and (mn\|P), and the rest | not forked yet |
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
//! launchers' refusals raw. The old layer's launchers that had none (the
//! metric's, the packed spherical-aux three-center one's and the undressed
//! bound's) were removed with their units (#2027).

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
