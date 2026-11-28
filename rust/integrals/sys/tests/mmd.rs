//! The forked mmd wrappers' refusals through `fb-integrals-sys` alone, and
//! the library's load check: host calls, so no device is touched.

use fb_integrals_sys::{
    FB_LAUNCH_INVALID_ARGUMENT, FB_LAUNCH_UNSUPPORTED, FB_PAIR_BOUND_MAX_MOMENTUM,
    FB_RECORD_BOUND_MAX_MOMENTUM, fb_mmd_bound, fb_mmd_records, fb_ordered_pair_bound,
    fb_primitive_pair_class_view, fb_primitive_pair_records, fb_primitive_pair_source,
};
use std::ptr::{null, null_mut};

/// A view of no arrays: every pointer null, for the fields a test sets.
fn empty_view(la: i32, lb: i32, n_rec: i32) -> fb_primitive_pair_class_view {
    fb_primitive_pair_class_view {
        la,
        lb,
        n_rec,
        zeta: null(),
        p_x: null(),
        p_y: null(),
        p_z: null(),
        pa_x: null(),
        pa_y: null(),
        pa_z: null(),
        pb_x: null(),
        pb_y: null(),
        pb_z: null(),
        s: null(),
        ea: null(),
        eb: null(),
        bound: null(),
        bound_ab: null(),
        bound_ba: null(),
        off_a: null(),
        off_b: null(),
        rank_a: null(),
        rank_b: null(),
    }
}

/// The bounds' tables refuse before any launch: the undressed bound
/// (la <= lb only) and the dressed one (every ordered pair) past their
/// limits are FB_LAUNCH_UNSUPPORTED, and the records refuse a count or a
/// null pointer. No device is touched.
#[test]
fn mmd_wrappers_refuse_before_launching() {
    let dangling = std::ptr::NonNull::<f64>::dangling().as_ptr();
    let pb = FB_PAIR_BOUND_MAX_MOMENTUM;
    let rb = FB_RECORD_BOUND_MAX_MOMENTUM;
    // SAFETY: every call below, through this closure and the next two, is
    // refused before it reads a device pointer.
    let bound = |la: i32, lb: i32, n_rec: i32| unsafe {
        fb_mmd_bound(null_mut(), la, lb, n_rec, dangling, dangling)
    };
    // SAFETY: as above.
    let ordered = |cls: *const fb_primitive_pair_class_view| unsafe {
        fb_ordered_pair_bound(null_mut(), cls, dangling)
    };
    for (la, lb) in [(1, 0), (0, pb + 1), (-1, 0)] {
        assert_eq!(bound(la, lb, 1), FB_LAUNCH_UNSUPPORTED, "({la}, {lb})");
    }
    assert_eq!(bound(0, 0, 0), FB_LAUNCH_INVALID_ARGUMENT);
    for (la, lb) in [(rb + 1, 0), (0, rb + 1), (-1, 0)] {
        assert_eq!(
            ordered(&empty_view(la, lb, 1)),
            FB_LAUNCH_UNSUPPORTED,
            "({la}, {lb})"
        );
    }
    assert_eq!(ordered(&empty_view(0, 0, 0)), FB_LAUNCH_INVALID_ARGUMENT);

    let src = fb_primitive_pair_source {
        n_pairs: 1,
        bra: null(),
        ket: null(),
        rec_begin: null(),
        prim_begin: null(),
        exponent: null(),
        coefficient: null(),
        c_x: null(),
        c_y: null(),
        c_z: null(),
        ao_offset: null(),
        rank: null(),
    };
    let no_pairs = fb_primitive_pair_source { n_pairs: 0, ..src };
    // Never read: each call is refused on another argument first.
    let out: *const fb_primitive_pair_records =
        std::ptr::NonNull::<fb_primitive_pair_records>::dangling().as_ptr();
    // SAFETY: as the closures above.
    let records = |n_rec: i32,
                   src: *const fb_primitive_pair_source,
                   out: *const fb_primitive_pair_records| unsafe {
        fb_mmd_records(null_mut(), n_rec, src, out)
    };
    for (n_rec, src, out, what) in [
        (0, &raw const src, out, "no records"),
        (5, null(), out, "a null source"),
        (5, &raw const no_pairs, out, "no pairs"),
        (5, &raw const src, null(), "a null out"),
    ] {
        assert_eq!(
            records(n_rec, src, out),
            FB_LAUNCH_INVALID_ARGUMENT,
            "{what}"
        );
    }
}

/// The library this binary loaded is the one the bindings describe: the
/// header's ABI version, built for the backend of the CMake build linked.
/// Host functions alone, so it needs no device.
#[test]
fn the_library_passes_the_load_check() {
    fb_integrals_sys::check_library().unwrap();
}
