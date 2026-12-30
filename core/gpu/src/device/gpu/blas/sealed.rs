//! The library's routine families behind [`Blas`](super::Blas): one
//! constant per routine, `f64`'s the `d` entry points and `f32`'s the `s`.

use wwr_sys::{
    wwr_blas_fill_mode, wwr_blas_handle, wwr_blas_operation, wwr_blas_side_mode, wwr_blas_status,
};

type Op = wwr_blas_operation;

/// The library's routines over `Self`.
pub trait Routines: Sized + Copy + Default + PartialEq {
    /// Whether the library can emulate `Self`'s gemm, which an
    /// emulated syrk runs as (`GpuResources::emulate_fp64`): `f64`'s.
    const EMULABLE: bool;
    const GEMM: unsafe extern "C" fn(
        wwr_blas_handle,
        Op,
        Op,
        i32,
        i32,
        i32,
        *const Self,
        *const Self,
        i32,
        *const Self,
        i32,
        *const Self,
        *mut Self,
        i32,
    ) -> wwr_blas_status;
    const GEMM_STRIDED_BATCHED: unsafe extern "C" fn(
        wwr_blas_handle,
        Op,
        Op,
        i32,
        i32,
        i32,
        *const Self,
        *const Self,
        i32,
        core::ffi::c_longlong,
        *const Self,
        i32,
        core::ffi::c_longlong,
        *const Self,
        *mut Self,
        i32,
        core::ffi::c_longlong,
        i32,
    ) -> wwr_blas_status;
    const GEMV: unsafe extern "C" fn(
        wwr_blas_handle,
        Op,
        i32,
        i32,
        *const Self,
        *const Self,
        i32,
        *const Self,
        i32,
        *const Self,
        *mut Self,
        i32,
    ) -> wwr_blas_status;
    const SYMV: unsafe extern "C" fn(
        wwr_blas_handle,
        wwr_blas_fill_mode,
        i32,
        *const Self,
        *const Self,
        i32,
        *const Self,
        i32,
        *const Self,
        *mut Self,
        i32,
    ) -> wwr_blas_status;
    const SYMM: unsafe extern "C" fn(
        wwr_blas_handle,
        wwr_blas_side_mode,
        wwr_blas_fill_mode,
        i32,
        i32,
        *const Self,
        *const Self,
        i32,
        *const Self,
        i32,
        *const Self,
        *mut Self,
        i32,
    ) -> wwr_blas_status;
    const SYRK: unsafe extern "C" fn(
        wwr_blas_handle,
        wwr_blas_fill_mode,
        Op,
        i32,
        i32,
        *const Self,
        *const Self,
        i32,
        *const Self,
        *mut Self,
        i32,
    ) -> wwr_blas_status;
    const SYR2K: unsafe extern "C" fn(
        wwr_blas_handle,
        wwr_blas_fill_mode,
        Op,
        i32,
        i32,
        *const Self,
        *const Self,
        i32,
        *const Self,
        i32,
        *const Self,
        *mut Self,
        i32,
    ) -> wwr_blas_status;
}

macro_rules! routines {
    ($($t:ty, $emulable:literal: $gemm:ident, $batched:ident, $gemv:ident, $symv:ident, $symm:ident, $syrk:ident, $syr2k:ident);* $(;)?) => {$(
        impl Routines for $t {
            const EMULABLE: bool = $emulable;
            const GEMM: unsafe extern "C" fn(
                wwr_blas_handle, Op, Op, i32, i32, i32, *const $t, *const $t, i32,
                *const $t, i32, *const $t, *mut $t, i32,
            ) -> wwr_blas_status = wwr_sys::$gemm;
            const GEMM_STRIDED_BATCHED: unsafe extern "C" fn(
                wwr_blas_handle, Op, Op, i32, i32, i32, *const $t, *const $t, i32,
                core::ffi::c_longlong, *const $t, i32, core::ffi::c_longlong, *const $t,
                *mut $t, i32, core::ffi::c_longlong, i32,
            ) -> wwr_blas_status = wwr_sys::$batched;
            const GEMV: unsafe extern "C" fn(
                wwr_blas_handle, Op, i32, i32, *const $t, *const $t, i32, *const $t, i32,
                *const $t, *mut $t, i32,
            ) -> wwr_blas_status = wwr_sys::$gemv;
            const SYMV: unsafe extern "C" fn(
                wwr_blas_handle, wwr_blas_fill_mode, i32, *const $t, *const $t, i32,
                *const $t, i32, *const $t, *mut $t, i32,
            ) -> wwr_blas_status = wwr_sys::$symv;
            const SYMM: unsafe extern "C" fn(
                wwr_blas_handle, wwr_blas_side_mode, wwr_blas_fill_mode, i32, i32,
                *const $t, *const $t, i32, *const $t, i32, *const $t, *mut $t, i32,
            ) -> wwr_blas_status = wwr_sys::$symm;
            const SYRK: unsafe extern "C" fn(
                wwr_blas_handle, wwr_blas_fill_mode, Op, i32, i32, *const $t, *const $t,
                i32, *const $t, *mut $t, i32,
            ) -> wwr_blas_status = wwr_sys::$syrk;
            const SYR2K: unsafe extern "C" fn(
                wwr_blas_handle, wwr_blas_fill_mode, Op, i32, i32, *const $t, *const $t,
                i32, *const $t, i32, *const $t, *mut $t, i32,
            ) -> wwr_blas_status = wwr_sys::$syr2k;
        }
    )*};
}
routines!(
    f64, true: wwr_blas_dgemm, wwr_blas_dgemm_strided_batched, wwr_blas_dgemv,
        wwr_blas_dsymv, wwr_blas_dsymm, wwr_blas_dsyrk, wwr_blas_dsyr2k;
    f32, false: wwr_blas_sgemm, wwr_blas_sgemm_strided_batched, wwr_blas_sgemv,
        wwr_blas_ssymv, wwr_blas_ssymm, wwr_blas_ssyrk, wwr_blas_ssyr2k;
);
