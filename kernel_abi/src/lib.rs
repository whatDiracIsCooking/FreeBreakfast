//! What every kernel library in the workspace shares above its `-sys` crate,
//! as types and functions of values passed in, so this crate links nothing
//! and its tests are tier 3, where no library is built:
//!
//! - The plain-C vocabulary of `device_headers/fb_launch.h`, generated from
//!   it by `devtools/rust-bindings.py` into this crate's one Rust copy
//!   (`docs/gpu_layer.md`, "From bridge to C ABI"): [`fb_launch_status`] and
//!   its values, [`FB_DEVICE_ALIGNMENT`], [`fb_backend`] and its values.
//!   Each `-sys` crate's bindings re-export them, so a test may still write
//!   `fb_recipes_sys::FB_LAUNCH_SUCCESS`.
//! - [`LaunchStatus`], the type a launch wrapper returns, and [`Backend`],
//!   a library's `fb_backend` read by value.
//! - [`check_library`], the kernel libraries' load check
//!   (`docs/gpu_layer.md`, "What the port changes"): what a
//!   `libfb_<module>_kernels.so` reports, its ABI version and backend,
//!   against what its `-sys` crate expects. Each `-sys` crate's own
//!   `check_library()` reads the two exports, bound as safe functions, and
//!   hands them here. The C half is one source too, `abi.cu` in this
//!   crate's directory, which `CMakeLists.txt` compiles into every
//!   kernel library with the module's names.
//! - [`launch_status`], a launch wrapper's [`LaunchStatus`] as a [`Status`]
//!   (`docs/gpu_layer.md`, "Statuses"), which every safe layer over a `-sys`
//!   crate calls on each wrapper's return, through `fb_core_gpu::device`'s
//!   bridge.
//!
//! Both functions read the header's values by the generated names, never by
//! number. A launch status's positive range is the C ABI's `wwr_status`,
//! which this crate cannot name without linking wwr, so the caller hands
//! that range over.

#![forbid(unsafe_code)]
#![allow(non_camel_case_types, reason = "the C header's names, kept as written")]

#[rustfmt::skip]
mod bindings;

pub use bindings::*;

use std::fmt;
use std::panic::Location;

use fb_core::error_handling::{Error, Status};

/// What a launch wrapper returns, [`fb_launch_status`] in the C header: an
/// `int32_t` that is [`FB_LAUNCH_SUCCESS`], a positive `wwr_status` (the
/// runtime's launch error) or a negative refusal ([`FB_LAUNCH_UNSUPPORTED`],
/// [`FB_LAUNCH_INVALID_ARGUMENT`]). [`launch_status`] turns it into a
/// [`Status`].
///
/// A type of its own, `#[repr(transparent)]` over the `i32`, so it is the
/// extern functions' return type as it is and every value the C side can
/// return is one of it, while a launch status is neither a `wwr_status` nor
/// a count:
///
/// ```compile_fail,E0308
/// let code: i32 = fb_kernel_abi::FB_LAUNCH_SUCCESS;
/// ```
///
/// Nor is one made from a number outside this crate; the header's values
/// are the only ones a caller names, but a test's
/// (`LaunchStatus::from_code`, behind the `test-support` feature):
///
/// ```compile_fail,E0423
/// let status = fb_kernel_abi::LaunchStatus(0);
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "a launch wrapper reports a refusal or a launch error only here"]
pub struct LaunchStatus(i32);

#[cfg(feature = "test-support")]
impl LaunchStatus {
    /// The launch status `code`, as the C side would return it: a test's,
    /// to stand a launch error (a positive `wwr_status`) or an unknown
    /// status in for a launch through `fb_core_gpu::device::fault`
    /// (`docs/gpu_layer.md`, "The runtime"). In a test build alone, the
    /// `test-support` feature that only a dependent's dev-dependency turns
    /// on; every other caller names the header's values.
    pub const fn from_code(code: i32) -> Self {
        Self(code)
    }
}

// launch_status reads FB_LAUNCH_SUCCESS as 0 and the refusals as negative,
// leaving the positive range to wwr_status: the header's values must sit
// there, each refusal its own.
const _: () = assert!(
    FB_LAUNCH_SUCCESS.0 == 0
        && FB_LAUNCH_UNSUPPORTED.0 < 0
        && FB_LAUNCH_INVALID_ARGUMENT.0 < 0
        && FB_LAUNCH_UNSUPPORTED.0 != FB_LAUNCH_INVALID_ARGUMENT.0
);

/// The GPU backend a kernel library was built for: the header's
/// [`fb_backend`], read by value with [`TryFrom`] (an unknown value is
/// handed back, never made a variant), and named by [`fmt::Display`] as the
/// CMake build names it, `CUDA` or `HIP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// [`FB_BACKEND_CUDA`].
    Cuda,
    /// [`FB_BACKEND_HIP`].
    Hip,
}

impl Backend {
    /// The backend `name`s, as its [`fmt::Display`] and the CMake build's
    /// `FREE_BREAKFAST_GPU_BACKEND` spell it. `const`, so a `-sys` crate
    /// reads the name `kernel_lib.rs` hands it at compile time:
    ///
    /// ```
    /// use fb_kernel_abi::Backend;
    ///
    /// const BUILT_FOR: Backend = Backend::named("HIP");
    /// assert_eq!(BUILT_FOR, Backend::Hip);
    /// ```
    ///
    /// # Panics
    ///
    /// If `name` is neither `CUDA` nor `HIP`; at compile time, in a `const`.
    #[must_use]
    pub const fn named(name: &str) -> Self {
        match name.as_bytes() {
            b"CUDA" => Self::Cuda,
            b"HIP" => Self::Hip,
            _ => panic!("a backend is CUDA or HIP"),
        }
    }
}

impl TryFrom<fb_backend> for Backend {
    /// The value, which names no backend.
    type Error = fb_backend;

    fn try_from(value: fb_backend) -> Result<Self, fb_backend> {
        match value {
            FB_BACKEND_CUDA => Ok(Self::Cuda),
            FB_BACKEND_HIP => Ok(Self::Hip),
            other => Err(other),
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cuda => "CUDA",
            Self::Hip => "HIP",
        })
    }
}

/// The load check of `libfb_<module>_kernels.so`, `module` naming it and
/// its crate (`recipes` for `libfb_recipes_kernels.so` and
/// `fb-recipes-sys`): `found`, the library's `(ABI version, fb_backend)` as
/// its two exports `fb_<module>_abi_version()` and `fb_<module>_backend()`
/// return them, against `expected`, the `(ABI version, backend)` of the
/// crate's committed bindings and of the CMake build it linked
/// (`docs/gpu_layer.md`, "What the port changes").
///
/// Each `-sys` crate's `check_library()` reads the two exports and calls
/// this, its backend read at compile time from the name
/// `kernel_lib.rs` hands it, `FB_KERNELS_BACKEND`; the caller runs that
/// once, before the first launch, since a library built for the other
/// backend, or from another header, otherwise fails at a launch or deep
/// inside wwr with nothing naming the cause. A function of values passed
/// in, so a mismatch is tested here, where no library is built:
///
/// ```
/// use fb_kernel_abi::{Backend, FB_BACKEND_CUDA, check_library};
///
/// assert!(check_library("recipes", (9, FB_BACKEND_CUDA), (9, Backend::Cuda)).is_ok());
/// assert!(check_library("recipes", (8, FB_BACKEND_CUDA), (9, Backend::Cuda)).is_err());
/// ```
///
/// # Errors
///
/// A mismatch of either, or a backend value [`Backend`] does not know,
/// with a message naming the found and the expected values.
pub fn check_library(
    module: &str,
    found: (u32, fb_backend),
    expected: (u32, Backend),
) -> Result<(), String> {
    let backend = Backend::try_from(found.1);
    if (found.0, backend) == (expected.0, Ok(expected.1)) {
        return Ok(());
    }
    let backend = match backend {
        Ok(b) => b.to_string(),
        Err(other) => format!("unknown backend {other}"),
    };
    Err(format!(
        "libfb_{module}_kernels.so is ABI version {} built for {backend}, but \
         fb-{module}-sys expects ABI version {} built for {}: rebuild the library \
         from this tree for this backend (README.md, \"Build and test\")",
        found.0, expected.0, expected.1
    ))
}

/// What a launch that ran out of memory adds to its error: the cause the
/// budget cannot see and what to change (`docs/memory.md`, "Caps and
/// margins").
const KERNEL_STACK_HINT: &str = "out of memory at a kernel launch, most likely the kernel stack, \
     which the budget does not count: lower the device cap or `[eri] mem_per_gpu`, or on HIP \
     set GPU_MAX_HW_QUEUES (docs/memory.md, \"Caps and margins\")";

/// A launch wrapper's [`LaunchStatus`] as a [`Status`], naming `what`, the
/// wrapper and whatever the caller adds (`fb_ordered_pair_bound (1, 2)`):
///
/// | `status` | Here |
/// |---|---|
/// | [`FB_LAUNCH_SUCCESS`] | `Ok(())` |
/// | [`FB_LAUNCH_UNSUPPORTED`] | `Unsupported`, "`what`: no kernel" |
/// | [`FB_LAUNCH_INVALID_ARGUMENT`] | `InvalidConfig`, "`what`: refused its arguments" |
/// | positive, a `wwr_status` | `runtime(code, at)`, with `what` as its context |
/// | `out_of_memory` | the same, its message followed by ": out of memory at a kernel launch, most likely the kernel stack, which the budget does not count: lower the device cap or `` `[eri] mem_per_gpu` ``, or on HIP set GPU_MAX_HW_QUEUES (docs/memory.md, "Caps and margins")" |
/// | anything else, or a positive code `runtime` does not know (`None`) | `GpuRuntime`, "`what`: unknown launch status `code`" |
///
/// `runtime` is the caller's bridge from the `wwr_status` of that code
/// (`fb_core_gpu::device`'s), so a launch error carries the same name and
/// description as every other wwr call's, at `at`, this function's caller.
/// `out_of_memory` is the code of that enum's out-of-memory member, which
/// only the caller can name. A launch allocates the kernel's stack and
/// nothing else, and no budget counts it, so that one error says so and
/// what to lower; the runtime's own name stays in front, to search by.
///
/// # Errors
///
/// Every status but [`FB_LAUNCH_SUCCESS`], as above.
#[track_caller]
pub fn launch_status(
    what: &str,
    status: LaunchStatus,
    out_of_memory: i32,
    runtime: impl FnOnce(i32, &'static Location<'static>) -> Option<Status>,
) -> Status {
    match status {
        FB_LAUNCH_SUCCESS => Ok(()),
        FB_LAUNCH_UNSUPPORTED => Err(Error::unsupported(format!("{what}: no kernel"))),
        FB_LAUNCH_INVALID_ARGUMENT => Err(Error::config(format!("{what}: refused its arguments"))),
        LaunchStatus(code)
            if code > 0
                && let Some(s) = runtime(code, Location::caller()) =>
        {
            s.map_err(|mut e| {
                if code == out_of_memory {
                    e.message = format!("{}: {KERNEL_STACK_HINT}", e.message);
                }
                e.with_context(what)
            })
        }
        LaunchStatus(code) => Err(Error::gpu(format!("{what}: unknown launch status {code}"))),
    }
}

#[cfg(test)]
mod tests {
    use std::panic::Location;

    use fb_core::error_handling::{Error, ErrorKind, Status};

    use super::{
        Backend, FB_BACKEND_CUDA, FB_BACKEND_HIP, FB_LAUNCH_INVALID_ARGUMENT, FB_LAUNCH_SUCCESS,
        FB_LAUNCH_UNSUPPORTED, LaunchStatus, check_library, launch_status,
    };

    #[test]
    fn equal_values_pass() {
        assert_eq!(
            check_library("recipes", (3, FB_BACKEND_HIP), (3, Backend::Hip)),
            Ok(())
        );
        assert_eq!(
            check_library("integrals", (1, FB_BACKEND_CUDA), (1, Backend::Cuda)),
            Ok(())
        );
    }

    #[test]
    fn another_version_is_refused_naming_both() {
        let e = check_library("recipes", (2, FB_BACKEND_CUDA), (3, Backend::Cuda)).unwrap_err();
        assert!(
            e.starts_with("libfb_recipes_kernels.so is ABI version 2 built for CUDA,"),
            "{e}"
        );
        assert!(
            e.contains("fb-recipes-sys expects ABI version 3 built for CUDA:"),
            "{e}"
        );
    }

    #[test]
    fn another_backend_is_refused_naming_both() {
        let e = check_library("integrals", (3, FB_BACKEND_CUDA), (3, Backend::Hip)).unwrap_err();
        assert!(
            e.starts_with("libfb_integrals_kernels.so is ABI version 3 built for CUDA,"),
            "{e}"
        );
        assert!(
            e.contains("fb-integrals-sys expects ABI version 3 built for HIP:"),
            "{e}"
        );
        let e = check_library("integrals", (3, 7), (3, Backend::Hip)).unwrap_err();
        assert!(e.contains("built for unknown backend 7,"), "{e}");
    }

    /// The header's two values read back as the two variants and no other
    /// value as any, and each variant's name is the one `named` reads: what
    /// the load check's message and `kernel_lib.rs`'s name rest on.
    #[test]
    fn every_backend_reads_back_from_its_value_and_its_name() {
        for (value, backend) in [
            (FB_BACKEND_CUDA, Backend::Cuda),
            (FB_BACKEND_HIP, Backend::Hip),
        ] {
            assert_eq!(Backend::try_from(value), Ok(backend));
            assert_eq!(Backend::named(&backend.to_string()), backend);
        }
        for value in [0, -1, 3, i32::MIN, i32::MAX] {
            assert_eq!(Backend::try_from(value), Err(value));
        }
    }

    /// A runtime that knows the codes 1 to 7, `wwr_status`'s, as
    /// `gpu_status_at` makes them: `GpuRuntime` at the location handed in.
    fn runtime(code: i32, at: &'static Location<'static>) -> Option<Status> {
        (1..=7).contains(&code).then(|| {
            Err(Error {
                origin: at,
                ..Error::gpu(format!("WWR_STATUS_{code}"))
            })
        })
    }

    /// `wwr_status`'s out-of-memory member, as the caller hands it over.
    const OUT_OF_MEMORY: i32 = 5;

    fn kind(status: i32) -> Option<ErrorKind> {
        launch_status(
            "fb_ordered_pair_bound (1, 2)",
            LaunchStatus(status),
            OUT_OF_MEMORY,
            runtime,
        )
        .err()
        .map(|e| e.kind)
    }

    #[test]
    fn every_status_maps_to_its_kind() {
        let kind_of = |s: LaunchStatus| kind(s.0);
        assert_eq!(kind_of(FB_LAUNCH_SUCCESS), None);
        assert_eq!(kind_of(FB_LAUNCH_UNSUPPORTED), Some(ErrorKind::Unsupported));
        assert_eq!(
            kind_of(FB_LAUNCH_INVALID_ARGUMENT),
            Some(ErrorKind::InvalidConfig)
        );
        for code in 1..=7 {
            assert_eq!(kind(code), Some(ErrorKind::GpuRuntime), "{code}");
        }
        for code in [-3, i32::MIN, 8, i32::MAX] {
            assert_eq!(kind(code), Some(ErrorKind::GpuRuntime), "{code}");
        }
    }

    #[test]
    fn the_message_names_the_wrapper_and_the_status() {
        let what = "fb_ordered_pair_bound (3, 3)";
        let msg = |status| {
            launch_status(what, LaunchStatus(status), OUT_OF_MEMORY, runtime)
                .unwrap_err()
                .message
        };
        assert_eq!(
            msg(FB_LAUNCH_UNSUPPORTED.0),
            "fb_ordered_pair_bound (3, 3): no kernel"
        );
        assert_eq!(
            msg(FB_LAUNCH_INVALID_ARGUMENT.0),
            "fb_ordered_pair_bound (3, 3): refused its arguments"
        );
        assert_eq!(
            msg(-3),
            "fb_ordered_pair_bound (3, 3): unknown launch status -3"
        );
        assert_eq!(
            msg(8),
            "fb_ordered_pair_bound (3, 3): unknown launch status 8"
        );
        let e = launch_status(what, LaunchStatus(3), OUT_OF_MEMORY, runtime).unwrap_err();
        assert_eq!(e.message, "WWR_STATUS_3");
        assert_eq!(e.context, [what]);
    }

    /// The whole line, as the binary prints it: the runtime's name first,
    /// the kernel stack and what to lower, then the wrapper.
    #[test]
    fn out_of_memory_names_the_kernel_stack_and_the_remedy() {
        let what = "fb_three_center_spherical_class (3, 3, 6)";
        let e =
            launch_status(what, LaunchStatus(OUT_OF_MEMORY), OUT_OF_MEMORY, runtime).unwrap_err();
        assert_eq!(e.kind, ErrorKind::GpuRuntime);
        assert_eq!(
            e.to_string(),
            "WWR_STATUS_5: out of memory at a kernel launch, most likely the kernel stack, \
             which the budget does not count: lower the device cap or `[eri] mem_per_gpu`, \
             or on HIP set GPU_MAX_HW_QUEUES (docs/memory.md, \"Caps and margins\") \
             [fb_three_center_spherical_class (3, 3, 6)]"
        );
    }

    /// No other status carries the hint, a runtime error or a refusal.
    #[test]
    fn only_out_of_memory_names_the_kernel_stack() {
        for status in (-3..=8).filter(|s| *s != 0 && *s != OUT_OF_MEMORY) {
            let e = launch_status("w", LaunchStatus(status), OUT_OF_MEMORY, runtime).unwrap_err();
            assert!(!e.to_string().contains("kernel stack"), "{status}: {e}");
        }
    }

    #[test]
    fn a_negative_status_never_reaches_the_runtime() {
        for status in [
            FB_LAUNCH_UNSUPPORTED.0,
            FB_LAUNCH_INVALID_ARGUMENT.0,
            -3,
            i32::MIN,
        ] {
            let _ = launch_status("w", LaunchStatus(status), OUT_OF_MEMORY, |_, _| {
                unreachable!("{status}")
            });
        }
        assert_eq!(
            launch_status("w", FB_LAUNCH_SUCCESS, OUT_OF_MEMORY, |_, _| unreachable!()),
            Ok(())
        );
    }

    #[test]
    fn every_error_is_located_at_the_caller() {
        for status in [-1, -2, -3, 3, 5, 8] {
            let here = Location::caller();
            let e = launch_status("w", LaunchStatus(status), OUT_OF_MEMORY, runtime).unwrap_err();
            assert_eq!(
                (e.origin.file(), e.origin.line()),
                (here.file(), here.line() + 1)
            );
        }
    }
}
