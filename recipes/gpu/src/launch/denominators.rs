//! The amplitudes' safe launches, [`divide_t1`] and [`divide_t2`], each
//! dividing by its orbital-energy denominators on a GPU's guarded stream
//! (`docs/gpu_layer.md`, "The safe wrapper").

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::{fb_recipes_divide_t1, fb_recipes_divide_t2};

/// The singles divided in place by their denominators, on `gpu`'s stream:
/// the library's [`fb_recipes_divide_t1`], one thread an amplitude.
///
/// With `n_occ`
/// active occupied energies `eps_occ` and `n_vir` virtual ones `eps_vir`,
/// over `t1`, `n_occ × n_vir` row-major,
///
/// ```text
/// t1[i, a] ← t1[i, a] / (eps_occ[i] − eps_vir[a])
/// ```
///
/// A zero denominator is not detected, and gives an Inf or a NaN.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal of an empty `eps_occ` or
/// `eps_vir`; a fault inside the kernel surfaces at the next sync.
#[requires(
    fits_i32!(eps_occ.len()) && fits_i32!(eps_vir.len()),
    "the orbital counts fit the kernel's 32-bit ones"
)]
#[requires(
    eq!(Some(t1.len()), eps_occ.len().checked_mul(eps_vir.len())),
    "t1 holds an amplitude a pair of an occupied and a virtual orbital"
)]
#[track_caller]
pub fn divide_t1(
    gpu: &GpuResources,
    eps_occ: &impl DeviceSlice<f64>,
    eps_vir: &impl DeviceSlice<f64>,
    t1: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "divide_t1's contract"
    )]
    let (n_occ, n_vir) = (eps_occ.len() as i32, eps_vir.len() as i32);
    let t1 = write_address(t1, gpu.stream());
    // SAFETY: `t1` holds n_occ n_vir doubles, `eps_occ` n_occ and `eps_vir`
    // n_vir (the contracts); `t1` has no other user until the work enqueued
    // here finishes (DeviceSliceMut's promise), so it is apart from the two
    // it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_recipes_divide_t1(
            gpu.stream().raw(),
            n_occ,
            n_vir,
            eps_occ.as_ptr().on(gpu.stream()),
            eps_vir.as_ptr().on(gpu.stream()),
            t1,
        )
    };
    launch_status("fb_recipes_divide_t1", launch)
}

/// The doubles divided in place by their denominators, on `gpu`'s stream:
/// the library's [`fb_recipes_divide_t2`], one thread an amplitude.
///
/// With the
/// energies as [`divide_t1`]'s, over `t2`, `n_occ × n_occ × n_vir × n_vir`
/// row-major,
///
/// ```text
/// t2[i, j, a, b] ← t2[i, j, a, b] / (eps_occ[i] + eps_occ[j] − eps_vir[a] − eps_vir[b])
/// ```
///
/// A zero denominator is not detected, and gives an Inf or a NaN.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal of an empty `eps_occ` or
/// `eps_vir`, or of more amplitudes than `2³¹ − 1` blocks of threads hold;
/// a fault inside the kernel surfaces at the next sync.
#[requires(
    fits_i32!(eps_occ.len()) && fits_i32!(eps_vir.len()),
    "the orbital counts fit the kernel's 32-bit ones"
)]
#[requires(
    eq!(Some(t2.len()), pairs(eps_occ.len(), eps_vir.len())),
    "t2 holds an amplitude a pair of occupied and a pair of virtual orbitals"
)]
#[track_caller]
pub fn divide_t2(
    gpu: &GpuResources,
    eps_occ: &impl DeviceSlice<f64>,
    eps_vir: &impl DeviceSlice<f64>,
    t2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "divide_t2's contract"
    )]
    let (n_occ, n_vir) = (eps_occ.len() as i32, eps_vir.len() as i32);
    let t2 = write_address(t2, gpu.stream());
    // SAFETY: `t2` holds n_occ² n_vir² doubles, `eps_occ` n_occ and
    // `eps_vir` n_vir (the contracts); `t2` has no other user until the work
    // enqueued here finishes (DeviceSliceMut's promise), so it is apart from
    // the two it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_recipes_divide_t2(
            gpu.stream().raw(),
            n_occ,
            n_vir,
            eps_occ.as_ptr().on(gpu.stream()),
            eps_vir.as_ptr().on(gpu.stream()),
            t2,
        )
    };
    launch_status("fb_recipes_divide_t2", launch)
}

/// `(n_occ n_vir)²`, `None` past a `usize`.
fn pairs(n_occ: usize, n_vir: usize) -> Option<usize> {
    n_occ.checked_mul(n_vir).and_then(|ov| ov.checked_mul(ov))
}
