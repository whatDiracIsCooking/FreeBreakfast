//! The coupled-cluster library's safe calls, on a GPU's guard and its one
//! stream (`docs/gpu_layer.md`, "The safe wrapper"): the permute-add
//! ([`permute`]) and the amplitudes' division by their denominators
//! ([`divide_t1`], [`divide_t2`]).

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::{Block, fb_cc_divide_t1, fb_cc_divide_t2, fb_cc_permute};

/// `out = alpha · input + beta · out` element by element over a block, on
/// `gpu`'s stream: the library's [`fb_cc_permute`], one thread an
/// element. `input`'s block is read in its own axis order, so a block
/// [`permuted`](Block::permuted) from the tensor it lies in is a
/// transpose, and `out`'s is written in its own, so a block of a larger
/// tensor is added into in place. At `beta` zero `out` is written and
/// never read, so it need not be initialised. An empty block enqueues
/// nothing. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal of a block of more elements than
/// `2³¹ − 1` blocks of threads hold; a fault inside the kernel surfaces at
/// the next sync.
#[requires(eq!(input.1.dims(), out.1.dims()), "the two blocks have one shape")]
#[requires(
    le!(input.1.reach(), input.0.len()) && le!(out.1.reach(), out.0.len()),
    "each block lies inside its slice"
)]
#[track_caller]
pub fn permute(
    gpu: &GpuResources,
    alpha: f64,
    input: (&impl DeviceSlice<f64>, &Block),
    beta: f64,
    out: (&mut impl DeviceSliceMut<f64>, &Block),
) -> Status {
    let ((data, from), (target, to)) = (input, out);
    if to.reach() == 0 {
        return Ok(());
    }
    let _current = ScopedDevice::new(gpu.physical());
    let target = write_address(target);
    // Each extent and stride is at most a reach, so at most a slice's
    // length, which is under isize::MAX.
    let (mut dims, mut in_strides, mut out_strides) = ([0i64; 4], [0i64; 4], [0i64; 4]);
    for (k, &d) in to.dims().iter().enumerate() {
        dims[k] = d as i64;
        in_strides[k] = from.strides()[k] as i64;
        out_strides[k] = to.strides()[k] as i64;
    }
    // Rank at most 4, a block's.
    let rank = to.dims().len() as i32;
    // SAFETY: each block's every element, from its offset, lies inside its
    // slice (the contracts), and the two have one shape, so the kernel's
    // reads of `data` and writes of `target` stay inside them; the arrays
    // are four long and read before the call returns. `target` has no other
    // user until the work enqueued here finishes (DeviceSliceMut's promise),
    // so it is apart from `data`, on the guard's live stream.
    let launch = || unsafe {
        fb_cc_permute(
            gpu.stream().raw(),
            rank,
            dims.as_ptr(),
            in_strides.as_ptr(),
            out_strides.as_ptr(),
            alpha,
            data.as_ptr().wrapping_add(from.offset()),
            beta,
            target.wrapping_add(to.offset()),
        )
    };
    launch_status("fb_cc_permute", launch)
}

/// The singles divided in place by their denominators, on `gpu`'s stream:
/// the library's [`fb_cc_divide_t1`], one thread an amplitude. With `n_occ`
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
    let t1 = write_address(t1);
    // SAFETY: `t1` holds n_occ n_vir doubles, `eps_occ` n_occ and `eps_vir`
    // n_vir (the contracts); `t1` has no other user until the work enqueued
    // here finishes (DeviceSliceMut's promise), so it is apart from the two
    // it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_cc_divide_t1(
            gpu.stream().raw(),
            eps_occ.len() as i32,
            eps_vir.len() as i32,
            eps_occ.as_ptr(),
            eps_vir.as_ptr(),
            t1,
        )
    };
    launch_status("fb_cc_divide_t1", launch)
}

/// The doubles divided in place by their denominators, on `gpu`'s stream:
/// the library's [`fb_cc_divide_t2`], one thread an amplitude. With the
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
    let t2 = write_address(t2);
    // SAFETY: `t2` holds n_occ² n_vir² doubles, `eps_occ` n_occ and
    // `eps_vir` n_vir (the contracts); `t2` has no other user until the work
    // enqueued here finishes (DeviceSliceMut's promise), so it is apart from
    // the two it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_cc_divide_t2(
            gpu.stream().raw(),
            eps_occ.len() as i32,
            eps_vir.len() as i32,
            eps_occ.as_ptr(),
            eps_vir.as_ptr(),
            t2,
        )
    };
    launch_status("fb_cc_divide_t2", launch)
}

/// `(n_occ n_vir)²`, `None` past a `usize`.
fn pairs(n_occ: usize, n_vir: usize) -> Option<usize> {
    n_occ.checked_mul(n_vir).and_then(|ov| ov.checked_mul(ov))
}
