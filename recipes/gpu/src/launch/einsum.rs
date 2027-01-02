//! The permute-add's safe launch, [`permute`], on a GPU's guarded stream
//! (`docs/gpu_layer.md`, "The safe wrapper").

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::einsum::Block;
use crate::{FB_RECIPES_PERMUTE_MAX_RANK, fb_recipes_permute};

/// `out = alpha · input + beta · out` element by element over a block, on
/// `gpu`'s stream: the library's [`fb_recipes_permute`], one thread an
/// element.
///
/// `input`'s block is read in its own axis order, so a block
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
    let target = write_address(target, gpu.stream());
    const RANK: usize = FB_RECIPES_PERMUTE_MAX_RANK as usize;
    let (mut dims, mut in_strides, mut out_strides) = ([0i64; RANK], [0i64; RANK], [0i64; RANK]);
    #[expect(
        clippy::cast_possible_wrap,
        reason = "permute's contracts: each is at most its slice's length"
    )]
    for (k, &d) in to.dims().iter().enumerate() {
        dims[k] = d as i64;
        in_strides[k] = from.strides()[k] as i64;
        out_strides[k] = to.strides()[k] as i64;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "Block::of's contract: at most FB_RECIPES_PERMUTE_MAX_RANK"
    )]
    let rank = to.dims().len() as i32;
    // SAFETY: each block's every element, from its offset, lies inside its
    // slice (the contracts), and the two have one shape, so the kernel's
    // reads of `data` and writes of `target` stay inside them; the arrays
    // are the kernel's rank long and read before the call returns. `target` has no other
    // user until the work enqueued here finishes (DeviceSliceMut's promise),
    // so it is apart from `data`, on the guard's live stream.
    let launch = || unsafe {
        fb_recipes_permute(
            gpu.stream().raw(),
            rank,
            dims.as_ptr(),
            in_strides.as_ptr(),
            out_strides.as_ptr(),
            alpha,
            data.as_ptr().on(gpu.stream()).wrapping_add(from.offset()),
            beta,
            target.wrapping_add(to.offset()),
        )
    };
    launch_status("fb_recipes_permute", launch)
}
