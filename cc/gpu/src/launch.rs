//! The coupled-cluster library's safe calls, on a GPU's guard and its one
//! stream (`docs/gpu_layer.md`, "The safe wrapper"): the unpack of packed
//! symmetric triangles into a dense block ([`unpack`]), and the
//! t1-dressing of a batch of rows by its blocks ([`dress`]).

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};
use fb_recipes::einsum::Block;

use crate::{fb_cc_dress, fb_cc_unpack};

/// `m` packed lower triangles of symmetric `d × d` matrices unpacked into
/// both triangles of a block, on `gpu`'s stream: the library's
/// [`fb_cc_unpack`], one thread an element of the block. `out`'s block is
/// `m × d × d`, and for each row `r` and `p`, `q` of `d`
///
/// ```text
/// out[r, p, q] ← packed[r d (d + 1) / 2 + p′ (p′ + 1) / 2 + q′]
/// ```
///
/// with `p′ = max(p, q)` and `q′ = min(p, q)`: row `r` of `packed` is its
/// triangle row by row, as the MO store holds `(ij|Q)` and `(ab|Q)`
/// (`docs/memory.md`, "The MO store"). A copy, every element of the block
/// one of `packed` bit for bit. An empty block enqueues nothing.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal of a block of more elements than
/// `2³¹ − 1` blocks of threads hold; a fault inside the kernel surfaces at
/// the next sync.
#[requires(
    eq!(out.1.dims().len(), 3) && eq!(out.1.dims()[1], out.1.dims()[2]),
    "the block is m × d × d"
)]
#[requires(fits_i32!(out.1.dims()[2]), "d fits the kernel's 32-bit one")]
#[requires(
    eq!(Some(packed.len()), triangles(out.1.dims()[0], out.1.dims()[2])),
    "packed holds m triangles of d (d + 1) / 2"
)]
#[requires(le!(out.1.reach(), out.0.len()), "the block lies inside its slice")]
#[track_caller]
pub fn unpack(
    gpu: &GpuResources,
    packed: &impl DeviceSlice<f64>,
    out: (&mut impl DeviceSliceMut<f64>, &Block),
) -> Status {
    let (target, to) = out;
    if to.reach() == 0 {
        return Ok(());
    }
    let _current = ScopedDevice::new(gpu.physical());
    let target = write_address(target);
    // Each extent and stride is at most a reach, so at most a slice's
    // length, which is under isize::MAX.
    let by = to.strides();
    let strides = [by[0] as i64, by[1] as i64, by[2] as i64];
    let (m, d) = (to.dims()[0] as i64, to.dims()[2] as i32);
    // SAFETY: `packed` holds m triangles of d (d + 1) / 2 doubles and the
    // block's every element, from its offset, lies inside its slice (the
    // contracts), so the kernel's reads and writes stay inside them; the
    // strides are three long and read before the call returns, and a
    // Block's multi-indices reach distinct elements. `target` has no other
    // user until the work enqueued here finishes (DeviceSliceMut's
    // promise), so it is apart from `packed`, on the guard's live stream.
    let launch = || unsafe {
        fb_cc_unpack(
            gpu.stream().raw(),
            m,
            d,
            packed.as_ptr(),
            strides.as_ptr(),
            target.wrapping_add(to.offset()),
        )
    };
    launch_status("fb_cc_unpack", launch)
}

/// `m` rows `B_Q`, each `n × n` row-major over `orbitals`, `(n_frz,
/// n_act, n_vir)` in that order, dressed into `bt` on `gpu`'s stream:
/// the library's [`fb_cc_dress`], `B̃_Q = (1 − t) B_Q (1 + t)` by its
/// blocks (`docs/ccsd.md`, "The dressing"),
///
/// ```text
/// X_Q,pj  = B_Q,pj + Σ_b B_Q,pb t_j^b       j active, any p
/// B̃_Q,aq = X_Q,aq − Σ_k t_k^a X_Q,kq       a virtual, k active
/// ```
///
/// every other element of `B_Q` carried as it is, with `t_j^b` at
/// `t[b ld_t + j]`, `t` the pair `(t, ld_t)`. Each sum runs in ascending
/// order on one thread, so a row's dressing is the same whatever `m`:
/// `2 n n_act n_vir` multiply-adds a row, where the dense `(1 ± t)`
/// products take `2 n³`. Enqueue-only.
///
/// # Errors
/// The launches' failure, or their refusal of more elements than
/// `2³¹ − 1` blocks of threads hold; a fault inside a kernel surfaces at
/// the next sync.
#[requires(
    fits_i32!(orbitals.0) && fits_i32!(orbitals.1) && fits_i32!(orbitals.2),
    "the orbital counts fit the kernel's 32-bit ones"
)]
#[requires(le!(orbitals.1, t.1), "t's leading dimension holds the active orbitals")]
#[requires(
    le!(t_reach(orbitals, t.1), t.0.len()),
    "t holds n_vir rows of n_act at its leading dimension"
)]
#[requires(
    le!(rows(m, orbitals), b.len()) && le!(rows(m, orbitals), bt.len()),
    "b and bt hold m rows of n²"
)]
#[track_caller]
pub fn dress(
    gpu: &GpuResources,
    m: usize,
    orbitals: (usize, usize, usize),
    t: (&impl DeviceSlice<f64>, usize),
    b: &impl DeviceSlice<f64>,
    bt: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (f, o, v) = orbitals;
    let _current = ScopedDevice::new(gpu.physical());
    let bt = write_address(bt);
    // SAFETY: `b` and `bt` hold m n² doubles and `t` its n_vir rows of
    // n_act at ld_t (the contracts), so the kernels' reads and writes stay
    // inside them. `bt` has no other user until the work enqueued here
    // finishes (DeviceSliceMut's promise), so it is apart from `t` and `b`,
    // on the guard's live stream. Each extent is at most a slice's length,
    // under isize::MAX.
    let launch = || unsafe {
        fb_cc_dress(
            gpu.stream().raw(),
            m as i64,
            f as i32,
            o as i32,
            v as i32,
            t.0.as_ptr(),
            t.1 as i64,
            b.as_ptr(),
            bt,
        )
    };
    launch_status("fb_cc_dress", launch)
}

/// `m n²`, `n` the orbitals' sum; `usize::MAX` past a `usize`, which no
/// slice holds.
fn rows(m: usize, (f, o, v): (usize, usize, usize)) -> usize {
    f.checked_add(o)
        .and_then(|n| n.checked_add(v))
        .and_then(|n| n.checked_mul(n))
        .and_then(|sq| sq.checked_mul(m))
        .unwrap_or(usize::MAX)
}

/// The elements `t` reaches, `(n_vir − 1) ld_t + n_act`, 0 with no
/// element; `usize::MAX` past a `usize`.
fn t_reach((_, o, v): (usize, usize, usize), ld_t: usize) -> usize {
    if o == 0 || v == 0 {
        return 0;
    }
    (v - 1)
        .checked_mul(ld_t)
        .and_then(|r| r.checked_add(o))
        .unwrap_or(usize::MAX)
}

/// `m d (d + 1) / 2`, `None` past a `usize`.
fn triangles(m: usize, d: usize) -> Option<usize> {
    d.checked_add(1)
        .and_then(|e| e.checked_mul(d))
        .and_then(|t| (t / 2).checked_mul(m))
}
