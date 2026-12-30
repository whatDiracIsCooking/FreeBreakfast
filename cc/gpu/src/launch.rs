//! The coupled-cluster library's safe calls, on a GPU's guard and its one
//! stream (`docs/gpu_layer.md`, "The safe wrapper"): the t1-dressing of a
//! batch of rows by its blocks ([`dress`]).

use contracts::requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::fb_cc_dress;

/// Dresses `m` rows `B_Q` into `bt` on `gpu`'s stream, by the library's
/// [`fb_cc_dress`].
///
/// `m` rows `B_Q`, each `n × n` row-major over `orbitals`, `(n_frz, n_act,
/// n_vir)` in that order, dressed into `bt` on `gpu`'s stream: the library's
/// [`fb_cc_dress`], `B̃_Q = (1 − t) B_Q (1 + t)` by its blocks
/// (`docs/ccsd.md`, "The dressing"),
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
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "dress's contract on the orbital counts"
    )]
    let (fi, oi, vi) = (f as i32, o as i32, v as i32);
    let past = |_| Error::unsupported("dress: an extent is past the kernel's 64-bit one");
    let (rows, ld_t) = (
        i64::try_from(m).map_err(past)?,
        i64::try_from(t.1).map_err(past)?,
    );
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
            rows,
            fi,
            oi,
            vi,
            t.0.as_ptr(),
            ld_t,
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
