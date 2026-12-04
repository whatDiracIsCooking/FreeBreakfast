//! The MP2 library's safe call, on a GPU's guard and its one stream
//! (`docs/gpu_layer.md`, "The safe wrapper"): [`pair_energies`].

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, extent, launch_status, write_address,
};

use crate::fb_mp2_pair_energies;

/// The MP2 pair energies of one block pair of occupied orbitals, on
/// `gpu`'s stream: the library's [`fb_mp2_pair_energies`], one block of
/// threads a pair. For each occupied i of the `ni` from `i0` and j of the
/// `nj` from `j0`, with `T_ab = (ia|jb)` the pair's `n_vir × n_vir` tile
/// of `v`,
///
/// ```text
/// e_os(i, j) = Σ_ab T_ab² / Δ_ab      e_ss(i, j) = Σ_ab T_ab (T_ab − T_ba) / Δ_ab
/// Δ_ab = eps_occ[i] + eps_occ[j] − eps_vir[a] − eps_vir[b]
/// ```
///
/// the tile holding its own exchange partner, `(ib|ja) = T_ba`. `v` is
/// the block pair's integrals, column-major `(ni n_vir) × (nj n_vir)` at
/// leading dimension `ni n_vir`, `(ia|jb)` at row `a + n_vir (i − i0)`
/// and column `b + n_vir (j − j0)`. `e_os(i, j)` is written to
/// `pairs[i + n_occ j]` and `e_ss(i, j)` to
/// `pairs[n_occ² + i + n_occ j]`, unweighted; no other element of `pairs`
/// is written. A zero `Δ_ab` is not detected, and gives an Inf or a NaN.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal of `ni nj` past `i32::MAX`
/// blocks; a fault inside the kernel surfaces at the next sync.
#[requires(
    le!(1, n_occ) && le!(1, n_vir) && le!(1, ni) && le!(1, nj),
    "an occupied orbital, a virtual one, and a block of each side"
)]
#[requires(
    le!(0, i0) && le!(0, j0) && le!(ni, n_occ - i0) && le!(nj, n_occ - j0),
    "the blocks lie in the occupied orbitals"
)]
#[requires(
    fits_i32!(ni.checked_mul(n_vir)) && fits_i32!(nj.checked_mul(n_vir)),
    "the block pair's sides fit a 32-bit index"
)]
#[requires(
    le!(extent(ni * n_vir, nj * n_vir, ni * n_vir), v.len() as u64),
    "v holds the block pair"
)]
#[requires(
    le!(n_occ as usize, eps_occ.len()) && le!(n_vir as usize, eps_vir.len()),
    "the orbital energies hold every orbital"
)]
#[requires(
    le!(2 * (n_occ as u64) * (n_occ as u64), pairs.len() as u64),
    "pairs holds the two n_occ × n_occ blocks"
)]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub fn pair_energies(
    gpu: &GpuResources,
    n_occ: i32,
    n_vir: i32,
    (i0, ni): (i32, i32),
    (j0, nj): (i32, i32),
    v: &impl DeviceSlice<f64>,
    eps_occ: &impl DeviceSlice<f64>,
    eps_vir: &impl DeviceSlice<f64>,
    pairs: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let pairs = write_address(pairs);
    // SAFETY: `v` holds the block pair's (ni n_vir) × (nj n_vir) integrals,
    // `eps_occ` n_occ doubles and `eps_vir` n_vir, and `pairs` 2 n_occ²,
    // the blocks inside the n_occ orbitals (the contracts); `pairs` has no
    // other user until the work enqueued here finishes (DeviceSliceMut's
    // promise), so it is apart from the three it reads, on the guard's
    // live stream.
    let launch = || unsafe {
        fb_mp2_pair_energies(
            gpu.stream().raw(),
            n_occ,
            n_vir,
            i0,
            ni,
            j0,
            nj,
            v.as_ptr(),
            eps_occ.as_ptr(),
            eps_vir.as_ptr(),
            pairs,
        )
    };
    launch_status("fb_mp2_pair_energies", launch)
}
