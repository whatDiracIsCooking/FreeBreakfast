//! The MP2 library's safe call, on a GPU's guard and its one stream
//! (`docs/gpu_layer.md`, "The safe wrapper"): [`pair_energies`], and the
//! density phase's two in-place passes over a row of tiles, [`amplitudes`]
//! and [`density_factors`], and the response phase's general one,
//! [`combine_tiles`].

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, extent, launch_status, write_address,
};

use crate::{
    fb_mp2_amplitudes, fb_mp2_combine_tiles, fb_mp2_density_factors, fb_mp2_pair_energies,
};

/// The MP2 pair energies of one block pair of occupied orbitals, on
/// `gpu`'s stream: the library's [`fb_mp2_pair_energies`], one block of
/// threads a pair.
///
/// For each occupied i of the `ni` from `i0` and j of the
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
    le!(extent(n_occ, 1, n_occ), eps_occ.len() as u64)
        && le!(extent(n_vir, 1, n_vir), eps_vir.len() as u64),
    "the orbital energies hold every orbital"
)]
#[requires(
    le!(2 * extent(n_occ, n_occ, n_occ), pairs.len() as u64),
    "pairs holds the two n_occ × n_occ blocks"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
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

/// A block pair of a row of `(ia|jb)` turned in place into `T̃ = 2 t − tᵀ`,
/// `t = (ia|jb) / Δ`, on `gpu`'s stream: the library's
/// [`fb_mp2_amplitudes`], one block of threads a tile.
///
/// For each occupied i
/// of the `ni` from `i0` and j of the `nj` from `j0`, with `T_ab` the
/// pair's `n_vir × n_vir` tile of `row`,
///
/// ```text
/// T_ab ← (2 T_ab − T_ba) / Δ_ab
/// Δ_ab = eps_occ[i] + eps_occ[j] − eps_vir[a] − eps_vir[b]
/// ```
///
/// `row` is the `ni` orbitals' integrals against every occupied orbital,
/// `ni n_occ` contiguous column-major tiles: `(ia|jb)` at
/// `a + n_vir (b + n_vir (j + n_occ (i − i0)))`. Only the tiles of the
/// `nj` orbitals from `j0` are read or written. A zero `Δ_ab` is not
/// detected, and gives an Inf or a NaN. Enqueue-only.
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
    le!(tiles_extent(n_vir, ni, n_occ), row.len() as u128),
    "row holds the ni orbitals' n_occ tiles"
)]
#[requires(
    le!(extent(n_occ, 1, n_occ), eps_occ.len() as u64)
        && le!(extent(n_vir, 1, n_vir), eps_vir.len() as u64),
    "the orbital energies hold every orbital"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub fn amplitudes(
    gpu: &GpuResources,
    n_occ: i32,
    n_vir: i32,
    (i0, ni): (i32, i32),
    (j0, nj): (i32, i32),
    eps_occ: &impl DeviceSlice<f64>,
    eps_vir: &impl DeviceSlice<f64>,
    row: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let row = write_address(row);
    // SAFETY: `row` holds the ni orbitals' n_occ tiles of n_vir² doubles,
    // `eps_occ` n_occ doubles and `eps_vir` n_vir, the blocks inside the
    // n_occ orbitals (the contracts); `row` has no other user until the
    // work enqueued here finishes (DeviceSliceMut's promise), so it is
    // apart from the two it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_mp2_amplitudes(
            gpu.stream().raw(),
            n_occ,
            n_vir,
            i0,
            ni,
            j0,
            nj,
            eps_occ.as_ptr(),
            eps_vir.as_ptr(),
            row,
        )
    };
    launch_status("fb_mp2_amplitudes", launch)
}

/// A block pair of a row of tiles turned in place into a combination of
/// each tile and its transpose, on `gpu`'s stream: the library's
/// [`fb_mp2_combine_tiles`], by the kernel [`amplitudes`] launches.
///
/// With
/// `(direct, exchange)` the two weights, for each occupied i of the `ni`
/// from `i0` and j of the `nj` from `j0`, over the pair's tile `T_ab` of
/// `row`,
///
/// ```text
/// T_ab ← (direct T_ab + exchange T_ba) / Δ_ab
/// Δ_ab = eps_occ[i] + eps_occ[j] − eps_vir[a] − eps_vir[b]
/// ```
///
/// with `energies` `Some((eps_occ, eps_vir))`, and `Δ_ab = 1` with `None`.
/// `row` is laid out as [`amplitudes`]' row, `ni n_occ` contiguous
/// column-major tiles. Only the tiles of the `nj` orbitals from `j0` are
/// read or written. A zero `Δ_ab` is not detected, and gives an Inf or a
/// NaN. Enqueue-only.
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
    le!(tiles_extent(n_vir, ni, n_occ), row.len() as u128),
    "row holds the ni orbitals' n_occ tiles"
)]
#[requires(
    le!(extent(n_occ, 1, n_occ), energies.map_or(u64::MAX, |(eps_occ, _)| eps_occ.len() as u64))
        && le!(extent(n_vir, 1, n_vir), energies.map_or(u64::MAX, |(_, eps_vir)| eps_vir.len() as u64)),
    "the orbital energies, when given, hold every orbital"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub fn combine_tiles<E: DeviceSlice<f64>>(
    gpu: &GpuResources,
    n_occ: i32,
    n_vir: i32,
    (i0, ni): (i32, i32),
    (j0, nj): (i32, i32),
    (direct, exchange): (f64, f64),
    energies: Option<(&E, &E)>,
    row: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let row = write_address(row);
    let (eps_occ, eps_vir) = match energies {
        Some((eps_occ, eps_vir)) => (eps_occ.as_ptr(), eps_vir.as_ptr()),
        None => (std::ptr::null(), std::ptr::null()),
    };
    // SAFETY: `row` holds the ni orbitals' n_occ tiles of n_vir² doubles,
    // and the energies, when given, n_occ and n_vir doubles, the blocks
    // inside the n_occ orbitals (the contracts); both energies are null
    // or neither. `row` has no other user until the work enqueued here
    // finishes (DeviceSliceMut's promise), so it is apart from the two it
    // reads, on the guard's live stream.
    let launch = || unsafe {
        fb_mp2_combine_tiles(
            gpu.stream().raw(),
            n_occ,
            n_vir,
            i0,
            ni,
            j0,
            nj,
            direct,
            exchange,
            eps_occ,
            eps_vir,
            row,
        )
    };
    launch_status("fb_mp2_combine_tiles", launch)
}

/// `n_tiles` tiles of `T̃ = 2 t − tᵀ` turned in place into the unrelaxed
/// density's factors, on `gpu`'s stream: the library's
/// [`fb_mp2_density_factors`], one block of threads a tile.
///
/// With
/// `c = √3 / 6`, over the `n_vir` virtuals a and b of each tile,
///
/// ```text
/// X_ab ← (½ + c) T̃_ab + (½ − c) T̃_ba
/// ```
///
/// which is `s + √3 u`, s and u the symmetric and antisymmetric parts of
/// t. A symmetric tile against an antisymmetric one sums to zero, so for
/// two tiles `Σ_ab X_ab X′_ab = Σ_ab t_ab T̃′_ab`, the occupied density's
/// sum, and `X Xᵀ` is `t T̃ᵀ` less a term that changes sign with the tile's
/// transpose, which the sum over every ordered pair of occupied orbitals
/// cancels: both densities are then Gram matrices of X, with no second
/// copy of a tile. `tiles` holds `n_tiles` contiguous `n_vir × n_vir`
/// tiles, element `(a, b)` of tile `k` at `a + n_vir (b + n_vir k)`.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n_vir) && le!(1, n_tiles), "a virtual orbital and a tile")]
#[requires(
    le!(tiles_extent(n_vir, n_tiles, 1), tiles.len() as u128),
    "tiles holds n_tiles tiles"
)]
#[track_caller]
pub fn density_factors(
    gpu: &GpuResources,
    n_vir: i32,
    n_tiles: i32,
    tiles: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let tiles = write_address(tiles);
    // SAFETY: `tiles` holds n_tiles tiles of n_vir² doubles (the
    // contract), with no other user until the work enqueued here finishes
    // (DeviceSliceMut's promise), on the guard's live stream.
    let launch = || unsafe { fb_mp2_density_factors(gpu.stream().raw(), n_vir, n_tiles, tiles) };
    launch_status("fb_mp2_density_factors", launch)
}

/// The doubles `rows × each` tiles of `n_vir × n_vir` take, every factor
/// positive. No overflow: four `i32`s.
fn tiles_extent(n_vir: i32, rows: i32, each: i32) -> u128 {
    [n_vir, n_vir, rows, each]
        .into_iter()
        .map(|x| u128::from(x.unsigned_abs()))
        .product()
}
