//! The width of `df_cubic`'s run (the parent's "The fit's width"), whose
//! body is [`EriManager::rhf_cubic_fit`].

use fb_basis::BasisSet;
use fb_core_gpu::budget::widest;
use fb_integrals::df_eri::{EriDims, EriManager};

/// `df_cubic`'s width within `limit` bytes, 0 when one coordinate does
/// not fit.
///
/// It is the [`widest`] run of
/// coordinates, one to `3 n_atom`, with every BLAS extent a 32-bit index,
/// whose [`fit_bytes`] on `n_gpus` GPUs is within `limit` on the device,
/// its pinned not fitted; 0 when one coordinate's is not.
#[must_use]
pub fn fit_width(
    dims: &EriDims,
    aux: &BasisSet,
    (n_atom, n_occ): (usize, usize),
    n_gpus: usize,
    limit: u64,
) -> usize {
    let (n, o, q) = (dims.n_ao, n_occ, dims.n_aux);
    let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    let admissible: Vec<usize> = (1..=3 * n_atom)
        .filter(|&w| {
            fits_i32((n * o).checked_mul(w))
                && fits_i32((q * q).checked_mul(w))
                && fits_i32((q * o).checked_mul(o))
                && fits_i32(w.checked_mul(w))
        })
        .collect();
    let bytes = |w| {
        let device = fit_bytes(dims, aux, (n_atom, n_occ), n_gpus, w);
        (usize::try_from(device).unwrap_or(usize::MAX), 0)
    };
    widest(&admissible, (limit, limit), bytes).unwrap_or(0)
}

/// The bytes a `df_cubic` run of `width` coordinates on `n_gpus` GPUs is
/// sized within.
///
/// They are the larger of the first-order call's least
/// ([`EriManager::cubic_first_order_least`]) and the three-centre walk's
/// ([`EriManager::three_center_walk_least`]) beside gpu0's buffers of a
/// pair of such runs ([`EriManager::rhf_cubic_fit_bytes`]).
#[must_use]
pub fn fit_bytes(
    dims: &EriDims,
    aux: &BasisSet,
    (n_atom, n_occ): (usize, usize),
    n_gpus: usize,
    width: usize,
) -> u64 {
    let first = EriManager::cubic_first_order_least(dims, aux, n_occ, n_gpus).0;
    let walk = EriManager::three_center_walk_least(dims, aux, n_occ).0;
    let own = EriManager::rhf_cubic_fit_bytes(dims, (n_atom, n_occ), width);
    (first.max(walk) as u64).saturating_add(own)
}
