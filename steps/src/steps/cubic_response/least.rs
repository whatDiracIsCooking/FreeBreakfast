//! The `cubic_response` step's least of the ERI buffer a run's calls
//! take, apart from the step's work so `cubic_response.rs` stays within
//! its length's ceiling.

use fb_basis::BasisSet;
use fb_integrals::df_eri::EriManager;

use crate::bus::Dims;

/// The `(device, pinned)` bytes of the ERI buffer the calls of a run of
/// `s` atoms at blocks of `b` left factors take at their least: the
/// derivative J/K's at one atom and R's `n_occ` columns whole, the
/// derivative transform's between C_o and C_o, the transform's of a block
/// of the run's left factors against C_o ([`z_block`]), and the stack's,
/// a block of left factors against the run's `ṽ^z`.
pub(super) fn calls_least(dims: &Dims, aux: &BasisSet, (s, b): (usize, usize)) -> (usize, usize) {
    let (n, o) = (dims.n_ao, dims.n_beta);
    [
        EriManager::jk_derivative_least(&dims.eri, aux, o, 1),
        EriManager::transform_derivative_least(&dims.eri, aux, (o, o)),
        EriManager::transform_least(&dims.eri, (z_block(n, o, s, b) * o, o)),
        EriManager::lambda_stack_least(&dims.eri, (o, 3 * s * o), b),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// The left factors a transform of `Z^z` takes: the block, at most the
/// run's `3 s` and `n_ao / n_occ` (a left block of at most `n_ao`).
pub(super) fn z_block(n: usize, o: usize, s: usize, b: usize) -> usize {
    b.min(3 * s).min(n / o.max(1)).max(1)
}
