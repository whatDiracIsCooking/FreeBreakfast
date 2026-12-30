//! What a 3-RDM call does, counted from its shape alone: [`Rdm3Counts`],
//! and [`rdm3_counts`] and [`trans_rdm3_counts`], which fill it.

use contracts::debug_requires;
use fb_core::le;

use super::{Parity, folded, rdm3_scratch_len, rdm3_width, trans_fixed, trans_width, walked};
#[cfg(doc)]
use super::{rdm3, trans_rdm3, trans_rdm3_f3};
use crate::launch::rdm::wedge_rows;

/// What one [`rdm3`], [`trans_rdm3_f3`] or [`trans_rdm3`] call does, counted from its shape
/// alone (`docs/measured/nevpt2.md`, "Measured").
///
/// Counts carry from card to card where seconds do not. Bytes are the tile's doubles, B (or R) and
/// L2, each operand counted once a launch that writes or reads it, whatever the library's blocking
/// re-reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rdm3Counts {
    /// The tiles, the call's return value.
    pub tiles: usize,
    /// The columns the tiles' gathers walk, each once a call.
    pub determinants: usize,
    /// The gemm launches that digest a tile, one a tile over the pair
    /// wedge's `P = n² (n² + 1) / 2` rows: [`rdm3`]'s `3 n² × P × width`,
    /// [`trans_rdm3`]'s `n² × P × width`.
    pub digest_gemms: usize,
    /// [`rdm3`]'s gemm of Φ̃ through the integrals, `n² × n_det × n²`, once
    /// a call. None for [`trans_rdm3`].
    pub consume_gemms: usize,
    /// dm1's gemv over Φ, once a call.
    pub gemvs: usize,
    /// Bytes of the tile written: the gathers' B (or R) and L2.
    pub tile_written: u64,
    /// Bytes of the tile read back: B (or R) and L2 by the digest's gemm.
    pub tile_read: u64,
}

/// [`rdm3`]'s counts over `n` orbitals and `n_det` determinants at a scratch of `scratch`
/// doubles, as it tiles them, for a vector declared `parity`.
///
/// With [`Parity::Even`] or [`Parity::Odd`], `n_det` is `m²` over one set for both spins and the
/// triangle's `m (m + 1) / 2` are walked.
///
/// ```
/// use fb_ci::rdm::{Parity, rdm3_counts, rdm3_scratch_len};
///
/// // A CAS(10,10)'s 252² determinants at a tile of 822.
/// let scratch = rdm3_scratch_len(10, 63_504, 822, Parity::None);
/// let counts = rdm3_counts(10, 63_504, scratch, Parity::None);
/// assert_eq!(counts.tiles, 78);
/// assert_eq!((counts.digest_gemms, counts.consume_gemms), (78, 1));
/// // Folded, the 31 878 elements of its triangle, at the same tile.
/// let scratch = rdm3_scratch_len(10, 63_504, 822, Parity::Even);
/// let folded = rdm3_counts(10, 63_504, scratch, Parity::Even);
/// assert_eq!((folded.tiles, folded.determinants), (39, 31_878));
/// ```
#[debug_requires(
    le!(rdm3_scratch_len(n, n_det, 1, parity), scratch) && le!(1, n_det),
    "the scratch holds one determinant's tile, and there is one"
)]
#[debug_requires(
    parity == Parity::None || n_det.isqrt().pow(2) == n_det,
    "a declared parity is over one set for both spins, m² determinants"
)]
#[must_use]
pub fn rdm3_counts(n: usize, n_det: usize, scratch: usize, parity: Parity) -> Rdm3Counts {
    let per_det = 3 * n * n + wedge_rows(n);
    let columns = walked(n_det, parity != Parity::None);
    let tiles = columns.div_ceil(rdm3_width(n, (n_det, columns, parity), scratch));
    let bytes = |per_det: usize| (per_det * columns * size_of::<f64>()) as u64;
    Rdm3Counts {
        tiles,
        determinants: columns,
        digest_gemms: tiles,
        consume_gemms: 1,
        gemvs: 1,
        tile_written: bytes(per_det),
        tile_read: bytes(per_det),
    }
}

/// [`trans_rdm3`]'s counts over `n` orbitals and `n_det` determinants at a scratch of
/// `scratch` doubles, as it tiles them, for a bra and a ket declared `parity`.
///
/// Folded as [`rdm3_counts`] is when they declare one parity, even or odd.
#[debug_requires(
    le!(trans_fixed(n, n_det, folded(parity)) + n * n + wedge_rows(n), scratch)
        && le!(1, n_det),
    "the scratch holds one determinant's tile, and there is one"
)]
#[debug_requires(
    parity.0 == Parity::None || n_det.isqrt().pow(2) == n_det,
    "a declared parity is over one set for both spins, m² determinants"
)]
#[must_use]
pub fn trans_rdm3_counts(
    n: usize,
    n_det: usize,
    scratch: usize,
    parity: (Parity, Parity),
) -> Rdm3Counts {
    let per_det = n * n + wedge_rows(n);
    let folded = folded(parity);
    let columns = walked(n_det, folded);
    let tiles = columns.div_ceil(trans_width(
        n,
        columns,
        scratch - trans_fixed(n, n_det, folded),
    ));
    let bytes = |per_det: usize| (per_det * columns * size_of::<f64>()) as u64;
    Rdm3Counts {
        tiles,
        determinants: columns,
        digest_gemms: tiles,
        consume_gemms: 0,
        gemvs: 1,
        tile_written: bytes(per_det),
        tile_read: bytes(per_det),
    }
}
