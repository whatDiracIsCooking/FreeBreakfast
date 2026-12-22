//! One vector's 3-RDM and its two contracted 4-RDMs on the device, the
//! three `n⁶` tensors SC- and PC-NEVPT2 read of a reference state. The port
//! of `cpp-final:src/nevpt2/rdm`'s one-vector `rdms` (its README is the
//! spec), over this crate's two string sets, so any `N_α` and `N_β`, built
//! through Φ by one-hop gathers and one gemm a tile (the port of
//! milestone 78's `experimental/rdm3_digests`, its `fused.md`).
//!
//! **The layout is PySCF's**, `n⁶` row-major, `(p, q, r, s, t, u)` at
//! `((((p n + q) n + r) n + s) n + t) n + u`:
//!
//! ```text
//! dm3[p, q, r, s, t, u]  = ⟨c| E_pq E_rs E_tu |c⟩
//! f3ca[p, q, r, s, t, u] = Σ_ijk (ki|uj) ⟨c| E_pq E_rs E_tj E_ki |c⟩
//! f3ac[p, q, r, s, t, u] = Σ_ijk (ik|jt) ⟨c| E_pq E_rs E_ju E_ik |c⟩
//! ```
//!
//! spin-summed: dm3 is `fci.rdm.make_dm123`'s raw third (before
//! `reorder_dm123`), and f3ca and f3ac are `mrpt.nevpt2._contract4pdm`'s
//! `'NEVPTkern_cedf_aedf'` and `'NEVPTkern_aedf_ecdf'`, the 4-RDM contracted
//! with the integrals, which is never formed. `(tu|vw)` is `n⁴` row-major
//! `(t, u, v, w)`, chemists' order, as [`crate::sigma`] takes it, read as
//! it is given: no symmetry of it is assumed.
//!
//! **Once a vector**, [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi)
//! writes `Φ[J, pq] = ⟨c|E_pq|J⟩`, a row of `n²` a determinant, over J's
//! own links; [`fb_ci_rdm3_consume_eri`](crate::fb_ci_rdm3_consume_eri)
//! copies the integrals into `consume[x, a, p, q] = (ax|qp)`, and one gemm
//! gives `Φ̃ = Φ consumeᵀ`, `Φ̃[J, x n + a] = Σ_pq (ax|qp) Φ[J, pq]`;
//! [`fb_ci_rdm3_pair_index`](crate::fb_ci_rdm3_pair_index) maps each
//! string's pair `rs` to its link's target and sign.
//!
//! **Per tile of determinants K**,
//! [`fb_ci_rdm3_gather_b`](crate::fb_ci_rdm3_gather_b) writes
//! `B[K] = [R | W_ca | W_ac]` over K's own links alone, one warp a
//! determinant: `R[K, tu] = ⟨K|E_tu|c⟩`, and each order's consume
//! `W[a, f, K] = Σ_pqx (ax|qp) ⟨c|E_pq E_xf|K⟩` (ca, `(f, a)`-major) or
//! `Σ_pqx (ax|qp) ⟨c|E_pq E_fx|K⟩` (ac, `(a, f)`-major), each link adding a
//! row of Φ̃; [`fb_ci_rdm3_gather_l2`](crate::fb_ci_rdm3_gather_l2) writes
//! `L2[K, (pq, rs)] = ⟨c|E_pq E_rs|K⟩` over the pair wedge's rows
//! `(pq) ≥ (rs)` alone, `P = n² (n² + 1) / 2` of `n⁴`, from K's
//! alpha and then its beta link of the pair rs, each adding a row of Φ.
//! Then one gemm, `Out += B L2ᵀ`, `3 n² × P` over the tile, takes dm3,
//! f3ca and f3ac's digests at once. After the last tile `dm1 = Φᵀ c` by a
//! gemv, [`fb_ci_rdm3_traced_dm2`](crate::fb_ci_rdm3_traced_dm2) traces dm2
//! from Out's dm3 (`Σ_t E_tt` is the number operator on the ket), and
//! [`fb_ci_rdm3_rebuild`](crate::fb_ci_rdm3_rebuild) writes each tensor
//! from Out, its rows `(pq) < (rs)` from the commutator
//! `[E_ab, E_cd] = δ_bc E_ad − δ_da E_cb` with the tensor of one excitation
//! fewer: dm3's with dm2, and each f3's with its order's fdm2 (`(tu|vw)`
//! contracted with the rebuilt dm3), which is PySCF's wedge reconstruction
//! and more. [`rdm3_counts`] and [`trans_rdm3_counts`] count a call's tiles,
//! launches and the tile's bytes. Nothing is atomic and every sum has a
//! fixed order, so a run's result does not depend on scheduling; tiles of
//! another width sum in another order, which moves the result by roundoff
//! alone.
//!
//! **The tile is as wide as the scratch allows**: the scratch the caller
//! passes is the budget, [`rdm3_scratch_len`]`(n, n_det, width, parity)`
//! doubles for a tile of `width` determinants, the widest that fits, at most
//! every determinant; the last tile takes the remainder. Its fixed regions
//! are Φ and Φ̃, `n²` doubles a row each, a row a determinant or, folded, a
//! triangle element, the two sets' pair indices
//! (`2 n² C(n, ⌊n/2⌋)`, a bound on any set's strings), Out, `3 n² P`, and
//! dm1, dm2 and fdm2; the tile's are B and L2, `3 n² + P` a determinant.
//! The consume's copy sits in Out's front until Φ̃ is written.
//!
//! **Between two vectors**, [`trans_rdm3`] is the same gathers with L2 over
//! the bra ⟨I|'s Φ and R alone over the ket |J⟩, so `dm3 += L2 Rᵀ`'s one
//! gemm, `n² × P`, is `⟨I|E_pq E_rs E_tu|J⟩`'s wedge as it stands; after
//! the last tile dm1 is one gemv over the bra's Φ, dm2 is traced from Out
//! and dm3 rebuilt with it, as in [`rdm3`]:
//!
//! ```text
//! dm1[p, q]                = ⟨I| E_pq |J⟩
//! dm2[p, q, r, s]          = ⟨I| E_pq E_rs |J⟩
//! dm3[p, q, r, s, t, u]    = ⟨I| E_pq E_rs E_tu |J⟩
//! ```
//!
//! dm2 and dm3 in `make_dm123(I, J)`'s order, dm1 the transpose of its (in
//! dm2's order, [`trans_rdm1`](super::trans_rdm1)'s). No f3: SC- and
//! PC-QD-NEVPT2 read f3ca and f3ac on a root's diagonal alone, which [`rdm3`]
//! gives, so this build has no Φ̃, consume, fdm2 or wedge and reads no
//! integrals; [`trans_rdm3_f3`] is the transition with them, [`rdm3`]'s
//! build over the ket's Φ̃ and the bra's Φ, for the off-root Dyall blocks
//! of the uniform PC-QD-NEVPT2. [`trans_rdm3`]'s fixed regions are the bra's Φ, the pair indices and Out
//! (`n² P`), its tile R and L2 alone, `n² + P` doubles a determinant, so
//! [`rdm3_scratch_len`]`(n, n_det, width, parity)` holds a tile at least
//! `width` wide. At one vector for both, dm3
//! is [`rdm3`]'s to roundoff.
//!
//! **Its adjoint**, [`trans_rdm3_adjoint`], gives dm3's bars on the bra and
//! on the ket apart: L2's bar goes onto the bra and R's onto the ket, by the
//! one-vector adjoint's gather transpose with the other bar left out. The
//! adjoints walk the two-hop gather,
//! [`fb_ci_rdm3_gather`](crate::fb_ci_rdm3_gather), with its R and L2
//! `[·, K]` at the tile's width.
//!
//! **Over the spin-swap triangle**: with one string set for both
//! spins (`N_α = N_β`), every spin-summed `E_pq` commutes with the swap of
//! the two strings, so for vectors of one definite swap parity σ a
//! determinant's mirror has R, W and L2 equal to its own times σ, and every
//! digest multiplies two of them, σ² = 1: the sum over every K is the sum
//! over the triangle `K_α ≥ K_β` with weight 2 off the diagonal,
//! [`Layout::Symmetric`](crate::sigma::Layout::Symmetric)'s identity. The
//! caller declares each vector's [`Parity`], which nothing reads back to
//! check: [`rdm3`] and [`trans_rdm3`] then gather the triangle's columns
//! alone, each off-diagonal one scaled by √2, and the gemm runs over the
//! folded tile unchanged, as does everything after it. Φ and Φ̃ hold the
//! triangle's rows alone, unweighted: a link's target `J_α < J_β` is read at
//! its mirror's row times σ, so the Φ̃ gemm runs over the triangle
//! too, and dm1's product walks Φ's rows a string at a time against the
//! vector, which stays in the full layout, and against its mirror times σ.
//! Half the tiles, launches, seconds and Φ bytes; the sums run in another
//! order, so the result moves by roundoff alone. The adjoints fold the same
//! way: their tiles walk the triangle's columns through the folded two-hop
//! gather, every digest and consume transposes as it stands, and the
//! transposed gather over the same columns at the same √2,
//! [`fb_ci_rdm3_gather_adjoint`](crate::fb_ci_rdm3_gather_adjoint), leaves g,
//! the gradient of the triangle's sum. That is not the bar: the triangle's
//! sum equals the whole one on vectors of parity σ alone. Their bar is
//! invariant under σ S, S the swap of the two strings, and the two sums
//! agree along every direction of parity σ, so the bar is g's part of parity
//! σ, `(g + σ S g) / 2`, which [`fb_ci_rdm3_mirror`](crate::fb_ci_rdm3_mirror)
//! writes in place. The integrals' bar needs no mirror: the two sums agree
//! for every `(tu|vw)`.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::binomial;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
    wwr_blas_operation,
};

use crate::launch::rdm as launch;
use crate::launch::rdm::{ONE_HOP_MAX_ORBITALS, wedge_rows};
use crate::strings::DeviceStringSet;

/// A CI vector's parity under the swap of its α and β strings,
/// `c(I_β, I_α) = ±c(I_α, I_β)`, as the caller of [`rdm3`] and
/// [`trans_rdm3`] declares it: a state of even S is even and one of odd S
/// odd, over one set for both spins; a vector of neither, or one its caller
/// cannot vouch for, is [`Parity::None`]. Nothing checks a declaration: a
/// wrong one is a wrong result, held by its caller's tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    /// `c(I_β, I_α) = c(I_α, I_β)`, as a solve in
    /// [`Layout::Symmetric`](crate::sigma::Layout::Symmetric) leaves it.
    Even,
    /// `c(I_β, I_α) = −c(I_α, I_β)`.
    Odd,
    /// No parity declared: every determinant is walked.
    None,
}

/// Whether a build over `alpha` and `beta` of vectors declared `bra` and
/// `ket` walks the triangle alone: one set for both spins, and one
/// declared parity, even or odd, for both vectors.
fn folds(alpha: &DeviceStringSet, beta: &DeviceStringSet, parity: (Parity, Parity)) -> bool {
    folded(parity)
        && alpha.n_electrons() == beta.n_electrons()
        && alpha.strings().len() == beta.strings().len()
        && alpha.replacements().len() == beta.replacements().len()
}

/// The columns a build walks, and the rows of its Φ and Φ̃, over `n_det`
/// determinants: every one, or folded over one set of `m` strings,
/// `n_det = m²`, the triangle's `m (m + 1) / 2`.
fn walked(n_det: usize, folded: bool) -> usize {
    if folded {
        let m = n_det.isqrt();
        m * (m + 1) / 2
    } else {
        n_det
    }
}

/// The doubles of the two sets' pair indices over `n` orbitals, `n²` an
/// entry a string, at a bound on either set's strings, `C(n, ⌊n/2⌋)`.
fn index_len(n: usize) -> usize {
    // C(n, n/2) is exact in a double, and at most C(16, 8) here.
    2 * n * n * binomial(n as i32, (n / 2) as i32) as usize
}

/// The doubles of scratch [`rdm3`] takes over `n` orbitals and `n_det`
/// determinants of a vector declared `parity`, at a tile of `width`: Φ and
/// Φ̃, `n²` a row each, a row a determinant, or with [`Parity::Even`] or
/// [`Parity::Odd`] a row of the triangle's `m (m + 1) / 2` over `n_det = m²`;
/// the pair indices, `2 n² C(n, ⌊n/2⌋)`, Out, `3 n² P` over the pair
/// wedge's `P = n² (n² + 1) / 2` rows, dm1, dm2 and fdm2, `n² + 2 n⁴`; and
/// the tile's B and L2, `3 n² + P` a column. A caller budgets
/// `rdm3_scratch_len(n, n_det, 1, parity)` at least, and
/// `rdm3_scratch_len(n, n_det, n_det, parity)` for one tile; [`trans_rdm3`]
/// takes a tile at least as wide from it. A build that cannot fold, a
/// declared parity over two sets, takes [`Parity::None`]'s.
///
/// ```
/// use fb_ci::rdm::{Parity, rdm3_scratch_len};
///
/// // CAS(12,12)'s 924² determinants: folded, Φ and Φ̃ hold 924 · 925 / 2
/// // rows of 144 doubles each, not 924².
/// let full = rdm3_scratch_len(12, 924 * 924, 0, Parity::None);
/// let folded = rdm3_scratch_len(12, 924 * 924, 0, Parity::Even);
/// assert_eq!(full - folded, 2 * 144 * (924 * 924 - 924 * 925 / 2));
/// ```
#[debug_requires(
    parity == Parity::None || n_det.isqrt().pow(2) == n_det,
    "a declared parity is over one set for both spins, m² determinants"
)]
#[must_use]
pub fn rdm3_scratch_len(n: usize, n_det: usize, width: usize, parity: Parity) -> usize {
    let (nn, n4, rows) = (n * n, n.pow(4), wedge_rows(n));
    let phi = walked(n_det, parity != Parity::None);
    2 * nn * phi + index_len(n) + 3 * nn * rows + nn + 2 * n4 + width * (3 * nn + rows)
}

/// [`trans_rdm3`]'s fixed doubles over `n` orbitals and `n_det`
/// determinants, `folded` or not: the bra's Φ, the pair indices and Out,
/// `n² P`.
fn trans_fixed(n: usize, n_det: usize, folded: bool) -> usize {
    n * n * walked(n_det, folded) + index_len(n) + n * n * wedge_rows(n)
}

/// The swap parity σ the one-hop kernels read a folded Φ or Φ̃ with, 1 or
/// −1, or 0 for a build that does not fold.
fn sigma(folded: bool, parity: Parity) -> i32 {
    match (folded, parity) {
        (true, Parity::Even) => 1,
        (true, Parity::Odd) => -1,
        _ => 0,
    }
}

/// `dm1 = Φᵀ c` over the triangle's rows of a folded Φ, `m (m + 1) / 2 × n²`
/// row-major, of vectors of swap parity `sigma` over one set of `m`
/// strings, and the full-layout `ket`, `m²`: string a's rows `(a, 0..=a)`
/// against `c(a, 0..=a)`, contiguous, then its rows `(a, 0..a)` against the
/// mirrors `c(0..a, a)` at stride m times σ, which a mirror's row is. Two
/// BLAS calls a string.
fn folded_dm1(
    gpu: &GpuResources,
    (n, m, sigma): (usize, usize, i32),
    phi: &impl DeviceSlice<f64>,
    ket: &impl DeviceSlice<f64>,
    dm1: &mut impl DeviceSliceMut<f64>,
) -> Status {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let nn = n * n;
    // n² is at most 2⁸ and m within the gathers' i32.
    let (nn32, m32) = (nn as i32, m as i32);
    for a in 0..m {
        let row = a * (a + 1) / 2 * nn;
        let rows = part(phi, row, (a + 1) * nn);
        let own = part(ket, a * m, a + 1);
        let beta = if a == 0 { 0.0 } else { 1.0 };
        gpu.gemv(OP_N, nn32, a as i32 + 1, 1.0, &rows, nn32, &own, beta, dm1)?;
        if a > 0 {
            // The mirrors c(b, a), b < a, as the 1 × a matrix at ld m.
            let mirrors = part(ket, a, (a - 1) * m + 1);
            gpu.gemm(
                OP_N,
                OP_T,
                nn32,
                1,
                a as i32,
                f64::from(sigma),
                &part(phi, row, a * nn),
                nn32,
                &mirrors,
                m32,
                1.0,
                dm1,
                nn32,
            )?;
        }
    }
    Ok(())
}

/// The widest tile [`rdm3`] takes over `n` orbitals and `n_det`
/// determinants of a vector declared `parity`, `columns` of them walked,
/// from `scratch` doubles, at least [`rdm3_scratch_len`]`(n, n_det, 1,
/// parity)`: at most every column, and within the BLAS's i32.
fn rdm3_width(n: usize, (n_det, columns, parity): (usize, usize, Parity), scratch: usize) -> usize {
    ((scratch - rdm3_scratch_len(n, n_det, 0, parity)) / (3 * n * n + wedge_rows(n)))
        .min(columns)
        .min(i32::MAX as usize)
}

/// The widest tile [`trans_rdm3`] takes from `scratch` doubles past its
/// fixed ones, at least one determinant's `n² + P`: at most every column,
/// and within the BLAS's i32.
fn trans_width(n: usize, columns: usize, scratch: usize) -> usize {
    (scratch / (n * n + wedge_rows(n)))
        .min(columns)
        .min(i32::MAX as usize)
}

/// What one [`rdm3`], [`trans_rdm3_f3`] or [`trans_rdm3`] call does,
/// counted from its shape alone (`docs/measured/nevpt2.md`, "Measured"): counts
/// carry from card to card where seconds do not. Bytes are the tile's doubles, B (or R) and L2,
/// each operand counted once a launch that writes or reads it, whatever the
/// library's blocking re-reads.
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

/// [`rdm3`]'s counts over `n` orbitals and `n_det` determinants at a
/// scratch of `scratch` doubles, as it tiles them, for a vector declared
/// `parity`: with [`Parity::Even`] or [`Parity::Odd`], `n_det` is `m²` over
/// one set for both spins and the triangle's `m (m + 1) / 2` are walked.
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

/// Whether a bra and a ket declared `parity` fold, over one set for both
/// spins: one parity, even or odd, for both.
fn folded(parity: (Parity, Parity)) -> bool {
    parity.0 != Parity::None && parity.0 == parity.1
}

/// [`trans_rdm3`]'s counts over `n` orbitals and `n_det` determinants at a
/// scratch of `scratch` doubles, as it tiles them, for a bra and a ket
/// declared `parity`: folded as [`rdm3_counts`] is when they declare one
/// parity, even or odd.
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

/// dm3 into `dm3`, f3ca into `f3ca` and f3ac into `f3ac`, each `n⁶`
/// row-major, of the full-layout unit vector `vector` over `alpha` and
/// `beta`, with the integrals `eri`, on `gpu`'s stream with its BLAS (the
/// module's conventions), tiled over the determinants at the widest tile
/// `scratch` holds: once [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi),
/// [`fb_ci_rdm3_consume_eri`](crate::fb_ci_rdm3_consume_eri), Φ̃'s gemm and
/// [`fb_ci_rdm3_pair_index`](crate::fb_ci_rdm3_pair_index); per tile
/// [`fb_ci_rdm3_gather_b`](crate::fb_ci_rdm3_gather_b),
/// [`fb_ci_rdm3_gather_l2`](crate::fb_ci_rdm3_gather_l2) over the pair
/// wedge and the gemm; then dm1's gemv,
/// [`fb_ci_rdm3_traced_dm2`](crate::fb_ci_rdm3_traced_dm2),
/// [`fb_ci_rdm3_rebuild`](crate::fb_ci_rdm3_rebuild) of dm3, and per order
/// [`fb_ci_rdm3_fdm2`](crate::fb_ci_rdm3_fdm2) and the rebuild of its f3.
/// Returns the number of tiles. It does not synchronize.
///
/// `parity` is the vector's, as its caller declares it: [`Parity::Even`]
/// or [`Parity::Odd`] over one set for both spins walks the triangle alone
/// (the module's "Over the spin-swap triangle"), its tiles counting
/// triangle elements; anything else walks every determinant.
///
/// # Errors
/// `InvalidConfig` for a vector whose length is not `n_α n_β`;
/// `Unsupported` for more than 16 orbitals, the one-hop kernels' bound, and
/// for a scratch under [`rdm3_scratch_len`]`(n, n_α n_β, 1, parity)`, a tile of one
/// determinant; each before anything is enqueued, the outputs untouched.
/// Then the failure of an enqueue, a launch, a gemm or the gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(eq!(eri.len(), alpha.n_orbitals().pow(4)), "eri is n⁴")]
#[debug_requires(
    eq!(dm3.len(), alpha.n_orbitals().pow(6))
        && eq!(f3ca.len(), alpha.n_orbitals().pow(6))
        && eq!(f3ac.len(), alpha.n_orbitals().pow(6)),
    "dm3, f3ca and f3ac are n⁶"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the two sets, the vector and its parity, the integrals, the three outputs and the \
              scratch"
)]
pub fn rdm3(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    eri: &impl DeviceSlice<f64>,
    dm3: &mut impl DeviceSliceMut<f64>,
    f3ca: &mut impl DeviceSliceMut<f64>,
    f3ac: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    build(
        gpu,
        (alpha, beta),
        ((vector, vector), (parity, parity)),
        eri,
        (None, dm3, f3ca, f3ac),
        scratch,
    )
}

/// [`rdm3`] between the bra and the ket of `vectors`, declared `parity`:
/// with the transition dm1 and dm2 of `outputs`' first, which then names a
/// transition, the ket's Φ̃ and R and the bra's Φ and L2, dm1 and dm2 into
/// the caller's and the ca order's fdm2 over dm3 as it stands; without, one
/// vector's, the bra, dm1 and dm2 in the scratch.
#[allow(
    clippy::type_complexity,
    reason = "the transition's dm1 and dm2 beside the three n⁶ outputs"
)]
fn build(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    ((bra, ket), parity): (
        (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (Parity, Parity),
    ),
    eri: &impl DeviceSlice<f64>,
    (pair, dm3, f3ca, f3ac): (
        Option<(PartMut<'_, f64>, PartMut<'_, f64>)>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let what = if pair.is_some() {
        "trans_rdm3_f3"
    } else {
        "rdm3"
    };
    let n = alpha.n_orbitals();
    let (nn, n4, rows) = (n * n, n.pow(4), wedge_rows(n));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    let vectors = if pair.is_some() {
        [("bra", bra.len()), ("ket", ket.len())]
    } else {
        [("vector", bra.len()); 2]
    };
    for (which, v) in vectors {
        if v != n_det {
            return Err(Error::config(format!(
                "{what}: the {which} holds {v} doubles, but {n_alpha} × {n_beta} determinants \
                 are {n_det}"
            )));
        }
    }
    if n > ONE_HOP_MAX_ORBITALS {
        return Err(Error::unsupported(format!(
            "{what}: {n} orbitals, past the one-hop kernels' {ONE_HOP_MAX_ORBITALS}"
        )));
    }
    let folded = folds(alpha, beta, parity);
    let walks = if folded { parity.0 } else { Parity::None };
    let least = rdm3_scratch_len(n, n_det, 1, walks);
    if scratch.len() < least {
        return Err(Error::unsupported(format!(
            "{what}: a tile of one determinant over {n} orbitals and {n_det} determinants needs \
             {least} doubles of scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    let columns = walked(n_det, folded);
    let sigma = sigma(folded, parity.0);
    let width = rdm3_width(n, (n_det, columns, walks), scratch.len());
    let (mut phi, mut rest) = split_at_mut(scratch, nn * columns);
    let (mut tilde, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut index, mut rest) = split_at_mut(&mut rest, index_len(n));
    let (mut out, mut rest) = split_at_mut(&mut rest, 3 * nn * rows);
    let (mut own_dm1, mut rest) = split_at_mut(&mut rest, nn);
    let (mut own_dm2, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2, mut rest) = split_at_mut(&mut rest, n4);
    let (mut b, mut l2) = split_at_mut(&mut rest, 3 * nn * width);
    let (mut alpha_index, mut beta_index) = split_at_mut(&mut index, nn * n_alpha);
    let transition = pair.is_some();
    let (mut dm1, mut dm2) = match pair {
        Some(dms) => dms,
        None => (part_mut(&mut own_dm1, 0, nn), part_mut(&mut own_dm2, 0, n4)),
    };

    // Φ̃ is the ket's and Φ the bra's: a transition gathers the ket's Φ
    // first, for Φ̃, and then the bra's over it.
    launch::gather_phi(gpu, folded, n, (alpha, beta), ket, &mut phi)?;
    // The consume's copy lives in Out's region until Φ̃ is written.
    let mut consume = part_mut(&mut out, 0, n4);
    launch::consume_eri(gpu, n, eri, &mut consume)?;
    // Φ's rows fit the gathers' i32, and n² at most 2⁸. Φ̃ᵀ = consumeᵀ Φᵀ,
    // column-major: Φ and Φ̃ are n² × columns and the consume n² × n²,
    // consume[x a, p q] at (x a) n² + p q.
    let (nn32, rows32, d32) = (nn as i32, rows as i32, columns as i32);
    gpu.gemm(
        OP_T, OP_N, nn32, d32, nn32, 1.0, &consume, nn32, &phi, nn32, 0.0, &mut tilde, nn32,
    )?;
    if transition {
        launch::gather_phi(gpu, folded, n, (alpha, beta), bra, &mut phi)?;
    }
    gpu.stream().zero(&mut out)?;
    launch::pair_index(gpu, n, alpha, &mut alpha_index)?;
    if !folded {
        launch::pair_index(gpu, n, beta, &mut beta_index)?;
    }
    let beta_index = if folded {
        part(&alpha_index, 0, nn * n_beta)
    } else {
        part(&beta_index, 0, nn * n_beta)
    };
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let mut bt = part_mut(&mut b, 0, count * 3 * nn);
        let mut l2t = part_mut(&mut l2, 0, count * rows);
        launch::gather_b(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            (begin, count),
            (ket, &tilde),
            &mut bt,
        )?;
        launch::gather_l2(
            gpu,
            sigma,
            n,
            (alpha, beta),
            (begin, count),
            (&alpha_index, &beta_index),
            &phi,
            &mut l2t,
        )?;
        // count is at most i32::MAX, and 3 n² and P at most 768 and 32 896.
        // Out[x, w] += Σ_K B[K, x] L2[K, w] over the wedge's rows w:
        // column-major, Out is 3 n² × P, B 3 n² × count and L2 P × count.
        let c32 = count as i32;
        gpu.gemm(
            OP_N,
            OP_T,
            3 * nn32,
            rows32,
            c32,
            1.0,
            &bt,
            3 * nn32,
            &l2t,
            rows32,
            1.0,
            &mut out,
            3 * nn32,
        )?;
        tiles += 1;
    }
    // dm1 = Φᵀ c over every determinant, the bra's Φ and the ket, dm2
    // traced from Out's dm3, then each tensor rebuilt from Out, its rows
    // (pq) < (rs) through the commutator with the tensor of one excitation
    // fewer.
    if folded {
        folded_dm1(gpu, (n, n_alpha, sigma), &phi, ket, &mut dm1)?;
    } else {
        gpu.gemv(OP_N, nn32, d32, 1.0, &phi, nn32, ket, 0.0, &mut dm1)?;
    }
    let electrons = alpha.n_electrons() + beta.n_electrons();
    launch::traced_dm2(gpu, n, (electrons, 3), &out, &dm1, &mut dm2)?;
    launch::rebuild(gpu, n, (3, 0), &out, &dm2, dm3)?;
    launch::fdm2(gpu, (false, transition), n, eri, &*dm3, &mut fdm2)?;
    launch::rebuild(gpu, n, (3, 1), &out, &fdm2, f3ca)?;
    launch::fdm2(gpu, (true, transition), n, eri, &*dm3, &mut fdm2)?;
    launch::rebuild(gpu, n, (3, 2), &out, &fdm2, f3ac)?;
    Ok(tiles)
}

/// [`trans_rdm3`] with f3ca and f3ac, the transition 4-RDM contracted with
/// the integrals `eri` as [`rdm3`] contracts one vector's: dm1 into `dm1`
/// (`n²`), dm2 into `dm2` (`n⁴`), and dm3, f3ca and f3ac into `dm3`, `f3ca`
/// and `f3ac` (`n⁶`), each row-major, between the full-layout unit vectors
/// `bra` and `ket` over `alpha` and `beta`, on `gpu`'s stream with its BLAS:
///
/// ```text
/// f3ca[p, q, r, s, t, u] = Σ_ijk (ki|uj) ⟨I| E_pq E_rs E_tj E_ki |J⟩
/// f3ac[p, q, r, s, t, u] = Σ_ijk (ik|jt) ⟨I| E_pq E_rs E_ju E_ik |J⟩
/// ```
///
/// dm1, dm2 and dm3 as [`trans_rdm3`] gives them. It is [`rdm3`]'s build
/// with the ket's Φ̃, R and W and the bra's Φ and L2: the ket's Φ is
/// gathered by [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi) for
/// Φ̃, through [`fb_ci_rdm3_consume_eri`](crate::fb_ci_rdm3_consume_eri)'s
/// copy, and the bra's over it; per tile
/// [`fb_ci_rdm3_gather_b`](crate::fb_ci_rdm3_gather_b) over the ket and
/// [`fb_ci_rdm3_gather_l2`](crate::fb_ci_rdm3_gather_l2) over the bra's Φ
/// through [`fb_ci_rdm3_pair_index`](crate::fb_ci_rdm3_pair_index); then
/// dm1's gemv, the bra's Φ against the ket,
/// [`fb_ci_rdm3_traced_dm2`](crate::fb_ci_rdm3_traced_dm2) and
/// [`fb_ci_rdm3_rebuild`](crate::fb_ci_rdm3_rebuild), whose ca order's
/// [`fb_ci_rdm3_fdm2`](crate::fb_ci_rdm3_fdm2) reads the transition dm3 as
/// it stands, where [`rdm3`]'s reads one vector's as its own reverse. Its
/// scratch is [`rdm3`]'s, [`rdm3_scratch_len`]`(n, n_det, width, parity)` for a
/// tile of `width`, and [`rdm3_counts`] counts its tiles; dm1 and dm2's
/// regions there are left unused. [`trans_rdm3`] gives the three RDMs alone
/// for a third of the digest's gemm and no integrals. Returns the number of
/// tiles. It does not synchronize. At one vector for both, dm3, f3ca and
/// f3ac are [`rdm3`]'s to roundoff.
///
/// `parity` as [`trans_rdm3`]'s.
///
/// # Errors
/// `InvalidConfig` for a bra or a ket whose length is not `n_α n_β`;
/// `Unsupported` for more than 16 orbitals, the one-hop kernels' bound, and
/// for a scratch under [`rdm3_scratch_len`]`(n, n_α n_β, 1, parity)`, a tile of one
/// determinant; each before anything is enqueued, the outputs untouched.
/// Then the failure of an enqueue, a launch, a gemm or the gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(eq!(eri.len(), alpha.n_orbitals().pow(4)), "eri is n⁴")]
#[debug_requires(
    eq!(dm1.len(), alpha.n_orbitals().pow(2))
        && eq!(dm2.len(), alpha.n_orbitals().pow(4))
        && eq!(dm3.len(), alpha.n_orbitals().pow(6))
        && eq!(f3ca.len(), alpha.n_orbitals().pow(6))
        && eq!(f3ac.len(), alpha.n_orbitals().pow(6)),
    "dm1 and dm2 are n² and n⁴, dm3, f3ca and f3ac n⁶"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the two sets, the vectors and their parities, the integrals, the five outputs and \
              the scratch"
)]
#[allow(
    clippy::type_complexity,
    reason = "the five outputs, the three RDMs' and the two f3s"
)]
pub fn trans_rdm3_f3(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    parity: (Parity, Parity),
    eri: &impl DeviceSlice<f64>,
    (dm1, dm2, dm3): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (f3ca, f3ac): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let (n1, n2) = (dm1.len(), dm2.len());
    build(
        gpu,
        (alpha, beta),
        ((bra, ket), parity),
        eri,
        (
            Some((part_mut(dm1, 0, n1), part_mut(dm2, 0, n2))),
            dm3,
            f3ca,
            f3ac,
        ),
        scratch,
    )
}

/// The transition dm1 into `dm1` (`n²`), dm2 into `dm2` (`n⁴`) and dm3 into
/// `dm3` (`n⁶`), each row-major, between the full-layout unit vectors `bra`
/// and `ket` over `alpha` and `beta`, on `gpu`'s stream with its BLAS (the
/// module's conventions), tiled over the determinants at the widest tile of
/// `n² + P` doubles a determinant that `scratch` holds past its fixed
/// regions: once [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi) of
/// the bra and [`fb_ci_rdm3_pair_index`](crate::fb_ci_rdm3_pair_index); per
/// tile [`fb_ci_rdm3_gather_b`](crate::fb_ci_rdm3_gather_b)'s R of the ket,
/// [`fb_ci_rdm3_gather_l2`](crate::fb_ci_rdm3_gather_l2) over the pair
/// wedge and dm3's gemm; then dm1's gemv over the bra's Φ,
/// [`fb_ci_rdm3_traced_dm2`](crate::fb_ci_rdm3_traced_dm2) and
/// [`fb_ci_rdm3_rebuild`](crate::fb_ci_rdm3_rebuild). Returns the number of
/// tiles. It does not synchronize.
///
/// # Errors
/// `InvalidConfig` for a bra or a ket whose length is not `n_α n_β`;
/// `Unsupported` for more than 16 orbitals, the one-hop kernels' bound, and
/// for a scratch that holds its fixed regions and no tile of one
/// determinant, which [`rdm3_scratch_len`]`(n, n_α n_β, 1, parity)` does; each
/// before anything is enqueued, the outputs untouched. Then the failure of
/// an enqueue, a launch, a gemm or the gemv.
///
/// `parity` is the bra's and the ket's, as their caller declares them:
/// one parity, even or odd, for both over one set for both spins walks the
/// triangle alone (the module's "Over the spin-swap triangle"); anything
/// else walks every determinant, opposite parities among them, whose
/// transition RDMs come out zero.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    eq!(dm1.len(), alpha.n_orbitals().pow(2))
        && eq!(dm2.len(), alpha.n_orbitals().pow(4))
        && eq!(dm3.len(), alpha.n_orbitals().pow(6)),
    "dm1, dm2 and dm3 are n², n⁴ and n⁶"
)]
pub fn trans_rdm3(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    parity: (Parity, Parity),
    (dm1, dm2, dm3): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let n = alpha.n_orbitals();
    let (nn, rows) = (n * n, wedge_rows(n));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    for (what, v) in [("bra", bra.len()), ("ket", ket.len())] {
        if v != n_det {
            return Err(Error::config(format!(
                "trans_rdm3: the {what} holds {v} doubles, but {n_alpha} × {n_beta} determinants \
                 are {n_det}"
            )));
        }
    }
    if n > ONE_HOP_MAX_ORBITALS {
        return Err(Error::unsupported(format!(
            "trans_rdm3: {n} orbitals, past the one-hop kernels' {ONE_HOP_MAX_ORBITALS}"
        )));
    }
    let folded = folds(alpha, beta, parity);
    let columns = walked(n_det, folded);
    let sigma = sigma(folded, parity.0);
    let fixed = trans_fixed(n, n_det, folded);
    if scratch.len() < fixed + nn + rows {
        return Err(Error::unsupported(format!(
            "trans_rdm3: a tile of one determinant over {n} orbitals and {n_det} determinants \
             needs {} doubles of scratch, and the scratch holds {}",
            fixed + nn + rows,
            scratch.len()
        )));
    }
    let width = trans_width(n, columns, scratch.len() - fixed);
    let (mut phi, mut rest) = split_at_mut(scratch, nn * columns);
    let (mut index, mut rest) = split_at_mut(&mut rest, index_len(n));
    let (mut out, mut rest) = split_at_mut(&mut rest, nn * rows);
    let (mut r, mut l2) = split_at_mut(&mut rest, nn * width);
    let (mut alpha_index, mut beta_index) = split_at_mut(&mut index, nn * n_alpha);

    gpu.stream().zero(&mut out)?;
    launch::gather_phi(gpu, folded, n, (alpha, beta), bra, &mut phi)?;
    launch::pair_index(gpu, n, alpha, &mut alpha_index)?;
    if !folded {
        launch::pair_index(gpu, n, beta, &mut beta_index)?;
    }
    let beta_index = if folded {
        part(&alpha_index, 0, nn * n_beta)
    } else {
        part(&beta_index, 0, nn * n_beta)
    };
    let (nn32, rows32) = (nn as i32, rows as i32);
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * rows);
        // R alone: Φ stands in for the Φ̃ it does not read.
        launch::gather_b(
            gpu,
            (sigma, false),
            n,
            (alpha, beta),
            (begin, count),
            (ket, &phi),
            &mut rt,
        )?;
        launch::gather_l2(
            gpu,
            sigma,
            n,
            (alpha, beta),
            (begin, count),
            (&alpha_index, &beta_index),
            &phi,
            &mut l2t,
        )?;
        // Out[tu, w] += Σ_K R[K, tu] L2[K, w], column-major as in rdm3.
        let c32 = count as i32;
        gpu.gemm(
            OP_N, OP_T, nn32, rows32, c32, 1.0, &rt, nn32, &l2t, rows32, 1.0, &mut out, nn32,
        )?;
        tiles += 1;
    }
    // dm1[pq] = Σ_K ⟨I|E_pq|K⟩ ket[K] over the bra's Φ, dm2 traced from
    // Out's dm3, and dm3 rebuilt from Out with dm2.
    if folded {
        folded_dm1(gpu, (n, n_alpha, sigma), &phi, ket, dm1)?;
    } else {
        gpu.gemv(OP_N, nn32, n_det as i32, 1.0, &phi, nn32, ket, 0.0, dm1)?;
    }
    let electrons = alpha.n_electrons() + beta.n_electrons();
    launch::traced_dm2(gpu, n, (electrons, 1), &out, &*dm1, dm2)?;
    launch::rebuild(gpu, n, (1, 0), &out, &*dm2, dm3)?;
    Ok(tiles)
}

/// The doubles of scratch [`rdm3_adjoint`] takes over `n` orbitals at a
/// tile of `width` determinants, with the f3 bars (`f3`) or without. With
/// them: the consume's `(tu|vw)` copy and its bar and the two fdm2 bars,
/// `n⁴` each; the two bars on f3 before the wedge, dm3's whole bar and dm3
/// (unread when the caller gives the built dm3), `n⁶` each; and the tile's R, L2 and W and their bars, `4 n² + 2 n⁴` a
/// determinant. Without them, R, L2 and their bars alone, `2 n² + 2 n⁴` a
/// determinant. A caller budgets `rdm3_adjoint_scratch_len(n, 1, f3)` at
/// least, and `rdm3_adjoint_scratch_len(n, n_det, f3)` for one tile.
#[must_use]
pub fn rdm3_adjoint_scratch_len(n: usize, width: usize, f3: bool) -> usize {
    let (nn, n4) = (n * n, n.pow(4));
    if f3 {
        4 * n4 + 4 * n4 * nn + width * (4 * nn + 2 * n4)
    } else {
        width * (2 * nn + 2 * n4)
    }
}

/// The adjoint of [`rdm3`]: with `dm3_bar` and, when given, the f3 bars
/// `(f3ca_bar, f3ac_bar, built)`, each `n⁶` in its tensor's layout, the bars of
/// E = ⟨dm3̄, dm3⟩ + ⟨f3cā, f3ca⟩ + ⟨f3ac̄, f3ac⟩ on the vector into
/// `vector_bar`, `n_α n_β`, and on `(tu|vw)` into `eri_bar`, `n⁴` in
/// `eri`'s layout, both overwritten, on `gpu`'s stream with its BLAS.
/// Returns the number of tiles. It does not synchronize.
///
/// The build run backwards, the port of `cpp-final:src/nevpt2/rdm`'s
/// one-vector `rdms_adjoint` (its README, "The adjoint"). Once, first, the
/// wedge and fdm2 are transposed, since they ran last:
/// [`fb_ci_rdm3_wedge_adjoint`](crate::fb_ci_rdm3_wedge_adjoint) per order
/// gives the bars on f3 before the wedge and on fdm2, and
/// [`fb_ci_rdm3_fdm2_adjoint`](crate::fb_ci_rdm3_fdm2_adjoint) adds the
/// fdm2 bars to `dm3_bar`, the bar dm3 carries into the tiles. Per tile of
/// determinants, R and L2 are gathered by the two-hop
/// [`fb_ci_rdm3_gather`](crate::fb_ci_rdm3_gather), `[·, K]`; each
/// digest `acc += L2 Bᵀ` transposes to two gemms, `L2̄ += acc̄ B` and
/// `B̄ = acc̄ᵀ L2`, and each consume `W = (tu|vw) · L2` to two loops of
/// gemms, onto L2̄ and onto the consume's own bar; then
/// [`fb_ci_rdm3_gather_adjoint`](crate::fb_ci_rdm3_gather_adjoint), the
/// gather run backwards over the tile's own links, adds R̄ and L2̄ onto
/// `vector_bar` by fp64 atomics, so `vector_bar`'s sums are in the
/// schedule's order, the same to roundoff from run to run. After the last
/// tile
/// [`fb_ci_rdm3_eri_adjoint`](crate::fb_ci_rdm3_eri_adjoint) writes
/// `eri_bar` from the fdm2 bars and the consume's, over the vector's dm3:
/// `built`, the dm3 [`rdm3`] built of this vector, when the caller holds
/// it, and otherwise dm3 summed again over the tiles from that gather,
/// one more `n² × n⁴ × width` gemm a tile, a seventh of the tile's gemm
/// work. The two differ by roundoff alone, the tiles' widths.
///
/// **`eri_bar` is by each stored element, with no symmetry imposed**: the
/// build reads `(tu|vw)` as it is given, so a caller whose integrals carry
/// the eightfold symmetry folds the bar itself. **Without the f3 bars**
/// only dm3's transposes run: `eri` is not read, and `eri_bar` is written
/// zero, since dm3 does not read the integrals.
///
/// **The tile is as wide as the scratch allows**, as for [`rdm3`]:
/// [`rdm3_adjoint_scratch_len`]`(n, width, f3)` doubles for a tile of
/// `width` determinants, the widest that fits, at most every determinant.
/// Any `N_α` and `N_β`: the adjoint is spin-summed as the build is.
///
/// `parity` is the vector's, as its caller declares it for [`rdm3`]:
/// [`Parity::Even`] or [`Parity::Odd`] over one set for both spins walks
/// the triangle alone and mirrors `vector_bar` after the last tile (the
/// module's "Over the spin-swap triangle"), its tiles counting triangle
/// elements; anything else walks every determinant. A wrong declaration is a
/// wrong bar.
///
/// # Errors
/// `InvalidConfig` for a vector whose length is not `n_α n_β`;
/// `Unsupported` for a scratch under
/// [`rdm3_adjoint_scratch_len`]`(n, 1, f3)`, a tile of one determinant;
/// both before anything is enqueued, the outputs untouched. Then the
/// failure of an enqueue, a launch or a gemm.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    eq!(eri.len(), alpha.n_orbitals().pow(4)) && eq!(eri_bar.len(), alpha.n_orbitals().pow(4)),
    "eri and eri_bar are n⁴"
)]
#[debug_requires(eq!(dm3_bar.len(), alpha.n_orbitals().pow(6)), "dm3_bar is n⁶")]
#[debug_requires(
    f3_bars.as_ref().is_none_or(|(ca, ac, built)| {
        ca.len() == alpha.n_orbitals().pow(6)
            && ac.len() == alpha.n_orbitals().pow(6)
            && built.as_ref().is_none_or(|d| d.len() == alpha.n_orbitals().pow(6))
    }),
    "the f3 bars and the built dm3 are n⁶"
)]
#[debug_requires(eq!(vector_bar.len(), vector.len()), "vector_bar is the vector's")]
#[allow(
    clippy::too_many_arguments,
    reason = "the two sets, the vector and its parity, the integrals, the three bars, the two \
              outputs and the scratch"
)]
#[allow(
    clippy::type_complexity,
    reason = "the f3 bars with the built dm3 the integrals' bar reads"
)]
pub fn rdm3_adjoint(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    eri: &impl DeviceSlice<f64>,
    dm3_bar: &impl DeviceSlice<f64>,
    f3_bars: Option<(Part<'_, f64>, Part<'_, f64>, Option<Part<'_, f64>>)>,
    vector_bar: &mut impl DeviceSliceMut<f64>,
    eri_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let n = alpha.n_orbitals();
    let (nn, n4, n6) = (n * n, n.pow(4), n.pow(6));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    let f3 = f3_bars.is_some();
    // dm3 summed again over the tiles, where the caller holds none.
    let resum = matches!(f3_bars, Some((_, _, None)));
    if vector.len() != n_det {
        return Err(Error::config(format!(
            "rdm3_adjoint: the vector holds {} doubles, but {n_alpha} × {n_beta} determinants \
             are {n_det}",
            vector.len()
        )));
    }
    if scratch.len() < rdm3_adjoint_scratch_len(n, 1, f3) {
        return Err(Error::unsupported(format!(
            "rdm3_adjoint: a tile of one determinant over {n} orbitals needs {} doubles of \
             scratch, and the scratch holds {}",
            rdm3_adjoint_scratch_len(n, 1, f3),
            scratch.len()
        )));
    }
    let folded = folds(alpha, beta, (parity, parity));
    let columns = walked(n_det, folded);
    // The widest tile the scratch holds, at most every column, and narrow
    // enough that n² · width, the consume's leading dimension, fits the
    // BLAS's i32.
    let per_det = rdm3_adjoint_scratch_len(n, 1, f3) - rdm3_adjoint_scratch_len(n, 0, f3);
    let width = ((scratch.len() - rdm3_adjoint_scratch_len(n, 0, f3)) / per_det)
        .min(columns)
        .min(i32::MAX as usize / nn);
    // Every f3-only region is empty without the f3 bars.
    let (f4, f6, tw) = if f3 { (n4, n6, nn * width) } else { (0, 0, 0) };
    let (mut consume, mut rest) = split_at_mut(scratch, f4);
    let (mut consume_bar, mut rest) = split_at_mut(&mut rest, f4);
    let (mut fdm2_ca_bar, mut rest) = split_at_mut(&mut rest, f4);
    let (mut fdm2_ac_bar, mut rest) = split_at_mut(&mut rest, f4);
    let (mut raw_ca_bar, mut rest) = split_at_mut(&mut rest, f6);
    let (mut raw_ac_bar, mut rest) = split_at_mut(&mut rest, f6);
    let (mut dm3_whole_bar, mut rest) = split_at_mut(&mut rest, f6);
    let (mut dm3, mut rest) = split_at_mut(&mut rest, f6);
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut w, mut rest) = split_at_mut(&mut rest, tw);
    let (mut r_bar, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2_bar, mut w_bar) = split_at_mut(&mut rest, n4 * width);

    let stream = gpu.stream();
    stream.zero(vector_bar)?;
    if let Some((ca_bar, ac_bar, _)) = &f3_bars {
        stream.zero(&mut consume_bar)?;
        if resum {
            stream.zero(&mut dm3)?;
        }
        launch::consume_eri(gpu, n, eri, &mut consume)?;
        // The wedge and fdm2, transposed first: they ran last.
        launch::wedge_adjoint(gpu, n, ca_bar, &mut raw_ca_bar, &mut fdm2_ca_bar)?;
        launch::wedge_adjoint(gpu, n, ac_bar, &mut raw_ac_bar, &mut fdm2_ac_bar)?;
        launch::fdm2_adjoint(
            gpu,
            n,
            eri,
            (&fdm2_ca_bar, &fdm2_ac_bar),
            dm3_bar,
            &mut dm3_whole_bar,
        )?;
    } else {
        stream.zero(eri_bar)?;
    }
    // The bar dm3 carries into the tiles: the caller's alone without f3.
    let carry = if f3 {
        part(&dm3_whole_bar, 0, n6)
    } else {
        part(dm3_bar, 0, n6)
    };
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        launch::gather_r_l2(
            gpu,
            folded,
            n,
            (alpha, beta),
            (begin, count),
            (vector, vector),
            &mut rt,
            &mut l2t,
        )?;
        if resum {
            // dm3 summed again, for the fdm2s' (tu|vw) bar after the last
            // tile. width is at most i32::MAX / n², so every dimension fits
            // the BLAS's i32.
            let (nn32, n4_32, c32) = (nn as i32, n4 as i32, count as i32);
            gpu.gemm(
                OP_T, OP_N, nn32, n4_32, c32, 1.0, &rt, c32, &l2t, c32, 1.0, &mut dm3, nn32,
            )?;
        }
        stream.zero(&mut l2_bar_t)?;
        digest_adjoint(
            gpu,
            n,
            count,
            &carry,
            (&l2t, &rt),
            &mut l2_bar_t,
            &mut r_bar_t,
        )?;
        if f3 {
            let mut wt = part_mut(&mut w, 0, count * nn);
            let mut w_bar_t = part_mut(&mut w_bar, 0, count * nn);
            for (ca, raw_bar) in [(true, &raw_ca_bar), (false, &raw_ac_bar)] {
                consume_w(gpu, n, count, ca, &consume, &l2t, &mut wt)?;
                digest_adjoint(
                    gpu,
                    n,
                    count,
                    raw_bar,
                    (&l2t, &wt),
                    &mut l2_bar_t,
                    &mut w_bar_t,
                )?;
                consume_adjoint(
                    gpu,
                    n,
                    count,
                    ca,
                    (&consume, &l2t),
                    &w_bar_t,
                    &mut l2_bar_t,
                    &mut consume_bar,
                )?;
            }
        }
        launch::gather_adjoint(
            gpu,
            folded,
            n,
            (alpha, beta),
            (begin, count),
            (&r_bar_t, &l2_bar_t),
            vector_bar,
            None,
        )?;
        tiles += 1;
    }
    if folded {
        launch::mirror(gpu, sigma(folded, parity), n_alpha, vector_bar)?;
    }
    if let Some((_, _, built)) = &f3_bars {
        let dm3 = built
            .as_ref()
            .map_or_else(|| part(&dm3, 0, n6), |d| part(d, 0, n6));
        launch::eri_adjoint(
            gpu,
            n,
            &dm3,
            (&fdm2_ca_bar, &fdm2_ac_bar),
            &consume_bar,
            eri_bar,
        )?;
    }
    Ok(tiles)
}

/// The adjoint of [`trans_rdm3`]'s dm3: with `dm3_bar`, `n⁶` in dm3's
/// layout, the bars of E = ⟨dm3̄, dm3⟩ on the bra into `bra_bar` and on the
/// ket into `ket_bar`, `n_α n_β` each, both overwritten, on `gpu`'s stream
/// with its BLAS. Returns the number of tiles. It does not synchronize.
///
/// The port of `cpp-final:src/nevpt2/rdm`'s bra/ket `rdms_adjoint` (its
/// README, "Between two vectors") at null f3 bars, the one call QD-NEVPT2
/// makes of it: f3ca and f3ac are read on a root's diagonal alone, whose
/// bars [`rdm3_adjoint`] takes. Per tile, R over the ket and L2 over the
/// bra are gathered by the two-hop gather, as [`rdm3_adjoint`] gathers
/// them; dm3's digest
/// `dm3 += L2 Rᵀ` transposes to two gemms, `L2̄ = dm3̄ R` and
/// `R̄ = dm3̄ᵀ L2`; and [`fb_ci_rdm3_gather_adjoint`](crate::fb_ci_rdm3_gather_adjoint)
/// adds R̄ onto `ket_bar` and L2̄ onto `bra_bar` in one pass over the
/// tile's own links, by fp64 atomics, so both bars' sums are in the
/// schedule's order, the same to roundoff from run to run.
/// dm3 is bilinear in (bra, ket), so each bar is dm3's derivative along
/// its vector contracted with `dm3_bar`; at one vector for both, their sum
/// is [`rdm3_adjoint`]'s `vector_bar` without the f3 bars, to roundoff.
/// No integrals are read. **There are no dm1 and dm2 bars**: dm2 and dm1
/// are dm3's traces over its last pair, `/ N`, and over its last two,
/// `/ N²`, between two states as of one, so a caller folds their bars into
/// `dm3_bar` along those traces.
///
/// **The tile is as wide as the scratch allows**, R, L2 and their bars,
/// [`rdm3_adjoint_scratch_len`]`(n, width, false)` doubles for a tile of
/// `width` determinants, the widest that fits, at most every determinant.
/// Any `N_α` and `N_β`.
///
/// `parity` is the bra's and the ket's, as their caller declares them for
/// [`trans_rdm3`]: one parity, even or odd, for both over one set for both
/// spins walks the triangle alone and mirrors both bars after the last tile
/// (the module's "Over the spin-swap triangle"); anything else walks every
/// determinant.
///
/// # Errors
/// `InvalidConfig` for a bra or a ket whose length is not `n_α n_β`;
/// `Unsupported` for a scratch under
/// [`rdm3_adjoint_scratch_len`]`(n, 1, false)`, a tile of one determinant;
/// both before anything is enqueued, the outputs untouched. Then the
/// failure of an enqueue, a launch or a gemm.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(eq!(dm3_bar.len(), alpha.n_orbitals().pow(6)), "dm3_bar is n⁶")]
#[debug_requires(
    eq!(bra_bar.len(), bra.len()) && eq!(ket_bar.len(), ket.len()),
    "bra_bar and ket_bar are the bra's and the ket's"
)]
pub fn trans_rdm3_adjoint(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    parity: (Parity, Parity),
    dm3_bar: &impl DeviceSlice<f64>,
    (bra_bar, ket_bar): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let n = alpha.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    for (what, v) in [("bra", bra.len()), ("ket", ket.len())] {
        if v != n_det {
            return Err(Error::config(format!(
                "trans_rdm3_adjoint: the {what} holds {v} doubles, but {n_alpha} × {n_beta} \
                 determinants are {n_det}"
            )));
        }
    }
    let per_det = rdm3_adjoint_scratch_len(n, 1, false);
    if scratch.len() < per_det {
        return Err(Error::unsupported(format!(
            "trans_rdm3_adjoint: a tile of one determinant over {n} orbitals needs {per_det} \
             doubles of scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    let folded = folds(alpha, beta, parity);
    let columns = walked(n_det, folded);
    // The widest tile the scratch holds, at most every column, and narrow
    // enough that n² · width fits the BLAS's i32, as in rdm3_adjoint.
    let width = (scratch.len() / per_det)
        .min(columns)
        .min(i32::MAX as usize / nn);
    let (mut r, mut rest) = split_at_mut(scratch, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, n4 * width);
    let (mut r_bar, mut l2_bar) = split_at_mut(&mut rest, nn * width);

    let stream = gpu.stream();
    stream.zero(bra_bar)?;
    stream.zero(ket_bar)?;
    let (bra_len, ket_len) = (bra_bar.len(), ket_bar.len());
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * n4);
        launch::gather_r_l2(
            gpu,
            folded,
            n,
            (alpha, beta),
            (begin, count),
            (bra, ket),
            &mut rt,
            &mut l2t,
        )?;
        stream.zero(&mut l2_bar_t)?;
        digest_adjoint(
            gpu,
            n,
            count,
            dm3_bar,
            (&l2t, &rt),
            &mut l2_bar_t,
            &mut r_bar_t,
        )?;
        launch::gather_adjoint(
            gpu,
            folded,
            n,
            (alpha, beta),
            (begin, count),
            (&r_bar_t, &l2_bar_t),
            &mut part_mut(ket_bar, 0, ket_len),
            Some(&mut part_mut(bra_bar, 0, bra_len)),
        )?;
        tiles += 1;
    }
    if folded {
        let sigma = sigma(folded, parity.0);
        launch::mirror(gpu, sigma, n_alpha, bra_bar)?;
        launch::mirror(gpu, sigma, n_alpha, ket_bar)?;
    }
    Ok(tiles)
}

/// The transpose of a digest `acc += L2 Bᵀ` over a tile of `count`
/// determinants, from the bar on `acc` (`n⁴ × n²` row-major, `rows` of
/// L2's): `L2̄ += acc̄ B` into `l2_bar` and `B̄ = acc̄ᵀ L2` into `b_bar`,
/// overwritten. L2 and its bar are `n⁴ × count` row-major and B and its
/// bar `n² × count`, the gather's layout.
fn digest_adjoint(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    acc_bar: &impl DeviceSlice<f64>,
    (l2, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    l2_bar: &mut impl DeviceSliceMut<f64>,
    b_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    // count is at most i32::MAX / n²: n² · count and every dimension fit
    // the BLAS's i32.
    let (nn32, n4_32, c32) = ((n * n) as i32, n.pow(4) as i32, count as i32);
    // Column-major, L2̄ is count × n⁴, B count × n² and acc̄ n² × n⁴.
    gpu.gemm(
        OP_N, OP_N, c32, n4_32, nn32, 1.0, b, c32, acc_bar, nn32, 1.0, l2_bar, c32,
    )?;
    gpu.gemm(
        OP_N, OP_T, c32, nn32, n4_32, 1.0, l2, c32, acc_bar, nn32, 0.0, b_bar, c32,
    )
}

/// The transpose of one order's [`consume_w`] over a tile of `count`
/// determinants, from `w_bar` in W's layout: per contracted x and free f,
/// `L2̄[p, q, x, f, K] += Σ_a consume[x, a, p, q] W̄[a, f, K]` into `l2_bar`
/// and `consumē[x, a, p, q] += Σ_K W̄[a, f, K] L2[p, q, x, f, K]` into
/// `consume_bar` (the ac order with L2's last two axes swapped), one gemm
/// each, as the forward's.
#[allow(
    clippy::too_many_arguments,
    reason = "the tile, the order, the forward's two operands and the three bars"
)]
fn consume_adjoint(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    ca: bool,
    (consume, l2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    w_bar: &impl DeviceSlice<f64>,
    l2_bar: &mut impl DeviceSliceMut<f64>,
    consume_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let nn = n * n;
    let nw = n * count;
    // As in consume_w.
    let (x_stride, f_stride) = if ca { (nw, count) } else { (count, nw) };
    let (a_stride, w_stride) = if ca { (count, nw) } else { (nw, count) };
    let (c32, n32, nn32) = (count as i32, n as i32, nn as i32);
    for f in 0..n {
        let wf = part(w_bar, f * w_stride, w_bar.len() - f * w_stride);
        for x in 0..n {
            let at = x * x_stride + f * f_stride;
            let b = part(consume, x * nn * n, nn * n);
            let mut l2_xf = part_mut(l2_bar, at, l2_bar.len() - at);
            gpu.gemm(
                OP_N,
                OP_T,
                c32,
                nn32,
                n32,
                1.0,
                &wf,
                a_stride as i32,
                &b,
                nn32,
                1.0,
                &mut l2_xf,
                nn32 * c32,
            )?;
            let a = part(l2, at, l2.len() - at);
            let mut bar_x = part_mut(consume_bar, x * nn * n, nn * n);
            gpu.gemm(
                OP_T,
                OP_N,
                nn32,
                n32,
                c32,
                1.0,
                &a,
                nn32 * c32,
                &wf,
                a_stride as i32,
                1.0,
                &mut bar_x,
                nn32,
            )?;
        }
    }
    Ok(())
}

/// One order's consume over a tile of `count` determinants into `w`,
/// `count n²` overwritten:
/// `W[a, f, K] = Σ_pqx consume[x, a, p, q] L2[p, q, x, f, K]` written
/// `(f, a)`-major with `ca`, and `Σ_pqx consume[x, a, p, q]
/// L2[p, q, f, x, K]` written `(a, f)`-major without. One gemm a contracted
/// x and free f, `k` the pair pq, x ascending into each `(·, f)` block: the
/// ca order's as one strided batch over f a contracted x, its blocks `n`
/// count apart; the ac order's blocks interleave, which a strided batch
/// over f, whose operands the wrapper holds apart, cannot write.
fn consume_w(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    ca: bool,
    consume: &impl DeviceSlice<f64>,
    l2: &impl DeviceSlice<f64>,
    w: &mut impl DeviceSliceMut<f64>,
) -> Status {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    let nn = n * n;
    let nw = n * count;
    // L2[p, q, x, f, K]'s offsets of x and f, and W's of a and f.
    let (x_stride, f_stride) = if ca { (nw, count) } else { (count, nw) };
    let (a_stride, w_stride) = if ca { (count, nw) } else { (nw, count) };
    // count is at most i32::MAX / n²: n² · count and every dimension fit
    // the BLAS's i32.
    let (c32, n32, nn32) = (count as i32, n as i32, nn as i32);
    if ca {
        // W's block of f is `nw` doubles from f nw, L2's x f slab `count`
        // from the x one: a batch over f, the consume's block of x for all.
        for x in 0..n {
            let at = x * x_stride;
            let a = part(l2, at, l2.len() - at);
            let b = part(consume, x * nn * n, nn * n);
            let beta = if x == 0 { 0.0 } else { 1.0 };
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                c32,
                n32,
                nn32,
                1.0,
                &a,
                nn32 * c32,
                f_stride as i64,
                &b,
                nn32,
                0,
                beta,
                w,
                a_stride as i32,
                w_stride as i64,
                n32,
            )?;
        }
        return Ok(());
    }
    for f in 0..n {
        let mut wf = part_mut(w, f * w_stride, w.len() - f * w_stride);
        for x in 0..n {
            let at = x * x_stride + f * f_stride;
            let a = part(l2, at, l2.len() - at);
            let b = part(consume, x * nn * n, nn * n);
            let beta = if x == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_N,
                OP_N,
                c32,
                n32,
                nn32,
                1.0,
                &a,
                nn32 * c32,
                &b,
                nn32,
                beta,
                &mut wf,
                a_stride as i32,
            )?;
        }
    }
    Ok(())
}
