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
//! **Over a restricted space** [`trans_rdm3`] alone is built: Φ and R gather
//! the extended space's rows from the space's vectors through its lookup,
//! L2 the extended space's rows from Φ through the extended space's, and
//! dm1 is the bra's D over the space's rows against the ket. Nothing folds
//! there.
//!
//! **Its adjoint**, [`trans_rdm3_adjoint`], gives dm3's bars on the bra and
//! on the ket apart, the build run backwards over the pair wedge: dm3's bar
//! once through [`fb_ci_rdm3_rebuild_adjoint`](crate::fb_ci_rdm3_rebuild_adjoint)
//! onto Out's and dm2's, dm2's through
//! [`fb_ci_rdm3_traced_dm2_adjoint`](crate::fb_ci_rdm3_traced_dm2_adjoint)
//! onto Out's and dm1's, and dm1's onto both vectors by
//! [`fb_ci_rdm3_dm1_adjoint`](crate::fb_ci_rdm3_dm1_adjoint); then per tile
//! L2's bar onto the bra and R's onto the ket by the two-hop gather over the
//! wedge's rows, [`fb_ci_rdm3_gather`](crate::fb_ci_rdm3_gather), and its
//! transpose, as [`rdm3_adjoint`] takes dm3's bar alone. With the f3 bars
//! [`rdm3_adjoint`] runs [`rdm3`]'s one-hop build backwards, two gemms a
//! tile and the one-hop gathers transposed, and [`trans_rdm3_f3_adjoint`]
//! runs [`trans_rdm3_f3`]'s so, onto the bra, the ket and the integrals.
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
//! way: their tiles walk the triangle's columns through the folded gathers,
//! every gemm transposes as it stands, and the transposed gathers over the
//! same columns at the same √2 leave g, the gradient of the triangle's sum. That is not the bar: the triangle's
//! sum equals the whole one on vectors of parity σ alone. Their bar is
//! invariant under σ S, S the swap of the two strings, and the two sums
//! agree along every direction of parity σ, so the bar is g's part of parity
//! σ, `(g + σ S g) / 2`, which [`fb_ci_rdm3_mirror`](crate::fb_ci_rdm3_mirror)
//! writes in place. The integrals' bar needs no mirror: the two sums agree
//! for every `(tu|vw)`.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::transpose;

use crate::launch::rdm as launch;
use crate::launch::rdm::{ONE_HOP_MAX_ORBITALS, wedge_rows};
use crate::strings::DeviceStringSet;
use fb_core::primitives::triangle_len;

/// A CI vector's parity under the swap of its α and β strings, `c(I_β, I_α) = ±c(I_α, I_β)`,
/// as the caller of [`rdm3`] and [`trans_rdm3`] declares it.
///
/// A state of even S is even and one of odd S odd, over one set for both spins; a vector of
/// neither, or one its caller cannot vouch for, is [`Parity::None`]. Nothing checks a declaration:
/// a wrong one is a wrong result, held by its caller's tests.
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
pub(super) fn folds(
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    parity: (Parity, Parity),
) -> bool {
    folded(parity)
        && alpha.n_electrons() == beta.n_electrons()
        && alpha.strings().len() == beta.strings().len()
        && alpha.replacements().len() == beta.replacements().len()
}

/// The columns a build walks, and the rows of its Φ and Φ̃, over `n_det`
/// determinants: every one, or folded over one set of `m` strings,
/// `n_det = m²`, the triangle's `m (m + 1) / 2`.
pub(super) fn walked(n_det: usize, folded: bool) -> usize {
    if folded {
        let m = n_det.isqrt();
        triangle_len(m)
    } else {
        n_det
    }
}

/// The doubles of the two sets' pair indices over `n` orbitals, `n²` an
/// entry a string, at a bound on either set's strings, `C(n, ⌊n/2⌋)`.
fn index_len(n: usize) -> usize {
    // C(n, i + 1) from C(n, i), each quotient exact; past a usize, which no
    // scratch holds, the most a usize counts.
    let strings = (0..n / 2)
        .try_fold(1_usize, |c, i| Some(c.checked_mul(n - i)? / (i + 1)))
        .unwrap_or(usize::MAX);
    (2 * n * n).saturating_mul(strings)
}

/// The doubles of scratch [`rdm3`] takes over `n` orbitals and `n_det` determinants of a
/// vector declared `parity`, at a tile of `width`.
///
/// They are Φ and Φ̃, `n²` a row each, a row a determinant, or with [`Parity::Even`] or
/// [`Parity::Odd`] a row of the triangle's `m (m + 1) / 2` over `n_det = m²`; the pair indices, `2
/// n² C(n, ⌊n/2⌋)`, Out, `3 n² P` over the pair wedge's `P = n² (n² + 1) / 2` rows, dm1, dm2 and
/// fdm2, `n² + 2 n⁴`; and the tile's B and L2, `3 n² + P` a column. A caller budgets
/// `rdm3_scratch_len(n, n_det, 1, parity)` at least, and `rdm3_scratch_len(n, n_det, n_det,
/// parity)` for one tile; [`trans_rdm3`] takes a tile at least as wide from it. A build that cannot
/// fold, a declared parity over two sets, takes [`Parity::None`]'s.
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
pub(super) fn trans_fixed(n: usize, n_det: usize, folded: bool) -> usize {
    n * n * walked(n_det, folded) + index_len(n) + n * n * wedge_rows(n)
}

/// The swap parity σ the one-hop kernels read a folded Φ or Φ̃ with, 1 or
/// −1, or 0 for a build that does not fold.
pub(super) fn sigma(folded: bool, parity: Parity) -> i32 {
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
    let nn = n * n;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "every caller's gather_phi holds n at most 16, and m is a set's strings, which StringSet::restricted holds under 2³¹"
    )]
    let (nn32, m32) = (nn as i32, m as i32);
    for a in 0..m {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "a is under m"
        )]
        let ai = a as i32;
        let row = triangle_len(a) * nn;
        let rows = part(phi, row, (a + 1) * nn);
        let own = part(ket, a * m, a + 1);
        let beta = if a == 0 { 0.0 } else { 1.0 };
        gpu.gemv(OP_N, nn32, ai + 1, 1.0, &rows, nn32, &own, beta, dm1)?;
        if a > 0 {
            // The mirrors c(b, a), b < a, as the 1 × a matrix at ld m.
            let mirrors = part(ket, a, (a - 1) * m + 1);
            gpu.gemm(
                OP_N,
                OP_T,
                nn32,
                1,
                ai,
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

/// Whether a bra and a ket declared `parity` fold, over one set for both
/// spins: one parity, even or odd, for both.
fn folded(parity: (Parity, Parity)) -> bool {
    parity.0 != Parity::None && parity.0 == parity.1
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

/// dm3 into `dm3`, f3ca into `f3ca` and f3ac into `f3ac`, each `n⁶` row-major, of the
/// full-layout unit vector `vector`, with the integrals `eri`; returns the number of tiles.
///
/// The vector is over `alpha` and `beta`, and the build runs on `gpu`'s stream with its BLAS (the
/// module's conventions), tiled over the determinants at the widest tile `scratch` holds: once
/// [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi),
/// [`fb_ci_rdm3_consume_eri`](crate::fb_ci_rdm3_consume_eri), Φ̃'s gemm and
/// [`fb_ci_rdm3_pair_index`](crate::fb_ci_rdm3_pair_index); per tile
/// [`fb_ci_rdm3_gather_b`](crate::fb_ci_rdm3_gather_b),
/// [`fb_ci_rdm3_gather_l2`](crate::fb_ci_rdm3_gather_l2) over the pair wedge and the gemm; then
/// dm1's gemv, [`fb_ci_rdm3_traced_dm2`](crate::fb_ci_rdm3_traced_dm2),
/// [`fb_ci_rdm3_rebuild`](crate::fb_ci_rdm3_rebuild) of dm3, and per order
/// [`fb_ci_rdm3_fdm2`](crate::fb_ci_rdm3_fdm2) and the rebuild of its f3. It does not synchronize.
///
/// `parity` is the vector's, as its caller declares it: [`Parity::Even`]
/// or [`Parity::Odd`] over one set for both spins walks the triangle alone
/// (the module's "Over the spin-swap triangle"), its tiles counting
/// triangle elements; anything else walks every determinant.
///
/// # Errors
/// `Unsupported` over a restricted space, whose tables `alpha` carries,
/// which [`trans_rdm3`] alone is built over;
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
#[expect(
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

/// `Unsupported` naming `what` when `alpha` carries a restricted space's
/// tables: over a space [`trans_rdm3`] alone is built, the f3s reaching
/// past its extended space's one more hole and electron, and no adjoint
/// built over one.
fn not_over_a_space(what: &str, alpha: &DeviceStringSet) -> Status {
    match alpha.dimensions() {
        Some([dim, _]) => Err(Error::unsupported(format!(
            "{what}: over a restricted space of {dim} determinants, which only trans_rdm3 is \
             built over"
        ))),
        None => Ok(()),
    }
}

/// [`rdm3`] between the bra and the ket of `vectors`, declared `parity`:
/// with the transition dm1 and dm2 of `outputs`' first, which then names a
/// transition, the ket's Φ̃ and R and the bra's Φ and L2, dm1 and dm2 into
/// the caller's and the ca order's fdm2 over dm3 as it stands; without, one
/// vector's, the bra, dm1 and dm2 in the scratch.
#[expect(
    clippy::type_complexity,
    reason = "the transition's dm1 and dm2 beside the three n⁶ outputs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the regions of one layout change owner through the build, so its order is its correctness"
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
    let what = if pair.is_some() {
        "trans_rdm3_f3"
    } else {
        "rdm3"
    };
    not_over_a_space(what, alpha)?;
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
    launch::gather_phi(gpu, folded, n, (alpha, beta), None, ket, &mut phi)?;
    // The consume's copy lives in Out's region until Φ̃ is written.
    let mut consume = part_mut(&mut out, 0, n4);
    launch::consume_eri(gpu, n, eri, &mut consume)?;
    // Φ's rows fit the gathers' i32, and n² at most 2⁸. Φ̃ᵀ = consumeᵀ Φᵀ,
    // column-major: Φ and Φ̃ are n² × columns and the consume n² × n²,
    // consume[x a, p q] at (x a) n² + p q.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "gather_phi's contracts: n is at most 16, so the wedge is 32 896 rows, and the determinants fit an i32"
    )]
    let (nn32, rows32, d32) = (nn as i32, rows as i32, columns as i32);
    gpu.gemm(
        OP_T, OP_N, nn32, d32, nn32, 1.0, &consume, nn32, &phi, nn32, 0.0, &mut tilde, nn32,
    )?;
    if transition {
        launch::gather_phi(gpu, folded, n, (alpha, beta), None, bra, &mut phi)?;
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
            None,
            (begin, count),
            (ket, &tilde),
            &mut bt,
        )?;
        launch::gather_l2(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            None,
            (begin, count),
            (&alpha_index, &beta_index),
            &phi,
            &mut l2t,
        )?;
        // count is at most i32::MAX, and 3 n² and P at most 768 and 32 896.
        // Out[x, w] += Σ_K B[K, x] L2[K, w] over the wedge's rows w:
        // column-major, Out is 3 n² × P, B 3 n² × count and L2 P × count.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_l2's contract on the columns' end"
        )]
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

/// [`trans_rdm3`] with f3ca and f3ac, the transition 4-RDM contracted with the integrals
/// `eri` as [`rdm3`] contracts one vector's.
///
/// dm1 into `dm1` (`n²`), dm2 into `dm2` (`n⁴`), and dm3, f3ca and f3ac into `dm3`, `f3ca` and
/// `f3ac` (`n⁶`), each row-major, between the full-layout unit vectors `bra` and `ket` over `alpha`
/// and `beta`, on `gpu`'s stream with its BLAS:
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
/// `Unsupported` over a restricted space, whose tables `alpha` carries,
/// which [`trans_rdm3`] alone is built over;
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
#[expect(
    clippy::too_many_arguments,
    reason = "the two sets, the vectors and their parities, the integrals, the five outputs and \
              the scratch"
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

/// The transition dm1 into `dm1` (`n²`), dm2 into `dm2` (`n⁴`) and dm3 into `dm3` (`n⁶`),
/// each row-major, between the full-layout unit vectors `bra` and `ket`; returns the tiles.
///
/// The vectors are over `alpha` and `beta`, and the build runs on `gpu`'s stream with its BLAS (the
/// module's conventions), tiled over the determinants at the widest tile of `n² + P` doubles a
/// determinant that `scratch` holds past its fixed regions: once
/// [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi) of the bra and
/// [`fb_ci_rdm3_pair_index`](crate::fb_ci_rdm3_pair_index); per tile
/// [`fb_ci_rdm3_gather_b`](crate::fb_ci_rdm3_gather_b)'s R of the ket,
/// [`fb_ci_rdm3_gather_l2`](crate::fb_ci_rdm3_gather_l2) over the pair wedge and dm3's gemm; then
/// dm1's gemv over the bra's Φ, [`fb_ci_rdm3_traced_dm2`](crate::fb_ci_rdm3_traced_dm2) and
/// [`fb_ci_rdm3_rebuild`](crate::fb_ci_rdm3_rebuild). Returns the number of tiles. It does not
/// synchronize.
///
/// Over a restricted space, whose tables `alpha` carries
/// ([`DeviceStringSet::upload_space`]), the vectors are the space's, in its
/// block order, and Φ, R and L2 run over the **extended space**'s rows
/// (`docs/rasscf.md`, "The space"): ⟨I|E_pq E_rs E_tu|J⟩ is a sum over
/// the K one hop from the ket and the J one hop from the bra, each in the
/// extended space, so its rows miss no term. dm1 is
/// [`fb_ci_rdm_gather_d`](crate::fb_ci_rdm_gather_d)'s D of the bra over
/// the space's rows against the ket, a chunk at a time in the tile's room,
/// as [`trans_rdm1`](super::trans_rdm1) takes it; the rest is unchanged, and
/// `n_det` of [`rdm3_scratch_len`] and [`trans_rdm3_counts`] is the extended
/// space's dimension. A copy with no space's tables takes the plain path,
/// unchanged.
///
/// # Errors
/// `InvalidConfig` for a bra or a ket whose length is not `n_α n_β`, or
/// over a restricted space its dimension;
/// `Unsupported` for more than 16 orbitals, the one-hop kernels' bound, and
/// for a scratch that holds its fixed regions and no tile of one
/// determinant, which [`rdm3_scratch_len`]`(n, n_det, 1, parity)` does; each
/// before anything is enqueued, the outputs untouched. Then the failure of
/// an enqueue, a launch, a gemm or the gemv.
///
/// `parity` is the bra's and the ket's, as their caller declares them:
/// one parity, even or odd, for both over one set for both spins walks the
/// triangle alone (the module's "Over the spin-swap triangle"); anything
/// else walks every determinant, opposite parities among them, whose
/// transition RDMs come out zero. Over a restricted space nothing folds.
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
#[expect(
    clippy::too_many_lines,
    reason = "the regions of one layout, then dm1 to dm3 over the same Φ, a restricted space's arm in each"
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
    let n = alpha.n_orbitals();
    let (nn, rows) = (n * n, wedge_rows(n));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    // The vectors' rows and Φ's: every determinant, or over a restricted
    // space the space's and the extended space's.
    let space = alpha.dimensions();
    let [n_vec, n_det] = space.unwrap_or([n_alpha * n_beta; 2]);
    for (what, v) in [("bra", bra.len()), ("ket", ket.len())] {
        if v != n_vec {
            let over = match space {
                Some(_) => "the restricted space's".to_owned(),
                None => format!("{n_alpha} × {n_beta}"),
            };
            return Err(Error::config(format!(
                "trans_rdm3: the {what} holds {v} doubles, but {over} determinants are {n_vec}"
            )));
        }
    }
    if n > ONE_HOP_MAX_ORBITALS {
        return Err(Error::unsupported(format!(
            "trans_rdm3: {n} orbitals, past the one-hop kernels' {ONE_HOP_MAX_ORBITALS}"
        )));
    }
    let folded = space.is_none() && folds(alpha, beta, parity);
    let columns = walked(n_det, folded);
    let sigma = sigma(folded, parity.0);
    let fixed = trans_fixed(n, n_det, folded);
    // Over a space Φ and R gather the extended space's rows from the
    // space's vectors, and L2 the extended space's rows from Φ.
    let (from_vector, from_phi) = match space {
        Some(_) => (Some((1, 0)), Some((1, 1))),
        None => (None, None),
    };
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
    launch::gather_phi(gpu, folded, n, (alpha, beta), from_vector, bra, &mut phi)?;
    launch::pair_index(gpu, n, alpha, &mut alpha_index)?;
    if !folded {
        launch::pair_index(gpu, n, beta, &mut beta_index)?;
    }
    let beta_index = if folded {
        part(&alpha_index, 0, nn * n_beta)
    } else {
        part(&beta_index, 0, nn * n_beta)
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "pair_index's contract: n is at most 16, so the wedge is 32 896 rows"
    )]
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
            from_vector,
            (begin, count),
            (ket, &phi),
            &mut rt,
        )?;
        launch::gather_l2(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            from_phi,
            (begin, count),
            (&alpha_index, &beta_index),
            &phi,
            &mut l2t,
        )?;
        // Out[tu, w] += Σ_K R[K, tu] L2[K, w], column-major as in rdm3.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_l2's contract on the columns' end"
        )]
        let c32 = count as i32;
        gpu.gemm(
            OP_N, OP_T, nn32, rows32, c32, 1.0, &rt, nn32, &l2t, rows32, 1.0, &mut out, nn32,
        )?;
        tiles += 1;
    }
    // dm1[pq] = Σ_K ⟨I|E_pq|K⟩ ket[K] over the bra's Φ, dm2 traced from
    // Out's dm3, and dm3 rebuilt from Out with dm2. Over a space Φ's rows
    // are the extended space's, so dm1 takes the bra's D over the space's
    // rows against the ket, a chunk at a time in the tile's room, at least
    // one row's n² + P.
    if space.is_some() {
        gpu.stream().zero(dm1)?;
        let chunk = (rest.len() / nn).min(n_vec);
        let sets = (alpha, beta);
        super::add_gamma(
            gpu,
            sets,
            false,
            (n_vec, chunk),
            1.0,
            (bra, ket),
            &mut rest,
            dm1,
        )?;
    } else if folded {
        folded_dm1(gpu, (n, n_alpha, sigma), &phi, ket, dm1)?;
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_phi's contract holds the determinants within an i32, and Space::new a dimension under 2³¹"
        )]
        let d32 = n_det as i32;
        gpu.gemv(OP_N, nn32, d32, 1.0, &phi, nn32, ket, 0.0, dm1)?;
    }
    let electrons = alpha.n_electrons() + beta.n_electrons();
    launch::traced_dm2(gpu, n, (electrons, 1), &out, &*dm1, dm2)?;
    launch::rebuild(gpu, n, (1, 0), &out, &*dm2, dm3)?;
    Ok(tiles)
}

/// The doubles of scratch [`rdm3_adjoint`] takes over `n` orbitals and `n_det` determinants
/// of a vector declared `parity`, at a tile of `width`, with the f3 bars (`f3`) or without.
///
/// With them: the consume's `(tu|vw)` copy and its bar, the two fdm2 bars and dm2's, `n⁴` each, and
/// dm1's, `n²`; dm3's whole bar, `n⁶`, holding dm3 summed again over the pair wedge once Out's bar
/// is formed (unread when the caller gives the built dm3); Out's bar over the wedge's `P = n² (n² +
/// 1) / 2` rows, `3 n² P`, holding the resummed dm3 rebuilt after the last tile; Φ, Φ̃ and their
/// bars, `n²` a row each, a row a determinant or, folded, a triangle element, as in
/// [`rdm3_scratch_len`]; the pair indices, `2 n² C(n, ⌊n/2⌋)`; and the tile's B, L2 and their bars,
/// `6 n² + 2 P` a column. Without them, Out's bar over dm3 alone, `n² P`, dm2's and dm1's bars, and
/// the two-hop R, L2 and their bars over the wedge, `2 n² + 2 P` a column. A caller budgets
/// `rdm3_adjoint_scratch_len(n, n_det, 1, parity, f3)` at least, and `rdm3_adjoint_scratch_len(n,
/// n_det, n_det, parity, f3)` for one tile; [`trans_rdm3_adjoint`] takes `f3` false's and
/// [`trans_rdm3_f3_adjoint`] `f3` true's. A call that cannot fold, a declared parity over two sets,
/// takes [`Parity::None`]'s.
///
/// ```
/// use fb_ci::rdm::{Parity, rdm3_adjoint_scratch_len};
///
/// // CAS(12,12)'s 924² determinants: folded, Φ, Φ̃ and their bars hold
/// // 924 · 925 / 2 rows of 144 doubles each, not 924².
/// let full = rdm3_adjoint_scratch_len(12, 924 * 924, 0, Parity::None, true);
/// let folded = rdm3_adjoint_scratch_len(12, 924 * 924, 0, Parity::Even, true);
/// assert_eq!(full - folded, 4 * 144 * (924 * 924 - 924 * 925 / 2));
/// // Without the f3 bars there is no Φ: the parity takes nothing.
/// let none = rdm3_adjoint_scratch_len(12, 924 * 924, 0, Parity::None, false);
/// assert_eq!(rdm3_adjoint_scratch_len(12, 924 * 924, 0, Parity::Even, false), none);
/// ```
#[debug_requires(
    parity == Parity::None || n_det.isqrt().pow(2) == n_det,
    "a declared parity is over one set for both spins, m² determinants"
)]
#[must_use]
pub fn rdm3_adjoint_scratch_len(
    n: usize,
    n_det: usize,
    width: usize,
    parity: Parity,
    f3: bool,
) -> usize {
    let (nn, n4, rows) = (n * n, n.pow(4), wedge_rows(n));
    if f3 {
        let phi = walked(n_det, parity != Parity::None);
        5 * n4
            + nn
            + n.pow(6)
            + 3 * nn * rows
            + 4 * nn * phi
            + index_len(n)
            + width * (6 * nn + 2 * rows)
    } else {
        nn * rows + n4 + nn + width * (2 * nn + 2 * rows)
    }
}

/// The adjoint of [`rdm3`]: the bars of E = ⟨dm3̄, dm3⟩ + ⟨f3cā, f3ca⟩ + ⟨f3ac̄, f3ac⟩ on the
/// vector and on `(tu|vw)`; returns the number of tiles.
///
/// With `dm3_bar` and, when given, the f3 bars `(f3ca_bar, f3ac_bar, built)`, each `n⁶` in its
/// tensor's layout, the bars go on the vector into `vector_bar`, `n_α n_β`, and on `(tu|vw)` into
/// `eri_bar`, `n⁴` in `eri`'s layout, both overwritten, on `gpu`'s stream with its BLAS. It does
/// not synchronize.
///
/// **With the f3 bars, the one-hop build run backwards** (the port of
/// milestone 78's `experimental/rdm3_digests`, its `adjoint_combined.md`'s
/// levers 2 and 3), over the pair wedge's rows `(pq) ≥ (rs)`. Once, first,
/// the rebuilds and fdm2 are transposed, since they ran last:
/// [`fb_ci_rdm3_rebuild_adjoint`](crate::fb_ci_rdm3_rebuild_adjoint) takes
/// each f3 bar onto its rows of Out's bar, `3 n² × P`, and its fdm2's bar,
/// [`fb_ci_rdm3_fdm2_adjoint`](crate::fb_ci_rdm3_fdm2_adjoint) adds the
/// fdm2 bars to `dm3_bar`, the rebuild's transpose takes that onto dm3's
/// rows and dm2's bar, and
/// [`fb_ci_rdm3_traced_dm2_adjoint`](crate::fb_ci_rdm3_traced_dm2_adjoint)
/// dm2's onto dm3's rows and dm1's, which
/// [`fb_ci_rdm3_dm1_adjoint`](crate::fb_ci_rdm3_dm1_adjoint) adds onto
/// `vector_bar`. Then Φ, Φ̃ and the pair indices, as [`rdm3`] builds them.
/// Per tile of determinants K, B = [R | W_ca | W_ac] and L2 by one hop, as
/// [`rdm3`] gathers them, and two gemms, `B̄ = Out̄ L2` and `L2̄ = Out̄ᵀ B`;
/// [`fb_ci_rdm3_gather_b_adjoint`](crate::fb_ci_rdm3_gather_b_adjoint) adds
/// B̄ onto `vector_bar` and Φ̃'s bar, and
/// [`fb_ci_rdm3_gather_l2_adjoint`](crate::fb_ci_rdm3_gather_l2_adjoint)
/// L2̄ onto Φ's, by fp64 atomics, so the sums are in the schedule's order,
/// the same to roundoff from run to run. After the last tile, Φ̃'s gemm
/// transposes to two, onto Φ's bar and the consume's, and
/// [`fb_ci_rdm3_gather_phi_adjoint`](crate::fb_ci_rdm3_gather_phi_adjoint)
/// adds Φ's bar onto `vector_bar`;
/// [`fb_ci_rdm3_eri_adjoint`](crate::fb_ci_rdm3_eri_adjoint) writes
/// `eri_bar` from the fdm2 bars and the consume's, over the vector's dm3:
/// `built`, the dm3 [`rdm3`] built of this vector, when the caller holds
/// it, and otherwise dm3 summed again over the tiles, one more
/// `n² × P × width` gemm a tile, a seventh of the tile's gemm work, and
/// rebuilt as [`rdm3`] rebuilds it. The two differ by roundoff alone, the
/// tiles' widths.
///
/// **`eri_bar` is by each stored element, with no symmetry imposed**: the
/// build reads `(tu|vw)` whole, through the consume's copy, so a caller
/// whose integrals carry the eightfold symmetry folds the bar itself.
/// **Without the f3 bars** only dm3's transposes run, by
/// [`trans_rdm3_adjoint`]'s build backwards at one vector for both, which
/// needs no Φ: `eri` is not read, and `eri_bar` is written zero, since dm3
/// does not read the integrals.
///
/// **The tile is as wide as the scratch allows**, as for [`rdm3`]:
/// [`rdm3_adjoint_scratch_len`]`(n, n_det, width, parity, f3)` doubles for a
/// tile of `width` determinants, the widest that fits, at most every
/// determinant. Any `N_α` and `N_β`: the adjoint is spin-summed as the build
/// is.
///
/// `parity` is the vector's, as its caller declares it for [`rdm3`]:
/// [`Parity::Even`] or [`Parity::Odd`] over one set for both spins walks
/// the triangle alone and mirrors `vector_bar` after the last tile (the
/// module's "Over the spin-swap triangle"), its tiles counting triangle
/// elements; anything else walks every determinant. A wrong declaration is a
/// wrong bar.
///
/// # Errors
/// `Unsupported` over a restricted space, whose tables `alpha` carries,
/// which [`trans_rdm3`] alone is built over;
/// `InvalidConfig` for a vector whose length is not `n_α n_β`;
/// `Unsupported` for more than 16 orbitals, the one-hop kernels' bound,
/// and for a scratch under
/// [`rdm3_adjoint_scratch_len`]`(n, n_α n_β, 1, parity, f3)`, a tile of one
/// determinant; each before anything is enqueued, the outputs untouched.
/// Then the failure of an enqueue, a launch or a gemm.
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
#[expect(
    clippy::too_many_arguments,
    reason = "the two sets, the vector and its parity, the integrals, the three bars, the two \
              outputs and the scratch"
)]
#[expect(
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
    let n = alpha.n_orbitals();
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    let f3 = f3_bars.is_some();
    not_over_a_space("rdm3_adjoint", alpha)?;
    if vector.len() != n_det {
        return Err(Error::config(format!(
            "rdm3_adjoint: the vector holds {} doubles, but {n_alpha} × {n_beta} determinants \
             are {n_det}",
            vector.len()
        )));
    }
    if f3 && n > ONE_HOP_MAX_ORBITALS {
        return Err(Error::unsupported(format!(
            "rdm3_adjoint: {n} orbitals, past the one-hop kernels' {ONE_HOP_MAX_ORBITALS}"
        )));
    }
    let folded = folds(alpha, beta, (parity, parity));
    let walks = if folded { parity } else { Parity::None };
    let least = rdm3_adjoint_scratch_len(n, n_det, 1, walks, f3);
    if scratch.len() < least {
        return Err(Error::unsupported(format!(
            "rdm3_adjoint: a tile of one determinant over {n} orbitals and {n_det} determinants \
             needs {least} doubles of scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    let sigma = sigma(folded, parity);
    let stream = gpu.stream();
    let Some((ca_bar, ac_bar, built)) = f3_bars else {
        stream.zero(eri_bar)?;
        let len = vector_bar.len();
        return two_hop_adjoint(
            gpu,
            (alpha, beta),
            ((vector, vector), (folded, sigma)),
            dm3_bar,
            (&mut part_mut(vector_bar, 0, len), None),
            scratch,
        );
    };
    let len = vector_bar.len();
    one_hop_adjoint(
        gpu,
        (alpha, beta),
        ((vector, vector), (folded, sigma)),
        eri,
        (dm3_bar, (ca_bar, ac_bar, built)),
        (&mut part_mut(vector_bar, 0, len), None),
        eri_bar,
        scratch,
    )
}

/// The adjoint of [`trans_rdm3_f3`]: the bars of E = ⟨dm3̄, dm3⟩ + ⟨f3cā, f3ca⟩ + ⟨f3ac̄, f3ac⟩
/// on the bra, the ket and `(tu|vw)`; returns the number of tiles.
///
/// With `dm3_bar` and the f3 bars `(f3ca_bar, f3ac_bar, built)`, each `n⁶` in its tensor's layout,
/// the bars go on the bra into `bra_bar` and on the ket into `ket_bar`, `n_α n_β` each, and on
/// `(tu|vw)` into `eri_bar`, `n⁴` in `eri`'s layout, all three overwritten, on `gpu`'s stream with
/// its BLAS. It does not synchronize.
///
/// It is [`rdm3_adjoint`]'s one-hop build backwards with the ket's Φ̃, R
/// and W and the bra's Φ and L2, as [`trans_rdm3_f3`] builds them:
/// [`fb_ci_rdm3_gather_b_adjoint`](crate::fb_ci_rdm3_gather_b_adjoint)
/// adds B̄ onto `ket_bar` and Φ̃'s bar, and
/// [`fb_ci_rdm3_gather_l2_adjoint`](crate::fb_ci_rdm3_gather_l2_adjoint)
/// L2̄ onto the bra's Φ's bar, which
/// [`fb_ci_rdm3_gather_phi_adjoint`](crate::fb_ci_rdm3_gather_phi_adjoint)
/// adds onto `bra_bar`; then the ket's Φ, gathered again in Φ̃'s region,
/// takes Φ̃'s gemm backwards onto its own bar and the consume's, and dm1 =
/// ⟨I|E_pq|J⟩'s bar goes onto each vector by
/// [`fb_ci_rdm3_dm1_adjoint`](crate::fb_ci_rdm3_dm1_adjoint), as in
/// [`trans_rdm3_adjoint`]. The ca order's fdm2 reads the transition dm3 as
/// it stands, `Σ_abc (ba|lc) dm3[i, j, k, c, b, a]`, so its two transposes
/// are gemms, onto dm3's bar through the integrals transposed as an
/// `n² × n²` matrix by a geam and onto `eri_bar` through dm3 and a
/// transpose; the ac order's are
/// [`fb_ci_rdm3_fdm2_adjoint`](crate::fb_ci_rdm3_fdm2_adjoint) and
/// [`fb_ci_rdm3_eri_adjoint`](crate::fb_ci_rdm3_eri_adjoint), as in
/// [`rdm3_adjoint`]. `built` is the dm3 [`trans_rdm3_f3`] built of
/// this pair, and without it dm3 is summed again over the tiles, as in
/// [`rdm3_adjoint`]. The function is bilinear in (bra, ket) and linear in
/// `(tu|vw)`, so each bar is its derivative along its argument contracted
/// with the three bars; at one vector for both, `bra_bar + ket_bar` is
/// [`rdm3_adjoint`]'s `vector_bar`. `eri_bar` is by each stored element,
/// with no symmetry imposed.
///
/// Its scratch is [`rdm3_adjoint`]'s with the f3 bars,
/// [`rdm3_adjoint_scratch_len`]`(n, n_det, width, parity, true)` for a tile
/// of `width`, the widest that fits, at most every determinant. Any `N_α`
/// and `N_β`.
///
/// `parity` is the bra's and the ket's, as their caller declares them for
/// [`trans_rdm3_f3`]: one parity, even or odd, for both over one set for
/// both spins walks the triangle alone and mirrors both bars after the last
/// tile (the module's "Over the spin-swap triangle"); anything else walks
/// every determinant.
///
/// # Errors
/// `Unsupported` over a restricted space, whose tables `alpha` carries,
/// which [`trans_rdm3`] alone is built over;
/// `InvalidConfig` for a bra or a ket whose length is not `n_α n_β`;
/// `Unsupported` for more than 16 orbitals, the one-hop kernels' bound, and
/// for a scratch under
/// [`rdm3_adjoint_scratch_len`]`(n, n_α n_β, 1, parity, true)`, a tile of
/// one determinant; each before anything is enqueued, the outputs
/// untouched. Then the failure of an enqueue, a launch, a gemm or a geam.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    eq!(eri.len(), alpha.n_orbitals().pow(4)) && eq!(eri_bar.len(), alpha.n_orbitals().pow(4)),
    "eri and eri_bar are n⁴"
)]
#[debug_requires(
    eq!(dm3_bar.len(), alpha.n_orbitals().pow(6))
        && eq!(f3_bars.0.len(), alpha.n_orbitals().pow(6))
        && eq!(f3_bars.1.len(), alpha.n_orbitals().pow(6))
        && f3_bars.2.as_ref().is_none_or(|d| d.len() == alpha.n_orbitals().pow(6)),
    "the three bars and the built dm3 are n⁶"
)]
#[debug_requires(
    eq!(bra_bar.len(), bra.len()) && eq!(ket_bar.len(), ket.len()),
    "bra_bar and ket_bar are the bra's and the ket's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the two sets, the vectors and their parities, the integrals, the three bars, the \
              three outputs and the scratch"
)]
pub fn trans_rdm3_f3_adjoint(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    parity: (Parity, Parity),
    eri: &impl DeviceSlice<f64>,
    dm3_bar: &impl DeviceSlice<f64>,
    f3_bars: (Part<'_, f64>, Part<'_, f64>, Option<Part<'_, f64>>),
    (bra_bar, ket_bar): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    eri_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let n = alpha.n_orbitals();
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    not_over_a_space("trans_rdm3_f3_adjoint", alpha)?;
    for (what, v) in [("bra", bra.len()), ("ket", ket.len())] {
        if v != n_det {
            return Err(Error::config(format!(
                "trans_rdm3_f3_adjoint: the {what} holds {v} doubles, but {n_alpha} × {n_beta} \
                 determinants are {n_det}"
            )));
        }
    }
    if n > ONE_HOP_MAX_ORBITALS {
        return Err(Error::unsupported(format!(
            "trans_rdm3_f3_adjoint: {n} orbitals, past the one-hop kernels' \
             {ONE_HOP_MAX_ORBITALS}"
        )));
    }
    let folded = folds(alpha, beta, parity);
    let walks = if folded { parity.0 } else { Parity::None };
    let least = rdm3_adjoint_scratch_len(n, n_det, 1, walks, true);
    if scratch.len() < least {
        return Err(Error::unsupported(format!(
            "trans_rdm3_f3_adjoint: a tile of one determinant over {n} orbitals and {n_det} \
             determinants needs {least} doubles of scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    let (bra_len, ket_len) = (bra_bar.len(), ket_bar.len());
    one_hop_adjoint(
        gpu,
        (alpha, beta),
        ((bra, ket), (folded, sigma(folded, parity.0))),
        eri,
        (dm3_bar, f3_bars),
        (
            &mut part_mut(ket_bar, 0, ket_len),
            Some(&mut part_mut(bra_bar, 0, bra_len)),
        ),
        eri_bar,
        scratch,
    )
}

/// The one-hop build run backwards, [`rdm3_adjoint`]'s with the f3 bars and
/// [`trans_rdm3_f3_adjoint`]'s whole: the ket's Φ̃, R and W and the bra's Φ
/// and L2, B̄ onto `ket_bar` and L2̄ onto the bra's Φ's bar, which goes onto
/// `bra_bar` or, when there is none, onto `ket_bar` with the ket's own;
/// each bar zeroed first and, with `folded`, mirrored at swap parity
/// `sigma` after the last tile. With `bra_bar` the ca order's fdm2 is the
/// transition's, which reads dm3 as it stands.
#[expect(
    clippy::too_many_arguments,
    reason = "the two sets, the vectors with their fold, the integrals, the bars, the vectors' \
              bars, the integrals' and the scratch"
)]
#[expect(
    clippy::type_complexity,
    reason = "the vectors with their fold, the bars with the built dm3, and the ket's bar with \
              the bra's"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the build backwards, region by region, in the order it ran"
)]
fn one_hop_adjoint<'y>(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    ((bra, ket), (folded, sigma)): (
        (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (bool, i32),
    ),
    eri: &impl DeviceSlice<f64>,
    (dm3_bar, (ca_bar, ac_bar, built)): (
        &impl DeviceSlice<f64>,
        (Part<'_, f64>, Part<'_, f64>, Option<Part<'_, f64>>),
    ),
    (ket_bar, mut bra_bar): (&mut PartMut<'y, f64>, Option<&mut PartMut<'y, f64>>),
    eri_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let n = alpha.n_orbitals();
    let (nn, n4, n6, rows) = (n * n, n.pow(4), n.pow(6), wedge_rows(n));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    let transition = bra_bar.is_some();
    let walks = if folded { Parity::Even } else { Parity::None };
    let fixed = rdm3_adjoint_scratch_len(n, n_det, 0, walks, true);
    let per_det = rdm3_adjoint_scratch_len(n, n_det, 1, walks, true) - fixed;
    let columns = walked(n_det, folded);
    // The widest tile the scratch holds, at most every column, and narrow
    // enough that n² · width fits the BLAS's i32.
    let width = ((scratch.len() - fixed) / per_det)
        .min(columns)
        .min(i32::MAX as usize / nn);
    let (mut consume, mut rest) = split_at_mut(scratch, n4);
    let (mut consume_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ca_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut fdm2_ac_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm1_bar, mut rest) = split_at_mut(&mut rest, nn);
    let (mut dm3_whole_bar, mut rest) = split_at_mut(&mut rest, n6);
    let (mut out_bar, mut rest) = split_at_mut(&mut rest, 3 * nn * rows);
    let (mut phi, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut tilde, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut phi_bar, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut tilde_bar, mut rest) = split_at_mut(&mut rest, nn * columns);
    let (mut index, mut rest) = split_at_mut(&mut rest, index_len(n));
    let (mut b, mut rest) = split_at_mut(&mut rest, 3 * nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, rows * width);
    let (mut b_bar, mut l2_bar) = split_at_mut(&mut rest, 3 * nn * width);
    let (mut alpha_index, mut beta_index) = split_at_mut(&mut index, nn * n_alpha);
    let electrons = alpha.n_electrons() + beta.n_electrons();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "rebuild_adjoint's and dm1_adjoint's contracts, before the first use: n is at most 16, so n³ is 4 096 and the wedge 32 896 rows, and the determinants fit an i32"
    )]
    let (n32, nn32, n3_32, rows32, d32) = (
        n as i32,
        nn as i32,
        n.pow(3) as i32,
        rows as i32,
        columns as i32,
    );

    let stream = gpu.stream();
    stream.zero(ket_bar)?;
    if let Some(bra_bar) = bra_bar.as_mut() {
        stream.zero(&mut **bra_bar)?;
    }
    // The build's last steps, transposed first: each f3's rebuild onto its
    // rows of Out's bar and its fdm2's bar, the fdm2s onto dm3's whole bar,
    // dm3's rebuild onto Out's and dm2's, and dm2's trace onto Out's and
    // dm1's, which goes onto the vectors through dm1 = ⟨bra|E_pq|ket⟩.
    launch::rebuild_adjoint(gpu, n, (3, 1), &ca_bar, &mut out_bar, &mut fdm2_ca_bar)?;
    launch::rebuild_adjoint(gpu, n, (3, 2), &ac_bar, &mut out_bar, &mut fdm2_ac_bar)?;
    if transition {
        // The kernel takes the ac order beside a zero ca bar, the consume's
        // bar's region, which Φ̃'s transpose overwrites. The transition's ca
        // fdm2[ijk, l] = Σ_abc (ba|lc) dm3[ijk, cba] transposes to
        // dm3̄[ijk, cba] += Σ_l fdm2_cā[ijk, l] E[l, cba], E[lc, ba] = (ba|lc)
        // the integrals transposed as an n² × n² matrix, in the consume's
        // region until its copy: column-major, dm3̄ is n³ × n³, E n³ × n and
        // the bar n × n³.
        stream.zero(&mut consume_bar)?;
        launch::fdm2_adjoint(
            gpu,
            n,
            eri,
            (&consume_bar, &fdm2_ac_bar),
            dm3_bar,
            &mut dm3_whole_bar,
        )?;
        transpose(gpu, (nn, nn, 1), eri, &mut consume)?;
        gpu.gemm(
            OP_N,
            OP_N,
            n3_32,
            n3_32,
            n32,
            1.0,
            &consume,
            n3_32,
            &fdm2_ca_bar,
            n32,
            1.0,
            &mut dm3_whole_bar,
            n3_32,
        )?;
    } else {
        launch::fdm2_adjoint(
            gpu,
            n,
            eri,
            (&fdm2_ca_bar, &fdm2_ac_bar),
            dm3_bar,
            &mut dm3_whole_bar,
        )?;
    }
    launch::rebuild_adjoint(gpu, n, (3, 0), &dm3_whole_bar, &mut out_bar, &mut dm2_bar)?;
    launch::traced_dm2_adjoint(gpu, n, (electrons, 3), &dm2_bar, &mut out_bar, &mut dm1_bar)?;
    // dm1's bar is Σ dm1̄[pq] E_pq ket on the bra and, transposed,
    // Σ dm1̄[pq] E_qp bra on the ket.
    match bra_bar.as_mut() {
        Some(bra_bar) => {
            launch::dm1_adjoint(gpu, false, n, (alpha, beta), &dm1_bar, ket, &mut **bra_bar)?;
        }
        None => launch::dm1_adjoint(gpu, false, n, (alpha, beta), &dm1_bar, ket, ket_bar)?,
    }
    launch::dm1_adjoint(gpu, true, n, (alpha, beta), &dm1_bar, bra, ket_bar)?;
    // dm3 summed again over the wedge, where the caller holds none, in
    // dm3's whole bar's region, which dm3's rebuild has read.
    let resum = built.is_none();
    let mut packed = part_mut(&mut dm3_whole_bar, 0, nn * rows);
    if resum {
        stream.zero(&mut packed)?;
    }
    // Φ̃ = Φ consumeᵀ of the ket, then the bra's Φ over the ket's, and the
    // pair indices, as the build makes them.
    launch::gather_phi(gpu, folded, n, (alpha, beta), None, ket, &mut phi)?;
    launch::consume_eri(gpu, n, eri, &mut consume)?;
    gpu.gemm(
        OP_T, OP_N, nn32, d32, nn32, 1.0, &consume, nn32, &phi, nn32, 0.0, &mut tilde, nn32,
    )?;
    if transition {
        launch::gather_phi(gpu, folded, n, (alpha, beta), None, bra, &mut phi)?;
    }
    launch::pair_index(gpu, n, alpha, &mut alpha_index)?;
    if !folded {
        launch::pair_index(gpu, n, beta, &mut beta_index)?;
    }
    let beta_index = if folded {
        part(&alpha_index, 0, nn * n_beta)
    } else {
        part(&beta_index, 0, nn * n_beta)
    };
    stream.zero(&mut phi_bar)?;
    stream.zero(&mut tilde_bar)?;
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let mut bt = part_mut(&mut b, 0, count * 3 * nn);
        let mut l2t = part_mut(&mut l2, 0, count * rows);
        let mut b_bar_t = part_mut(&mut b_bar, 0, count * 3 * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * rows);
        let tile = (begin, count);
        launch::gather_b(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            None,
            tile,
            (ket, &tilde),
            &mut bt,
        )?;
        launch::gather_l2(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            None,
            tile,
            (&alpha_index, &beta_index),
            &phi,
            &mut l2t,
        )?;
        // count is at most i32::MAX / n², and 3 n² and P at most 768 and
        // 32 896. Column-major, Out̄ is 3 n² × P, B 3 n² × count and L2
        // P × count, and the forward's digest Out += B L2ᵀ.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_l2's contract on the columns' end"
        )]
        let c32 = count as i32;
        if resum {
            // dm3[tu, w] += Σ_K R[tu, K] L2[w, K], R B's first n² rows.
            gpu.gemm(
                OP_N,
                OP_T,
                nn32,
                rows32,
                c32,
                1.0,
                &bt,
                3 * nn32,
                &l2t,
                rows32,
                1.0,
                &mut packed,
                nn32,
            )?;
        }
        gpu.gemm(
            OP_N,
            OP_N,
            3 * nn32,
            c32,
            rows32,
            1.0,
            &out_bar,
            3 * nn32,
            &l2t,
            rows32,
            0.0,
            &mut b_bar_t,
            3 * nn32,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            rows32,
            c32,
            3 * nn32,
            1.0,
            &out_bar,
            3 * nn32,
            &bt,
            3 * nn32,
            0.0,
            &mut l2_bar_t,
            rows32,
        )?;
        launch::gather_b_adjoint(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            tile,
            &b_bar_t,
            ket_bar,
            &mut tilde_bar,
        )?;
        launch::gather_l2_adjoint(
            gpu,
            (sigma, true),
            n,
            (alpha, beta),
            tile,
            (&alpha_index, &beta_index),
            &l2_bar_t,
            &mut phi_bar,
        )?;
        tiles += 1;
    }
    // Φ̃ = consumeᵀ Φ of the ket, column-major, backwards: Φ̄ += consume Φ̃̄
    // and consumē = Φ Φ̃̄ᵀ, then Φ's gather backwards onto the ket. Between
    // two vectors Φ's bar so far is the bra's, which goes onto the bra
    // first, and the ket's Φ is gathered again in Φ̃'s region, which the
    // last tile has read.
    let ket_phi = match bra_bar.as_mut() {
        Some(bra_bar) => {
            launch::gather_phi_adjoint(gpu, folded, n, (alpha, beta), &phi_bar, &mut **bra_bar)?;
            launch::gather_phi(gpu, folded, n, (alpha, beta), None, ket, &mut tilde)?;
            &tilde
        }
        None => &phi,
    };
    gpu.gemm(
        OP_N,
        OP_N,
        nn32,
        d32,
        nn32,
        1.0,
        &consume,
        nn32,
        &tilde_bar,
        nn32,
        if transition { 0.0 } else { 1.0 },
        &mut phi_bar,
        nn32,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        nn32,
        nn32,
        d32,
        1.0,
        ket_phi,
        nn32,
        &tilde_bar,
        nn32,
        0.0,
        &mut consume_bar,
        nn32,
    )?;
    launch::gather_phi_adjoint(gpu, folded, n, (alpha, beta), &phi_bar, ket_bar)?;
    if folded {
        launch::mirror(gpu, sigma, n_alpha, ket_bar)?;
        if let Some(bra_bar) = bra_bar.as_mut() {
            launch::mirror(gpu, sigma, n_alpha, &mut **bra_bar)?;
        }
    }
    // The resummed dm3 rebuilt as the build rebuilds it, in Out's bar's
    // region, which the last tile has read: dm1 over the bra's Φ against
    // the ket, dm2 traced, dm3 rebuilt.
    if resum {
        if folded {
            folded_dm1(gpu, (n, n_alpha, sigma), &phi, ket, &mut dm1_bar)?;
        } else {
            gpu.gemv(OP_N, nn32, d32, 1.0, &phi, nn32, ket, 0.0, &mut dm1_bar)?;
        }
        launch::traced_dm2(gpu, n, (electrons, 1), &packed, &dm1_bar, &mut dm2_bar)?;
        launch::rebuild(gpu, n, (1, 0), &packed, &dm2_bar, &mut out_bar)?;
    }
    let dm3 = built
        .as_ref()
        .map_or_else(|| part(&out_bar, 0, n6), |d| part(d, 0, n6));
    if transition {
        // The kernel takes the ac order and the consume's bar beside a zero
        // ca bar, dm2's bar's region, which the resummed rebuild has read,
        // into the consume's region, which Φ̃'s transpose has read. The ca
        // order's bar on (ba|lc) is Σ_ijk fdm2_cā[ijk, l] dm3[ijk, cba]:
        // G[v, wtu] = Σ_ijk fdm2_cā[ijk, v] dm3[ijk, wtu] by a gemm in dm2's
        // bar's region, column-major n³ × n, and (tu|vw)'s bar takes
        // G[vw, tu], Gᵀ as an n² × n² matrix.
        stream.zero(&mut dm2_bar)?;
        launch::eri_adjoint(
            gpu,
            n,
            &dm3,
            (&dm2_bar, &fdm2_ac_bar),
            &consume_bar,
            &mut consume,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            n3_32,
            n32,
            n3_32,
            1.0,
            &dm3,
            n3_32,
            &fdm2_ca_bar,
            n32,
            0.0,
            &mut dm2_bar,
            n3_32,
        )?;
        gpu.geam(
            OP_N, OP_T, nn32, nn32, 1.0, &consume, nn32, 1.0, &dm2_bar, nn32, eri_bar, nn32,
        )?;
    } else {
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

/// The adjoint of [`trans_rdm3`]'s dm3: the bars of E = ⟨dm3̄, dm3⟩ on the bra and on the
/// ket; returns the number of tiles.
///
/// With `dm3_bar`, `n⁶` in dm3's layout, the bars go on the bra into `bra_bar` and on the ket into
/// `ket_bar`, `n_α n_β` each, both overwritten, on `gpu`'s stream with its BLAS. It does not
/// synchronize.
///
/// The port of `cpp-final:src/nevpt2/rdm`'s bra/ket `rdms_adjoint` (its
/// README, "Between two vectors") at null f3 bars, the one call QD-NEVPT2
/// makes of it: its f3ca and f3ac are read on a root's diagonal alone, whose
/// bars [`rdm3_adjoint`] takes, and a pair's are [`trans_rdm3_f3_adjoint`]'s. [`trans_rdm3`]'s build runs backwards over
/// the pair wedge's `P = n² (n² + 1) / 2` rows: once, dm3's rebuild, dm2's
/// trace and dm1's product transposed (the module's "Its adjoint") give
/// Out's bar, `n² × P`, and dm1's share of both bars. Per tile, R over the
/// ket and L2 over the bra, the wedge's rows alone, are gathered by the
/// two-hop gather; the digest `Out += L2 Rᵀ` transposes to two gemms,
/// `L2̄ = Out̄ R` and `R̄ = Out̄ᵀ L2`; and
/// [`fb_ci_rdm3_gather_adjoint`](crate::fb_ci_rdm3_gather_adjoint)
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
/// **The tile is as wide as the scratch allows**, past Out's, dm2's and
/// dm1's bars R, L2 and their bars,
/// [`rdm3_adjoint_scratch_len`]`(n, n_det, width, parity, false)` doubles for a tile of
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
/// `Unsupported` over a restricted space, whose tables `alpha` carries,
/// which [`trans_rdm3`] alone is built over;
/// `InvalidConfig` for a bra or a ket whose length is not `n_α n_β`;
/// `Unsupported` for a scratch under
/// [`rdm3_adjoint_scratch_len`]`(n, n_det, 1, parity, false)`, a tile of one determinant;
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
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    not_over_a_space("trans_rdm3_adjoint", alpha)?;
    for (what, v) in [("bra", bra.len()), ("ket", ket.len())] {
        if v != n_det {
            return Err(Error::config(format!(
                "trans_rdm3_adjoint: the {what} holds {v} doubles, but {n_alpha} × {n_beta} \
                 determinants are {n_det}"
            )));
        }
    }
    let least = rdm3_adjoint_scratch_len(n, n_det, 1, Parity::None, false);
    if scratch.len() < least {
        return Err(Error::unsupported(format!(
            "trans_rdm3_adjoint: a tile of one determinant over {n} orbitals needs {least} \
             doubles of scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    let folded = folds(alpha, beta, parity);
    let (bra_len, ket_len) = (bra_bar.len(), ket_bar.len());
    two_hop_adjoint(
        gpu,
        (alpha, beta),
        ((bra, ket), (folded, sigma(folded, parity.0))),
        dm3_bar,
        (
            &mut part_mut(ket_bar, 0, ket_len),
            Some(&mut part_mut(bra_bar, 0, bra_len)),
        ),
        scratch,
    )
}

/// dm3's adjoint by the two-hop gather over the pair wedge,
/// [`trans_rdm3_adjoint`]'s whole and [`rdm3_adjoint`]'s without the f3
/// bars: once, dm3's rebuild transposed onto Out's bar and dm2's, dm2's
/// trace onto Out's and dm1's, and dm1 = ⟨bra|E_pq|ket⟩'s bar onto
/// `bra_bar` and `ket_bar`; then per tile of `scratch`'s widest, R over
/// `ket` and L2 over `bra`, the digest's two transposed gemms, and the
/// gather run backwards, R̄ onto `ket_bar` and L2̄ onto `bra_bar`, or onto
/// `ket_bar` too when there is none; each bar zeroed first and, with
/// `folded`, mirrored at swap parity `sigma` after the last tile.
fn two_hop_adjoint<'y>(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    ((bra, ket), (folded, sigma)): (
        (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        (bool, i32),
    ),
    dm3_bar: &impl DeviceSlice<f64>,
    (ket_bar, mut bra_bar): (&mut PartMut<'y, f64>, Option<&mut PartMut<'y, f64>>),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let n = alpha.n_orbitals();
    let (nn, n4, rows) = (n * n, n.pow(4), wedge_rows(n));
    let n_alpha = alpha.strings().len();
    let fixed = rdm3_adjoint_scratch_len(n, 0, 0, Parity::None, false);
    let per_det = rdm3_adjoint_scratch_len(n, 0, 1, Parity::None, false) - fixed;
    let columns = walked(n_alpha * beta.strings().len(), folded);
    // The widest tile the scratch holds, at most every column, and narrow
    // enough that n² · width fits the BLAS's i32.
    let width = ((scratch.len() - fixed) / per_det)
        .min(columns)
        .min(i32::MAX as usize / nn);
    let (mut out_bar, mut rest) = split_at_mut(scratch, nn * rows);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, n4);
    let (mut dm1_bar, mut rest) = split_at_mut(&mut rest, nn);
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut rest) = split_at_mut(&mut rest, rows * width);
    let (mut r_bar, mut l2_bar) = split_at_mut(&mut rest, nn * width);

    let stream = gpu.stream();
    stream.zero(ket_bar)?;
    if let Some(bra_bar) = bra_bar.as_mut() {
        stream.zero(&mut **bra_bar)?;
    }
    let electrons = alpha.n_electrons() + beta.n_electrons();
    launch::rebuild_adjoint(gpu, n, (1, 0), dm3_bar, &mut out_bar, &mut dm2_bar)?;
    launch::traced_dm2_adjoint(gpu, n, (electrons, 1), &dm2_bar, &mut out_bar, &mut dm1_bar)?;
    // dm1[pq] = ⟨bra|E_pq|ket⟩: its bar is Σ dm1̄[pq] E_pq ket on the bra
    // and, transposed, Σ dm1̄[pq] E_qp bra on the ket.
    match bra_bar.as_mut() {
        Some(bra_bar) => {
            launch::dm1_adjoint(gpu, false, n, (alpha, beta), &dm1_bar, ket, &mut **bra_bar)?;
        }
        None => launch::dm1_adjoint(gpu, false, n, (alpha, beta), &dm1_bar, ket, ket_bar)?,
    }
    launch::dm1_adjoint(gpu, true, n, (alpha, beta), &dm1_bar, bra, ket_bar)?;
    let mut tiles = 0;
    for begin in (0..columns).step_by(width) {
        let count = width.min(columns - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * rows);
        let mut r_bar_t = part_mut(&mut r_bar, 0, count * nn);
        let mut l2_bar_t = part_mut(&mut l2_bar, 0, count * rows);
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
        digest_adjoint(
            gpu,
            n,
            count,
            &out_bar,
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
            ket_bar,
            bra_bar.as_deref_mut(),
        )?;
        tiles += 1;
    }
    if folded {
        launch::mirror(gpu, sigma, n_alpha, ket_bar)?;
        if let Some(bra_bar) = bra_bar.as_mut() {
            launch::mirror(gpu, sigma, n_alpha, &mut **bra_bar)?;
        }
    }
    Ok(tiles)
}

/// The transpose of a digest `acc += L2 Bᵀ` over the pair wedge's
/// `P = n² (n² + 1) / 2` rows and a tile of `count` determinants, from the
/// bar on `acc` (column-major `n² × P`, Out's): `L2̄ = acc̄ B` into
/// `l2_bar` and `B̄ = acc̄ᵀ L2` into `b_bar`, both overwritten. L2 and its
/// bar are `P × count` row-major and B and its bar `n² × count`, the
/// gather's layout.
fn digest_adjoint(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    acc_bar: &impl DeviceSlice<f64>,
    (l2, b): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    l2_bar: &mut impl DeviceSliceMut<f64>,
    b_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "two_hop_adjoint's gather_r_l2 holds n at most 64, so the wedge under 2²⁴ rows, and the tile's end within an i32"
    )]
    let (nn32, rows32, c32) = ((n * n) as i32, wedge_rows(n) as i32, count as i32);
    // Column-major, L2̄ is count × P, B count × n² and acc̄ n² × P.
    gpu.gemm(
        OP_N, OP_N, c32, rows32, nn32, 1.0, b, c32, acc_bar, nn32, 0.0, l2_bar, c32,
    )?;
    gpu.gemm(
        OP_N, OP_T, c32, nn32, rows32, 1.0, l2, c32, acc_bar, nn32, 0.0, b_bar, c32,
    )
}

#[cfg(test)]
mod tests {
    //! The one-hop gathers' transposes against their forwards (tier 4), by
    //! the dot product: `⟨F x, y⟩ = ⟨x, Fᵀ y⟩` relative to `‖F x‖ ‖y‖`,
    //! within 1e-12, for random x and y. Each side is one sum of products
    //! of O(1) terms, the forward's in its order and the transpose's in the
    //! atomics', so they differ by their roundoff, ~1e-16 relative (the
    //! prototype's eleven checks, worst 1.6e-16); 1e-12 leaves room for
    //! the sizes and fails any transposed index, which is O(1).

    #![expect(
        clippy::disallowed_methods,
        reason = "a test builds its inputs on the host and reads its result back: the harness \
                  waits, not a step's body"
    )]
    #![expect(
        clippy::disallowed_macros,
        reason = "a test's small host vectors, outside any step's body"
    )]
    #![expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "test sizes are literals"
    )]

    use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout as Scratch, Ledger};
    use fb_core_gpu::device::Stream;

    use fb_core::testing::Seeded;

    use super::*;
    use crate::strings::StringSet;

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn norm(a: &[f64]) -> f64 {
        dot(a, a).sqrt()
    }

    fn ledger() -> Ledger {
        crate::check_library().unwrap();
        fb_core_gpu::check_library().unwrap();
        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        Ledger::new(caps, Backing::Real, vec![0], false)
    }

    fn device(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
        let mut buf = budget.device::<f64>(0, values.len());
        let mut staged = budget.pinned::<f64>(0, values.len());
        staged.copy_from_slice(values);
        drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
        buf
    }

    fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
        let host = budget.pinned::<f64>(0, d.len());
        stream.download(host, d).unwrap().sync().unwrap().to_vec()
    }

    /// `want` against `got` relative to `scale`, within 1e-12, by name.
    fn check(what: &str, want: f64, got: f64, scale: f64) -> f64 {
        let err = (want - got).abs() / scale;
        assert!(
            err < 1e-12,
            "{what}: ⟨F x, y⟩ {want:e} against ⟨x, Fᵀ y⟩ {got:e}, {err:e} of {scale:e}"
        );
        err
    }

    /// Each one-hop gather's transpose against its forward: Φ's, B's with
    /// W and without, and L2's over every pair and over the wedge, on a
    /// doublet over every determinant and on CAS(6,6) folded even and odd,
    /// over a tile that starts past the first column.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "one dot-product test per gather, over the same strings, vectors and bar"
    )]
    fn each_one_hop_transpose_is_its_forwards() {
        let ledger = ledger();
        let budget = ledger.budget("test");
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let stream = gpu.stream();
        let mut worst = 0.0_f64;
        for (n, na, nb, parity) in [(5_usize, 3, 2, 0_i32), (6, 3, 3, 1), (6, 3, 3, -1)] {
            let (alpha, beta) = (
                StringSet::new(n, na).unwrap(),
                StringSet::new(n, nb).unwrap(),
            );
            let one = na == nb;
            let mut at = Scratch::new();
            let span_a = at.span(DeviceStringSet::staging_len(&alpha));
            let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(&beta)));
            let tables = ledger_with(&at);
            let lease = tables.lease("tables");
            let upload = |span, set: &StringSet| {
                let mut copy = DeviceStringSet::new(lease.device(0, span), set);
                let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
                drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
                copy
            };
            let dev_a = upload(span_a, &alpha);
            let dev_b = span_b.map(|span| upload(span, &beta));
            let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
            let sets = (&dev_a, dev_b);
            let folded = parity != 0;
            let (nn, n_det) = (n * n, alpha.count() * beta.count());
            let rows = walked(n_det, folded);
            let (begin, width) = (3, rows - 5);
            let mut state = Seeded::splitmix64(
                4667 + (n * 100 + na * 10 + nb) as u64 + u64::from(parity.unsigned_abs()),
            );
            let what = |name: &str| format!("({n}, {na}, {nb}) parity {parity}: {name}");

            // The pair indices, as rdm3 builds them.
            let mut index = budget.device::<f64>(0, nn * (alpha.count() + beta.count()));
            let (mut ia, mut ib) = split_at_mut(&mut index, nn * alpha.count());
            launch::pair_index(&gpu, n, &dev_a, &mut ia).unwrap();
            launch::pair_index(&gpu, n, dev_b, &mut ib).unwrap();

            // Φ: c → Φ.
            let c = state.uniform(n_det);
            let y = state.uniform(rows * nn);
            let (cd, yd) = (device(&budget, stream, &c), device(&budget, stream, &y));
            let mut phi = budget.device::<f64>(0, rows * nn);
            launch::gather_phi(&gpu, folded, n, sets, None, &cd, &mut phi).unwrap();
            let mut c_bar = budget.device::<f64>(0, n_det);
            stream.zero(&mut c_bar).unwrap();
            launch::gather_phi_adjoint(&gpu, folded, n, sets, &yd, &mut c_bar).unwrap();
            let fx = read(&budget, stream, &phi);
            let ft = read(&budget, stream, &c_bar);
            worst = worst.max(check(
                &what("Φ"),
                dot(&fx, &y),
                dot(&c, &ft),
                norm(&fx) * norm(&y),
            ));

            // B with W and without: (c, Φ̃) → B over the tile.
            let tilde = state.uniform(rows * nn);
            let td = device(&budget, stream, &tilde);
            for with_w in [true, false] {
                let len = width * nn * if with_w { 3 } else { 1 };
                let y = state.uniform(len);
                let yd = device(&budget, stream, &y);
                let mut b = budget.device::<f64>(0, len);
                launch::gather_b(
                    &gpu,
                    (parity, with_w),
                    n,
                    sets,
                    None,
                    (begin, width),
                    (&cd, &td),
                    &mut b,
                )
                .unwrap();
                let mut c_bar = budget.device::<f64>(0, n_det);
                let mut tilde_bar = budget.device::<f64>(0, rows * nn);
                stream.zero(&mut c_bar).unwrap();
                stream.zero(&mut tilde_bar).unwrap();
                launch::gather_b_adjoint(
                    &gpu,
                    (parity, with_w),
                    n,
                    sets,
                    (begin, width),
                    &yd,
                    &mut c_bar,
                    &mut tilde_bar,
                )
                .unwrap();
                let fx = read(&budget, stream, &b);
                let mut got = dot(&c, &read(&budget, stream, &c_bar));
                if with_w {
                    got += dot(&tilde, &read(&budget, stream, &tilde_bar));
                }
                let name = if with_w { "B" } else { "R" };
                worst = worst.max(check(&what(name), dot(&fx, &y), got, norm(&fx) * norm(&y)));
            }

            // L2 over every pair and over the wedge: Φ → L2 over the tile.
            let phi_x = state.uniform(rows * nn);
            let pd = device(&budget, stream, &phi_x);
            let beta_index = if one {
                part(&ia, 0, nn * beta.count())
            } else {
                part(&ib, 0, nn * beta.count())
            };
            for wedge in [false, true] {
                let len = width * launch::l2_rows(n, wedge);
                let y = state.uniform(len);
                let yd = device(&budget, stream, &y);
                let mut l2 = budget.device::<f64>(0, len);
                launch::gather_l2(
                    &gpu,
                    (parity, wedge),
                    n,
                    sets,
                    None,
                    (begin, width),
                    (&ia, &beta_index),
                    &pd,
                    &mut l2,
                )
                .unwrap();
                let mut phi_bar = budget.device::<f64>(0, rows * nn);
                stream.zero(&mut phi_bar).unwrap();
                launch::gather_l2_adjoint(
                    &gpu,
                    (parity, wedge),
                    n,
                    sets,
                    (begin, width),
                    (&ia, &beta_index),
                    &yd,
                    &mut phi_bar,
                )
                .unwrap();
                let fx = read(&budget, stream, &l2);
                let got = dot(&phi_x, &read(&budget, stream, &phi_bar));
                let name = if wedge {
                    "L2 over the wedge"
                } else {
                    "L2 over every pair"
                };
                worst = worst.max(check(&what(name), dot(&fx, &y), got, norm(&fx) * norm(&y)));
            }
        }

        println!("the one-hop transposes' worst: {worst:e}");
    }

    /// The pair wedge's transposes against their forwards, by the same dot
    /// product and bar: the rebuild's of each tensor onto Out's and y's
    /// bars, the traced dm2's onto Out's and dm1's, dm1's product on each
    /// vector, and the two-hop gather over the wedge, on a doublet over
    /// every determinant and on CAS(6,6) folded even and odd, over a tile
    /// that starts past the first column. Each forward is linear in its
    /// inputs taken together, so `⟨F x, y⟩` is the sum over them of
    /// `⟨x_i, (Fᵀ y)_i⟩`.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    #[expect(
        clippy::too_many_lines,
        reason = "one dot-product test per wedge transpose, over the same strings, vectors and bar"
    )]
    fn each_wedge_transpose_is_its_forwards() {
        let ledger = ledger();
        let budget = ledger.budget("test");
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        let stream = gpu.stream();
        let mut worst = 0.0_f64;
        for (n, na, nb, parity) in [(5_usize, 3, 2, 0_i32), (6, 3, 3, 1), (6, 3, 3, -1)] {
            let (alpha, beta) = (
                StringSet::new(n, na).unwrap(),
                StringSet::new(n, nb).unwrap(),
            );
            let one = na == nb;
            let mut at = Scratch::new();
            let span_a = at.span(DeviceStringSet::staging_len(&alpha));
            let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(&beta)));
            let tables = ledger_with(&at);
            let lease = tables.lease("tables");
            let upload = |span, set: &StringSet| {
                let mut copy = DeviceStringSet::new(lease.device(0, span), set);
                let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
                drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
                copy
            };
            let dev_a = upload(span_a, &alpha);
            let dev_b = span_b.map(|span| upload(span, &beta));
            let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
            let sets = (&dev_a, dev_b);
            let folded = parity != 0;
            let (nn, n4, n6, rows) = (n * n, n.pow(4), n.pow(6), wedge_rows(n));
            let n_det = alpha.count() * beta.count();
            let columns = walked(n_det, folded);
            let (begin, width) = (3, columns - 5);
            let mut state = Seeded::splitmix64(
                4668 + (n * 100 + na * 10 + nb) as u64 + u64::from(parity.unsigned_abs()),
            );
            let what = |name: &str| format!("({n}, {na}, {nb}) parity {parity}: {name}");

            // The rebuild: (Out's tensor, y) → x, each of one and three tensors.
            for (tensors, block) in [(1, 0), (3, 0), (3, 2)] {
                let out = state.uniform(tensors * nn * rows);
                let y = state.uniform(n4);
                let x_bar = state.uniform(n6);
                let (od, yd, xd) = (
                    device(&budget, stream, &out),
                    device(&budget, stream, &y),
                    device(&budget, stream, &x_bar),
                );
                let mut x = budget.device::<f64>(0, n6);
                launch::rebuild(&gpu, n, (tensors, block), &od, &yd, &mut x).unwrap();
                let mut out_bar = budget.device::<f64>(0, tensors * nn * rows);
                let mut y_bar = budget.device::<f64>(0, n4);
                stream.zero(&mut out_bar).unwrap();
                launch::rebuild_adjoint(&gpu, n, (tensors, block), &xd, &mut out_bar, &mut y_bar)
                    .unwrap();
                let fx = read(&budget, stream, &x);
                let got = dot(&out, &read(&budget, stream, &out_bar))
                    + dot(&y, &read(&budget, stream, &y_bar));
                let name = format!("the rebuild of tensor {block} of {tensors}");
                let scale = norm(&fx) * norm(&x_bar);
                worst = worst.max(check(&what(&name), dot(&fx, &x_bar), got, scale));
            }

            // The traced dm2: (Out's dm3, dm1) → dm2.
            let electrons = na + nb;
            let out = state.uniform(3 * nn * rows);
            let dm1 = state.uniform(nn);
            let dm2_bar = state.uniform(n4);
            let (od, d1d, d2d) = (
                device(&budget, stream, &out),
                device(&budget, stream, &dm1),
                device(&budget, stream, &dm2_bar),
            );
            let mut dm2 = budget.device::<f64>(0, n4);
            launch::traced_dm2(&gpu, n, (electrons, 3), &od, &d1d, &mut dm2).unwrap();
            let mut out_bar = budget.device::<f64>(0, 3 * nn * rows);
            let mut dm1_bar = budget.device::<f64>(0, nn);
            stream.zero(&mut out_bar).unwrap();
            launch::traced_dm2_adjoint(&gpu, n, (electrons, 3), &d2d, &mut out_bar, &mut dm1_bar)
                .unwrap();
            let fx = read(&budget, stream, &dm2);
            let got = dot(&out, &read(&budget, stream, &out_bar))
                + dot(&dm1, &read(&budget, stream, &dm1_bar));
            let scale = norm(&fx) * norm(&dm2_bar);
            worst = worst.max(check(
                &what("the traced dm2"),
                dot(&fx, &dm2_bar),
                got,
                scale,
            ));

            // dm1 = ⟨bra|E_pq|ket⟩, Φ of the bra against the ket: its bar on
            // the bra, and transposed on the ket.
            let (bra, ket) = (state.uniform(n_det), state.uniform(n_det));
            let (bd, kd) = (device(&budget, stream, &bra), device(&budget, stream, &ket));
            let mut phi = budget.device::<f64>(0, n_det * nn);
            launch::gather_phi(&gpu, false, n, sets, None, &bd, &mut phi).unwrap();
            let mut dm1 = budget.device::<f64>(0, nn);
            let (nn32, d32) = (nn as i32, n_det as i32);
            gpu.gemv(OP_N, nn32, d32, 1.0, &phi, nn32, &kd, 0.0, &mut dm1)
                .unwrap();
            let x = state.uniform(nn);
            let xd = device(&budget, stream, &x);
            let fx = dot(&read(&budget, stream, &dm1), &x);
            for (transpose, v, onto, name) in [
                (false, &kd, &bra, "dm1's bar on the bra"),
                (true, &bd, &ket, "dm1's bar on the ket"),
            ] {
                let mut y = budget.device::<f64>(0, n_det);
                stream.zero(&mut y).unwrap();
                launch::dm1_adjoint(&gpu, transpose, n, sets, &xd, v, &mut y).unwrap();
                let got = dot(onto, &read(&budget, stream, &y));
                let scale = norm(&read(&budget, stream, &dm1)) * norm(&x);
                worst = worst.max(check(&what(name), fx, got, scale));
            }

            // The two-hop gather over the wedge: (bra, ket) → (R, L2).
            let (r_bar, l2_bar) = (state.uniform(width * nn), state.uniform(width * rows));
            let (rbd, lbd) = (
                device(&budget, stream, &r_bar),
                device(&budget, stream, &l2_bar),
            );
            let mut r = budget.device::<f64>(0, width * nn);
            let mut l2 = budget.device::<f64>(0, width * rows);
            launch::gather_r_l2(
                &gpu,
                folded,
                n,
                sets,
                (begin, width),
                (&bd, &kd),
                &mut r,
                &mut l2,
            )
            .unwrap();
            let mut ket_y = budget.device::<f64>(0, n_det);
            let mut bra_y = budget.device::<f64>(0, n_det);
            stream.zero(&mut ket_y).unwrap();
            stream.zero(&mut bra_y).unwrap();
            launch::gather_adjoint(
                &gpu,
                folded,
                n,
                sets,
                (begin, width),
                (&rbd, &lbd),
                &mut ket_y,
                Some(&mut bra_y),
            )
            .unwrap();
            let (fr, fl) = (read(&budget, stream, &r), read(&budget, stream, &l2));
            let want = dot(&fr, &r_bar) + dot(&fl, &l2_bar);
            let got = dot(&ket, &read(&budget, stream, &ket_y))
                + dot(&bra, &read(&budget, stream, &bra_y));
            let scale = (dot(&fr, &fr) + dot(&fl, &fl)).sqrt()
                * (dot(&r_bar, &r_bar) + dot(&l2_bar, &l2_bar)).sqrt();
            worst = worst.max(check(
                &what("the two-hop gather over the wedge"),
                want,
                got,
                scale,
            ));
        }
        println!("the wedge's transposes' worst: {worst:e}");
    }

    /// A finished ledger on GPU 0 whose one step, `tables`, holds
    /// `device`'s bytes of scratch.
    fn ledger_with(device: &Scratch) -> Ledger {
        let tables = ledger();
        tables
            .budget("tables")
            .scratch(0, Kind::Device, device.bytes());
        tables.finish(&["tables"], &[vec![]]).unwrap();
        tables
    }
}
