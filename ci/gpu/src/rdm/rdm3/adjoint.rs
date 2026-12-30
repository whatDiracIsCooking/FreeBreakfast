//! The 3-RDM builds' adjoints: [`rdm3_adjoint`] and
//! [`trans_rdm3_f3_adjoint`], one hop, and [`trans_rdm3_adjoint`], two,
//! with the scratch they take ([`rdm3_adjoint_scratch_len`]).

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, part_mut, split_at_mut,
};

use super::one_hop_adjoint::one_hop_adjoint;
use super::{Parity, folds, index_len, not_over_a_space, sigma, walked};
use crate::launch::rdm as launch;
use crate::launch::rdm::{ONE_HOP_MAX_ORBITALS, wedge_rows};
use crate::strings::DeviceStringSet;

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
