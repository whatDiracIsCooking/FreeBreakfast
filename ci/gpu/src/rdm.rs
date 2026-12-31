//! The spin-summed 1- and 2-RDMs of CI vectors on the device, in PySCF's
//! `make_rdm12` convention (`docs/casscf.md`, "Orbitals, pairs and
//! conventions").
//!
//! They are the state average of a block of vectors at given weights,
//! and the transition RDMs between two. The port of `cpp-final:src/ci/rdm`.
//!
//! ```text
//! γ_tu   = Σ_r w_r ⟨c_r| E_tu |c_r⟩
//! Γ_tuvw = Σ_r w_r ⟨c_r| E_tu E_vw − δ_uv E_tw |c_r⟩ = Σ_r w_r ⟨c_r| a†_t a†_v a_w a_u |c_r⟩
//! ```
//!
//! spin-summed, `E_tu = E^α_tu + E^β_tu`, Γ_pqrs = ⟨a†_p a†_r a_s a_q⟩ as
//! `make_rdm12` writes it. γ is `n × n` and Γ `n⁴`, both row-major,
//! Γ_tuvw at `((t n + u) n + v) n + w`; Γ_tuvw = Γ_wvut for real vectors,
//! so that is also the column-major index `docs/casscf.md` gives.
//!
//! **A resolution of the identity over the determinants.**
//! `⟨c|E_tu E_vw|c⟩ = Σ_K D_K[tu] D_K[wv]` with the one-replacement
//! intermediate `D_K[pq] = ⟨c|E_pq|K⟩`, since for c real
//! `⟨K|E_vw|c⟩ = ⟨c|E_wv|K⟩`. D is gathered over each determinant's own
//! lists, one thread a determinant, `a†_p a_q |K⟩ = s |J⟩` being
//! `⟨J|E_pq|K⟩ = s`, into a `count × n²` column-major block a chunk of
//! determinants, column `p n + q`. Then per chunk and root `M += w_r Dᵀ D`, a
//! gemm, and `γ += w_r Dᵀ c_r`, a gemv; and one kernel writes
//! `Γ_tuvw = M(tu, wv) − δ_uv γ_tw`. A thread owns its row and nothing is
//! atomic, so a run's result does not depend on scheduling. The cost is
//! `O(Σ_r dim n⁴)`, in the gemms.
//!
//! **The transition RDMs from the same D.** With D^I and D^J gathered over
//! the bra I and the ket J, `⟨I|E_tu E_vw|J⟩ = Σ_K D^I_K[tu] D^J_K[wv]` and
//! `⟨I|E_tu|J⟩ = (D^Iᵀ c_J)_tu`. [`trans_rdm1`] is that gemv alone,
//! γ^IJ_pq = ⟨I|E_pq|J⟩, not symmetric, γ^JI = γ^IJᵀ: the transpose of
//! PySCF's `trans_rdm1(I, J)`, whose `[p, q]` is ⟨I|a†_q a_p|J⟩, and what a
//! coupling's CSF term reads the antisymmetric part of
//! (`docs/casscf_gradient.md`, "The coupling"). [`trans_rdm12`] is the
//! symmetrized pair, ½ (PySCF's `trans_rdm12(I, J)` + `trans_rdm12(J, I)`):
//! `M = ½ (D^Iᵀ D^J + D^Jᵀ D^I)` by two gemms and `γ = ½ (D^Iᵀ c_J +
//! D^Jᵀ c_I)` by two gemvs, then the same assembly, which holds for each
//! order and so for their average. So γ is symmetric and
//! Γ_tuvw = Γ_vwtu = Γ_utwv, what a real Hamiltonian's ⟨I|H|J⟩ reads, and
//! with I = J both are [`rdm12`]'s at weight 1 on that vector.
//!
//! **Its own gather, not the sigma's.** [`crate::sigma`]'s D is packed over
//! the pairs `v ≥ w` as `D_vw + D_wv`, all σ and γ need, but Γ's q and v are
//! not symmetric in a Fock's `Σ (pv|wx) Γ_qvwx`, so this one writes every
//! ordered pair.
//!
//! **Over a restricted space** (`docs/rasscf.md`, "The space"), the α
//! copy carrying its tables ([`DeviceStringSet::upload_space`]), the
//! vectors are the space's, the concatenation of its class-pair blocks,
//! and M's D is gathered over the rows of the **extended space**, one hole
//! fewer in RAS1 than its least and one more than its most, and one more
//! electron in RAS3: every K with
//! `⟨K|E_vw|c⟩ ≠ 0` for c in the space is one of them, so the sum through
//! K is complete for two vectors of the space. γ reads D on the space's
//! rows alone, so it takes its own gather over them after M's
//! ([`fb_ci_rdm_gather_d`](crate::fb_ci_rdm_gather_d) over the space's
//! rows), and a target outside the space reads zero. The assembly and the
//! conventions are unchanged, and [`scratch_len`] is over the extended
//! space's rows. The symmetric layout is not over a space. [`trans_rdm3`]
//! takes a space the same way, Φ, R and L2 over the extended space's rows
//! and dm1 over the space's: ⟨I|E E E|J⟩ is a sum through the K one hop
//! from the ket and the J one hop from the bra, both in it. [`rdm3`] and
//! [`trans_rdm3_f3`] refuse one, an f3 being four generators, two past the
//! space on a side, more than one hole and electron hold; so do the
//! adjoints, which are not built over a space. [`rdm4_f`] takes one through
//! [`trans_rdm3`], F|c⟩ its part inside the space: exact for the f its
//! caller zeroes between RAS subspaces, which keeps F|c⟩ in the space.
//! Each is between two vectors of one space. Two spaces' vectors take
//! [`trans_rdm1`] alone, over a space that holds both
//! ([`Space::embed`](crate::strings::Space::embed)): γ has no
//! intermediate, where a sum through K can need more than one hole below
//! the ket's least.
//!
//! **[`Layout::Symmetric`] halves the gather and the gemm.** For a vector
//! symmetric under the swap of the two strings, over one set for both
//! spins, the spin-summed `E_tu` commutes with the swap, so `D_K` is `D` of
//! K's mirror, and a sum over every K is a sum over the triangle with
//! weight 2 off its diagonal: the gather walks the triangle's rows alone,
//! each off-diagonal one scaled by √2, so the gemm gives M exactly, and the
//! packed c's own √2 completes γ's product. The same holds pairwise for two
//! such vectors, so the transition RDMs take it too, both vectors packed.
//!
//! **Scratch** is M, `n⁴`, and at most 64 MiB of D: one chunk for
//! [`rdm12`] and [`trans_rdm1`], or one of half the rows for each vector of
//! [`trans_rdm12`] ([`scratch_len`], one length for the three): the
//! caller's step scratch, which does not grow with the roots. It reads only
//! the replacement lists, so it takes the two [`DeviceStringSet`]s and no
//! integrals.
//!
//! **[`rdm3`] is one vector's 3-RDM** and its two contracted 4-RDMs, f3ca
//! and f3ac, `n⁶` each, PySCF's `make_dm123` and `_contract4pdm`'s, which
//! SC- and PC-NEVPT2 read: the port of `cpp-final:src/nevpt2/rdm`, tiled
//! over the determinants at the widest tile its scratch holds
//! ([`rdm3_scratch_len`]), through Φ by one-hop gathers and one gemm a tile; [`trans_rdm3`] is the transition dm1, dm2 and
//! dm3 between two vectors from the same gather, and [`trans_rdm3_f3`] the
//! same with the transition f3ca and f3ac; [`rdm3_adjoint`] is
//! [`rdm3`] run backwards, from bars on dm3, f3ca and f3ac onto the vector's
//! and `(tu|vw)`'s, [`trans_rdm3_adjoint`] [`trans_rdm3`]'s dm3 run
//! backwards onto the bra's and the ket's apart, and
//! [`trans_rdm3_f3_adjoint`] [`trans_rdm3_f3`] run backwards onto the bra's,
//! the ket's and `(tu|vw)`'s. Their own conventions are in their own docs.
//! [`rdm4_f`] is one vector's 4-RDM contracted with a symmetric one-body f in
//! its last generator, CASPT2's dm4f (`docs/caspt2.md`, "Conventions and
//! layouts"): [`trans_rdm3`]'s dm3 between the vector and F|c⟩, tiled as it is
//! ([`rdm4_f_scratch_len`]), and [`rdm4_f_adjoint`] its adjoint.

#![forbid(unsafe_code)]

mod rdm3;
pub use rdm3::{
    Parity, Rdm3Counts, rdm3, rdm3_adjoint, rdm3_adjoint_scratch_len, rdm3_counts,
    rdm3_scratch_len, trans_rdm3, trans_rdm3_adjoint, trans_rdm3_counts, trans_rdm3_f3,
    trans_rdm3_f3_adjoint,
};
mod rdm4_f;
use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::budget::rows_under;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, part, part_mut, split_at_mut,
};
pub use rdm4_f::{
    Rdm4FInputs, rdm4_f, rdm4_f_adjoint, rdm4_f_adjoint_scratch_len, rdm4_f_scratch_len,
};

use crate::launch::rdm as launch;
use crate::launch::sigma::rows;
use crate::sigma::{CHUNK_BYTES, Layout};
use crate::strings::DeviceStringSet;

/// The rows of D one chunk holds over n orbitals and vectors of `rows`,
/// when `vectors` chunks, one a vector, share the 64 MiB.
fn chunk(n: usize, rows: usize, vectors: usize) -> usize {
    rows_under(CHUNK_BYTES, vectors * size_of::<f64>() * n * n, rows)
}

/// `[rows, d_rows]`: a vector's rows over `alpha` and `beta` in the
/// layout, and the rows Γ's D runs over, the same; over a restricted
/// space, whose tables `alpha` carries, the space's dimension and its
/// extended space's.
fn spans(symmetric: bool, alpha: &DeviceStringSet, beta: &DeviceStringSet) -> [usize; 2] {
    alpha
        .dimensions()
        .unwrap_or([rows(symmetric, alpha, beta); 2])
}

/// A gather's spaces over `alpha`'s tables, its rows over space `rows` (0
/// the space, 1 the extended space) and its vector over the space; `None`,
/// the plain layout, when `alpha` carries none.
fn over(alpha: &DeviceStringSet, rows: usize) -> Option<(usize, usize)> {
    alpha.dimensions().map(|_| (rows, 0))
}

/// The rows γ's D is gathered over, and the chunk of them one gather takes.
#[derive(Clone, Copy)]
struct Chunks<'a> {
    /// The α strings' set, which carries a restricted space's tables.
    alpha: &'a DeviceStringSet<'a>,
    /// The β strings' set.
    beta: &'a DeviceStringSet<'a>,
    /// Whether the vectors are packed, [`Layout::Symmetric`]'s.
    symmetric: bool,
    /// The vector's own rows, the space's over a restricted one.
    rows: usize,
    /// The rows of D a gather writes at most.
    chunk: usize,
}

/// `γ += w Dᵀ x` a chunk of `at`'s rows at a time in `d`, D of `c`
/// gathered over the vector's own rows: γ's half of the module's, which
/// reads D on the space's rows alone.
fn add_gamma(
    gpu: &GpuResources,
    at: &Chunks<'_>,
    w: f64,
    c: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    d: &mut impl DeviceSliceMut<f64>,
    gamma: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Chunks {
        alpha,
        beta,
        symmetric,
        rows,
        chunk,
    } = *at;
    let n = alpha.n_orbitals();
    let nn = n * n;
    for begin in (0..rows).step_by(chunk) {
        let count = chunk.min(rows - begin);
        let mut dc = part_mut(d, 0, count * nn);
        gpu.stream().zero(&mut dc)?;
        let span = launch::Span {
            n,
            alpha,
            beta,
            space: over(alpha, 0),
            begin,
            count,
        };
        launch::gather_pairs(gpu, symmetric, &span, c, &mut dc)?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_pairs' contracts: the rows' end fits an i32, and n is at most 64"
        )]
        let (ci, nni) = (count as i32, nn as i32);
        gpu.gemv(
            OP_T,
            ci,
            nni,
            w,
            &dc,
            ci,
            &part(x, begin, count),
            1.0,
            gamma,
        )?;
    }
    Ok(())
}

/// The doubles of step scratch [`rdm12`], [`trans_rdm1`] and
/// [`trans_rdm12`] take over `n` orbitals and D's `rows`.
///
/// `rows` is a vector's,
/// `Sigma::dim` in the call's layout, or over a restricted space its
/// extended space's dimension (`DeviceStringSet::dimensions`' second). The
/// scratch is M,
/// `n⁴`, and at most 64 MiB of D, one chunk or the transition pair's two
/// (more only when a vector's whole D is under it).
#[must_use]
pub fn scratch_len(n: usize, rows: usize) -> usize {
    let n1 = n.max(1);
    n.pow(4) + chunk(n1, rows, 1).max(2 * chunk(n1, rows, 2)) * n * n
}

/// γ into `gamma` and Γ into `gamma2` of the `weights.len()` vectors of
/// `vectors` at `weights`, on `gpu`'s stream with its BLAS
/// (the module's conventions).
///
/// Each vector is `rows` long in `layout` and they lie side by side, root r at
/// `[r rows, (r + 1) rows)`. Per root of nonzero weight and chunk, the
/// library's [`fb_ci_rdm_gather_d`](crate::fb_ci_rdm_gather_d), the gemm
/// and the gemv, then [`fb_ci_rdm_assemble`](crate::fb_ci_rdm_assemble).
/// A single state is `weights = [1.0]`; for γ and Γ to be RDMs the vectors
/// are unit ones. [`Layout::Symmetric`] takes packed vectors symmetric
/// under the swap of the two strings, as every state of even S is.
/// Vectors that are no roots, `c ± z` at the roots' weights, are taken as
/// they are, the derivative of the RDMs along z being half the difference.
/// Over a restricted space, whose tables `alpha` carries, the vectors are
/// the space's, the gemm's D runs over the extended space's rows and the
/// gemv's over the space's (the module's).
///
/// # Errors
/// The failure of an enqueue, a launch, the gemm or the gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    layout == Layout::Full || alpha.strings().len() == beta.strings().len(),
    "the symmetric layout is over one set for both spins"
)]
#[debug_requires(
    layout == Layout::Full || alpha.dimensions().is_none(),
    "the symmetric layout is not over a restricted space"
)]
#[debug_requires(
    !weights.is_empty() && weights.iter().all(|w| *w >= 0.0)
        && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
    "the weights are an average: non-negative, summing to 1"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * spans(layout == Layout::Symmetric, alpha, beta)[0]),
    "a vector a weight"
)]
#[debug_requires(
    eq!(gamma.len(), alpha.n_orbitals().pow(2)) && eq!(gamma2.len(), alpha.n_orbitals().pow(4)),
    "gamma is n² and gamma2 n⁴"
)]
#[debug_requires(
    le!(scratch_len(alpha.n_orbitals(), spans(layout == Layout::Symmetric, alpha, beta)[1]), scratch.len()),
    "the scratch holds M and D"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
pub fn rdm12(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    layout: Layout,
    weights: &[f64],
    vectors: &impl DeviceSlice<f64>,
    gamma: &mut impl DeviceSliceMut<f64>,
    gamma2: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let symmetric = layout == Layout::Symmetric;
    let n = alpha.n_orbitals();
    let nn = n * n;
    let [rows, extended] = spans(symmetric, alpha, beta);
    let chunk = chunk(n, extended, 1);
    let (mut m, mut d) = split_at_mut(scratch, nn * nn);
    gpu.stream().zero(&mut m)?;
    gpu.stream().zero(gamma)?;
    for (r, &w) in weights.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let c = part(vectors, r * rows, rows);
        // M over D's rows; γ in the same pass when those are the vector's,
        // else after it over the space's.
        for begin in (0..extended).step_by(chunk) {
            let count = chunk.min(extended - begin);
            let mut dc = part_mut(&mut d, 0, count * nn);
            gpu.stream().zero(&mut dc)?;
            let span = launch::Span {
                n,
                alpha,
                beta,
                space: over(alpha, 1),
                begin,
                count,
            };
            launch::gather_pairs(gpu, symmetric, &span, &c, &mut dc)?;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "gather_pairs' contracts: the rows' end fits an i32, and n is at most 64"
            )]
            let (ci, nni) = (count as i32, nn as i32);
            // Not the syrk of half the flops, which at D's shape, n² columns
            // of tens of thousands of rows, is the slower one
            // (`docs/measured/casscf.md`, "The RDMs' products").
            gpu.gemm(
                OP_T, OP_N, nni, nni, ci, w, &dc, ci, &dc, ci, 1.0, &mut m, nni,
            )?;
            if extended == rows {
                gpu.gemv(
                    OP_T,
                    ci,
                    nni,
                    w,
                    &dc,
                    ci,
                    &part(&c, begin, count),
                    1.0,
                    gamma,
                )?;
            }
        }
        if extended != rows {
            let at = Chunks {
                alpha,
                beta,
                symmetric: false,
                rows,
                chunk,
            };
            add_gamma(gpu, &at, w, &c, &c, &mut d, gamma)?;
        }
    }
    launch::assemble(gpu, n, &m, &*gamma, gamma2)
}

/// The transition 1-RDM γ^IJ_pq = ⟨bra|E_pq|ket⟩ into `gamma`, `n × n`
/// row-major, of the two vectors `bra` and `ket` in `layout`, on `gpu`'s
/// stream with its BLAS (the module's conventions).
///
/// Per chunk,
/// [`fb_ci_rdm_gather_d`](crate::fb_ci_rdm_gather_d) of the bra's D and
/// `γ += Dᵀ ket` by a gemv. Not symmetric: γ^JI = γ^IJᵀ,
/// and γ^IJ is the transpose of PySCF's `trans_rdm1(bra, ket)`.
/// [`Layout::Symmetric`] takes two packed vectors, each symmetric under the
/// swap of the two strings. Over a restricted space, whose tables `alpha`
/// carries, D runs over the space's rows alone.
///
/// # Errors
/// The failure of an enqueue, a launch or the gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    layout == Layout::Full || alpha.strings().len() == beta.strings().len(),
    "the symmetric layout is over one set for both spins"
)]
#[debug_requires(
    layout == Layout::Full || alpha.dimensions().is_none(),
    "the symmetric layout is not over a restricted space"
)]
#[debug_requires(
    eq!(bra.len(), spans(layout == Layout::Symmetric, alpha, beta)[0])
        && eq!(ket.len(), spans(layout == Layout::Symmetric, alpha, beta)[0]),
    "bra and ket are one vector each"
)]
#[debug_requires(eq!(gamma.len(), alpha.n_orbitals().pow(2)), "gamma is n²")]
#[debug_requires(
    le!(scratch_len(alpha.n_orbitals(), spans(layout == Layout::Symmetric, alpha, beta)[1]), scratch.len()),
    "the scratch holds M and D"
)]
pub fn trans_rdm1(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    layout: Layout,
    bra: &impl DeviceSlice<f64>,
    ket: &impl DeviceSlice<f64>,
    gamma: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let symmetric = layout == Layout::Symmetric;
    let rows = spans(symmetric, alpha, beta)[0];
    let chunk = chunk(alpha.n_orbitals(), rows, 1);
    gpu.stream().zero(gamma)?;
    let at = Chunks {
        alpha,
        beta,
        symmetric,
        rows,
        chunk,
    };
    add_gamma(gpu, &at, 1.0, bra, ket, scratch, gamma)
}

/// The symmetrized transition RDMs of `bra` and `ket` in `layout`, into
/// `gamma` and `gamma2`, on `gpu`'s stream with
/// its BLAS (the module's conventions).
///
/// `γ = ½ (⟨bra|E_tu|ket⟩ + ⟨ket|E_tu|bra⟩)` goes into `gamma` and Γ alike into
/// `gamma2`, in [`rdm12`]'s convention and order. Per chunk,
/// [`fb_ci_rdm_gather_d`](crate::fb_ci_rdm_gather_d) of both vectors' D,
/// `M += ½ (D_braᵀ D_ket + D_ketᵀ D_bra)` by two gemms and
/// `γ += ½ (D_braᵀ ket + D_ketᵀ bra)` by two gemvs, then
/// [`fb_ci_rdm_assemble`](crate::fb_ci_rdm_assemble). The same with `bra`
/// and `ket` swapped, ½ (PySCF's `trans_rdm12(bra, ket)` +
/// `trans_rdm12(ket, bra)`); with `bra` equal to `ket`, [`rdm12`]'s at
/// weight 1. [`Layout::Symmetric`] takes two packed vectors, each symmetric
/// under the swap of the two strings. Over a restricted space, whose tables
/// `alpha` carries, the gemms' D runs over the extended space's rows and
/// the gemvs' over the space's (the module's).
///
/// # Errors
/// The failure of an enqueue, a launch, a gemm or a gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    layout == Layout::Full || alpha.strings().len() == beta.strings().len(),
    "the symmetric layout is over one set for both spins"
)]
#[debug_requires(
    layout == Layout::Full || alpha.dimensions().is_none(),
    "the symmetric layout is not over a restricted space"
)]
#[debug_requires(
    eq!(bra.len(), spans(layout == Layout::Symmetric, alpha, beta)[0])
        && eq!(ket.len(), spans(layout == Layout::Symmetric, alpha, beta)[0]),
    "bra and ket are one vector each"
)]
#[debug_requires(
    eq!(gamma.len(), alpha.n_orbitals().pow(2)) && eq!(gamma2.len(), alpha.n_orbitals().pow(4)),
    "gamma is n² and gamma2 n⁴"
)]
#[debug_requires(
    le!(scratch_len(alpha.n_orbitals(), spans(layout == Layout::Symmetric, alpha, beta)[1]), scratch.len()),
    "the scratch holds M and D"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
pub fn trans_rdm12(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    layout: Layout,
    bra: &impl DeviceSlice<f64>,
    ket: &impl DeviceSlice<f64>,
    gamma: &mut impl DeviceSliceMut<f64>,
    gamma2: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let symmetric = layout == Layout::Symmetric;
    let n = alpha.n_orbitals();
    let nn = n * n;
    let [rows, extended] = spans(symmetric, alpha, beta);
    let chunk = chunk(n, extended, 2);
    let (mut m, mut d) = split_at_mut(scratch, nn * nn);
    let (mut d_bra, mut d_ket) = split_at_mut(&mut d, chunk * nn);
    gpu.stream().zero(&mut m)?;
    gpu.stream().zero(gamma)?;
    // M over D's rows; γ in the same pass when those are the vector's, else
    // after it over the space's.
    for begin in (0..extended).step_by(chunk) {
        let count = chunk.min(extended - begin);
        let mut db = part_mut(&mut d_bra, 0, count * nn);
        let mut dk = part_mut(&mut d_ket, 0, count * nn);
        let span = launch::Span {
            n,
            alpha,
            beta,
            space: over(alpha, 1),
            begin,
            count,
        };
        gpu.stream().zero(&mut db)?;
        launch::gather_pairs(gpu, symmetric, &span, bra, &mut db)?;
        gpu.stream().zero(&mut dk)?;
        launch::gather_pairs(gpu, symmetric, &span, ket, &mut dk)?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "gather_pairs' contracts: the rows' end fits an i32, and n is at most 64"
        )]
        let (nn, count_i) = (nn as i32, count as i32);
        for (x, y) in [(&db, &dk), (&dk, &db)] {
            gpu.gemm(
                OP_T, OP_N, nn, nn, count_i, 0.5, x, count_i, y, count_i, 1.0, &mut m, nn,
            )?;
        }
        if extended == rows {
            let (ket_at, bra_at) = (part(ket, begin, count), part(bra, begin, count));
            for (x, v) in [(&db, &ket_at), (&dk, &bra_at)] {
                gpu.gemv(OP_T, count_i, nn, 0.5, x, count_i, v, 1.0, gamma)?;
            }
        }
    }
    if extended != rows {
        let at = Chunks {
            alpha,
            beta,
            symmetric: false,
            rows,
            chunk,
        };
        add_gamma(gpu, &at, 0.5, bra, ket, &mut d_bra, gamma)?;
        add_gamma(gpu, &at, 0.5, ket, bra, &mut d_bra, gamma)?;
    }
    launch::assemble(gpu, n, &m, &*gamma, gamma2)
}
