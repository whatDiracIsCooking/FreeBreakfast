//! Reads a degenerate inactive pair's Hessian terms by PC's product in bases turned within the pair.
//!
//! # A degenerate inactive pair
//!
//! PC is invariant to a rotation within the core or within the virtuals,
//! so where `hessian_tangents`' rule leaves a pair P = (p, q) under the
//! gap floor unrotated (κ_oo^x_pq = 0) the energy along the path is the
//! functional N, which reads f's diagonal alone, plus the Taylor terms of
//! the resolvent Ẽ in the pair's off-diagonal δ_P = f_pq
//! (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"):
//!
//! ```text
//! H_ij += Σ_P (φ^P_i K^P_j + φ^P_j K^P_i) + Σ_PP' M_PP' φ^P_i φ^P'_j
//! φ^P_i = f^(i)_pq      K^P_j = ∂_t_j (∂Ẽ/∂δ_P) at fixed δ      M_PP' = ∂²Ẽ/∂δ_P ∂δ_P'
//! ```
//!
//! [`degenerate_terms`] reads each term by PC's product at z = 0 in a
//! basis C U turned within the pair, the point (Uᵀ h U, Uᵀ B_Q U), along
//! the h direction +1 at p′p′ and −1 at q′q′, a unit step in the pair's
//! split d′ = d cos 2θ + δ sin 2θ there, d = (f_pp − f_qq) / 2: by π/4 it
//! reads M_PP from the split of h̄'s change, and paired with each t_j
//! turned back (U · Uᵀ on h̄ and on each Λ_Q) G^P_j = K^P_j − M^dP d^P_j +
//! M_PP φ^P_j, d^P_j the split's change; by π/8 and 0 the splits give
//! M^dP = ∂²Ẽ/∂δ_P ∂d_P. Disjoint pairs' M_PP' are the split of P′ along
//! P's in a basis turning both by π/4; two sharing an orbital s, P = (a,
//! s) and P′ = (s, b), take the polarization (Y·Y − M_PP − M_P′P′) / 2 of
//! Y = δ_P + δ_P′, read along Y in the basis that diagonalizes it within
//! (a, s, b). Nothing divides by the gap: the terms are exact at a
//! degenerate pair and O(gap) off one. The pairs are the tangents' PC
//! rule's, every pair under its 1e-4 Eh reach and every pair of a cluster
//! they chain together ([`crate::nevpt2::hessian_tangents::taken_pairs`]);
//! [`degenerate_pairs`] gathers their records, [`clusters`] the orbitals
//! each cluster joins, and a cluster past
//! [`crate::nevpt2::hessian_tangents::CLUSTER`] orbitals, which only pairs under
//! the 1e-6 Eh floor still join after the fallback to disjoint pairs, is
//! refused. Each turned basis's E_corr against the canonical one is
//! reported, round-off where PC is invariant. At a QD state every H_eff
//! element is such a resolvent in f^SA's blocks, so the same readings of
//! the QD product at term (i)'s W take the pair in tr(W H_eff).
//! At dynamic weights t_j carries the weight slot ẇ^j, whose share of
//! f^SA's tangent φ^P_j and d^P_j already hold, so each π/4 reading's
//! G^P_j gains ⟨ẇ^j, ṗ⟩, ṗ = ∂p/∂δ_P the reading's own weight row.
//!
//! # Three functions
//!
//! G^P_j's one term over Ḃ is ⟨Ḃ_j, Λ̇_P⟩, Λ̇_P the π/4 reading's turned
//! back, so Ḃ is read apart from every product:
//!
//! 1. [`degenerate_readings`], a batch of pairs' own readings, leaves
//!    their Λ̇_P in the caller's slab.
//! 2. The walk pairs the slab with every Ḃ: [`degenerate_pairing`] over
//!    the stack of them.
//! 3. [`degenerate_part`] takes the M_PP' of two pairs and sums.
//!
//! [`degenerate_terms`] is the three at one pair a batch.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, part, part_mut,
    split_at_mut,
};

use super::super::adjoint::read;
use super::super::hessian_tangents::{CLUSTER, Degenerate};
use super::super::pc_adjoint::HeldPool;
use crate::class::Batch;
use crate::functional::Functional;

mod part;
mod readings;

pub use part::degenerate_part;
pub use readings::{
    PairReadings, QdReading, ReadingPoint, ReadingRun, degenerate_pairing, degenerate_readings,
    degenerate_readings_scratch,
};

/// Returns the orbitals each cluster of `pairs` joins.
///
/// The pairs are chained by a shared orbital, each ascending, the clusters
/// in the order of their first pair; a lone pair is a cluster of two (the
/// module's "A degenerate inactive pair").
///
/// ```
/// use fb_mrpt::nevpt2::hessian::clusters;
///
/// let got = clusters(&[[10, 9], [15, 14], [11, 10], [15, 13]]);
/// assert_eq!(got, [vec![9, 10, 11], vec![13, 14, 15]]);
/// ```
#[must_use]
pub fn clusters(pairs: &[[usize; 2]]) -> Vec<Vec<usize>> {
    #[expect(clippy::disallowed_macros, reason = "a flag a pair on the host")]
    let mut seen = vec![false; pairs.len()];
    let mut out = Vec::new();
    for start in 0..pairs.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut orbitals = Vec::from(pairs[start]);
        let mut grew = true;
        while grew {
            grew = false;
            for (at, pair) in pairs.iter().enumerate() {
                if !seen[at] && pair.iter().any(|o| orbitals.contains(o)) {
                    (seen[at], grew) = (true, true);
                    for &o in pair {
                        if !orbitals.contains(&o) {
                            orbitals.push(o);
                        }
                    }
                }
            }
        }
        orbitals.sort_unstable();
        out.push(orbitals);
    }
    out
}

/// The pairs `records` hold (`hessian_tangents::tangents`' PC records,
/// every coordinate's), each once in the order first recorded, `[p, q]`
/// with q < p.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::degenerate_pairs;
/// use fb_mrpt::nevpt2::hessian_tangents::Degenerate;
///
/// let at = |coordinate, p, q| Degenerate { coordinate, p, q, gap: 0.0, f: 0.1, split: 0.0 };
/// let pairs = degenerate_pairs(&[at(0, 10, 9), at(0, 12, 11), at(1, 10, 9)]).unwrap();
/// assert_eq!(pairs, [[10, 9], [12, 11]]);
/// // A chain of six pairs joins seven orbitals: one cluster past six.
/// let chain: Vec<_> = (1..7).map(|p| at(0, p, p - 1)).collect();
/// assert!(degenerate_pairs(&chain).unwrap_err().to_string().contains("0, 1, 2, 3, 4, 5, 6"));
/// ```
///
/// # Errors
/// `Unsupported` for a cluster ([`clusters`]) of more than
/// [`CLUSTER`] orbitals, naming them: the tangents' rule takes a larger
/// one as disjoint pairs, so only pairs under the 1e-6 Eh floor join it.
pub fn degenerate_pairs(records: &[Degenerate]) -> Result<Vec<[usize; 2]>> {
    let mut pairs: Vec<[usize; 2]> = Vec::new();
    for d in records {
        if !pairs.contains(&[d.p, d.q]) {
            pairs.push([d.p, d.q]);
        }
    }
    if let Some(past) = clusters(&pairs).into_iter().find(|c| c.len() > CLUSTER) {
        let named: Vec<String> = past.iter().map(ToString::to_string).collect();
        return Err(Error::unsupported(format!(
            "nevpt2 PC Hessian: a cluster of {} near-degenerate inactive orbitals ({}) is \
             past the {CLUSTER} the pairs' terms take, joined by pairs under the 1e-6 Eh \
             floor: their cross terms grow as the fourth power of its size",
            past.len(),
            named.join(", ")
        )));
    }
    Ok(pairs)
}

/// What [`degenerate_terms`] returns.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DegenerateTerms {
    /// The pairs' part, `k × k` column-major, (i, j) at `i + k j`,
    /// symmetric by construction.
    pub part: Vec<f64>,
    /// The largest |E_corr(C U) − E_corr(C)| over every turned basis,
    /// hartree: round-off, PC being invariant to the turns.
    pub rotation_shift: f64,
}

/// Returns the `(device, pinned)` doubles [`degenerate_terms`] takes
/// beside [`pc_hessian_product`]'s scratch, over `n_det` determinants and
/// `k` coordinates.
///
/// On the device they are [`degenerate_readings_scratch`]'s at one pair
/// a batch and `n_det` more, which nothing writes.
///
/// ```
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian::degenerate_scratch;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(degenerate_scratch(&f, 36, 9), (7 * 121 + 3 * 10 * 121 + 3 * 36 + 9, 2 * 121));
/// ```
///
/// [`pc_hessian_product`]: crate::nevpt2::hessian_product::pc_hessian_product
#[must_use]
pub fn degenerate_scratch(f: &Functional, n_det: usize, k: usize) -> (usize, usize) {
    let (device, pinned) = degenerate_readings_scratch(f, n_det, k, 1);
    (device + n_det, pinned)
}

/// Returns a degenerate inactive pair's own terms (the module's "A
/// degenerate inactive pair") over the k coordinates.
///
/// `pairs` is [`degenerate_pairs`]', `phi` and `split` φ^P_i and d^P_i,
/// `i + k P`, the coordinates' f^(i)_pq and split change; `energy` E_corr
/// at the point `(h_mo, b_mo, vector)`, `stacks` the coordinates' ḣ, Ḃ and
/// ċ (the total tangent's) that each π/4 reading is paired with. Each
/// reading is one [`pc_hessian_product`] at z = 0 and one direction, at
/// `batch`, the floor `floor` and `lwork`, in its scratch, host end,
/// `work`, `pool` and `info`; `held` holds [`degenerate_scratch`]'s device
/// doubles and the host end the more of its pinned ones and the product's.
/// Three products a pair, one a group of disjoint partners, one a pair
/// sharing an orbital with it.
///
/// **At a QD state** `qd` is the roots' weights and W (`n × n`,
/// symmetric, term (i)'s), `vector` every root's CI vector, root after
/// root, `stacks`' ċ every root's, and `energy` E_corr\[W\] = Σ W_rs
/// H_eff,rs at the point: each reading is one [`qd_pc_hessian_product`]
/// at z = 0 along (diag, 0, 0) with no partners and no weight slot, the
/// same terms of tr(W H_eff), every element a resolvent in f^SA's blocks
/// (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"); its scratch
/// is that product's, `n_det` in [`degenerate_scratch`] every root's.
/// At dynamic weights `qd`'s third entry is the coordinates' weight slot,
/// ẇ^j_r at `r + n j` (the stacks' ẇ, whose share of f^SA's tangent
/// `phi` and `split` hold), and each π/4 reading's pairing gains
/// ⟨ẇ^j, ṗ⟩ over the reading's ṗ = ∂p/∂δ_P; `None` at fixed weights.
///
/// [`pc_hessian_product`]: crate::nevpt2::hessian_product::pc_hessian_product
/// [`qd_pc_hessian_product`]: crate::nevpt2::hessian_product::qd_pc_hessian_product
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`degenerate_scratch`]'s or an extent past the BLAS's 32-bit dispatch;
/// [`pc_hessian_product`]'s or [`qd_pc_hessian_product`]'s; a gemm's, a
/// copy's, a zero's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(phi.len(), pairs.len() * (stacks.0.len() / h_mo.len()))
        && eq!(split.len(), phi.len()),
    "φ and d are k a pair"
)]
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h is n_mo²")]
#[debug_requires(eq!(b_mo.len(), f.counts.aux * h_mo.len()), "B is n_aux n_mo²")]
#[debug_requires(
    qd.is_none_or(|(weights, w, _)| w.len() == weights.len() * weights.len()
        && vector.len() % weights.len().max(1) == 0),
    "W is n × n and the vectors a root each"
)]
#[debug_requires(
    qd.and_then(|(_, _, w_dot)| w_dot).is_none_or(|w_dot| qd.is_some_and(|(weights, _, _)| {
        w_dot.len() * h_mo.len() == weights.len() * stacks.0.len()
    })),
    "ẇ is one number a root and coordinate"
)]
#[debug_requires(
    eq!(stacks.0.len() % h_mo.len(), 0)
        && eq!(stacks.1.len() * h_mo.len(), stacks.0.len() * b_mo.len())
        && eq!(stacks.2.len() * h_mo.len(), stacks.0.len() * vector.len()),
    "the stacks are whole coordinates"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn degenerate_terms<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, qd): (Part<'_, f64>, Option<(&[f64], &[f64], Option<&[f64]>)>),
    (batch, floor, lwork): (Batch, f64, usize),
    (pairs, phi, split, energy): (&[[usize; 2]], &[f64], &[f64], f64),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    held: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<DegenerateTerms>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (t_h, t_b, t_c) = stacks;
    let (bq, n_det, k) = (b_mo.len(), vector.len(), t_h.len() / h_mo.len());
    if pairs.is_empty() {
        #[expect(clippy::disallowed_macros, reason = "the part, k² on the host")]
        let part = vec![0.0; k * k];
        return Ok(DegenerateTerms {
            part,
            rotation_shift: 0.0,
        });
    }
    let (need, pinned) = degenerate_scratch(f, n_det, k);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if held.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 degenerate pairs: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} they take",
            held.len()
        )));
    }
    let at = ReadingPoint {
        f,
        h_mo,
        b_mo,
        vector,
        strings,
        qd: qd.map(|(weights, w, w_dot)| QdReading { weights, w, w_dot }),
        batch,
        floor,
        lwork,
        energy,
        h_dot: t_h,
        c_dot: t_c,
    };
    let (mut slab, mut own) = split_at_mut(held, bq);
    let mut run = ReadingRun {
        sigma,
        host,
        host_info,
        work,
        pool,
        held: &mut own,
        scratch,
        info,
    };
    let mut readings = PairReadings::new(pairs, k);
    for p in 0..pairs.len() {
        degenerate_readings(gpu, &at, &mut readings, p..p + 1, &mut slab, &mut run)?;
        // The readings' scratch is free between two calls.
        let mut pairing = part_mut(run.held, 0, k);
        gpu.stream().zero(&mut pairing)?;
        degenerate_pairing(gpu, f, &t_b, &part(&slab, 0, bq), &mut pairing)?;
        readings.add_walk(p..p + 1, &read(gpu, run.host, &pairing)?);
    }
    degenerate_part(gpu, &at, &readings, phi, split, &mut slab, &mut run)
}
