//! `nevpt2_hessian_response`'s product (the step's doc, stage 4), in a
//! module of its own beside the step's body, which would pass its length's
//! cap with it: SC's [`sc_product_terms`] with its partners, or every
//! coordinate's [`pc_hessian_product`] at the run's floor, paired with the
//! coordinates' stacks by three gemms, what PC reports of it, and the
//! terms of the degenerate pairs PC's rule recorded ([`degenerate_terms`]).

use std::ops::DerefMut;

use fb_ci::sigma::Sigma;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Lease, PinnedScratch, widest};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::{
    Coordinates, ProductTerms, degenerate_pairs, degenerate_terms, sc_product_terms,
};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_scratch, product_len, qd_sc_hessian_product_scratch,
    sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::{
    hessian_tangents::Degenerate, pc_adjoint::HeldPool, pc_lift::Lift, sc::Class,
};

use super::LIFT_BOUND;
use super::qd_product::QdTerms;
use super::tenants::{BATCH, PcTenants, down};
use crate::DEFAULT_MEM_PER_GPU;
use crate::steps::{GPU0, OP_N, OP_T};

/// PC's walks at the run's floor and `syevd`'s work at every order of
/// its largest basis, `max(n_act³, 2 n_act²)`, as `nevpt2_response`'s,
/// and how a refused coordinate is named; none under SC.
#[derive(Clone, Copy)]
pub(super) struct Pc {
    /// `[hessian] pc_floor` ([`HessianTable::floor`](crate::HessianTable::floor)).
    pub(super) floor: f64,
    pub(super) lwork: usize,
    /// Whether `[hessian] coordinates` is written: a refused coordinate
    /// is named by its index there, else by its Cartesian label.
    pub(super) keyed: bool,
}

/// The fewest directions a chunk of the SC product takes: one direction
/// and its partner, two sets (`sc_hessian_product`'s least where
/// partnered); PC's, which has no partners, one; a QD state's, a
/// partnered pair's two directions and two partners, four sets.
const fn least_directions(pc: bool, qd: bool) -> usize {
    match (pc, qd) {
        (true, _) => 1,
        (false, true) => 4,
        (false, false) => 2,
    }
}

/// The directions a chunk of the product takes over `k` coordinates
/// (`docs/nevpt2_hessian.md`, "What it holds"): the widest, from
/// [`least_directions`] to the more of k and four under SC (every
/// coordinate's in one chunk, and a pair's two directions and two
/// partners) and to k under PC, whose [`sc_hessian_product_scratch`] or
/// [`pc_hessian_product_scratch`] is within `limit` (`[eri]
/// mem_per_gpu`, unset [`DEFAULT_MEM_PER_GPU`], the ERI's batch widths'
/// own), device and pinned: the step's limit, never what a cap leaves
/// (`docs/memory.md`, "Batched only"). The product takes its directions
/// in chunks of the most its scratch holds, so a narrower width costs
/// passes, not answers.
///
/// # Errors
/// `Unsupported` where not even the least fits, naming the key, its
/// value and the least's bytes; the scratch queries'.
pub(super) fn directions(
    f: &Functional,
    sigma: &SigmaSpans,
    (k, pc, qd): (usize, Option<Pc>, Option<usize>),
    limit: Option<u64>,
) -> Result<usize> {
    let bytes = |w: usize| {
        match (pc, qd) {
            (Some(pc), _) => pc_hessian_product_scratch(f, sigma, w, (BATCH, pc.lwork)),
            (None, Some(roots)) => qd_sc_hessian_product_scratch(f, sigma, roots, w, BATCH),
            (None, None) => sc_hessian_product_scratch(f, sigma, w, BATCH),
        }
        .map(|(device, pinned, _)| (8 * device, 8 * pinned))
    };
    let first = least_directions(pc.is_some(), qd.is_some());
    let least = bytes(first)?;
    let room = limit.unwrap_or(DEFAULT_MEM_PER_GPU);
    let last = match pc {
        Some(_) => k.max(first),
        None => k.max(4),
    };
    #[allow(
        clippy::disallowed_methods,
        reason = "a few widths, at most k, on the host"
    )]
    let widths: Vec<usize> = (first..=last).collect();
    widest(&widths, (room, room), |w| {
        bytes(w).unwrap_or((usize::MAX, usize::MAX))
    })
    .ok_or_else(|| {
        let key = match limit {
            Some(l) => format!("[eri] mem_per_gpu = {l}"),
            None => format!("[eri] mem_per_gpu unset, its default {DEFAULT_MEM_PER_GPU} B"),
        };
        let what = match (pc, qd) {
            (Some(_), _) => "the PC product's least, one direction,",
            (None, Some(_)) => "the SC-QD product's least, two directions and their partners,",
            (None, None) => "the SC product's least, one direction and its partner,",
        };
        Error::unsupported(format!(
            "nevpt2_hessian_response: {what} is {} B on gpu0 and {} B pinned, past {key}; \
             raise [eri] mem_per_gpu",
            least.0, least.1
        ))
    })
}

/// The product's terms, the contraction's.
pub(super) enum Product<'l> {
    Sc(ProductTerms),
    Pc(PcTerms<'l>),
    Qd(QdTerms),
}

impl Product<'_> {
    /// Σ ⟨t_i, product(t_j)⟩ over the `k` coordinates, `k × k`
    /// column-major, (i, j) at `i + k j`.
    pub(super) fn hvp(&self, k: usize) -> &[f64] {
        match self {
            Product::Sc(sc) => &sc.hvp,
            Product::Pc(pc) => &pc.hvp[..k * k],
            Product::Qd(qd) => &qd.hvp[..k * k],
        }
    }

    /// PC's degenerate pairs' part, `k × k` column-major; empty under SC.
    pub(super) fn degenerate(&self) -> &[f64] {
        match self {
            Product::Sc(_) | Product::Qd(_) => &[],
            Product::Pc(pc) => &pc.degenerate,
        }
    }
}

/// The product of the step's doc, stage 4, at the point `(h_mo, b_mo, vector)` and
/// `nevpt2_response`'s z^c `z`, over the coordinates' `stacks`: SC's [`sc_product_terms`]
/// where `pc` is none, else [`pc_terms`] at it in the tenants `t` of `lease` and `pool`'s
/// slabs, then the terms of PC's degenerate pairs, `records` along the Cartesians, in the
/// coordinates `q`. `end`, `h_work` and `work` are the layout's host end, host work and
/// device scratch.
///
/// # Errors
/// [`sc_product_terms`]' (`Numerical` naming every refused pair) or
/// [`pc_terms`]'; [`degenerate_pairs`]' and [`degenerate_terms`]'.
#[allow(
    clippy::too_many_arguments,
    reason = "the product's operands, as the two contractions take them"
)]
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
pub(super) fn product<'h, 'l, D: DeviceSliceMut<f64>>(
    (pc, t, lease, pool): (Option<Pc>, PcTenants, &'l Lease<'l>, &HeldPool),
    held: &mut Held<'_>,
    f: &Functional,
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z): (Part<'_, f64>, Part<'_, f64>),
    (stacks, (records, q)): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&[Degenerate], &Coordinates),
    ),
    (end, h_work, work): (&mut Option<PinnedScratch<'h, f64>>, &mut [f64], &mut D),
) -> Result<Product<'l>> {
    let Some(pc) = pc else {
        let terms = sc_product_terms(
            held.gpu(GPU0),
            f,
            point_mo,
            (sigma, strings),
            (vector, z, BATCH),
            stacks,
            (end, h_work),
            work,
        )?;
        return Ok(Product::Sc(terms));
    };
    let [mut products, mut paired] = t.products.map(|s| lease.device(GPU0, s));
    let mut info = lease.device(GPU0, t.info);
    let mut host_info = Some(lease.pinned(GPU0, t.h_info));
    let mut terms = pc_terms(
        held,
        (f, pc),
        point_mo,
        (&mut *sigma, strings),
        (vector, z),
        stacks,
        (&mut products, &mut paired),
        (&mut *end, &mut host_info, &mut *h_work),
        (&mut *work, &mut info, pool),
        lease.pinned(GPU0, t.h_hvp),
    )?;
    terms.pairs = degenerate_pairs(records)?;
    if terms.pairs.is_empty() {
        return Ok(Product::Pc(terms));
    }
    let _stage = scope!(info, "degenerate pairs");
    // φ^P_i and d^P_i, `i + k P`, from the Cartesian records: Σ_x Q_ix of
    // each, Q's row i at `i n_x`.
    let (k, np) = (q.k(), terms.pairs.len());
    let n_x = q.rows().len() / k.max(1);
    #[allow(clippy::disallowed_macros, reason = "two np k doubles on the host")]
    let (mut phi, mut split) = (vec![0.0; np * k], vec![0.0; np * k]);
    for d in records {
        let at = (terms.pairs.iter()).position(|p| *p == [d.p, d.q]);
        let at = at.unwrap_or_default();
        for i in 0..k {
            let q_ix = q.rows()[i * n_x + d.coordinate];
            phi[at * k + i] += q_ix * d.f;
            split[at * k + i] += q_ix * d.split;
        }
    }
    let got = degenerate_terms(
        held.gpu(GPU0),
        f,
        point_mo,
        (sigma, strings),
        vector,
        (BATCH, pc.floor, pc.lwork),
        (&terms.pairs, &phi, &split, terms.energy),
        stacks,
        &mut lease.device(GPU0, t.degenerate),
        (end, &mut host_info, h_work, pool),
        work,
        &mut info,
    )?;
    (terms.degenerate, terms.rotation_shift) = (got.part, got.rotation_shift);
    Ok(Product::Pc(terms))
}

/// What PC's product hands the step: Σ ⟨t_i, product(t_j)⟩, `k × k`
/// column-major, (i, j) at `i + k j`, not symmetrized; each class's
/// smallest kept metric eigenvalue over its largest, and its smallest
/// Schur-lift step t* over the coordinates, bohr, `None` where nothing
/// lifts; both in `Class::ALL`'s order; E_corr at the point; the
/// degenerate pairs, their part (`k × k` column-major, zero where there
/// are none) and the largest shift of E_corr in a turned basis.
pub(super) struct PcTerms<'l> {
    pub(super) hvp: PinnedScratch<'l, f64>,
    pub(super) kept: [f64; 8],
    pub(super) lift_step: [Option<f64>; 8],
    pub(super) energy: f64,
    pub(super) pairs: Vec<[usize; 2]>,
    pub(super) degenerate: Vec<f64>,
    pub(super) rotation_shift: f64,
}

/// [`PcTerms`] over the k coordinates' tangents `stacks` (ḣ, Ḃ and ċ,
/// `n_mo²`, `n_aux n_mo²` and `n_det` a coordinate, on gpu0): PC's
/// product at the point `(h_mo, b_mo, vector)`, the fixed multipliers
/// `z` and `pc`'s floor into `products` (every coordinate's,
/// [`product_len`] each, field by field), then `paired` = Ḣᵀ ḣ̄ + Ḃᵀ Λ̇ +
/// Ċᵀ ẏ by three gemms, read into `h_hvp`. `scratch`, the host end,
/// `info`, `host_info` and `work` hold the step's layout's, `pool` its
/// base walks' reports.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's 32-bit dispatch;
/// [`pc_hessian_product`]'s, as they stand (a pole among them, its kind
/// and message unchanged); [`lift_refusal`]'s; a gemm's or a read's
/// failure.
#[allow(
    clippy::too_many_arguments,
    reason = "pc_hessian_product's, the stacks in place of the directions"
)]
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
fn pc_terms<'h, 'l, D: DeviceSliceMut<f64>, E: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    (f, pc): (&Functional, Pc),
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z): (Part<'_, f64>, Part<'_, f64>),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (products, paired): (&mut E, &mut E),
    (end, host_info, work): (
        &mut Option<PinnedScratch<'h, f64>>,
        &mut Option<impl HostSliceMut<i32> + DerefMut<Target = [i32]>>,
        &mut [f64],
    ),
    (scratch, info, pool): (&mut D, &mut impl DeviceSliceMut<i32>, &HeldPool),
    h_hvp: PinnedScratch<'l, f64>,
) -> Result<PcTerms<'l>> {
    let (m2, n_det) = (f.n_mo() * f.n_mo(), vector.len());
    let bq = f.counts.aux * m2;
    let k = stacks.0.len() / m2;
    let len = k * product_len(f, n_det);
    let got = pc_hessian_product(
        held.gpu(GPU0),
        f,
        point_mo,
        (sigma, strings),
        vector,
        z,
        (BATCH, pc.floor, pc.lwork),
        stacks,
        &mut part_mut(products, 0, len),
        (end, host_info, work, pool),
        scratch,
        info,
    )?;
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::unsupported(format!(
                "nevpt2_hessian_response: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let ki = blas("k", k)?;
    // The product's fields over every direction: ḣ̄, then Λ̇, then ẏ.
    let fields = [
        (&stacks.0, 0, blas("n_mo²", m2)?),
        (&stacks.1, k * m2, blas("n_aux n_mo²", bq)?),
        (&stacks.2, k * (m2 + bq), blas("n_det", n_det)?),
    ];
    let gpu = held.gpu(GPU0);
    let pairing = &mut part_mut(paired, 0, k * k);
    for (i, (stack, at, rows)) in fields.into_iter().enumerate() {
        let field = part(products, at, k * usize::try_from(rows).unwrap_or_default());
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(
            OP_T, OP_N, ki, ki, rows, 1.0, stack, rows, &field, rows, beta, pairing, ki,
        )?;
    }
    lift_refusal(&got.lifts, pc.keyed)?;
    let hvp = down(held, h_hvp, paired, k * k)?;
    let mut kept = [0.0; 8];
    let mut lift_step = [None; 8];
    for (c, class) in got.energies.classes.iter().enumerate() {
        kept[c] = class.kept;
        let least = (got.lifts.iter()).fold(f64::INFINITY, |l, lifts| l.min(lifts[c].step));
        lift_step[c] = least.is_finite().then_some(least);
    }
    #[allow(clippy::disallowed_macros, reason = "the pairs' part, k² on the host")]
    let degenerate = vec![0.0; k * k];
    Ok(PcTerms {
        hvp,
        kept,
        lift_step,
        energy: got.energies.total,
        pairs: Vec::new(),
        degenerate,
        rotation_shift: 0.0,
    })
}

/// The one-root PC Hessian's refusal of a Schur lift within
/// [`LIFT_BOUND`] (`docs/nevpt2_hessian.md`, "PC") over each coordinate's
/// `lifts` along its own t, its CI part the CP response, so t\* is in
/// bohr: every coordinate and class under the bound named in one
/// `Numerical` with its t\*, by its index in `[hessian] coordinates`
/// where `keyed`, else by its atom and axis.
///
/// # Errors
/// `Numerical` as above.
fn lift_refusal(lifts: &[[Lift; 8]], keyed: bool) -> Status {
    let mut refused = Vec::new();
    for (i, classes) in lifts.iter().enumerate() {
        let name = match keyed {
            true => format!("coordinate {i}"),
            false => format!("atom {}'s {}", i / 3, ["x", "y", "z"][i % 3]),
        };
        for (class, lift) in Class::ALL.iter().zip(classes) {
            if lift.step < LIFT_BOUND {
                refused.push(format!(
                    "{name}, class {class:?}, t* {:.3e} bohr",
                    lift.step
                ));
            }
        }
    }
    match refused.is_empty() {
        true => Ok(()),
        false => Err(Error::numerical(format!(
            "nevpt2_hessian_response: the PC-NEVPT2 Hessian has no analytic form along these \
             coordinates: a null mode of a class's metric, lifted along each, reaches the cut \
             within {LIFT_BOUND:e} bohr, where the PC surface switches branch inside a \
             vibrational or finite-difference step; {}",
            refused.join("; ")
        ))),
    }
}
