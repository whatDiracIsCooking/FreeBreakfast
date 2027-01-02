//! `nevpt2_hessian_response`'s product (the step's doc, stage 4), in a
//! module of its own beside the step's body, which would pass its length's
//! cap with it: the directions a batch or a chunk of it takes
//! ([`directions`]), one root's SC product ([`sc_product`]; its PC one is
//! [`super::pc_batches`]'), and what each hands the step ([`Product`]).
//! The operands the products share are its child module's ([`operands`]).

mod operands;

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{DeviceSliceMut, Part};
use fb_core_gpu::flow::Held;
use fb_mrpt::functional::Functional;
use fb_mrpt::nevpt2::hessian::{ProductTerms, sc_product_terms};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product_scratch, qd_pc_hessian_product_scratch,
    qd_pc_uniform_hessian_product_scratch, qd_sc_hessian_product_scratch,
    sc_hessian_product_scratch,
};
pub(super) use operands::{At, DegenerateTenants, Run, Wz};

use super::batches::{batched, slab_len};
use super::pc_batches::PcTerms;
use super::qd_product::QdTerms;
use super::refusals::rounding;
use super::tenants::BATCH;
use crate::DEFAULT_MEM_PER_GPU;
use crate::steps::GPU0;

/// PC's walks at the run's floor and `syevd`'s work at every order of
/// its largest basis, `max(n_act³, 2 n_act²)`, as `nevpt2_response`'s
/// (under the uniform perturber space the roots' stacks', n times it),
/// how a refused coordinate is named, and whether the space is the
/// uniform one; none under SC.
#[derive(Clone, Copy)]
pub(super) struct Pc {
    /// `[hessian] pc_floor` ([`HessianTable::floor`](crate::HessianTable::floor)).
    pub(super) floor: f64,
    pub(super) lwork: usize,
    /// Whether `[hessian] coordinates` is written: a refused coordinate
    /// is named by its index there, else by its Cartesian label.
    pub(super) keyed: bool,
    /// `[nevpt2] perturbers = "uniform"`: a QD state's product is
    /// [`qd_pc_uniform_hessian_product`](fb_mrpt::nevpt2::hessian_product::qd_pc_uniform_hessian_product).
    pub(super) uniform: bool,
    /// `[hessian] root`, the QD state a uniform lift's refusal names.
    pub(super) state: usize,
}

/// The fewest directions a chunk of the SC product takes: one direction
/// and its partner, two sets (`sc_hessian_product`'s least where
/// partnered); PC's at one root, which has no partners, one; a QD
/// state's, a partnered pair's two directions and two partners, four
/// sets, PC's too, whose partners pair a refused pair for the Schur
/// lift's block refusal, but the uniform space's, which takes none, one.
const fn least_directions(pc: Option<Pc>, qd: bool) -> usize {
    match (pc, qd) {
        (Some(_), false) | (Some(Pc { uniform: true, .. }), true) => 1,
        (_, true) => 4,
        (None, false) => 2,
    }
}

/// The directions a chunk of the product takes over `k` coordinates of
/// `n_det` determinants a root, a batch of them where it is taken by
/// [`batches`](super::batches::batches) (`docs/nevpt2_hessian.md`, "What
/// it holds"): the widest, from
/// [`least_directions`] to the more of k and four under SC (every
/// coordinate's in one chunk, and a pair's two directions and two
/// partners) and to k under PC, whose [`sc_hessian_product_scratch`] or
/// [`pc_hessian_product_scratch`] is within `limit` (`[eri]
/// mem_per_gpu`, unset [`DEFAULT_MEM_PER_GPU`], the ERI's batch widths'
/// own), device and pinned: the step's limit, never what a cap leaves
/// (`docs/memory.md`, "Batched only"). One root's PC batch is charged its
/// Ḃ and products ([`slab_len`]) beside the scratch, and its limit, the
/// key unset, is the more of the default and one direction's bytes, so
/// that only a set key refuses it. A narrower width costs passes, not
/// answers.
///
/// # Errors
/// `Unsupported` where not even the least fits, naming the key, its
/// value and the least's bytes; the scratch queries'.
pub(super) fn directions(
    f: &Functional,
    sigma: &SigmaSpans,
    k: usize,
    n_det: usize,
    pc: Option<Pc>,
    qd: Option<usize>,
    limit: Option<u64>,
) -> Result<usize> {
    let batched = batched(pc, qd.is_some());
    let slab = if batched { slab_len(f, n_det) } else { 0 };
    let bytes = |w: usize| {
        match (pc, qd) {
            (Some(pc), Some(roots)) if pc.uniform => {
                qd_pc_uniform_hessian_product_scratch(f, sigma, roots, w, (BATCH, pc.lwork))
            }
            (Some(pc), Some(roots)) => {
                qd_pc_hessian_product_scratch(f, sigma, roots, w, (BATCH, pc.lwork))
            }
            (Some(pc), None) => pc_hessian_product_scratch(f, sigma, w, (BATCH, pc.lwork)),
            (None, Some(roots)) => qd_sc_hessian_product_scratch(f, sigma, roots, w, BATCH),
            (None, None) => sc_hessian_product_scratch(f, sigma, w, BATCH),
        }
        .map(|(device, pinned, _)| (8 * (device + w * slab), 8 * pinned))
    };
    let first = least_directions(pc, qd.is_some());
    let least = bytes(first)?;
    let floor = if batched { least.0.max(least.1) } else { 0 };
    let room = limit.unwrap_or(DEFAULT_MEM_PER_GPU.max(floor as u64));
    let last = match (pc, qd) {
        (Some(pc), Some(_)) if pc.uniform => k.max(first),
        (Some(_), None) => k.max(first),
        _ => k.max(4),
    };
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
            (Some(pc), Some(_)) if pc.uniform => {
                "the uniform PC-QD product's least, one direction,"
            }
            (Some(_), Some(_)) => "the PC-QD product's least, two directions and their partners,",
            (Some(_), None) => "the PC product's least, one direction,",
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
pub(super) enum Product {
    Sc(ProductTerms),
    Pc(PcTerms),
    Qd(QdTerms),
}

impl Product {
    /// Σ ⟨t_i, product(t_j)⟩ over the `k` coordinates, `k × k`
    /// column-major, (i, j) at `i + k j`.
    pub(super) fn hvp(&self, k: usize) -> &[f64] {
        match self {
            Self::Sc(sc) => &sc.hvp,
            Self::Pc(pc) => &pc.hvp[..k * k],
            Self::Qd(qd) => &qd.hvp[..k * k],
        }
    }

    /// PC's degenerate pairs' part, `k × k` column-major, a PC-QD
    /// state's too; empty under SC.
    pub(super) fn degenerate(&self) -> &[f64] {
        match self {
            Self::Sc(_) => &[],
            Self::Qd(qd) => &qd.degenerate,
            Self::Pc(pc) => &pc.degenerate,
        }
    }
}

/// SC's product at `at` and `nevpt2_response`'s z^c `z`,
/// [`sc_product_terms`] over the whole stacks with the partners.
///
/// # Errors
/// [`sc_product_terms`]' (`Numerical` naming every refused pair), then
/// SC's conditioning refusal ([`rounding`]).
pub(super) fn sc_product<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    z: Part<'_, f64>,
    run: Run<'_, '_, '_, D>,
) -> Result<ProductTerms> {
    let terms = sc_product_terms(
        held.gpu(GPU0),
        at.f,
        at.point_mo,
        (run.sigma, at.strings),
        (at.vectors, z, BATCH),
        at.stacks,
        (run.end, run.h_work),
        run.work,
    )?;
    rounding(terms.reports.iter().map(std::slice::from_ref))?;
    Ok(terms)
}
