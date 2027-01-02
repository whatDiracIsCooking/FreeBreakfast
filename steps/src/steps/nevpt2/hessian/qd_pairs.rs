//! `nevpt2_hessian_response`'s QD product and rotation rows at each
//! coupling pair (the step's doc, stages 4 and 5; `docs/nevpt2_hessian.md`,
//! "The QD Hessian"), in a module of their own beside the step's body,
//! which would pass its length's cap with them: the product's tenants
//! carved once ([`QdCarve`]), so that [`qd_state`] runs at W^P and again
//! at each pair's trace-0 W^PQ and kept z^c, and [`rotation`] at each
//! pair's kept MO adjoint (h̄, Λ, X), under
//! [`Nevpt2HessianRequest::coupling_pairs`](super::request::Nevpt2HessianRequest::coupling_pairs);
//! at dynamic weights each pair's product with the state's weight slot,
//! its ṗ and corrections kept ([`super::pairs_dw`]).

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part};
use fb_core_gpu::flow::Held;
use fb_mcscf::gradient::MoAdjoint;

use super::coordinates::to_cartesian;
use super::eigenvector::Nevpt2EigenvectorResponseOutput;
use super::pairs_dw::Keep;
use super::pc_qd::qd_state;
use super::product::{At, Run, Wz};
use super::qd_product::QdTerms;
use super::tenants::{PcTenants, copy_up};
use super::terms::{Turn, rotation, rows};
use crate::steps::GPU0;

/// The blocks a pair keeps, `files::PARTS`' `hvp` to `degenerate`.
pub(super) const BLOCKS: usize = 5;

/// A QD state's product's tenants carved once from [`PcTenants`] and SC's
/// partnered pair's two sets, each host end in its home between runs:
/// every coordinate's products and their pairing, the pair's two sets
/// (none under PC), PC's solver flag and its host end, the pairing's read
/// and the degenerate pairs' readings.
pub(super) struct QdCarve<'l> {
    pub(super) products: DeviceScratch<'l, f64>,
    pub(super) paired: DeviceScratch<'l, f64>,
    pub(super) pair: Option<[DeviceScratch<'l, f64>; 2]>,
    pub(super) info: DeviceScratch<'l, i32>,
    pub(super) h_info: Option<PinnedScratch<'l, i32>>,
    pub(super) h_hvp: Option<PinnedScratch<'l, f64>>,
    pub(super) degenerate: DeviceScratch<'l, f64>,
}

impl<'l> QdCarve<'l> {
    /// `t` and the pair's `pair` carved from `lease`.
    pub(super) fn carve(t: PcTenants, pair: Option<[Span<f64>; 2]>, lease: &'l Lease<'_>) -> Self {
        let [products, paired] = t.products.map(|s| lease.device(GPU0, s));
        Self {
            products,
            paired,
            pair: pair.map(|p| p.map(|s| lease.device(GPU0, s))),
            info: lease.device(GPU0, t.info),
            h_info: Some(lease.pinned(GPU0, t.h_info)),
            h_hvp: Some(lease.pinned(GPU0, t.h_hvp)),
            degenerate: lease.device(GPU0, t.degenerate),
        }
    }
}

/// What one pair's product and rotation rows are taken at.
pub(super) struct Of<'a> {
    /// Its W, `n × n`.
    pub(super) w: &'a [f64],
    /// Its z^c on the host.
    pub(super) z_core: &'a [f64],
    /// Its MO adjoint.
    pub(super) adjoint: MoAdjoint<'a>,
    /// The weight slot, `None` at fixed weights.
    pub(super) slot: Option<&'a [f64]>,
}

/// What a pair's product and rotation rows run in, beside [`Run`].
///
/// The product's tenants carved once, the multipliers' device buffers a
/// pair's kept quantities go up into, and the copies' host ends.
pub(super) struct PairTenants<'s, 'l, 'h, 'b> {
    pub(super) carve: &'s mut QdCarve<'l>,
    /// z^c on gpu0.
    pub(super) zc: &'s mut DeviceScratch<'l, f64>,
    pub(super) h_bar: &'s mut DeviceScratch<'l, f64>,
    pub(super) lambda: &'s mut DeviceScratch<'l, f64>,
    /// The coordinates' X(t) at the pair's adjoint.
    pub(super) x_t: &'s mut DeviceScratch<'l, f64>,
    /// The copies' host end.
    pub(super) io: &'s mut Option<PinnedScratch<'h, f64>>,
    /// B's host end.
    pub(super) b_end: &'s mut Option<PinnedScratch<'b, f64>>,
}

/// Each coupling pair P < Q's product and rotation rows, `ev`'s, into
/// `into`.
///
/// The product is at W^PQ = (R_P R_Qᵀ + R_Q R_Pᵀ)/2, trace 0, and the
/// pair's kept z^c, the rotation rows at its kept MO adjoint; a pair's
/// [`BLOCKS`] `x × x` blocks, `x` `at`'s, go after another's in row order
/// ([`rows`]' layout, in Cartesians), by [`one`]. At dynamic weights
/// (`dynamic`) each pair's product takes the state's weight slot, its ṗ
/// and corrections kept ([`Keep::after`]), and then the state's own at
/// (P, P) through the same path.
///
/// # Errors
/// `InvalidConfig` where `ev` keeps no pair; [`one`]'s and
/// [`Keep::after`]'s.
pub(super) fn each_pair<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    tenants: PairTenants<'_, '_, 'h, '_>,
    run: Run<'_, '_, 'h, D>,
    ev: &Nevpt2EigenvectorResponseOutput,
    into: &mut [f64],
    dynamic: Option<Keep<'_>>,
) -> Status {
    let (mut tenants, mut run, mut dynamic) = (tenants, run, dynamic);
    let (_, vectors) = ev.spectrum();
    let r = at.weights.len();
    let (q, keyed, x) = (at.q, at.keyed, at.x);
    let slot = dynamic.as_ref().and_then(|keep| keep.slot(q));
    let at_pairs = (0..r).flat_map(|p| (p + 1..r).map(move |q| (p, q)));
    for ((pair_at, (p, q_root)), into) in at_pairs
        .enumerate()
        .zip(into.chunks_exact_mut(BLOCKS * x * x))
    {
        let pair = ev.pair(pair_at).ok_or_else(|| {
            Error::config(format!(
                "nevpt2_hessian_response: nevpt2_eigenvector_response keeps no pair {pair_at}"
            ))
        })?;
        let (rp, rq) = (&vectors[p * r..][..r], &vectors[q_root * r..][..r]);
        let w: Vec<f64> = (0..r * r)
            .map(|ij| 0.5 * (rp[ij / r] * rq[ij % r] + rq[ij / r] * rp[ij % r]))
            .collect();
        let adjoint = MoAdjoint {
            h_bar: pair.h_bar,
            lambda: ([None, None], pair.lambda),
            x: pair.x,
        };
        let of = Of {
            w: &w[..],
            z_core: pair.z_core,
            adjoint,
            slot: slot.as_deref(),
        };
        let terms = one(held, at, &mut tenants, run.again(), &of, into)?;
        if let Some(keep) = dynamic.as_mut() {
            keep.after((q, keyed), Some(pair_at), &terms)?;
        }
    }
    let Some(mut keep) = dynamic else {
        return Ok(());
    };
    let (of, into) = keep.state(slot.as_deref());
    let terms = one(held, at, &mut tenants, run, &of, into)?;
    keep.after((q, keyed), None, &terms)
}

/// One pair's product and rotation rows at `of`, into `into`'s
/// [`BLOCKS`] `x × x` blocks ([`rows`]' layout, in Cartesians).
///
/// The product is at `of`'s W, z^c (up into `tenants`' `zc`) and weight
/// slot, the rotation rows at its adjoint (up into `h_bar` and `lambda`);
/// the product's terms are handed back.
///
/// # Errors
/// [`qd_state`]'s and [`rotation`]'s.
///
/// # Panics
/// If the copies' host end is not home: an earlier copy failed and took
/// it.
fn one<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    tenants: &mut PairTenants<'_, '_, 'h, '_>,
    run: Run<'_, '_, 'h, D>,
    of: &Of<'_>,
    into: &mut [f64],
) -> Result<QdTerms> {
    let mut run = run;
    let (q, keyed) = (at.q, at.keyed);
    let ((h_dot, _, _), rotating) = (at.stacks, at.rotating);
    let m2 = at.f.n_mo() * at.f.n_mo();
    let k = h_dot.len() / m2.max(1);
    let host = (tenants.io.take()).expect("the copies' host end is home");
    *tenants.io = Some(copy_up(held, host, of.z_core, &mut *tenants.zc)?);
    let wz = Wz {
        w: of.w,
        z: part(&*tenants.zc, 0, m2),
        w_dot: of.slot,
    };
    let terms = qd_state(held, at, wz, &mut *tenants.carve, run.again())?;
    let turn = Turn {
        point_mo: at.point_mo,
        stacks: rotating,
        h_bar: &mut *tenants.h_bar,
        lambda: &mut *tenants.lambda,
        x_t: &mut *tenants.x_t,
        io: &mut *tenants.io,
        b_end: &mut *tenants.b_end,
        end: run.end,
        work: run.work,
    };
    let turned = rotation(held, at.f, &of.adjoint, turn)?;
    let four = [
        &turned.tau[..],
        &turned.kappa,
        &turned.kappa_oo,
        &terms.degenerate,
    ];
    rows(into, &terms.hvp[..k * k], four, at.x);
    if keyed {
        to_cartesian(q, into);
    }
    Ok(terms)
}
