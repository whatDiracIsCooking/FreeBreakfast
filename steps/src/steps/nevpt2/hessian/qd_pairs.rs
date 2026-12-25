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

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part};
use fb_core_gpu::flow::Held;
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::Coordinates;
use fb_mcscf::nevpt2::hessian_tangents::Degenerate;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;

use super::coordinates::to_cartesian;
use super::eigenvector::Nevpt2EigenvectorResponseOutput;
use super::pairs_dw::Keep;
use super::pc_qd::qd_state;
use super::product::Pc;
use super::qd_product::QdTerms;
use super::tenants::{PcTenants, copy_up};
use super::terms::{rotation, rows};
use crate::steps::GPU0;

/// The blocks a pair keeps, `files::PARTS`' `hvp` to `degenerate`.
pub(super) const BLOCKS: usize = 5;

/// A QD state's product's tenants carved once from [`PcTenants`] and SC's
/// partnered pair's two sets, each host end in its home between runs:
/// every coordinate's products and their pairing, the pair's two sets,
/// PC's solver flag and its host end, the pairing's read and the
/// degenerate pairs' readings.
pub(super) struct QdCarve<'l> {
    pub(super) products: DeviceScratch<'l, f64>,
    pub(super) paired: DeviceScratch<'l, f64>,
    pub(super) two: DeviceScratch<'l, f64>,
    pub(super) swap: DeviceScratch<'l, f64>,
    pub(super) info: DeviceScratch<'l, i32>,
    pub(super) h_info: Option<PinnedScratch<'l, i32>>,
    pub(super) h_hvp: Option<PinnedScratch<'l, f64>>,
    pub(super) degenerate: DeviceScratch<'l, f64>,
}

impl<'l> QdCarve<'l> {
    /// `t` and the pair's `pair` carved from `lease`.
    pub(super) fn carve(t: PcTenants, pair: [Span<f64>; 2], lease: &'l Lease<'_>) -> Self {
        let [products, paired] = t.products.map(|s| lease.device(GPU0, s));
        let [two, swap] = pair.map(|s| lease.device(GPU0, s));
        Self {
            products,
            paired,
            two,
            swap,
            info: lease.device(GPU0, t.info),
            h_info: Some(lease.pinned(GPU0, t.h_info)),
            h_hvp: Some(lease.pinned(GPU0, t.h_hvp)),
            degenerate: lease.device(GPU0, t.degenerate),
        }
    }
}

/// What a pair's product and rotation rows are taken at, beside W^PQ and
/// its kept quantities: the functional, PC's floor (none under SC), PC's
/// degenerate records and the coordinates, whether they are keyed (the
/// rows brought back to Cartesians), the point `(h_mo, b_mo)`, the
/// strings, the roots at their weights, and the coordinates' stacks, (ḣ,
/// Ḃ, ċ) the product's and (ḣ, Ḃ, κ, κ_nr) the rotation's.
pub(super) struct At<'a> {
    pub(super) f: &'a Functional,
    pub(super) pc: Option<Pc>,
    pub(super) q: (&'a [Degenerate], &'a Coordinates, bool),
    pub(super) point_mo: (Part<'a, f64>, Part<'a, f64>),
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) roots: (&'a [f64], Part<'a, f64>),
    #[allow(
        clippy::type_complexity,
        reason = "the product's stacks and the rotation's"
    )]
    pub(super) stacks: (
        (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
        (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    ),
}

/// The QD product ([`qd_state`]) at `at` and `(w, z^c, ẇ)`, W^P or a
/// pair's W^PQ and z^c the state's or the pair's, ẇ the coordinates'
/// weight slot (`None` at fixed weights), over `carve`'s
/// tenants and `pool`'s slabs; `end`, `h_work` and `work` the step's host
/// end, host work and device scratch.
///
/// # Errors
/// [`qd_state`]'s.
#[allow(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
pub(super) fn product<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    sigma: &mut Sigma<'_>,
    (w, z, w_dot): (&[f64], Part<'_, f64>, Option<&[f64]>),
    tenants: (&mut QdCarve<'_>, &HeldPool),
    (end, h_work, work): (&mut Option<PinnedScratch<'h, f64>>, &mut [f64], &mut D),
) -> Result<QdTerms> {
    let (records, q, _) = at.q;
    let ((h_dot, b_dot, c_dot), _) = at.stacks;
    qd_state(
        held,
        (at.f, at.pc, (records, q)),
        at.point_mo,
        (sigma, at.strings),
        at.roots,
        (w, z),
        (h_dot, b_dot, c_dot, w_dot),
        tenants,
        (end, h_work),
        work,
    )
}

/// What one pair's product and rotation rows are taken at: its W, its
/// z^c on the host, its MO adjoint and the weight slot (`None` at fixed
/// weights).
pub(super) type Of<'a> = (&'a [f64], &'a [f64], MoAdjoint<'a>, Option<&'a [f64]>);

/// Each coupling pair P < Q's product at W^PQ = (R_P R_Qᵀ + R_Q R_Pᵀ)/2,
/// trace 0, and its kept z^c (up into `zc`), and its rotation rows at its
/// kept MO adjoint (up into `(h_bar, lambda)`), `ev`'s, into `into`, a
/// pair's [`BLOCKS`] `x × x` blocks after another's in row order
/// ([`rows`]' layout, in Cartesians), by [`one`]; over `carve`'s tenants
/// and `pool`'s slabs, `io`, `b_end`, `end`, `h_work` and `work` the
/// step's host ends, host work and device scratch. At dynamic weights
/// (`into`'s [`Keep`]) each pair's product takes the state's weight slot, its ṗ
/// and corrections kept ([`Keep::after`]), and then the state's own at
/// (P, P) through the same path.
///
/// # Errors
/// `InvalidConfig` where `ev` keeps no pair; [`one`]'s and
/// [`Keep::after`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the sigma, the pairs, their buffers, the tenants, the ends and into"
)]
#[allow(
    clippy::type_complexity,
    reason = "the buffers and ends, as the calls take them"
)]
pub(super) fn each_pair<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    sigma: &mut Sigma<'_>,
    bufs: (
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    tenants: (&mut QdCarve<'_>, &HeldPool),
    ios: (
        &mut Option<PinnedScratch<'h, f64>>,
        &mut Option<PinnedScratch<'_, f64>>,
    ),
    ends: (&mut Option<PinnedScratch<'h, f64>>, &mut [f64], &mut D),
    (ev, (into, x), mut dynamic): (
        &Nevpt2EigenvectorResponseOutput,
        (&mut [f64], usize),
        Option<Keep<'_>>,
    ),
) -> Status {
    let (mut bufs, mut tenants, mut ios, mut ends) = (bufs, tenants, ios, ends);
    let (_, vectors) = ev.spectrum();
    let r = at.roots.0.len();
    let (_, q, keyed) = at.q;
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
        let of = (&w[..], pair.z_core, adjoint, slot.as_deref());
        let args = (&mut bufs, &mut tenants, &mut ios, &mut ends);
        let terms = one(held, at, &mut *sigma, args, of, (into, x))?;
        if let Some(keep) = dynamic.as_mut() {
            keep.after((q, keyed), Some(pair_at), &terms)?;
        }
    }
    let Some(mut keep) = dynamic else {
        return Ok(());
    };
    let (of, into) = keep.state(slot.as_deref());
    let args = (&mut bufs, &mut tenants, &mut ios, &mut ends);
    let terms = one(held, at, &mut *sigma, args, of, (into, x))?;
    keep.after((q, keyed), None, &terms)
}

/// One pair's product at `of`'s W, z^c (up into `zc`) and weight slot,
/// and its rotation rows at `of`'s adjoint (up into `(h_bar, lambda)`),
/// into `into`'s [`BLOCKS`] `x × x` blocks ([`rows`]' layout, in
/// Cartesians); the product's terms handed back.
///
/// # Errors
/// [`product`]'s and [`rotation`]'s.
///
/// # Panics
/// If the copies' host end is not home: an earlier copy failed and took
/// it.
#[allow(
    clippy::type_complexity,
    reason = "the buffers and ends, as the calls take them"
)]
fn one<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    sigma: &mut Sigma<'_>,
    ((zc, h_bar, lambda), (carve, pool), (io, b_end), (end, h_work, work)): (
        &mut (
            &mut DeviceScratch<'_, f64>,
            &mut DeviceScratch<'_, f64>,
            &mut DeviceScratch<'_, f64>,
        ),
        &mut (&mut QdCarve<'_>, &HeldPool),
        &mut (
            &mut Option<PinnedScratch<'h, f64>>,
            &mut Option<PinnedScratch<'_, f64>>,
        ),
        &mut (&mut Option<PinnedScratch<'h, f64>>, &mut [f64], &mut D),
    ),
    (w, z_core, adjoint, slot): Of<'_>,
    (into, x): (&mut [f64], usize),
) -> Result<QdTerms> {
    let (_, q, keyed) = at.q;
    let ((h_dot, _, _), rotating) = at.stacks;
    let m2 = at.f.n_mo() * at.f.n_mo();
    let k = h_dot.len() / m2.max(1);
    let host = io.take().expect("the copies' host end is home");
    **io = Some(copy_up(held, host, z_core, &mut **zc)?);
    let wz = (w, part(&**zc, 0, m2), slot);
    let ends = (&mut **end, &mut **h_work, &mut **work);
    let terms = product(held, at, &mut *sigma, wz, (&mut **carve, pool), ends)?;
    let turned = rotation(
        held,
        at.f,
        at.point_mo,
        &adjoint,
        (&mut **h_bar, &mut **lambda),
        (&mut **io, &mut **b_end),
        rotating,
        (&mut **end, &mut **work),
    )?;
    let four = [
        &turned.tau[..],
        &turned.kappa,
        &turned.kappa_oo,
        &terms.degenerate,
    ];
    rows(into, (&terms.hvp[..k * k], four), x);
    if keyed {
        to_cartesian(q, into);
    }
    Ok(terms)
}
