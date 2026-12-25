//! The inner-outer CPHF's side of the `hessian_response` step, under
//! `[scf.response] kept_pair_threshold` (`docs/hessian.md`, "The solver",
//! "The kept exchange"): its tenants in the plan, the localization and
//! the kept exchange's blocks in the body, and what a device cap's
//! refusal says of them.
//!
//! **The tenants.** On gpu0, after the response part's own
//! ([`ResponseSpans::layouts`], [`plan`]): the Pipek-Mezey localization's
//! (`df_hessian`'s, [`Localizing`]) and gpu0's buffer of the blocks; on
//! every other GPU its buffer alone, its step scratch. Each buffer is
//! [`EriManager::kept_exchange_len`]'s `f32` elements at `[scf.response]
//! max_kept_pairs` pairs, absent the all-pairs bound, `n_occ (n_occ + 1)
//! / 2`: the plan is made before the localization, which alone knows how
//! many pairs τ keeps (`docs/memory.md`, "Batched only").
//!
//! **The body.** The SCF's occupied orbitals localized ([`localize`],
//! U = `C_oᵀ S C_loc`), then [`EriManager::kept_exchange_blocks`] over
//! the MO store at τ into the buffers, refused naming `max_kept_pairs`
//! where the norms keep more ([`past_the_cap`]); the response part's run
//! solves each block's CPHF through them.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriManager, KeptExchange};
use fb_localization::{block_layout, check_blocks};
use fb_recipes::pcg::FlexibleCounts;
use fb_scf::hessian_response::ResponseSpans;

use super::HessianResponseStep;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::hessian::pieces::{Localizing, localize};
use crate::steps::scf::ScfOutput;
use fb_core::primitives::triangle_len;

/// `[scf.response] kept_pair_threshold`, τ, where it is set.
pub(crate) fn threshold(shared: &Shared) -> Option<f64> {
    shared.options::<HessianResponseStep>().kept_pair_threshold
}

/// The pairs the plan holds the kept exchange's blocks at:
/// `[scf.response] max_kept_pairs`, or every occupied pair where that is
/// fewer or the key is absent.
fn planned_pairs(shared: &Shared) -> usize {
    let o = shared.dims.n_beta;
    let all = triangle_len(o);
    let cap = shared.options::<HessianResponseStep>().max_kept_pairs;
    cap.map_or(all, |c| c.min(all))
}

/// Each GPU's buffer of the kept exchange at [`planned_pairs`] over
/// `gpus` GPUs, `f32` elements; `None` past a `usize`.
fn blocks_len(shared: &Shared, gpus: usize) -> Option<usize> {
    let dims = &shared.dims;
    let (o, v) = (dims.n_beta, dims.n_ao.saturating_sub(dims.n_beta));
    EriManager::kept_exchange_len(dims.eri.n_aux, (o, v), planned_pairs(shared), gpus)
}

/// What the plan holds the blocks at, for a message: `max_kept_pairs`'s
/// clause where the key is set, else the all-pairs bound.
fn held_at(shared: &Shared) -> String {
    let cap = shared.options::<HessianResponseStep>().max_kept_pairs;
    cap.map_or_else(
        || "the all-pairs bound".to_owned(),
        |c| format!("max_kept_pairs = {c}"),
    )
}

/// The inner-outer's tenants of the step's scratch: gpu0's localization
/// and its buffer of the blocks, after the response part's, and each
/// GPU's buffer, `len` `f32` elements.
pub(crate) struct KeptSpans {
    localizing: Localizing,
    gpu0: Span<f32>,
    len: usize,
}

/// `spans` with τ set over `gpus` GPUs: its solver's flexible tenants
/// ([`ResponseSpans::flexible`]) and the inner-outer's after them on gpu0;
/// as it is without τ. `mem_budget` declares the other GPUs' buffers
/// ([`declare`]) and the body carves them ([`build`]).
///
/// # Errors
/// `Unsupported` for occupied orbitals past the localization's kernels
/// or the buffer past a `usize`.
pub(crate) fn plan(
    shared: &Shared,
    spans: ResponseSpans,
    gpus: usize,
) -> Result<(ResponseSpans, Option<KeptSpans>)> {
    let Some(tau) = threshold(shared) else {
        return Ok((spans, None));
    };
    let mut spans = spans.flexible();
    let dims = &shared.dims;
    let (n, o, n_atom) = (dims.n_ao, dims.n_beta, dims.n_atom);
    check_blocks(n, n_atom, (o, o))?;
    let len = blocks_len(shared, gpus).ok_or_else(|| {
        Error::unsupported(format!(
            "[scf.response] kept_pair_threshold = {tau}: the kept exchange's blocks of {o} \
             occupied orbitals pass a usize"
        ))
    })?;
    let (device, pinned) = spans.layouts();
    let localizing = Localizing {
        block: block_layout(device, pinned, n, n_atom, o),
        c: device.span(n * o),
        w: device.span(n * o),
        u: device.span(o * o),
        h_c: pinned.span(n * o),
        h_w: pinned.span(n * o),
        h_u: pinned.span(o * o),
        h_sorted: pinned.span(o * o),
        h_centroids: pinned.span(4 * o),
        h_order: pinned.span(o),
    };
    let gpu0 = device.span(len);
    let kept = KeptSpans {
        localizing,
        gpu0,
        len,
    };
    Ok((spans, Some(kept)))
}

/// Every GPU but gpu0's buffer of the blocks, its step scratch, where
/// the plan has them.
pub(crate) fn declare(budget: &Budget<'_>, spans: Option<&KeptSpans>) {
    let Some(spans) = spans else {
        return;
    };
    for g in (0..budget.gpus()).filter(|&g| g != GPU0) {
        budget.scratch(g, Kind::Device, spans.len * size_of::<f32>());
    }
}

/// The kept pairs and each GPU's buffer of their blocks, which the
/// response part's run reads.
type Kept<'l> = (KeptExchange, Vec<DeviceScratch<'l, f32>>);

/// The kept exchange over the MO store `store` at τ on `gpus` GPUs, where
/// the plan laid out `spans`: the SCF's occupied orbitals localized on
/// gpu0 ([`localize`], against the overlap `s`), then
/// [`EriManager::kept_exchange_blocks`] into each GPU's buffer, carved
/// from `scratch`. `None` without τ.
///
/// # Errors
/// `InvalidConfig` where the plan holds no MO store; the localization's,
/// and [`EriManager::kept_exchange_blocks`]'s.
pub(crate) fn build<'l>(
    held: &mut Held<'_>,
    shared: &Shared,
    (scratch, spans, gpus): (&'l Lease<'_>, Option<KeptSpans>, usize),
    (scf, s): (&ScfOutput, &DeviceBuf<f64>),
    manager: &EriManager,
    store: Option<(&[f64], &[f64], &[f64])>,
) -> Result<Option<Kept<'l>>> {
    let (Some(spans), Some(tau)) = (spans, threshold(shared)) else {
        return Ok(None);
    };
    let store = store.ok_or_else(|| {
        Error::config("hessian_response: the inner-outer CPHF's plan holds no MO store")
    })?;
    let dims = &shared.dims;
    let (o, v, q) = (dims.n_beta, dims.n_ao - dims.n_beta, dims.eri.n_aux);
    let (_, u) = localize(held.gpu(GPU0), shared, scratch, spans.localizing, (scf, s))?;
    let len = spans.len;
    let mut blocks: Vec<DeviceScratch<'l, f32>> = std::iter::once(scratch.device(GPU0, spans.gpu0))
        .chain((1..gpus).map(|g| scratch.device(g, Layout::new().span::<f32>(len))))
        .collect();
    let mut parts: Vec<_> = blocks
        .iter_mut()
        .map(|b| {
            let l = b.len();
            part_mut(b, 0, l)
        })
        .collect();
    let kept = manager
        .kept_exchange_blocks(held, (o, v, q), store, &u, tau, &mut parts)
        .map_err(|e| past_the_cap(shared, e))?;
    drop(parts);
    log::info!(
        "hessian_response: the kept exchange keeps {} of {} occupied pairs at \
         kept_pair_threshold = {tau}",
        kept.pairs.len(),
        triangle_len(o)
    );
    Ok(Some((kept, blocks)))
}

/// The context [`crate::run`] puts on a device cap's refusal of a plan
/// with `[scf.response] kept_pair_threshold`: each GPU's bytes of the kept
/// exchange's blocks at the pairs the plan holds, so `max_kept_pairs`,
/// unsetting the key, or more GPUs, lowers them. `None` without the key.
pub(crate) fn kept_beside_the_cap(shared: &Shared) -> Option<String> {
    let tau = threshold(shared)?;
    let gpus = shared.config.resources.devices.len().max(1);
    let len = blocks_len(shared, gpus)?;
    let v = shared.dims.n_ao.saturating_sub(shared.dims.n_beta);
    Some(format!(
        "[scf.response] kept_pair_threshold = {tau}: each GPU holds {} bytes of the kept \
         exchange's blocks at {}, {} occupied pairs of {v}² floats over {gpus} GPU(s) with U \
         and its run of the store's (ai|Q) rows, planned before the localization keeps fewer; \
         set max_kept_pairs to the pairs the norms keep, unset the key and the CPHF is the \
         plain solve, or add GPUs",
        len * size_of::<f32>(),
        held_at(shared),
        planned_pairs(shared)
    ))
}

/// The kept exchange's refusal `error` with `[scf.response]
/// max_kept_pairs` set: its context names the key, which a buffer under
/// the pairs the norms keep is held at; as it is without the key.
pub(super) fn past_the_cap(shared: &Shared, error: Error) -> Error {
    match shared.options::<HessianResponseStep>().max_kept_pairs {
        Some(cap) if error.kind == ErrorKind::Unsupported => error.with_context(format!(
            "[scf.response] max_kept_pairs = {cap}: the plan holds each GPU's kept exchange \
             at {} occupied pairs; raise or unset the key to hold the pairs the norms keep",
            planned_pairs(shared)
        )),
        _ => error,
    }
}

/// The report line's clause of the inner-outer CPHF with τ set: its
/// counts ([`HessianResponseOutput::inner_outer`]), the outer's exact
/// fp64 product-columns and the inner's fp32 ones; empty without τ.
///
/// [`HessianResponseOutput::inner_outer`]: super::HessianResponseOutput::inner_outer
pub(crate) fn line(shared: &Shared, counts: FlexibleCounts) -> String {
    threshold(shared).map_or_else(String::new, |tau| {
        format!(
            ", inner-outer at kept_pair_threshold {tau:e}: {} exact fp64 and {} inner fp32 \
             product-columns, {} inner sweeps",
            counts.exact, counts.inner_fp32, counts.inner_sweeps
        )
    })
}
