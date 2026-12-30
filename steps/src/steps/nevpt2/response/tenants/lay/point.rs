//! The point's part of [`lay`](super::lay): its tenants on gpu0, group
//! by group under their marks ([`point_spans`]).

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSpans;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager};
use fb_mcscf::relaxed_hessian::Response;
use fb_mcscf::{fock, hessian};

use super::{Extents, Laid};

/// The point's tenants on gpu0, [`PreludeSpans`](super::super::PreludeSpans)' but its host ends.
pub(super) struct PointSpans {
    pub(super) strings: StringSpans,
    pub(super) sigmas: (SigmaSpans, SigmaSpans),
    pub(super) h_eff: Span<f64>,
    pub(super) eri: Span<f64>,
    pub(super) ppaa: Span<f64>,
    pub(super) papa: Span<f64>,
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) rdm: Span<f64>,
    pub(super) store: Span<f64>,
    pub(super) response: Response,
    pub(super) t: Span<f64>,
    pub(super) h_mo: Span<f64>,
    pub(super) b_mo: Option<Span<f64>>,
}

/// The point's tenants: the strings and sigmas, the active-space
/// integrals, the RDMs and Fock matrices, H's store, H̃'s response, and h
/// (and B) over every orbital.
///
/// # Errors
/// [`SigmaSpans::new`]'s.
pub(super) fn point_spans(c: &Extents<'_>, laid: &mut Laid) -> Result<PointSpans> {
    let (n, m, q, a, nc, sets) = (c.n, c.m, c.q, c.a, c.nc, c.sets);
    let dims = &c.shared.dims;
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    let strings = StringSpans::new(&mut laid.device, &mut laid.pinned, sets, true);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &sets.0, &sets.1);
    let sigmas = (sigma(&mut laid.device)?, sigma(&mut laid.device)?);
    laid.mark("the strings and sigmas");
    let h_eff = laid.device.span(a * a);
    let eri = laid.device.span(a4);
    let ppaa = laid.device.span(m2a2);
    let papa = laid.device.span(m2a2);
    let active_space = EriManager::active_space_scratch(&mut laid.device, &dims.eri, (m, a));
    laid.mark("the active-space integrals");
    let (gamma, gamma2) = (laid.device.span(a * a), laid.device.span(a4));
    let matrices = [m * m, m * m, m * m, c.count].map(|len| laid.device.span(len));
    let fock = laid.device.span(fock::scratch_len(n, m, a));
    let rdm = laid.device.span(rdm::scratch_len(a, c.dim));
    laid.mark("the RDMs and Fock matrices");
    let store = laid.device.span(hessian::store_len(n, m, nc, a));
    laid.mark("H's store");
    let response = Response::new(
        &mut laid.device,
        &mut laid.pinned,
        &sigmas.0,
        (&sets.0, &sets.1),
        (m, nc, a),
        (c.roots, 1),
    )
    .deflating(&mut laid.device, &mut laid.pinned);
    laid.mark("H̃'s response");
    let t = laid.device.span(n * m);
    let h_mo = laid.device.span(m * m);
    let b_mo = c.device_b.then(|| laid.device.span(q * m * m));
    let group = ["h over every orbital", "h and B over every orbital"][usize::from(c.device_b)];
    laid.mark(group);
    Ok(PointSpans {
        strings,
        sigmas,
        h_eff,
        eri,
        ppaa,
        papa,
        active_space,
        gamma,
        gamma2,
        matrices,
        fock,
        rdm,
        store,
        response,
        t,
        h_mo,
        b_mo,
    })
}
