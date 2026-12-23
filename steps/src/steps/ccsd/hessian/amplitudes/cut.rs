//! `ccsd_hessian_amplitudes`' cut: the batch and the sigma's phases from
//! `[ccsd] mem_per_gpu` ([`sizing`]) and gpu0's spans past the solve's
//! ([`layout`]), which `mem_budget` declares and the body carves.

use fb_cc::ccsd::hessian::amplitudes::{self, Layout as SolveLayout};
use fb_cc::eom::solve::Phases;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::flow::Step;

use super::CcsdHessianAmplitudesStep;
use crate::bus::Shared;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::Cut;

/// gpu0's spans past the solve's: ξ^x, a batch's `B^[x]`, M¹ and their
/// host ends, and h's.
pub(super) struct Spans {
    pub(super) xi: Span<f64>,
    pub(super) slab: Span<f64>,
    pub(super) m1: Span<f64>,
    pub(super) h_xi: Span<f64>,
    pub(super) h_slab: Span<f64>,
    pub(super) h_m1: Span<f64>,
    pub(super) h_h: Span<f64>,
}

/// gpu0's device bytes past the solve's at a batch of `s` atoms: ξ^x's
/// column, the batch's `B^[x]` and M¹, from a 64-byte boundary.
fn beside(cut: &Cut, (q, n): (usize, usize), s: usize) -> u64 {
    let mut l = Layout::new();
    let _ = (
        l.span::<f64>(cut.column()),
        l.span::<f64>(3 * s * q * n * n),
        l.span::<f64>(3 * q * q),
    );
    (l.bytes() as u64).next_multiple_of(64)
}

/// The solve's layout at the phases `p` and a ring of `space` pairs, the
/// step's spans after it on gpu0 at a batch of `s` atoms of `(q, n)`.
pub(super) fn layout(
    cut: &Cut,
    p: &Phases,
    space: usize,
    (q, n, s): (usize, usize, usize),
) -> (SolveLayout, Spans) {
    let mut l = amplitudes::layout(cut, p, space);
    let (d, h) = (&mut l.tenants.device, &mut l.tenants.pinned);
    let spans = Spans {
        xi: d.span(cut.column()),
        slab: d.span(3 * s * q * n * n),
        m1: d.span(3 * q * q),
        h_xi: h.span(cut.column()),
        h_slab: h.span(3 * s * q * n * n),
        h_m1: h.span(3 * q * q),
        h_h: h.span(n * n),
    };
    (l, spans)
}

/// The batch and the sigma's phases at `shared`: the most atoms whose
/// spans beside the solve leave it its least within `[ccsd]
/// mem_per_gpu`, and the phases cut from the rest.
///
/// # Errors
/// `InvalidConfig` for a set `[ccsd] mem_per_gpu` under one atom's spans
/// and the solve's least, naming the key and both bytes.
pub(super) fn sizing(shared: &Shared, cut: &Cut) -> Result<(usize, Phases)> {
    let options = shared.options::<CcsdStep>();
    let (q, n) = (shared.dims.eri.n_aux, shared.dims.n_ao);
    let least = amplitudes::least(cut, options.diis_space);
    let limit = options.grant(least + beside(cut, (q, n), 1));
    let s = (1..=shared.dims.n_atom)
        .rev()
        .find(|&s| least + beside(cut, (q, n), s) <= limit)
        .ok_or_else(|| {
            Error::config(format!(
                "[ccsd] mem_per_gpu = {limit}: the {} step takes at least {} bytes of gpu0, the \
                 first-order amplitudes' solve's {least} and one atom's first-order blocks",
                CcsdHessianAmplitudesStep::NAME,
                least + beside(cut, (q, n), 1)
            ))
        })?;
    let phases = amplitudes::phases(cut, limit - beside(cut, (q, n), s), options.diis_space)?;
    Ok((s, phases))
}
