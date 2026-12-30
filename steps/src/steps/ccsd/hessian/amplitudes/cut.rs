//! `ccsd_hessian_amplitudes`' cut: the batch, the sigma's phases, the
//! first-order densities' and ζ's from `[ccsd] mem_per_gpu` ([`sizing`]),
//! gpu0's spans past the solve's and the densities' and ζ's tenants on
//! every GPU ([`layout`]), and the manager's tenants past them ([`manager`]), which
//! `mem_budget` declares and the body carves.

use fb_cc::ccsd::hessian::amplitudes::{self, Layout as SolveLayout};
use fb_cc::ccsd::hessian::store::{self, Tenants};
use fb_cc::eom::solve::{Phases, zeta};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::flow::Step;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::CcsdHessianAmplitudesStep;
use crate::bus::Shared;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::Cut;

/// gpu0's spans past the solve's: ξ^x, a batch's `B^[x]` (then its
/// `r^x`), M¹ and their host ends, and h's.
pub(super) struct Spans {
    pub(super) xi: Span<f64>,
    pub(super) slab: Span<f64>,
    pub(super) m1: Span<f64>,
    pub(super) h_xi: Span<f64>,
    pub(super) h_slab: Span<f64>,
    pub(super) h_m1: Span<f64>,
    pub(super) h_h: Span<f64>,
}

/// The cut `[ccsd] mem_per_gpu` makes: the atoms a batch, the sigma's
/// phases, the first-order densities' and ζ's.
#[derive(Clone, Copy)]
pub(crate) struct Sizing {
    pub(super) atoms: usize,
    pub(super) sigma: Phases,
    pub(super) densities: store::Phases,
    pub(super) zeta: zeta::Phases,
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

/// The densities' device bytes on each GPU at the phases `p`, from a
/// 64-byte boundary.
fn densities_bytes(cut: &Cut, p: &store::Phases) -> u64 {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    #[expect(
        clippy::let_underscore_must_use,
        reason = "only the layouts' byte counts are wanted, not the spans"
    )]
    let _ = store::layout(cut, p, &mut device, &mut pinned);
    (device.bytes() as u64).next_multiple_of(64)
}

/// The solve's layout at the sizing `z` and a ring of `space` pairs, the
/// step's spans after it on gpu0 at `(q, n)`, and the densities' tenants
/// and ζ's after those, the same spans on every GPU.
pub(super) fn layout(
    cut: &Cut,
    z: &Sizing,
    space: usize,
    (q, n): (usize, usize),
) -> (SolveLayout, Spans, Tenants, zeta::Tenants) {
    let s = z.atoms;
    let mut l = amplitudes::layout(cut, &z.sigma, space);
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
    let tenants = store::layout(cut, &z.densities, &mut *d, &mut *h);
    let zeta = zeta::Tenants::new(cut, &z.zeta, d, h);
    (l, spans, tenants, zeta)
}

/// The manager's tenants past the step's `past` bytes, `(device,
/// pinned)`: the derivative transform's records on gpu0, then the fit's
/// and pass two's at no Coulomb pair on every GPU. Each call's `past`,
/// then the end every GPU declares.
pub(super) fn manager(eri: &EriDims, n_atom: usize, past: (usize, usize)) -> [(usize, usize); 3] {
    let records = EriManager::transform_derivative_scratch(eri, past.into());
    let fit = EriManager::fit_scratch(eri, records.into());
    [
        records,
        fit,
        EriManager::three_center_scratch(eri, n_atom, 0, fit.into()),
    ]
}

/// The cut at `shared`: the sigma and the solve their least, then the
/// most atoms whose spans beside them leave the first-order densities
/// and ζ their leasts within `[ccsd] mem_per_gpu`, then the densities'
/// widest phases within the rest but ζ's least, ζ at its least, and what
/// those leave back to the sigma.
///
/// # Errors
/// `InvalidConfig` for a set `[ccsd] mem_per_gpu` under the solve's
/// least, one atom's spans, the densities' least and ζ's, naming the key
/// and both bytes.
pub(super) fn sizing(shared: &Shared, cut: &Cut) -> Result<Sizing> {
    let options = shared.options::<CcsdStep>();
    let (q, n) = (shared.dims.eri.n_aux, shared.dims.n_ao);
    let space = options.diis_space;
    let solve = amplitudes::least(cut, space);
    let least = store::Phases::least(cut).next_multiple_of(64);
    let zeta_least = zeta::Phases::least(cut).next_multiple_of(64);
    let one = solve + beside(cut, (q, n), 1) + least + zeta_least;
    let limit = options.grant(one);
    let s = (1..=shared.dims.n_atom)
        .rev()
        .find(|&s| solve + beside(cut, (q, n), s) + least + zeta_least <= limit)
        .ok_or_else(|| {
            Error::config(format!(
                "[ccsd] mem_per_gpu = {limit}: the {} step takes at least {one} bytes of gpu0, \
                 the first-order amplitudes' solve's {solve}, one atom's first-order blocks and \
                 the first-order densities' {least} and ζ's {zeta_least}",
                CcsdHessianAmplitudesStep::NAME,
            ))
        })?;
    let rest = limit - solve - beside(cut, (q, n), s) - zeta_least;
    let widest = store::Phases::within(cut, u64::MAX)?;
    let densities = if densities_bytes(cut, &widest) <= rest {
        widest
    } else {
        store::Phases::within(cut, rest)?
    };
    let sigma = limit - beside(cut, (q, n), s) - densities_bytes(cut, &densities) - zeta_least;
    Ok(Sizing {
        atoms: s,
        sigma: amplitudes::phases(cut, sigma, space)?,
        densities,
        zeta: zeta::Phases::within(cut, zeta::Phases::least(cut))?,
    })
}
