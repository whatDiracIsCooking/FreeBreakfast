//! The `casscf` step's scratch, one layout for `mem_budget`'s declaration
//! and the body's carving ([`Tenants`]), in a module of its own beside the
//! step, which would pass its length's cap with it; and the `Output`'s
//! device arrays a later step reads, which only a child module can lend.

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, Layout, Span};
use fb_mcscf::solve;

use super::CasscfOutput;
use super::options::CasscfStart;
use crate::bus::Shared;
use crate::steps::carry::{Carry, Extrapolation};
use crate::steps::casci::body::Strings;

/// The start from `input`'s files: the orbitals' and the CI's host ends
/// and device copies, and the orbitals' carry into this run's overlap;
/// with `[casscf] earlier_input`, the earlier orbitals' device copy and
/// host end, and their [`Extrapolation`].
pub(super) struct StartSpans {
    pub(super) c: Span<f64>,
    pub(super) ci: Span<f64>,
    pub(super) h_c: Span<f64>,
    pub(super) h_ci: Span<f64>,
    pub(super) carry: Carry,
    pub(super) earlier: Option<(Span<f64>, Span<f64>, Extrapolation)>,
}

/// The step's scratch on gpu0: the start from `input`, the strings, the
/// two sigmas' tables (H₀'s and the response's H′), then the loop's
/// ([`solve::Spans`]); pinned, the start's and the strings' staging, then
/// the loop's. Over a restricted space the strings are its sets, the α
/// copy with the space's tables, and the sigmas' and the loop's tenants
/// are over the space ([`SigmaSpans::restricted`],
/// [`solve::Spans::restricted`]).
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) start: Option<StartSpans>,
    pub(super) strings: Strings,
    pub(super) sigmas: (SigmaSpans, SigmaSpans),
    pub(super) body: solve::Spans,
}

/// [`Tenants`] over `out`'s space; `lwork` is syevd's work at an order on
/// gpu0.
///
/// # Errors
/// `lwork`'s, the sigma's and the loop's refusals.
pub(super) fn layout(
    shared: &Shared,
    out: &CasscfOutput,
    mut lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (dims, space) = (&shared.dims, &out.space);
    let (n, block) = (dims.n_ao, out.dim() * out.nroots);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let start = match out.start {
        CasscfStart::Input => Some(StartSpans {
            c: device.span(n * n),
            ci: device.span(block),
            h_c: pinned.span(n * n),
            h_ci: pinned.span(block),
            carry: Carry::new(
                (&mut device, &mut pinned),
                (n, space.n_core, space.n_act),
                &mut lwork,
            )?,
            earlier: match out.earlier {
                Some(_) => Some((
                    device.span(n * n),
                    pinned.span(n * n),
                    Extrapolation::new(
                        (&mut device, &mut pinned),
                        (n, space.n_core, space.n_act),
                        &mut lwork,
                    )?,
                )),
                None => None,
            },
        }),
        CasscfStart::Scf => None,
    };
    let (na, nb) = space.electrons;
    let strings = Strings::new(&mut device, &mut pinned, &out.sets, na != nb);
    let (alpha, beta) = &out.sets;
    let sigma = |device: &mut Layout| match &out.ras {
        None => SigmaSpans::new(device, alpha, beta),
        Some((_, s, e)) => SigmaSpans::restricted(device, alpha, beta, (s, e)),
    };
    let sigmas = (sigma(&mut device)?, sigma(&mut device)?);
    let tables = (&sigmas.0, alpha, beta);
    let body = match &out.ras {
        None => solve::Spans::new(
            &mut device,
            &mut pinned,
            &dims.eri,
            tables,
            (n, space.n_core, space.n_act),
            out.nroots,
            lwork,
        )?,
        Some((spec, _, _)) => solve::Spans::restricted(
            &mut device,
            &mut pinned,
            &dims.eri,
            tables,
            (n, space.n_core, spec, out.hold_ras1),
            out.nroots,
            lwork,
        )?,
    };
    Ok(Tenants {
        device,
        pinned,
        start,
        strings,
        sigmas,
        body,
    })
}

/// The solution's device arrays a later step reads on gpu0, the gradient's
/// (`docs/casscf_gradient.md`, "Steps"): beside the step, since a child
/// module reads its `Output`'s fields.
impl CasscfOutput {
    /// The canonical orbitals, `n_ao × n_ao`: core, active, virtual.
    pub(crate) fn c(&self) -> &DeviceBuf<f64> {
        &self.c
    }

    /// Root r's CI vector at `[r dim, (r + 1) dim)`, the full layout.
    pub(crate) fn vectors(&self) -> &DeviceBuf<f64> {
        &self.vectors
    }
}
