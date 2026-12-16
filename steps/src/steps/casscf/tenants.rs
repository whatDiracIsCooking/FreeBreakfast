//! The `casscf` step's scratch, one layout for `mem_budget`'s declaration
//! and the body's carving ([`Tenants`]), in a module of its own beside the
//! step, which would pass its length's cap with it; and the `Output`'s
//! device arrays a later step reads, which only a child module can lend.

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, Layout, Span};
use fb_mcscf::solve;

use super::options::{CasscfStart, dim};
use super::{CasscfOutput, CasscfStep};
use crate::bus::Shared;
use crate::steps::carry::Carry;
use fb_ci::strings::StringSpans;

/// The start from `input`'s files: the orbitals' and the CI's host ends
/// and device copies, and the orbitals' carry into this run's overlap.
pub(super) struct StartSpans {
    pub(super) c: Span<f64>,
    pub(super) ci: Span<f64>,
    pub(super) h_c: Span<f64>,
    pub(super) h_ci: Span<f64>,
    pub(super) carry: Carry,
}

/// The step's scratch on gpu0: the start from `input`, the strings, the
/// two sigmas' tables (H₀'s and the response's H′), then the loop's
/// ([`solve::Spans`]); pinned, the start's and the strings' staging, then
/// the loop's.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) start: Option<StartSpans>,
    pub(super) strings: StringSpans,
    pub(super) sigmas: (SigmaSpans, SigmaSpans),
    pub(super) body: solve::Spans,
}

/// [`Tenants`] over `out`'s space; `lwork` is syevd's work at an order on
/// gpu0.
///
/// # Errors
/// `lwork`'s, [`SigmaSpans::new`]'s and [`solve::Spans::new`]'s.
pub(super) fn layout(
    shared: &Shared,
    out: &CasscfOutput,
    mut lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (dims, space) = (&shared.dims, &out.space);
    let options = shared.options::<CasscfStep>();
    let (n, block) = (dims.n_ao, dim(space)? * options.nroots);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let start = match options.start {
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
        }),
        CasscfStart::Scf => None,
    };
    let (na, nb) = space.electrons;
    let strings = StringSpans::new(&mut device, &mut pinned, &out.sets, na != nb);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &out.sets.0, &out.sets.1);
    let sigmas = (sigma(&mut device)?, sigma(&mut device)?);
    let body = solve::Spans::new(
        &mut device,
        &mut pinned,
        &dims.eri,
        (&sigmas.0, &out.sets.0, &out.sets.1),
        (n, space.n_core, space.n_act),
        options.nroots,
        lwork,
    )?;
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
