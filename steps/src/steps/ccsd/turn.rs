//! The `ccsd` step's body: `fb_cc::ccsd::iteration::iterate`, the
//! closed-shell DF-CCSD iteration (`docs/ccsd.md`, "The phases"), over
//! the step's guards, its ring streams, the tenants carved from its lease
//! and the SCF's and the MO store's outputs; the widths logged and the
//! result kept in the `Output`. Its scopes are `scopes.rs`'s.

use fb_cc::ccsd::iteration::{self, Context, Gpu0, OnGpu, carve, carve_gpu0, tenants};
use fb_cc::ccsd::{Carved, Gpus, Vector};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{GpuStreams, Held, StepStreams, View};

use super::{CcsdOutput, CcsdStep};
use crate::bus::MainBus;
use crate::steps::log_widths;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;

/// The iteration into `out`: the start, then turns until `|ΔE|` and
/// `‖Δt‖` are under `[ccsd]`'s tolerances.
///
/// # Errors
/// A phase's, a copy's or the update's failure; `InvalidConfig` with no
/// device; `Numerical` at `max_iterations`, naming the last two.
pub(crate) fn iterate(
    out: &mut CcsdOutput,
    view: &View<'_, MainBus, CcsdStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let options = shared.options::<CcsdStep>();
    if streams.gpus().is_empty() {
        return Err(Error::config("the ccsd step runs on a device"));
    }
    let (cut, p) = (out.cut, out.phases);
    log_widths::<CcsdStep>(
        format_args!(
            "dress batches of {} aux rows, ladder blocks of {} virtuals, residual blocks of {} \
             occupied, within {} B ([ccsd] mem_per_gpu)",
            p.dress.width(),
            p.ladder.width(),
            p.residual.width(),
            options.grant(cut.least())
        ),
        p.ladder.width() == 1 && cut.v > 1,
    );
    let scf = view.read(ScfStep);
    let store = view.read(MoStoreStep);
    let layout = || tenants(&cut, &p, options.diis_space);
    let n = streams.gpus().len();
    // The layout is every GPU's; a lease carves a span once.
    let mut on: Vec<OnGpu<'_>> = (0..n).map(|k| carve(scratch, k, layout())).collect();
    let mut zero: Gpu0<'_> = carve_gpu0(scratch, layout());
    let ctx = Context {
        cut,
        phases: p,
        eps: scf.epsilon(),
        store: [store.oo(), store.vo(), store.vv()],
    };
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;
    let ended = iteration::iterate(
        &ctx,
        Gpus {
            guards: &mut held.all_gpus(),
            rings: &rings,
        },
        Carved {
            on: &mut on,
            zero: &mut zero,
        },
        &mut out.work,
        Vector {
            singles: &mut out.t1,
            doubles: &mut out.t2,
        },
        &iteration::Options {
            energy_tolerance: options.energy_tolerance,
            amplitude_tolerance: options.amplitude_tolerance,
            max_iterations: options.max_iterations,
            diis_space: options.diis_space,
        },
    )?;
    out.scf = scf.energy();
    (out.mp2, out.correlation, out.iterations) = (ended.mp2, ended.correlation, ended.iterations);
    (out.energy_change, out.update_norm) = (ended.energy_change, ended.update_norm);
    Ok(())
}

/// The ring stream of one GPU's step streams.
///
/// # Errors
/// `InvalidConfig` for a GPU without one.
pub(crate) fn ring_of(its: &GpuStreams) -> Result<&ForkStream> {
    (its.streams().first()).ok_or_else(|| Error::config("the ccsd step has a ring stream a GPU"))
}
