//! The `ccsd_lambda` step's body: `fb_cc::ccsd::lambda::iterate`, the Λ
//! iteration (`docs/ccsd_gradient.md`, "Λ", the iteration), over the
//! step's guards, its ring streams, the tenants carved from its lease,
//! the converged amplitudes, the core Hamiltonian and the SCF's orbitals;
//! the widths logged and the result kept in the `Output`. Its scopes are
//! the iteration's (`start`, a `turn` and its `update`), which
//! `steps/tests/device/ccsd_lambda_device.rs` keeps.

use fb_cc::ccsd::lambda::{self, Context, Gpu0, OnGpu, gpu_of, gpu0_of, layout_of};
use fb_cc::ccsd::{Carved, Gpus, Vector};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{Held, StepStreams, View};

use super::{CcsdLambdaOutput, CcsdLambdaStep};
use crate::bus::MainBus;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::log_widths;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;

/// The iteration into `out`: the start, then turns until the update's
/// largest element is under `[ccsd_lambda] tolerance`.
///
/// # Errors
/// A phase's, a copy's or the update's failure; `InvalidConfig` with no
/// device; `MaxIterationsExceeded` at `[ccsd_lambda] max_iterations`, naming the last
/// update's largest element.
pub(super) fn iterate(
    out: &mut CcsdLambdaOutput,
    view: &View<'_, MainBus, CcsdLambdaStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let options = shared.options::<CcsdLambdaStep>();
    let space = shared.options::<CcsdStep>().diis_space;
    if streams.gpus().is_empty() {
        return Err(Error::config("the ccsd_lambda step runs on a device"));
    }
    let (cut, p) = (out.cut, out.phases);
    log_widths::<CcsdLambdaStep>(
        format_args!(
            "Λ blocks of {} occupied (B_vv {}), ladder blocks of {} virtuals, density batches \
             of {} aux rows and ladder rows of {} virtuals",
            p.lambda.width(),
            if p.lambda.resident() {
                "resident"
            } else {
                "streamed"
            },
            p.ladder.width(),
            p.density.batch(),
            p.density.width(),
        ),
        p.lambda.width() == 1 && cut.o > 1,
    );
    let scf = view.read(ScfStep);
    let store = view.read(MoStoreStep);
    let ccsd = view.read(CcsdStep);
    let core = view.read(CoreHamiltonianStep);
    let layout = || layout_of(&cut, &p, space);
    let n = streams.gpus().len();
    let mut on: Vec<OnGpu<'_>> = (0..n).map(|k| gpu_of(scratch, k, layout())).collect();
    let mut zero: Gpu0<'_> = gpu0_of(scratch, layout());
    let ctx = Context {
        cut,
        phases: p,
        eps: scf.epsilon(),
        store: [store.oo(), store.vo(), store.vv()],
    };
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;
    let CcsdLambdaOutput { l1, l2, work, .. } = out;
    let ended = lambda::iterate(
        &ctx,
        Gpus {
            guards: &mut held.all_gpus(),
            rings: &rings,
        },
        Carved {
            on: &mut on,
            zero: &mut zero,
        },
        work,
        lambda::Start {
            t: Vector {
                singles: ccsd.t1(),
                doubles: ccsd.t2(),
            },
            core_h: core.h(),
            c_mo: scf.c_device(),
        },
        Vector {
            singles: l1,
            doubles: l2,
        },
        &lambda::Options {
            tolerance: options.tolerance,
            max_iterations: options.max_iterations,
            diis_space: space,
        },
    )?;
    out.iterations = ended.iterations;
    (out.update, out.update_norm) = (ended.update, ended.update_norm);
    Ok(())
}
