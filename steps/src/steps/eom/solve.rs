//! The `eom` step's body: `fb_cc::eom::solve::solve`, the EOM-CCSD solve
//! (`docs/eom_ccsd.md`, "The solver"), over the step's guards, its ring
//! streams, the tenants carved from its lease and the SCF's, the MO
//! store's and the amplitudes' outputs; the result kept in the `Output`.

use fb_cc::ccsd::Vector;
use fb_cc::eom::solve::{self, Context, layout, tenants};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{Held, StepStreams, View};

use super::{EomOutput, EomStep};
use crate::bus::MainBus;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;

/// The solve into `out`: the sigma's start, the Davidson over its turn,
/// and the Ritz vectors down into R1 and R2.
///
/// # Errors
/// A phase's, a copy's or the solve's failure, its statuses among them (a
/// complex pair, the kernel's flag, `MaxIterationsExceeded`);
/// `InvalidConfig` with no device.
pub(super) fn solve(
    out: &mut EomOutput,
    view: &View<'_, MainBus, EomStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let options = view.shared().options::<EomStep>();
    if streams.gpus().is_empty() {
        return Err(Error::config("the eom step runs on a device"));
    }
    let (scf, store, ccsd) = (
        view.read(ScfStep),
        view.read(MoStoreStep),
        view.read(CcsdStep),
    );
    let (cut, p, subspace) = (out.cut, out.phases, out.subspace);
    let roots = out.omega.len();
    // The layout is every GPU's; a lease carves a span once.
    let n = streams.gpus().len();
    let gpus = (0..n)
        .map(|k| tenants(&cut, &p).carve(scratch, k))
        .collect();
    let zero = tenants(&cut, &p).carve_gpu0(scratch);
    let solver = layout(&cut, &p, roots, subspace)?.carve(scratch);
    let ctx = Context {
        cut,
        phases: p,
        eps: scf.epsilon(),
        store: [store.oo(), store.vo(), store.vv()],
        t1: ccsd.t1(),
        t2: ccsd.t2(),
    };
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;
    let EomOutput {
        omega,
        residuals,
        r1,
        r2,
        iterations,
        diagonal,
        work,
        ..
    } = out;
    *iterations = solve::solve(
        &ctx,
        held,
        &rings,
        solve::Scratch {
            gpus,
            zero,
            solver,
            work,
            diagonal,
        },
        solve::Roots {
            omega,
            residuals,
            vectors: Vector {
                singles: r1,
                doubles: r2,
            },
        },
        &solve::Options {
            tolerance: options.tolerance,
            max_iterations: options.max_iterations,
        },
    )?;
    Ok(())
}
