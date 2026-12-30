//! The `eom_left` step's body: `fb_cc::eom::left::solve`, the left solve
//! (`docs/eom_ccsd.md`, "The solver"), over the step's guards, its ring
//! streams, the tenants carved from its lease and the SCF's, the core
//! Hamiltonian's, the MO store's, the amplitudes' and the right vectors'
//! outputs, then `fb_cc::eom::left::biorthonormalize`; the result kept in
//! the `Output`.

use fb_cc::ccsd::Vector;
use fb_cc::ccsd::lambda::{gpu_of, gpu0_of};
use fb_cc::eom::left::{self, Context, biorthonormalize, layout_of};
use fb_cc::eom::solve::{Options, Roots};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{Held, StepStreams, View};

use super::{EomLeftOutput, EomLeftStep};
use crate::bus::MainBus;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eom::EomStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;

/// The left solve into `out`, from the right vectors, then the left
/// vectors biorthonormalised to them.
///
/// # Errors
/// A phase's, a copy's or the solve's failure, its statuses among them;
/// `Numerical` naming a root whose left ω is off its right one by more
/// than `10 × [eom] tolerance`, or whose left vector is too
/// ill-conditioned to biorthonormalise; `InvalidConfig` with no device.
pub(super) fn solve(
    out: &mut EomLeftOutput,
    view: &View<'_, MainBus, EomLeftStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let options = view.shared().options::<EomStep>();
    if streams.gpus().is_empty() {
        return Err(Error::config("the eom_left step runs on a device"));
    }
    let (scf, core, store, ccsd, eom) = (
        view.read(ScfStep),
        view.read(CoreHamiltonianStep),
        view.read(MoStoreStep),
        view.read(CcsdStep),
        view.read(EomStep),
    );
    let (cut, p, subspace) = (out.cut, out.phases, out.subspace);
    let roots = out.omega.len();
    // The layout is every GPU's; a lease carves a span once.
    let tenants = || layout_of(&cut, &p, roots, subspace).map(|l| l.tenants);
    let n = streams.gpus().len();
    let on = (0..n)
        .map(|k| tenants().map(|t| gpu_of(scratch, k, t)))
        .collect::<Result<_>>()?;
    let zero = gpu0_of(scratch, tenants()?);
    let solver = layout_of(&cut, &p, roots, subspace)?.carve(scratch);
    let ctx = Context {
        cut,
        phases: p,
        eps: scf.epsilon(),
        store: [store.oo(), store.vo(), store.vv()],
        t1: ccsd.t1(),
        t2: ccsd.t2(),
    };
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;
    let EomLeftOutput {
        omega,
        residuals,
        l1,
        l2,
        overlaps,
        iterations,
        diagonal,
        work,
        ..
    } = out;
    let right = left::Right {
        omega: eom.omega(),
        vectors: Vector {
            singles: eom.r1(),
            doubles: eom.r2(),
        },
    };
    *iterations = left::solve(
        &ctx,
        held,
        &rings,
        left::Scratch {
            on,
            zero,
            solver,
            work,
            diagonal,
        },
        left::Operands {
            core_h: core.h(),
            c_mo: scf.c_device(),
            right,
        },
        Roots {
            omega,
            residuals,
            vectors: Vector {
                singles: &mut l1[..],
                doubles: &mut l2[..],
            },
        },
        &Options {
            tolerance: options.tolerance,
            max_iterations: options.max_iterations,
        },
    )?;
    let l = Vector {
        singles: &mut l1[..],
        doubles: &mut l2[..],
    };
    biorthonormalize(&cut, right, 10.0 * options.tolerance, l, overlaps)?;
    Ok(())
}
