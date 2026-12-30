//! The `ccsd_density` step's body (`docs/ccsd_gradient.md`, "The dressed
//! densities", "The generalized Fock matrix and the invariance", "The
//! Z-vector"): `fb_cc::ccsd::density::densities` and `finish`
//! over the step's guards, rings and lease, and the energy identity; and
//! `ccsd_density.json`'s record and its read.

use fb_cc::ccsd::density::{self, Gpu0, OnGpu, layout_of};
use fb_cc::ccsd::{Carved, Gpus, Vector};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{Held, StepStreams, View};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{CcsdDensityOutput, CcsdDensityStep, RECORD};
use crate::bus::MainBus;
use crate::files::read_back;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::gradient::CcsdLambdaStep;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::log_widths;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;

/// The fields of `ccsd_density.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    electronic_energy: f64,
    identity: f64,
    asymmetry_occupied: f64,
    asymmetry_virtual: f64,
}

impl CcsdDensityOutput {
    /// `tr D`.
    pub(super) fn trace(&self) -> f64 {
        let n = self.cut.f + self.cut.o + self.cut.v;
        self.d.iter().step_by(n + 1).fold(0.0, |s, x| s + x)
    }

    /// `ccsd_density.json` (the module doc's "Its files").
    pub(super) fn record(&self) -> Value {
        json!({
            "frozen_orbitals": self.cut.f,
            "active_occupied_orbitals": self.cut.o,
            "virtual_orbitals": self.cut.v,
            "electronic_energy": self.energy,
            "identity": self.identity,
            "asymmetry_occupied": self.asymmetry.0,
            "asymmetry_virtual": self.asymmetry.1,
            "trace": self.trace(),
        })
    }

    /// The fields of `ccsd_density.json` a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them.
    pub(super) fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<CcsdDensityStep, _>(RECORD, record)?;
        (self.energy, self.identity) = (r.electronic_energy, r.identity);
        self.asymmetry = (r.asymmetry_occupied, r.asymmetry_virtual);
        Ok(())
    }
}

/// The step's body: `fb_cc::ccsd::density::densities` over the step's
/// guards, its ring streams, the tenants carved from its lease, the MO
/// store, the core Hamiltonian, the SCF's orbitals, the amplitudes and the
/// multipliers; then the energy identity and `fb_cc::ccsd::density::finish`
/// on the host, ℓ³, x and the asymmetries.
///
/// # Errors
/// A phase's, a copy's or a product's failure; `InvalidConfig` with no
/// device.
pub(super) fn densities(
    out: &mut CcsdDensityOutput,
    view: &View<'_, MainBus, CcsdDensityStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    if streams.gpus().is_empty() {
        return Err(Error::config("the ccsd_density step runs on a device"));
    }
    let (cut, p) = (out.cut, out.phases);
    log_widths::<CcsdDensityStep>(
        format_args!(
            "dress batches of {} aux rows, ladder rows of {} virtuals (B_vv {}), density \
             batches of {} aux rows",
            p.dress.width(),
            p.density.width(),
            if p.density.resident() {
                "resident"
            } else {
                "streamed"
            },
            p.density.batch(),
        ),
        p.density.batch() == 1 && cut.q > 1,
    );
    let (scf, store) = (view.read(ScfStep), view.read(MoStoreStep));
    let (ccsd, lambda) = (view.read(CcsdStep), view.read(CcsdLambdaStep));
    let core = view.read(CoreHamiltonianStep);
    // The layout is every GPU's; a lease carves a span once.
    let layout = || layout_of(&cut, &p);
    let n = streams.gpus().len();
    let mut on: Vec<OnGpu<'_>> = (0..n).map(|k| OnGpu::carve(scratch, k, layout())).collect();
    let mut zero = Gpu0::carve(scratch, layout());
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;
    let CcsdDensityOutput {
        d, g3, fg, work, ..
    } = out;
    let energy = density::densities(
        &cut,
        &p,
        Gpus {
            guards: &mut held.all_gpus(),
            rings: &rings,
        },
        Carved {
            on: &mut on,
            zero: &mut zero,
        },
        work,
        density::Inputs {
            store: [store.oo(), store.vo(), store.vv()],
            core_h: core.h(),
            c_mo: scf.c_device(),
            t: Vector {
                singles: ccsd.t1(),
                doubles: ccsd.t2(),
            },
            l: Vector {
                singles: lambda.l1(),
                doubles: lambda.l2(),
            },
        },
        density::Outputs { d, g3, fg },
    )?;
    out.energy = energy;
    out.identity = energy + view.shared().e_nuc - ccsd.energy();
    out.asymmetry = density::finish(&cut, scf.epsilon(), &out.fg, &mut out.rhs, &mut out.x);
    Ok(())
}
