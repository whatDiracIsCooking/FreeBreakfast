//! `common::reference_point`'s second golden (tier 4, #4055): the carried
//! `hcn_sto3g`'s reference point, all-electron, at its `active`
//! [5, 6, 7, 8], CAS(4,4), which the Schur lift (#4041) runs on.
//!
//! **The point** (`hcn_sto3gs_point_reaches_its_golden`): the one-root
//! DF-CASSCF converged in the test from the committed start
//! (`tests/data/nevpt2_point_hcn_sto3g_c.npy`,
//! `tools/emit/nevpt2_reference_point.py`, PySCF's at |g| 1.0e-10 and
//! 1.4e-14 hartree off the golden) in the helper's gauge
//! ([`GAUGE`]), against the golden's `energies.casscf` within its
//! `tolerances.analytic`, 1e-8 hartree. The start is converged, so the
//! solve runs a macro iteration or two to its own |g| < 1e-8 (`Sa`'s
//! assert, its count on its line), and E is stationary there: the two
//! differ at second order in |g|, far under the bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};

use crate::common;

use common::reference_point::{GAUGE, Golden};
use common::water::{self, Cas, EriS, Run, Sa, Shared};

/// The golden.
const CASE: &str = "hcn_sto3g";

struct ProbeOutput {
    sa: Sa,
    energy: f64,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Golden>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Golden>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Golden>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Golden>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Golden>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Golden>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.water.c.clone())
            .gauged(GAUGE);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput { sa, energy: 0.0 })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Golden>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let energy = &mut out.energy;
        out.sa.run(s, manager, held, lease, |_, p| {
            *energy = p.energies[0];
            Ok(())
        })
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Golden>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Golden>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The point (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hcn_sto3gs_point_reaches_its_golden() {
    let (golden, point) = Golden::load(CASE);
    let basis = golden.basis.clone();
    let plan = water::run_on(point, (&basis, "cc-pvdz-jkfit"), Probe, golden);
    let golden = &plan.bus().shared.extra;
    let energy = plan.output(Probe).energy;
    let off = (energy - golden.energy).abs();
    println!(
        "{}: E {energy:.12} against the golden's {:.12}, off {off:.1e} (bar {:e})",
        golden.name, golden.energy, golden.bar
    );
    assert!(
        off <= golden.bar,
        "the CASSCF energy is {off:e} off the golden's"
    );
}
