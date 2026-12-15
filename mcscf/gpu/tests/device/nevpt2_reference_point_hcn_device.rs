//! `common::reference_point`'s second golden (tier 4, #4055, #4060): the
//! carried `hcn_sto3g`'s reference point, all-electron, at its `active`
//! [5, 6, 7, 8], CAS(4,4), which the Schur lift (#4041) runs on, and its
//! physical tangents.
//!
//! **The point** (`hcn_sto3gs_point_is_canonical_and_takes_its_tangents`):
//! the one-root DF-CASSCF converged in the test from the committed start
//! (`tests/data/nevpt2_point_hcn_sto3g_c.npy`,
//! `tools/emit/nevpt2_reference_point.py`, PySCF's at |g| 1.0e-10 and
//! 1.4e-14 hartree off the golden) in the helper's gauge
//! ([`GAUGE`]), against the golden's `energies.casscf` within its
//! `tolerances.analytic`, 1e-8 hartree. The start is converged, so the
//! solve runs a macro iteration or two to its own |g| < 1e-8 (`Sa`'s
//! assert, its count on its line), and E is stationary there: the two
//! differ at second order in |g|, far under the bar.
//!
//! **The point is canonical and still converged**: at the canonical,
//! gauged orbitals |g_SA| is under the solve's tolerance
//! ([`water::SA_CONV_TOL_GRAD`]), and f^SA's off-diagonal core and virtual
//! blocks are under 1e-8, the bar `hessian_tangents::tangents` refuses
//! past. A core–core or virtual–virtual rotation and a sign leave E and
//! |g|, so both hold at the solve's own rounding; before #4060 the gauge
//! negated the active orbital 8 alone without its CI and γ, and |g_SA| was
//! 5.1e-3. Then [`Physical::run`] and [`Physical::along`] over the
//! golden's nine coordinates succeed, every CP column's unreduced
//! residual under the response tolerance 1e-10.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};

use crate::common;

use common::reference_point::{self, GAUGE, Golden, Physical};
use common::water::{self, EriS, Run, Sa, Shared};

/// The golden.
const CASE: &str = "hcn_sto3g";
/// f's off-diagonal inactive pairs: `hessian_tangents`' refusal.
const CANONICAL: f64 = 1e-8;
/// Every CP column's unreduced residual.
const RESIDUAL: f64 = 1e-10;

/// What the probe saw at the point.
#[derive(Default)]
struct Got {
    energy: f64,
    gradient: f64,
    /// The largest |f^SA_pq|, p ≠ q, over the core and over the virtuals.
    off_diagonal: f64,
    residual: f64,
    coordinates: usize,
}

struct ProbeOutput {
    sa: Sa,
    physical: Physical,
    got: Got,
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
        let (device, pinned) = reference_point::least(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Golden>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.water.c.clone())
            .gauged(GAUGE);
        let physical = Physical::new(s, budget, (&mut device, &mut pinned))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            physical,
            got: Got::default(),
        })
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
        let w = &s.water;
        let (m, nc, v0) = (w.n_mo, w.n_core, w.n_core + w.n_act);
        let ProbeOutput { sa, physical, got } = out;
        let mut scratch = lease.device(0, physical.scratch());
        sa.run(s, manager, held, lease, |held, mut p| {
            got.energy = p.energies[0];
            got.gradient = p.gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
            for (begin, end) in [(0, nc), (v0, m)] {
                for i in begin..end {
                    for j in (begin..end).filter(|&j| j != i) {
                        got.off_diagonal = got.off_diagonal.max(p.f_sa[i + m * j].abs());
                    }
                }
            }
            let inputs = physical.run(s, manager, held, lease, &mut p)?;
            got.residual = inputs.residuals.iter().fold(0.0, |l, r| l.max(r.abs()));
            let rows = &s.extra.coordinates;
            physical.along(s, held, &p, &inputs, rows, &mut scratch)?;
            got.coordinates = rows.len();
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
fn hcn_sto3gs_point_is_canonical_and_takes_its_tangents() {
    let (golden, point) = Golden::load(CASE);
    let basis = golden.basis.clone();
    let plan = water::run_on(point, (&basis, "cc-pvdz-jkfit"), Probe, golden);
    let golden = &plan.bus().shared.extra;
    let got = &plan.output(Probe).got;
    let off = (got.energy - golden.energy).abs();
    println!(
        "{}: E {:.12} against the golden's {:.12}, off {off:.1e} (bar {:e}); |g_SA| {:.1e} \
         (bar {:e}), f's off-diagonal core and virtual {:.1e} (bar {CANONICAL:e}); the \
         tangents along {} coordinates, the CP columns' residual {:.1e} (bar {RESIDUAL:e})",
        golden.name,
        got.energy,
        golden.energy,
        golden.bar,
        got.gradient,
        water::SA_CONV_TOL_GRAD,
        got.off_diagonal,
        got.coordinates,
        got.residual
    );
    assert!(
        off <= golden.bar,
        "the CASSCF energy is {off:e} off the golden's"
    );
    assert!(
        got.gradient < water::SA_CONV_TOL_GRAD,
        "|g_SA| is {:e} at the canonical point",
        got.gradient
    );
    assert!(
        got.off_diagonal < CANONICAL,
        "f's off-diagonal core or virtual block reaches {:e}",
        got.off_diagonal
    );
    assert!(
        got.residual < RESIDUAL,
        "a CP column's residual is {:e}",
        got.residual
    );
}
