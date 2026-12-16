//! `common::point_casscf_hessian` (tier 4, #4267; `docs/nevpt2_hessian.md`,
//! "The single-state assembly", "The bars"): E_cas's share of the carried
//! golden `nh3_cs_sto3g`'s one-root Hessian at its reference point
//! (`common::reference_point`, #4031), the state-specific CASSCF Hessian
//! E_xy + E_xλ λ^y over the point's own CP columns.
//!
//! - **Check (d)**: the sum in the golden's coordinates, Q H Qᵀ
//!   (`coordinates.vectors`), against its `casscf.hessian`, every element of
//!   all twelve rows within its `casscf.bar` element (2.8e-8 to 5.5e-8
//!   hartree/bohr²). E_cas is stationary at the point, so its whole
//!   Hessian is defined there, the A″ block included.
//! - **The asymmetry** before symmetrizing, Cartesian, under 1e-9 of max
//!   |H|: the CP residuals through the first-order form.
//! - **The sum over atoms per axis** of the symmetrized H under 1e-7
//!   hartree/bohr²: translational invariance at the device bar.
//!
//! The point is the harness's converged one-root DF-CASSCF, no random
//! input; its energy against the golden's within `tolerances.analytic` and
//! each CP column's unreduced residual under the response tolerance 1e-10
//! are its own preconditions, checked first.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals_host::df_hessian::{sum_rule, symmetrize};
use fb_integrals_host::pool::HostPool;

use crate::common;

use common::point_casscf_hessian::{self, Parts, PointCasscfHessian};
use common::reference_point::{self, GAUGE, Golden, Inputs, Physical};
use common::water::{self, EriS, Run, Sa, Shared};

/// The golden.
const CASE: &str = "nh3_cs_sto3g";
/// The host pool's threads.
const THREADS: usize = 8;
/// Every CP column's unreduced residual.
const RESIDUAL: f64 = 1e-10;
/// The asymmetry, of max |H|.
const ASYMMETRY: f64 = 1e-9;
/// The sum over atoms per axis, hartree/bohr².
const SUM_RULE: f64 = 1e-7;

/// The bus's extra: the golden and the host terms' pool.
struct Extra {
    golden: Golden,
    pool: HostPool,
}

/// What the probe saw.
struct Got {
    energy: f64,
    inputs: Inputs,
    parts: Parts,
}

struct ProbeOutput {
    cas: PointCasscfHessian,
    sa: Sa,
    physical: Physical,
    got: Option<Got>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Extra>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>) {
        let (point, body) = (reference_point::least(s), point_casscf_hessian::least(s));
        on.bytes(EriS, point.0.max(body.0), point.1.max(body.1));
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = PointCasscfHessian::new(s, budget, (&mut device, &mut pinned))?;
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.water.c.clone())
            .gauged(GAUGE);
        let physical = Physical::new(s, budget, (&mut device, &mut pinned))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            cas,
            sa,
            physical,
            got: None,
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let ProbeOutput {
            cas,
            sa,
            physical,
            got,
        } = out;
        sa.run(s, manager, held, lease, |held, mut p| {
            let energy = p.energies[0];
            let inputs = physical.run(s, manager, held, lease, &mut p)?;
            let parts = cas.run(s, manager, held, lease, &p, &inputs, &s.extra.pool)?;
            *got = Some(Got {
                energy,
                inputs,
                parts,
            });
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// Every check, over one run (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_points_casscf_hessian_is_the_goldens() {
    let (golden, point) = Golden::load(CASE);
    let basis = golden.basis.clone();
    let pool = HostPool::new(THREADS).expect("the host pool");
    let plan = water::run_on(
        point,
        (&basis, "cc-pvdz-jkfit"),
        Probe,
        Extra { golden, pool },
    );
    let s = &plan.bus().shared;
    let golden = &s.extra.golden;
    let output = plan.output(Probe);
    let got = output.got.as_ref().expect("the probe ran");
    let n3 = 3 * s.water.molecule.natoms() as usize;

    // The point.
    let off = (got.energy - golden.energy).abs();
    println!(
        "{}: E {:.12} against the golden's {:.12}, off {off:.1e} (bar {:e})",
        golden.name, got.energy, golden.energy, golden.bar
    );
    assert!(
        off <= golden.bar,
        "the CASSCF energy is {off:e} off the golden's"
    );
    let worst = largest(&got.inputs.residuals);
    println!("the CP columns: residuals at most {worst:.1e}");
    assert!(worst <= RESIDUAL, "a CP column's residual is {worst:e}");

    // The sum, its asymmetry and its sum rule, Cartesian.
    let Parts { exy, cp } = &got.parts;
    let mut h: Vec<f64> = exy.iter().zip(cp).map(|(a, b)| a + b).collect();
    let scale = largest(&h);
    let asymmetry = symmetrize(&mut h, n3);
    let rule = sum_rule(&h, n3);
    println!(
        "max |H| {scale:.3e} (E_xy {:.3e}, E_xλ λ^y {:.3e}); asymmetry {asymmetry:.1e} (bar \
         {:.1e}); sum rule {rule:.1e} (bar {SUM_RULE:e})",
        largest(exy),
        largest(cp),
        ASYMMETRY * scale
    );
    assert!(
        asymmetry <= ASYMMETRY * scale,
        "the asymmetry is {asymmetry:e}, past {:e}",
        ASYMMETRY * scale
    );
    assert!(rule <= SUM_RULE, "the sum rule is {rule:e}");

    // Check (d): Q H Qᵀ against casscf.hessian within casscf.bar.
    let q = &golden.coordinates;
    let rows = |key: &str| -> Vec<Vec<f64>> {
        (golden.doc["casscf"][key]
            .as_array()
            .expect("the rows")
            .iter())
        .map(|row| {
            (row.as_array().expect("a row").iter())
                .map(|v| v.as_f64().expect("a number"))
                .collect()
        })
        .collect()
    };
    let (want, bar) = (rows("hessian"), rows("bar"));
    assert_eq!(
        (q.len(), want.len(), bar.len()),
        (n3, n3, n3),
        "twelve rows"
    );
    let mut worst = (0.0_f64, 0, 0, 0.0);
    for i in 0..n3 {
        for j in 0..n3 {
            let mut v = 0.0;
            for x in 0..n3 {
                for y in 0..n3 {
                    v += q[i][x] * h[x * n3 + y] * q[j][y];
                }
            }
            let ratio = (v - want[i][j]).abs() / bar[i][j];
            if ratio > worst.0 {
                worst = (ratio, i, j, (v - want[i][j]).abs());
            }
        }
    }
    let (ratio, i, j, miss) = worst;
    println!(
        "Q H Qᵀ against casscf.hessian: worst ({}, {}) [{} × {}] off {miss:.2e}, {ratio:.3} of its \
         bar {:.2e}",
        golden.labels[i], golden.labels[j], golden.irreps[i], golden.irreps[j], bar[i][j]
    );
    assert!(
        ratio <= 1.0,
        "({}, {}) is {miss:e} off casscf.hessian, past its bar {:e}",
        golden.labels[i],
        golden.labels[j],
        bar[i][j]
    );
}
