//! `common::point_lagrangian` (tier 4; `docs/nevpt2_gradient.md`,
//! "The single-state Lagrangian", "The bars"): the SC Lagrangian at the
//! carried golden `nh3_cs_sto3g`'s reference point (`common::reference_point`,
//! the one-root DF-CASSCF converged in the test from the committed start
//! and gauged), all-electron, at its `active` [3, 5], and the SC nuclear
//! gradient taken from it through the derivative pass and the host's sum.
//!
//! - **The Lagrangian**: the Z-vector's unreduced residual at or under
//!   the response tolerance, 1e-10, and the symmetry gate's six blocks
//!   under 1e-8.
//! - **The SC gradient** against the golden's `sc.gradient` (PySCF's DF
//!   SC-NEVPT2 over the same aux set, a fourth-order central difference of
//!   re-converged energies, `n_atom × 3`): every component within 1e-6
//!   hartree/bohr, first order in ‖g‖ and the Z-vector's residual; and its
//!   sum over the atoms under 1e-8 a component, translational invariance,
//!   which holds term by term to the pass's rounding.
//!
//! The point is the converged one: the Lagrangian relies on its
//! stationarity, and no input is random.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::gradient;

use crate::common;

use common::point_lagrangian::{self, PointLagrangian};
use common::reference_point::{GAUGE, Golden};
use common::water::{self, Cas, EriS, Run, Sa, Shared};

/// The golden.
const CASE: &str = "nh3_cs_sto3g";
/// The Z-vector's unreduced residual.
const RESIDUAL: f64 = 1e-10;
/// The gate's blocks.
const GATE: f64 = 1e-8;
/// A gradient component against the golden's.
const BAR: f64 = 1e-6;
/// The sum over the atoms, a component.
const TRANSLATION: f64 = 1e-8;

/// What the probe saw.
#[derive(Default)]
struct Got {
    energy: f64,
    e_corr: f64,
    residual: f64,
    products: usize,
    asymmetry: [f64; 6],
    gradient: Vec<f64>,
}

struct ProbeOutput {
    pass: Option<gradient::Spans>,
    sa: Sa,
    lagrangian: PointLagrangian,
    /// Z, z, D and W on gpu0.
    on_gpu: [DeviceBuf<f64>; 4],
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

    fn demands(
        s: &Shared<Golden>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Golden>, Self>,
    ) {
        let w = &s.water;
        let calls = [
            Cas::demands(s),
            gradient::adjoint_least(&s.dims, &s.aux, (w.n_core + w.n_act, w.n_mo), gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Golden>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (n, m, nc, a) = (s.dims.n_ao, w.n_mo, w.n_core, w.n_act);
        let (dim, count) = (s.dim(), s.count());
        gradient::adjoint_fits(
            &s.dims,
            &s.aux,
            (nc + a, m),
            budget.gpus(),
            (None, u64::MAX),
            1,
        )?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The pass's tenants first, where its manager calls take them.
        let pass = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, nc, a),
            (1, dim),
            1,
        );
        let (d, p) = pass.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(w.c.clone())
            .gauged(GAUGE);
        let lagrangian = PointLagrangian::new(s, budget, (&mut device, &mut pinned))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            pass: Some(pass),
            sa,
            lagrangian,
            on_gpu: [count, dim, n * n, n * n].map(|len| budget.device(0, len)),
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
        let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
        let ProbeOutput {
            pass,
            sa,
            lagrangian,
            on_gpu,
            got,
        } = out;
        let mut tenants = pass.take().expect("laid out once").carve(lease)?;
        sa.run(s, manager, held, lease, |held, mut p| {
            got.energy = p.energies[0];
            let mult = lagrangian.run(s, manager, held, lease, &mut p)?;
            got.e_corr = mult.report.energies.total;
            got.residual = mult.report.residual;
            got.products = mult.report.products;
            got.asymmetry = mult.report.asymmetry;
            let [z_o, z_c, d, w_ao] = on_gpu;
            let passed = point_lagrangian::pass(
                (manager, held),
                &mut tenants,
                (&s.dims, &s.basis, &s.aux),
                ((p.c, m), (nc, a)),
                (p.sets, part(&p.roots, 0, s.dim()), p.weights),
                (
                    part(&p.fock.inactive, 0, m * m),
                    p.ppaa_papa.0,
                    p.ppaa_papa.1,
                ),
                ((&[1.0], None), (&mult.z_o, &mult.z_c, &[]), &mult.adjoint()),
                [z_o, z_c, d, w_ao],
                p.staging,
            )?;
            got.gradient = point_lagrangian::sum((&s.basis, &s.aux, &w.molecule), &passed);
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

/// Every check, over one run (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn nh3_sc_gradient_at_the_point_matches_the_golden() {
    let (golden, point) = Golden::load(CASE);
    let basis = golden.basis.clone();
    let start = std::time::Instant::now();
    let plan = water::run_on(point, (&basis, "cc-pvdz-jkfit"), Probe, golden);
    println!("one evaluation: {:.1} s", start.elapsed().as_secs_f64());
    let golden = &plan.bus().shared.extra;
    let got = &plan.output(Probe).got;

    let off = (got.energy - golden.energy).abs();
    println!(
        "{}: E {:.12} against the golden's {:.12}, off {off:.1e} (bar {:e})",
        golden.name, got.energy, golden.energy, golden.bar
    );
    assert!(
        off <= golden.bar,
        "the CASSCF energy is {off:e} off the golden's"
    );
    println!(
        "E_corr {:.12} (the golden's {:.12}); the Z-vector: {} products, residual {:.1e}; the \
         gate's blocks {:?}",
        got.e_corr,
        golden.doc["e_corr"]["sc"]
            .as_f64()
            .expect("the golden's SC E_corr"),
        got.products,
        got.residual,
        got.asymmetry
    );
    assert!(
        got.residual <= RESIDUAL,
        "the Z-vector's residual is {:e}",
        got.residual
    );
    for (block, value) in got.asymmetry.iter().enumerate() {
        assert!(*value < GATE, "the gate's block {block} is {value:e}");
    }

    let want: Vec<f64> = (golden.doc["sc"]["gradient"]
        .as_array()
        .expect("sc.gradient")
        .iter())
    .flat_map(|row| {
        (row.as_array().expect("an atom's row").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect::<Vec<f64>>()
    })
    .collect();
    assert_eq!(got.gradient.len(), want.len(), "n_atom × 3");
    let mut worst: f64 = 0.0;
    for (atom, (g, r)) in got.gradient.chunks(3).zip(want.chunks(3)).enumerate() {
        let off: Vec<f64> = g.iter().zip(r).map(|(g, r)| g - r).collect();
        let shown =
            |v: &[f64], f: fn(&f64) -> String| v.iter().map(f).collect::<Vec<_>>().join(", ");
        println!(
            "atom {atom}: [{}], off the golden's by [{}]",
            shown(g, |x| format!("{x:+.10}")),
            shown(&off, |x| format!("{x:+.1e}"))
        );
        worst = off.iter().fold(worst, |l, x| l.max(x.abs()));
    }
    println!("the SC gradient: at most {worst:.1e} off the golden's (bar {BAR:e})");
    assert!(
        worst <= BAR,
        "the SC gradient is {worst:e} off the golden's"
    );
    for axis in 0..3 {
        let total: f64 = got.gradient.iter().skip(axis).step_by(3).sum();
        println!("Σ over the atoms, axis {axis}: {total:.1e} (bar {TRANSLATION:e})");
        assert!(
            total.abs() < TRANSLATION,
            "axis {axis}: the atoms sum to {total:e}"
        );
    }
}
