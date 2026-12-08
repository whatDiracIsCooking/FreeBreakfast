//! The CPHF's system's case through the steps (tier 4): one right-hand
//! side on water after the SCF, with no `hessian_response` in the graph.
//! The system is `fb-scf`'s [`Cphf`](fb_scf::Cphf); this file keeps its
//! case, whose chain is the steps'.

#[cfg(test)]
use fb_core::error_handling::{Result, Status};
#[cfg(test)]
use fb_core_gpu::budget::{Layout, Lease, Span};
#[cfg(test)]
use fb_core_gpu::device::part;
#[cfg(test)]
use fb_core_gpu::flow::Held;
#[cfg(test)]
use fb_scf::{Cphf, OrbitalHessian};

#[cfg(test)]
use crate::bus::Shared;
#[cfg(test)]
use crate::steps::GPU0;

#[cfg(test)]
pub(crate) mod tests {
    //! One right-hand side on water through the system (tier 4), with no
    //! `hessian_response` in the graph: the chain to the SCF (cc-pVDZ /
    //! cc-pVDZ-JKFIT, `[scf]` at its defaults) and a probe step that reads
    //! the manager and the SCF, as a second step does, declares its scratch
    //! with [`Cphf::new`] at one column and solves a fixed right-hand side
    //! of norm 1 from zero.
    //!
    //! **The bar, by analysis, one run.** The true residual `‖M x − b‖` is
    //! the recurrence's stopping `‖r‖ ≤ TOL` plus its drift and the final
    //! product's rounding, at most `n_vo ε κ ‖b‖` ([`Pcg`]'s cases' bound):
    //! M's largest eigenvalue is about the largest `ε_a − ε_i`, 25 hartree
    //! here (the oxygen 1s to the highest virtual), its smallest about the
    //! smallest, 0.5 or more, so `κ ≤ 100` with room, and the drift is
    //! `95 × 2.2e-16 × 100`, 2e-12 beside the 1e-10 asked for.
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its results back, outside any step's run"
    )]
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's run"
    )]

    use super::*;
    use std::path::Path;

    use fb_core::error_handling::Error;
    use fb_core_gpu::budget::{Backing, Budget, DeviceBuf, Kind};
    use fb_core_gpu::device::part_mut;
    use fb_core_gpu::flow::{Bus, Dag, Executor, Placement, Slot, Step, StepStreams, View};

    use crate::bus::{Config, MainBus, ScfTable};
    use crate::steps::core_hamiltonian::CoreHamiltonianStep;
    use crate::steps::eri::EriStep;
    use crate::steps::guess::GuessStep;
    use crate::steps::lock_eri_and_every_gpu;
    use crate::steps::metric::MetricStep;
    use crate::steps::orthogonalizer::OrthogonalizerStep;
    use crate::steps::overlap::OverlapStep;
    use crate::steps::scf::ScfStep;

    /// The absolute tolerance on the column's residual norm.
    const TOL: f64 = 1e-10;
    /// A bound on M's condition number on water (the module's bar).
    const KAPPA: f64 = 100.0;
    /// The sweeps allowed.
    const MAX_ITERATIONS: usize = 100;

    /// The probe's buffers and what the solve left.
    pub(crate) struct Solved {
        b: DeviceBuf<f64>,
        x: DeviceBuf<f64>,
        residual: f64,
        sweeps: usize,
        /// The J/K passes the solve made.
        passes: usize,
        /// The smallest and the largest `ε_a − ε_i`.
        gaps: (f64, f64),
    }

    #[derive(Clone, Copy)]
    struct Probe;

    /// The probe's layouts: the system's at one column, then b's staging.
    fn layouts(shared: &Shared) -> (Layout, Layout, Cphf, Span<f64>) {
        let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cphf = Cphf::new(&mut device, &mut pinned, (n, o), 1);
        let staged = pinned.span((n - o) * o);
        (device, pinned, cphf, staged)
    }

    /// The right-hand side: a fixed vector of mixed sign, of norm 1.
    fn right_hand_side(len: usize) -> Vec<f64> {
        let b: Vec<f64> = (0..len)
            .map(|i| (3.1 + 1.618 * i as f64).sin() + 0.5 * (0.37 * i as f64).cos())
            .collect();
        let norm = b.iter().map(|e| e * e).sum::<f64>().sqrt();
        b.iter().map(|e| e / norm).collect()
    }

    impl Step<MainBus> for Probe {
        const NAME: &'static str = "cphf probe";
        type Output = Solved;
        type Reads = (EriStep, ScfStep);

        fn slot(bus: &MainBus) -> &Slot<Solved> {
            &bus.cphf_probe
        }

        fn placement(_: &Shared) -> Placement {
            Placement::AllGpus
        }

        fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Solved> {
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let (device, pinned, _, _) = layouts(shared);
            budget.scratch(GPU0, Kind::Device, device.bytes());
            budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
            lock_eri_and_every_gpu(budget);
            Ok(Solved {
                b: budget.device(GPU0, (n - o) * o),
                x: budget.device(GPU0, (n - o) * o),
                residual: f64::NAN,
                sweeps: 0,
                passes: 0,
                gaps: (f64::NAN, f64::NAN),
            })
        }

        fn run(
            out: &mut Solved,
            view: &View<'_, MainBus, Self>,
            held: &mut Held<'_>,
            _: &StepStreams,
            scratch: &Lease<'_>,
        ) -> Status {
            let shared = view.shared();
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let v = n - o;
            let scf = view.read(ScfStep);
            if !scf.converged() {
                return Err(Error::config("the probe's SCF did not converge"));
            }
            let eri = view.read(EriStep);
            let manager = eri.fitted()?;
            let eps = scf.epsilon();
            out.gaps = (eps[o] - eps[o - 1], eps[n - 1] - eps[0]);
            let c_o = part(scf.c_device(), 0, n * o);
            let c_v = part(scf.c_device(), n * o, n * v);
            let (_, _, cphf, staged) = layouts(shared);
            let mut staged = scratch.pinned(GPU0, staged);
            staged.copy_from_slice(&right_hand_side(v * o));
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut out.b, staged)?);
            let mut system = cphf.carve(scratch, gpu, eps)?;
            let mut weights = [0.0; 2];
            OrbitalHessian::weights(&mut weights, 1);
            let passes = manager.passes();
            (out.sweeps, _) = system.solve(
                held,
                Self::NAME,
                (manager, &shared.dims.eri, &shared.basis),
                (c_o, c_v, &weights),
                (&out.b, &mut part_mut(&mut out.x, 0, v * o)),
                (TOL, MAX_ITERATIONS, false),
                std::slice::from_mut(&mut out.residual),
            )?;
            out.passes = manager.passes() - passes;
            Ok(())
        }
    }

    /// One right-hand side of norm 1 on water, from zero, through the
    /// shared system with no `hessian_response` step in the graph: the
    /// true residual `‖M x − b‖` within the tolerance asked for, 1e-10,
    /// plus the recurrence's drift and the final product's rounding (the
    /// module's bar), in at least one sweep, each sweep's product and the
    /// true residual's one J/K pass. Catches a system only
    /// `hessian_response` can drive: scratch its layout does not declare,
    /// a diagonal it does not upload, a product that is not one `build_jk`.
    /// Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn one_right_hand_side_on_water_solves_with_no_hessian_response() {
        let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                    [eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(text, &dir).unwrap();
        // A test's run writes nothing (`docs/step_files.md`, "Config").
        config.output = None;
        config.scf.get_or_insert_with(ScfTable::default);
        let mut dag = Dag::new();
        dag.add(OverlapStep)
            .add(CoreHamiltonianStep)
            .add(GuessStep)
            .add(OrthogonalizerStep)
            .add(MetricStep)
            .add(EriStep)
            .add(ScfStep)
            .add(Probe);
        let executor = Executor::new(config.resources.host_task_threads);
        let plan = dag
            .build(MainBus::setup(config, Backing::Real).unwrap())
            .unwrap();
        plan.budget(&executor).unwrap();
        plan.execute(&executor).expect("the probe's solve runs");
        let out = plan.output(Probe);
        let dims = &plan.bus().shared().dims;
        let vo = (dims.n_ao - dims.n_beta) * dims.n_beta;
        let bar = TOL + vo as f64 * f64::EPSILON * KAPPA;
        println!(
            "water: {vo} unknowns, gaps {:.3} to {:.3} hartree, {} sweeps, {} J/K passes, true \
             |M x - b| {:.3e} against {bar:.3e}",
            out.gaps.0, out.gaps.1, out.sweeps, out.passes, out.residual
        );
        assert!(out.gaps.1 / out.gaps.0 <= KAPPA, "the bar's κ holds");
        assert!(out.sweeps >= 1, "a right-hand side of norm 1 takes a sweep");
        assert!(out.residual <= bar, "true |M x - b| {:e}", out.residual);
        assert_eq!(
            out.passes,
            out.sweeps + 1,
            "one J/K pass a sweep, and one for the true residual"
        );
    }
}
