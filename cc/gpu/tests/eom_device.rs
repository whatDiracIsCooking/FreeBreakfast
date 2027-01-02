//! The EOM-CCSD solve on a card (tier 4, `docs/eom_ccsd.md`, "The bars"):
//! `fb_cc::eom::solve::solve`'s lowest four singlet ω against PySCF's
//! `EOMEESinglet` over the SCF's own fit, `tests/data/eom_ccsd.json`
//! (`eom_ccsd_reference.py`), on formaldehyde with its cores frozen
//! (`h2co_ccpvdz_fc`), cc-pVDZ over cc-pVDZ-JKFIT, over the committed MO
//! store of `fb-steps`' run directory `h2co_skew_ccpvdz`
//! (`ccsd_mo_store.json`'s `ccsd_h2co_skew_ccpvdz`) at the CCSD
//! iteration's amplitudes (`common::ccsd`), at the `[ccsd]` and `[eom]`
//! keys the case records: `amplitude_tolerance` 1e-10, `tolerance` 1e-9,
//! 4 roots, the default `space` of 8, on one GPU, a bus of one step
//! whose body is the solve. `fb-steps`' `tests/device/eom_device.rs`
//! keeps the water with every electron, the chain run.
//!
//! **Against PySCF, 1e-8 Eh** on each ω: a converged ω is within its
//! residual times the root's condition of the operator's, 1e-9 times a
//! condition under 10 here, and the reference stopped at amplitudes of
//! 1e-10 and a Davidson of 1e-10, through which ω moves at first order;
//! the tree's B meets PySCF's to 1e-10 of its largest element (`fb-steps`'
//! `tests/device/chain_device.rs`, `waters_b_matches_pyscf`). Four roots
//! at the default subspace collapse, which an antisymmetric direction
//! stalled before σ2 was made exactly symmetric.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's own bus and host data: it builds its inputs on the plain heap and reads its results back, the harness waits"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use std::sync::Arc;

use fb_cc::ccsd::Vector;
use fb_cc::ccsd::iteration::Cut;
use fb_cc::eom::solve::{self, Context, Phases, Work, layout, tenants};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Lease, Ledger, LockId};
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, GpuStreams, Held, Locks, Placement, Slot, Step, StepStreams, View,
    WriteScratch,
};

/// The bar on ω against PySCF, hartree.
const BAR: f64 = 1e-8;
/// The `eom` step's default `[eom] space`, vectors a root.
const SPACE: usize = 8;

/// What the solve reads: the case's cut, the sigma's phases, the
/// orbital energies, the MO store, the amplitudes, the roots, the
/// subspace's bound and the stopping rule.
struct Case {
    cut: Cut,
    phases: Phases,
    eps: Vec<f64>,
    store: [Vec<f64>; 3],
    t1: Vec<f64>,
    t2: Vec<f64>,
    roots: usize,
    subspace: usize,
    options: solve::Options,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    case: Case,
    roots: Slot<Roots>,
}

impl Bus for Run {
    type Shared = Case;
    fn shared(&self) -> &Case {
        &self.case
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The solve's results and its host buffers.
struct Roots {
    omega: Vec<f64>,
    residuals: Vec<f64>,
    r1: Vec<f64>,
    r2: Vec<f64>,
    diagonal: Vec<f64>,
    iterations: usize,
    work: Work,
}

/// A step whose body is the solve, as the `eom` step's is.
#[derive(Clone, Copy)]
struct Solve;

impl Step<Run> for Solve {
    const NAME: &'static str = "eom solve";
    const STREAMS: usize = 1;
    type Output = Roots;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Roots> {
        &bus.roots
    }

    fn placement(_: &Case) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Roots> {
        let (c, p) = (&case.cut, &case.phases);
        let t = layout(c, p, case.roots, case.subspace)?.tenants;
        budget.scratch(0, Kind::Device, t.device.bytes());
        budget.scratch(0, Kind::Pinned, t.pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Roots {
            omega: vec![0.0; case.roots],
            residuals: vec![0.0; case.roots],
            r1: vec![0.0; case.roots * c.o * c.v],
            r2: vec![0.0; case.roots * c.l2()],
            diagonal: vec![0.0; c.column()],
            iterations: 0,
            work: Work::budget(Work::lens(c, p), budget),
        })
    }

    fn compute(
        out: &mut Roots,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let (c, p) = (case.cut, case.phases);
        let gpus = vec![tenants(&c, &p).carve(scratch, 0)];
        let zero = tenants(&c, &p).carve_gpu0(scratch);
        let solver = layout(&c, &p, case.roots, case.subspace)?.carve(scratch);
        let ctx = Context {
            cut: c,
            phases: p,
            eps: &case.eps,
            store: [&case.store[0], &case.store[1], &case.store[2]],
            t1: &case.t1,
            t2: &case.t2,
        };
        let rings: Vec<&ForkStream> = (streams.gpus().iter())
            .map(|its: &GpuStreams| its.streams().first())
            .collect::<Option<_>>()
            .ok_or_else(|| Error::config("the solve has a ring stream a GPU"))?;
        let Roots {
            omega,
            residuals,
            r1,
            r2,
            diagonal,
            iterations,
            work,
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
            &case.options,
        )?;
        Ok(())
    }

    fn load(
        _: &mut Roots,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Roots,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Formaldehyde in cc-pVDZ, both 1s cores frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_with_its_cores_frozen_matches_pyscf() {
    let (name, row) = ("h2co_ccpvdz_fc", "ccsd_h2co_skew_ccpvdz");
    let case = common::eom_ccsd_case(name);
    let start = std::time::Instant::now();
    let (ended, _, (t1, t2)) = common::ccsd(row, &case, 100);
    let ccsd = ended.expect("the CCSD iteration converges");
    let (store, eps, _) = common::ccsd_store(row);
    let n = |key: &str| case[key].as_u64().unwrap() as usize;
    let cut = Cut::extents(n("naux"), (n("frozen"), n("nocc"), n("nvir"))).unwrap();
    let eom = &case["config"]["eom"];
    let roots = eom["roots"].as_u64().unwrap() as usize;
    let solving = Case {
        cut,
        phases: Phases::new(&cut, u64::MAX).unwrap(),
        eps,
        store,
        t1,
        t2,
        roots,
        subspace: (SPACE * roots).min(cut.column()),
        options: solve::Options {
            tolerance: eom["tolerance"].as_f64().unwrap(),
            max_iterations: 100,
        },
    };
    let devices = [0];
    // Not fb_core_gpu::testing::ledger: every buffer NaN-filled.
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), true),
        locks: Locks::new(&devices),
        case: solving,
        roots: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Solve);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(Solve);
    println!(
        "ccsd {} iterations, eom {} iterations, in {:.1?}",
        ccsd.iterations,
        out.iterations,
        start.elapsed()
    );
    let want: Vec<f64> = (case["omega"].as_array().unwrap().iter())
        .map(|w| w.as_f64().unwrap())
        .collect();
    assert_eq!(out.omega.len(), want.len());
    assert!(
        out.omega.windows(2).all(|w| w[0] <= w[1]),
        "{:?} ascending",
        out.omega
    );
    for (k, (got, want)) in out.omega.iter().zip(&want).enumerate() {
        let miss = (got - want).abs();
        println!(
            "{name} root {}: ω {got:.12} against {want:.12}, {miss:.1e}; |r| {:.1e}",
            k + 1,
            out.residuals[k]
        );
        assert!(miss <= BAR, "{name} root {}: {got} against {want}", k + 1);
    }
}
