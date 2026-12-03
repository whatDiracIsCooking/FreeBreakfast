//! The `stability` step on the card (tier 4): water's lowest orbital
//! Hessian eigenvalues against PySCF's, stretched F2's two RHF solutions
//! told apart, and the step's file round trip; and its Davidson's host
//! waits, two an iteration, counted on a probe of its own.
//!
//! **The bar, by analysis, one run.** An eigenvalue the Davidson returns
//! with residual `‖r‖` is within `‖r‖² / gap` of the operator's, `gap` its
//! distance to the rest of the spectrum (the reference's). The operator
//! is taken at each code's converged orbitals, which differ from the
//! exact ones by a rotation `κ ≤ g / λ_min`, `g` the SCF's stopping
//! gradient (1e-10 in both, the commutator here, `conv_tol_grad` in
//! PySCF) and `λ_min` M's lowest eigenvalue; M moves under it by at most
//! `4 ‖M‖ κ` (the rotation of its two index pairs, and of the integrals',
//! each `2 ‖κ‖ ‖M‖`), `‖M‖` its largest eigenvalue. Each eigenvalue is
//! held to `‖r‖² / gap + 4 ‖M‖ (κ + κ_PySCF)`.

mod common;

use std::sync::Arc;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, sync_meter, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_scf::{Accelerator, Davidson};
use fb_steps::{Config, ScfStep, StabilityStep};

use common::converged;

/// The chain's config of `xyz` with `[stability]` at its defaults but
/// `extra`, and the SCF's tolerances `scf`.
fn with_stability(xyz: &str, extra: &str, scf: &str) -> Config {
    common::chain_with(xyz, &format!("[scf]\n{scf}[stability]\n{extra}"))
}

/// Water's lowest three eigenvalues of the orbital Hessian, cc-pVDZ over
/// cc-pVDZ-JKFIT, against PySCF's dense DF ones
/// (`tests/data/orbital_hessian_reference.py`, `orbital_hessian.json`) at
/// the module's bar, every residual at or under the tolerance, and the
/// solution stable. Catches a product off M (a wrong factor on J or K, a
/// transposed left factor), a Ritz value or a residual formed wrong, and a
/// preconditioner or start that converges to a higher root. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_lowest_eigenvalues_match_pyscf() {
    let _card = common::hold_the_card();
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("orbital_hessian.json")).unwrap(),
    )
    .unwrap();
    let case = &reference["case"];
    let floats = |key: &str| -> Vec<f64> {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    let (want, gaps) = (floats("eigenvalues"), floats("gaps"));
    let largest = case["largest"].as_f64().unwrap();
    let config = with_stability(
        case["xyz"].as_str().unwrap(),
        "roots = 3\n",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    let tolerance = config.stability.as_ref().unwrap().tolerance;
    let run = converged(config);
    let out = run.plan.output(StabilityStep);
    let orbitals = 4.0 * largest * (1e-10 + 1e-10) / want[0];
    println!(
        "water: {} Davidson iterations, {} J/K passes, SCF E {:.12} (PySCF {:.12})",
        out.iterations(),
        out.passes(),
        run.plan.output(ScfStep).energy(),
        case["energy"].as_f64().unwrap()
    );
    for (j, (&got, &r)) in out.eigenvalues().iter().zip(out.residuals()).enumerate() {
        let bar = r * r / gaps[j] + orbitals;
        println!(
            "root {j}: {got:.12} against PySCF {:.12}, |r| {r:.2e}, |off| {:.2e} against {bar:.2e}",
            want[j],
            (got - want[j]).abs()
        );
        assert!(r <= tolerance, "root {j}: |r| {r:e}");
        assert!(
            (got - want[j]).abs() <= bar,
            "root {j}: {got} against {} at {bar:e}",
            want[j]
        );
    }
    assert!(out.stable());
}

/// F2 at 3.0 Å (`tests/data/f2_stretched.xyz`): from SAD the default
/// loop converges to an RHF solution 24 mEh above the one `"ediis+cdiis"`
/// reaches (`chain_device.rs`), and that higher one is a saddle point: the
/// orbital Hessian's lowest eigenvalue is negative, below `−tolerance`,
/// and the step calls it unstable. The lower one has no negative
/// eigenvalue. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_f2s_higher_solution_is_unstable() {
    let _card = common::hold_the_card();
    let xyz = "f2_stretched.xyz";
    let mut lowest = Vec::new();
    for accelerator in [Accelerator::Cdiis, Accelerator::EdiisCdiis] {
        let mut config = with_stability(xyz, "", "");
        config.scf.as_mut().unwrap().accelerator = accelerator;
        let tolerance = config.stability.as_ref().unwrap().tolerance;
        let run = converged(config);
        let out = run.plan.output(StabilityStep);
        println!(
            "{xyz}, {accelerator:?}: E {:.10}, eigenvalues {:?}, residuals {:?}, {} iterations, \
             stable {}",
            run.plan.output(ScfStep).energy(),
            out.eigenvalues(),
            out.residuals(),
            out.iterations(),
            out.stable()
        );
        assert!(out.residuals().iter().all(|&r| r <= tolerance) || !out.stable());
        lowest.push((out.eigenvalues()[0], out.stable(), tolerance));
    }
    let [(cdiis, cdiis_stable, tolerance), (ediis, ediis_stable, _)] = lowest[..] else {
        unreachable!("two runs");
    };
    assert!(
        cdiis < -tolerance && !cdiis_stable,
        "the default's: {cdiis}"
    );
    assert!(ediis > -tolerance && ediis_stable, "EDIIS's: {ediis}");
}

/// gly10 (`tests/data/gly10.xyz`) at the `[stability]` defaults, one
/// root: the Davidson converges its lowest eigenvalue within the default
/// `max_iterations` (63 iterations on the GH200 from the block of four at
/// a subspace of 24, #2502; its next roots are a band within 0.9 mEh that
/// converged in none of 100 when three were asked for) and the solution
/// is stable. A slow case
/// (`docs/testing.md`, "Slow cases"): about 15 s on the GH200. Needs a
/// GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gly10s_check_converges_at_the_defaults() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let config = with_stability("gly10.xyz", "", "");
    let tolerance = config.stability.as_ref().unwrap().tolerance;
    let run = converged(config);
    let out = run.plan.output(StabilityStep);
    println!(
        "gly10: eigenvalues {:?}, residuals {:?}, {} iterations, stable {}",
        out.eigenvalues(),
        out.residuals(),
        out.iterations(),
        out.stable()
    );
    assert_eq!(out.eigenvalues().len(), 1, "the default is one root");
    assert!(out.residuals()[0] <= tolerance);
    assert!(out.stable());
}

/// The step's file round trip (`docs/step_files.md`, "The round-trip
/// tests"): water's `stability.json` written, loaded in a fresh plan and
/// written again byte for byte, the loaded `Output` the run's bitwise, and
/// the load's refusals. Nothing reads the step, so no downstream product.
/// Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stability_files_round_trip() {
    let _card = common::hold_the_card();
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[stability]\n";
    let (ran, loaded) =
        common::round_trip::<StabilityStep>(text, Backing::Real, "stability", &["stability.json"]);
    let (a, b) = (
        ran.plan.output(StabilityStep),
        loaded.plan.output(StabilityStep),
    );
    let bits = |v: &[f64]| v.iter().map(|e| e.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.eigenvalues()), bits(b.eigenvalues()));
    assert_eq!(bits(a.residuals()), bits(b.residuals()));
    assert_eq!(
        (a.iterations(), a.passes(), a.stable()),
        (b.iterations(), b.passes(), b.stable())
    );
}

/// The probe's operator's order, pairs, subspace and tolerance.
const N: usize = 64;
const K: usize = 3;
const SUBSPACE: usize = 24;
const TOLERANCE: f64 = 1e-8;

/// The probe's bus: one GPU, nothing shared.
struct Waits {
    ledger: Ledger,
    locks: Locks,
    probe: Slot<WaitsOutput>,
}

impl Bus for Waits {
    type Shared = ();
    fn shared(&self) -> &() {
        &()
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// A solve's iterations, the host waits it made, and its residuals.
type Solve = (usize, u64, Vec<f64>);

struct WaitsOutput {
    a: DeviceBuf<f64>,
    diagonal: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    davidson: Option<Davidson>,
    solves: Vec<Solve>,
}

/// The probe: two solves of the lowest K pairs of a dense symmetric
/// operator on gpu0, its product one GEMM, each solve's host waits
/// counted by `sync_meter` from its call to its return.
#[derive(Clone, Copy)]
struct WaitsProbe;

/// The operator, column-major: `1 + i` on the diagonal, coupled by up to
/// 0.05 off it, so its lowest pairs lie near the first unit vectors and
/// the Davidson takes several iterations to them.
fn operator() -> Vec<f64> {
    #[allow(clippy::disallowed_macros, reason = "the probe's host operator")]
    let mut a = vec![0.0; N * N];
    for j in 0..N {
        for i in 0..N {
            a[i + N * j] = if i == j {
                1.0 + i as f64
            } else {
                0.05 * (((i + j) * 7 + i * j) % 11) as f64 / 11.0
            };
        }
    }
    a
}

impl Step<Waits> for WaitsProbe {
    const NAME: &'static str = "waits";
    type Output = WaitsOutput;
    type Reads = ();

    fn slot(bus: &Waits) -> &Slot<WaitsOutput> {
        &bus.probe
    }

    fn placement(_: &()) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(_: &(), budget: &Budget<'_>) -> Result<WaitsOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let davidson = Davidson::new(&mut device, &mut pinned, N, K, SUBSPACE);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks(std::iter::once(LockId::Gpu(0)));
        Ok(WaitsOutput {
            a: budget.device(0, N * N),
            diagonal: budget.device(0, N),
            vectors: budget.device(0, N * K),
            staging: Some(budget.pinned(0, N * N)),
            davidson: Some(davidson),
            solves: Vec::new(),
        })
    }

    #[allow(
        clippy::disallowed_macros,
        clippy::disallowed_methods,
        reason = "a probe's own host arrays and its operator's upload, before what it counts"
    )]
    fn run(
        out: &mut WaitsOutput,
        _: &View<'_, Waits, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let a = operator();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&a);
        staging = held.gpu(0).stream().upload(&mut out.a, staging)?.sync()?;
        for i in 0..N {
            staging[i] = 1.0 / a[i + N * i];
        }
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.diagonal, staging)?
            .sync()?;
        out.staging = Some(staging);
        let mut solver = out.davidson.take().expect("one run").carve(scratch);
        let (a, n) = (&out.a, N as i32);
        let op_n = wwr_blas_operation::WWR_BLAS_OP_N;
        for _ in 0..2 {
            let (mut values, mut residuals) = (vec![0.0; K], vec![0.0; K]);
            let (before, _) = sync_meter();
            let iterations = solver.solve(
                held,
                Self::NAME,
                &out.diagonal,
                (&[0, 1, 2], None),
                (TOLERANCE, 100, f64::NEG_INFINITY),
                (&mut values, &mut residuals),
                &mut out.vectors,
                |held, input, output| {
                    let m = (input.len() / N) as i32;
                    held.gpu(0)
                        .gemm(op_n, op_n, n, m, n, 1.0, a, n, input, n, 0.0, output, n)
                },
            )?;
            let (after, _) = sync_meter();
            out.solves.push((iterations, after - before, residuals));
        }
        Ok(())
    }
}

/// The Davidson's host waits are two an iteration, by construction: G's
/// read joined with the new block's transform's upload, and the norms'
/// and S's joined with the Ritz pairs' (`fb_scf::Davidson`'s module doc,
/// `docs/gpu_layer.md`, "The runtime"); the 1.0 the start is cut from goes
/// up once a run and is no wait. Two solves in one run, so the second
/// has the 1.0 resident. Each takes several iterations, so the new
/// block's path runs, and converges. One process holds the card, so
/// nothing else waits while it counts. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_davidson_iteration_makes_two_host_waits() {
    let _card = common::hold_the_card();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Waits {
        ledger: Ledger::new(caps, Backing::Real, Vec::from([0]), false),
        locks: Locks::new(&[0]),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(WaitsProbe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(1);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let solves = &plan.output(WaitsProbe).solves;
    assert_eq!(solves.len(), 2);
    for (solve, (iterations, waits, residuals)) in solves.iter().enumerate() {
        println!(
            "solve {solve}: {iterations} iterations, {waits} host waits, residuals {residuals:?}"
        );
        assert!(*iterations >= 2, "solve {solve}: the new block's path runs");
        assert!(residuals.iter().all(|&r| r <= TOLERANCE), "solve {solve}");
        assert_eq!(
            *waits,
            2 * *iterations as u64,
            "solve {solve}: two host waits an iteration"
        );
    }
}
