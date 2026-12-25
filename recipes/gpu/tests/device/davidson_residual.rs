//! `fb_recipes::davidson` on GPU 0 (tier 4) when an indefinite
//! preconditioner maps a residual into the subspace: the residual extends
//! it in the correction's place, and the solve converges where it once
//! stopped as stagnated (the CASSCF's TRAH, whose `1 / diag(H)` is
//! indefinite at negative curvature). In a step of its own, since the
//! Davidson runs on a step's guards.
//!
//! **The case.** The augmented Hessian `A = [[0, gᵀ], [g, M]]` of
//! `M = [[1, 0.3], [0.3, −1]]` and `g = (½, ½)`, from the head's unit
//! vector, preconditioned by `[1, 1 / diag(M)] = diag(1, 1, −1)`. The
//! first correction is `P r = (0, ½, −½)`, so V's second vector is
//! `v = (0, 1, −1) / √2`; `gᵀ diag(M)⁻¹ g = 0` makes `G = Vᵀ A V`
//! diagonal, the Ritz pair `(−0.3, v)`, its residual `(0, 1, 1) / √2` of
//! norm 1, and `P r = v`, in V exactly: the correction's kept share is
//! rounding, far under `KEEP`, every time. The residual, orthogonal to V,
//! completes it to the whole space, where the third iteration's Ritz pair
//! is A's lowest eigenpair to rounding.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::sync::Arc;

use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, sync_meter, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_recipes::davidson::{Davidson, Start};

/// The augmented Hessian's order.
const N: usize = 3;
/// The residual's bar.
const TOLERANCE: f64 = 1e-10;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;

/// A, column-major and symmetric: `[[0, gᵀ], [g, M]]`.
#[rustfmt::skip]
const A: [f64; N * N] = [
    0.0, 0.5, 0.5,
    0.5, 1.0, 0.3,
    0.5, 0.3, -1.0,
];

/// The preconditioner, `[1, 1 / diag(M)]`.
const P: [f64; N] = [1.0, 1.0, -1.0];

struct Run {
    ledger: Ledger,
    locks: Locks,
    probe: Slot<Solved>,
}

impl Bus for Run {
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

struct Solved {
    a: DeviceBuf<f64>,
    diagonal: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    davidson: Option<Davidson>,
    /// The solve's iterations, eigenvalue and residual, or its error.
    solved: Option<std::result::Result<(usize, f64, f64), Error>>,
    /// The solve's host waits.
    waits: u64,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "davidson residual probe";
    type Output = Solved;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.probe
    }

    fn placement(_: &()) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(_: &(), budget: &Budget<'_>) -> Result<Solved> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let davidson = Davidson::new(&mut device, &mut pinned, N, 1, N, |order| {
            Err(Error::config(format!("no syevd at order {order}")))
        })?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Solved {
            a: budget.device(0, N * N),
            diagonal: budget.device(0, N),
            vectors: budget.device(0, N),
            staging: Some(budget.pinned(0, N * N)),
            davidson: Some(davidson),
            solved: None,
            waits: 0,
        })
    }

    fn compute(
        out: &mut Solved,
        _: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&A);
        staging = held.gpu(0).stream().upload(&mut out.a, staging)?.sync()?;
        staging[..N].copy_from_slice(&P);
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.diagonal, staging)?
            .sync()?;
        out.staging = Some(staging);
        let mut solver = out.davidson.take().expect("home").carve(scratch);
        let (ad, n) = (&out.a, N as i32);
        let (mut values, mut residuals) = ([0.0], [0.0]);
        let (before, _) = sync_meter();
        let solved = solver.solve(
            held,
            Self::NAME,
            &out.diagonal,
            Start::Units(&[0], None),
            (TOLERANCE, 10, f64::NEG_INFINITY),
            (&mut values, &mut residuals),
            &mut out.vectors,
            |held: &mut Held<'_>, input: &Part<'_, f64>, output: &mut PartMut<'_, f64>| {
                let m = (input.len() / N) as i32;
                held.gpu(0)
                    .gemm(OP_N, OP_N, n, m, n, 1.0, ad, n, input, n, 0.0, output, n)
            },
        );
        out.waits = sync_meter().0 - before;
        out.solved = Some(solved.map(|iterations| (iterations, values[0], residuals[0])));
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The module doc's case: the second iteration's correction lies in V,
/// its residual extends V instead, and the third iteration converges to
/// A's lowest eigenvalue (the host's Jacobi) within 1e-12, a few ε of
/// A's norm, its residual at or under the tolerance; in a host wait an
/// iteration and one more, the residuals' turn (`fb_recipes::davidson`'s
/// module doc, "One turn an iteration"). One process holds the card, so
/// nothing else waits while it counts.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_residual_the_preconditioner_maps_into_v_extends_it() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(Probe);
    let (solved, waits) = (out.solved.clone().expect("the solve ran"), out.waits);
    let (iterations, value, residual) = solved.expect("the Davidson converges");
    let (mut a, mut v) = (A, [0.0; N * N]);
    jacobi(&mut a, &mut v, N);
    let lowest = a[ascending(&a, N)[0] * (N + 1)];
    println!(
        "{iterations} iterations, {waits} host waits: {value:.15} against {lowest:.15}, \
         |r| {residual:.3e}"
    );
    assert_eq!(iterations, N, "V completed by the residual");
    assert_eq!(
        waits,
        iterations as u64 + 1,
        "a wait an iteration, one the residuals'"
    );
    assert!(residual <= TOLERANCE, "|r| {residual:e}");
    assert!((value - lowest).abs() < 1e-12, "{value} against {lowest}");
}
