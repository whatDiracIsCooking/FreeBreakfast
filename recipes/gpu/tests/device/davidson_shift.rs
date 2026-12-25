//! `fb_recipes::davidson` preconditioned by the operator's diagonal
//! shifted by each pair's Ritz value, `(d − θ)⁻¹`, on GPU 0 (tier 4), in a
//! step of its own, since the Davidson runs on a step's guards. The
//! operator is an augmented Hessian `[[0, gᵀ], [g, M]]` whose M has an
//! indefinite diagonal, entries near zero among them, as a CASSCF's has at
//! its first macro iterations (`docs/casscf.md`, "The step"): from the head's
//! unit vector, the shifted solve finds its lowest eigenvalue, as the host's
//! Jacobi does; a two-pair solve, its second pair preconditioned at its
//! own θ, finds the two lowest; and so does a block of three from the two
//! heads' unit vectors and a dense column of the caller's
//! ([`Start::Dense`]), the start a shifted preconditioner takes in place of
//! a fixed diagonal's dense one.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::sync::Arc;

use common::uniform;
use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_recipes::davidson::{Davidson, Preconditioner, Start};

/// The augmented operator's order: the head and M's 39.
const N: usize = 40;
/// The subspace: TRAH's.
const SUBSPACE: usize = 16;
/// The most iterations.
const ITERATIONS: usize = 100;
/// The residuals' bar.
const TOLERANCE: f64 = 1e-8;
/// The shifted denominators' floor, the CASSCF's.
const FLOOR: f64 = 1e-8;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;

/// The augmented Hessian, column-major: M's diagonal spread over
/// `[−0.3, 5]` with entries of 1e-5 and −2e-4 among them, its off-diagonal
/// 0.05 of a uniform, and the gradient 0.1 of one.
fn operator() -> Vec<f64> {
    let mut state = 3254;
    let mut a = vec![0.0; N * N];
    for c in 1..N {
        for r in 1..=c {
            let v = if r == c {
                match c {
                    1 => -0.3,
                    2 => -0.05,
                    3 => 1e-5,
                    4 => -2e-4,
                    _ => 0.02 + 5.0 * (c - 5) as f64 / (N - 6) as f64,
                }
            } else {
                0.05 * uniform(&mut state)
            };
            a[r + N * c] = v;
            a[c + N * r] = v;
        }
        let g = 0.1 * uniform(&mut state);
        a[c] = g;
        a[N * c] = g;
    }
    a
}

/// The operator's eigenvalues ascending, by the host's Jacobi.
fn spectrum(a: &[f64]) -> Vec<f64> {
    let (mut d, mut v) = (a.to_vec(), vec![0.0; N * N]);
    jacobi(&mut d, &mut v, N);
    let order = ascending(&d, N);
    order.iter().map(|&i| d[i + N * i]).collect()
}

/// What each solve gave: its values and residuals.
#[derive(Clone, Debug)]
struct Solve {
    values: Vec<f64>,
    residuals: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    a: Vec<f64>,
    probe: Slot<Solved>,
}

impl Bus for Run {
    type Shared = Vec<f64>;
    fn shared(&self) -> &Vec<f64> {
        &self.a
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
    vectors: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    one: Option<Davidson>,
    two: Option<Davidson>,
    three: Option<Davidson>,
    /// The one-pair solve's, the two-pair solve's, then the dense start's.
    solves: Vec<Solve>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "davidson shift probe";
    type Output = Solved;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.probe
    }

    fn placement(_: &Vec<f64>) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(_: &Vec<f64>, budget: &Budget<'_>) -> Result<Solved> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let lwork = |order| Err(Error::config(format!("no syevd at order {order}")));
        let one = Davidson::new(&mut device, &mut pinned, N, 1, SUBSPACE, lwork)?
            .shifted(&mut device, &mut pinned);
        let two = Davidson::new(&mut device, &mut pinned, N, 2, SUBSPACE, lwork)?
            .shifted(&mut device, &mut pinned);
        let three = Davidson::new(&mut device, &mut pinned, N, 3, SUBSPACE, lwork)?
            .shifted(&mut device, &mut pinned);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Solved {
            a: budget.device(0, N * N),
            vectors: budget.device(0, N * 3),
            staging: Some(budget.pinned(0, N * N)),
            one: Some(one),
            two: Some(two),
            three: Some(three),
            solves: Vec::new(),
        })
    }

    fn compute(
        out: &mut Solved,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let a = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(a);
        staging = held.gpu(0).stream().upload(&mut out.a, staging)?.sync()?;
        out.staging = Some(staging);
        let diagonal: Vec<f64> = (0..N).map(|i| a[i + N * i]).collect();
        let (ad, n) = (&out.a, N as i32);
        // The dense column: A's first, off the two heads, at unit norm.
        let scale = 1.0 / (2..N).map(|i| a[i] * a[i]).sum::<f64>().sqrt();
        let column = part(ad, 0, N);
        for (layout, units, dense) in [
            (out.one.take().expect("home"), &[0][..], false),
            (out.two.take().expect("home"), &[0, 1][..], false),
            (out.three.take().expect("home"), &[0, 1][..], true),
        ] {
            let mut solver = layout.carve(scratch);
            let k = units.len();
            let (mut values, mut residuals) = (vec![0.0; k], vec![0.0; k]);
            solver.solve(
                held,
                Self::NAME,
                Preconditioner::Shifted(&diagonal, FLOOR),
                match dense {
                    true => Start::Dense(units, scale, column),
                    false => Start::Units(units, None),
                },
                (TOLERANCE, ITERATIONS, f64::NEG_INFINITY),
                (&mut values, &mut residuals),
                &mut out.vectors,
                |held: &mut Held<'_>, input: &Part<'_, f64>, output: &mut PartMut<'_, f64>| {
                    let m = input.len() / N;
                    held.gpu(0).gemm(
                        OP_N, OP_N, n, m as i32, n, 1.0, ad, n, input, n, 0.0, output, n,
                    )
                },
            )?;
            out.solves.push(Solve { values, residuals });
        }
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

/// The shifted solve of one pair converges, its residual at the bar, on the augmented Hessian's lowest eigenvalue to
/// 1e-12: a converged value is within `‖r‖² / gap`, 1e-16 over a gap of
/// 5e-2 or more here, of the host's, whose own error is about `ε ‖A‖`,
/// 1e-15. The two-pair solve, its second column preconditioned at its own
/// θ, converges on the two lowest to as much, and so does the block of
/// three from the dense start, reporting two.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_shifted_preconditioner_finds_the_lowest_pairs() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let a = operator();
    let exact = spectrum(&a);
    assert!(
        exact[2] - exact[1] > 0.05 && exact[1] - exact[0] > 0.05,
        "gaps over 0.05: {:?}",
        &exact[..3]
    );
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        a,
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let solves = plan.output(Probe).solves.clone();
    let [one, two, dense] = &solves[..] else {
        panic!("three solves, not {}", solves.len())
    };
    println!(
        "one pair: {one:?}\ntwo pairs: {two:?}\ntwo from a dense start: {dense:?}\nexact: {:?}",
        &exact[..2]
    );
    for s in [one, two, dense] {
        for (j, (v, r)) in s.values.iter().zip(&s.residuals).enumerate() {
            assert!(*r <= TOLERANCE, "pair {j}: {s:?}");
            assert!(
                (v - exact[j]).abs() < 1e-12,
                "pair {j}: {s:?} against {exact:?}"
            );
        }
    }
}
