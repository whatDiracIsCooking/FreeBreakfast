//! `fb_recipes::davidson`'s start from the caller's vectors on GPU 0
//! (tier 4), in a step of its own, since the Davidson runs on a step's
//! guards: a solve started from a cold solve's converged Ritz vectors
//! returns after one iteration, its start's products alone, at the same
//! values; a start holding a vector nearly dependent on the others drops
//! its direction and still converges, and so does one led by a zero
//! column, its others moved down over it. Refused, each `Numerical`
//! naming the step: a start spanning fewer directions than the pairs
//! asked for, and a solve whose subspace holds its block alone, which
//! has no room for a correction and stagnates.

#![expect(
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::sync::Arc;

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::OP_N;
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_recipes::davidson::{Davidson, Eigensolver, Start};

/// The operator's order.
const N: usize = 40;
/// The pairs asked for, and the block.
const PAIRS: usize = 3;
const K: usize = 4;
/// The residuals' bar.
const TOLERANCE: f64 = 1e-10;

/// A, column-major, symmetric and diagonally dominant, its diagonal
/// spread over `[1, N]`.
fn operator() -> Vec<f64> {
    let mut state = Seeded::splitmix64(3062);
    let mut a = vec![0.0; N * N];
    for c in 0..N {
        for r in 0..=c {
            let v = if r == c {
                1.0 + c as f64
            } else {
                0.1 * state.next_f64()
            };
            a[r + N * c] = v;
            a[c + N * r] = v;
        }
    }
    a
}

/// What each solve gave: its iterations, values and the operator products
/// it asked for.
#[derive(Clone, Debug)]
struct Solve {
    iterations: usize,
    values: Vec<f64>,
    products: usize,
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
    diagonal: DeviceBuf<f64>,
    cold: DeviceBuf<f64>,
    warm: DeviceBuf<f64>,
    /// The cold vectors and one nearly dependent on them, `N × K`.
    start: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    davidson: Option<Davidson>,
    /// A solver whose subspace is its block, `K` wide.
    narrow: Option<Davidson>,
    solves: Vec<Solve>,
    /// The refused solves' errors: the start short of the pairs, then the
    /// narrow solver's.
    refusals: Vec<Error>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "davidson start probe";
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
        let davidson = Davidson::new(&mut device, &mut pinned, N, K, 16, lwork)?;
        let narrow = Davidson::new(&mut device, &mut pinned, N, K, K, lwork)?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Solved {
            a: budget.device(0, N * N),
            diagonal: budget.device(0, N),
            cold: budget.device(0, N * K),
            warm: budget.device(0, N * K),
            start: budget.device(0, N * K),
            staging: Some(budget.pinned(0, N * N)),
            davidson: Some(davidson),
            narrow: Some(narrow),
            solves: Vec::new(),
            refusals: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's starts, each built from the first one's vectors"
    )]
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
        for i in 0..N {
            staging[i] = 1.0 / a[i + N * i];
        }
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.diagonal, staging)?
            .sync()?;
        let mut solver = out.davidson.take().expect("home").carve(scratch);
        let mut narrow = out.narrow.take().expect("home").carve(scratch);
        let (ad, n) = (&out.a, N as i32);
        let products = std::cell::Cell::new(0);
        let solve = |solver: &mut Eigensolver<'_>,
                     held: &mut Held<'_>,
                     start: Start<'_>,
                     vectors: &mut DeviceBuf<f64>|
         -> Result<Solve> {
            products.set(0);
            let (mut values, mut residuals) = (vec![0.0; PAIRS], vec![0.0; PAIRS]);
            let iterations = solver.solve(
                held,
                Self::NAME,
                &out.diagonal,
                start,
                (TOLERANCE, 100, f64::NEG_INFINITY),
                (&mut values, &mut residuals),
                vectors,
                |held: &mut Held<'_>, input: &Part<'_, f64>, output: &mut PartMut<'_, f64>| {
                    let m = input.len() / N;
                    products.set(products.get() + m);
                    held.gpu(0).gemm(
                        OP_N, OP_N, n, m as i32, n, 1.0, ad, n, input, n, 0.0, output, n,
                    )
                },
            )?;
            Ok(Solve {
                iterations,
                values,
                products: products.get(),
            })
        };
        let cold = solve(
            &mut solver,
            held,
            Start::Units(&[0, 1, 2, 3], None),
            &mut out.cold,
        )?;
        out.solves.push(cold);
        let warm = solve(
            &mut solver,
            held,
            Start::Vectors(part(&out.cold, 0, N * PAIRS)),
            &mut out.warm,
        )?;
        out.solves.push(warm);
        // The cold vectors, then the first again plus 1e-6 of the second:
        // within KEEP of the span of the others, so dropped.
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &part(&out.cold, 0, N * PAIRS))?
            .sync()?;
        for i in 0..N {
            staging[N * PAIRS + i] = staging[i] + 1e-6 * staging[N + i];
        }
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.start, staging)?
            .sync()?;
        let dependent = solve(
            &mut solver,
            held,
            Start::Vectors(part(&out.start, 0, N * K)),
            &mut out.warm,
        )?;
        out.solves.push(dependent);
        // A zero column, then the cold vectors: no candidate, so the
        // three kept move down over it.
        staging.copy_within(0..N * PAIRS, N);
        staging[..N].fill(0.0);
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.start, staging)?
            .sync()?;
        let led = solve(
            &mut solver,
            held,
            Start::Vectors(part(&out.start, 0, N * K)),
            &mut out.warm,
        )?;
        out.solves.push(led);
        // The first two cold vectors and the first plus 1e-6 of the
        // second: two directions for three pairs.
        staging.copy_within(N..N * PAIRS, 0);
        for i in 0..N {
            staging[N * 2 + i] = staging[i] + 1e-6 * staging[N + i];
        }
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.start, staging)?
            .sync()?;
        let short = solve(
            &mut solver,
            held,
            Start::Vectors(part(&out.start, 0, N * PAIRS)),
            &mut out.warm,
        );
        out.refusals
            .push(short.expect_err("two directions for three pairs"));
        let stagnated = solve(
            &mut narrow,
            held,
            Start::Units(&[0, 1, 2, 3], None),
            &mut out.warm,
        );
        out.refusals
            .push(stagnated.expect_err("a subspace of its block alone"));
        out.staging = Some(staging);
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

/// A cold solve converges in several iterations; one started from its
/// Ritz vectors returns after one, having applied the operator to its
/// three start vectors alone, at the same values within 1e-12 (each value
/// is within `‖r‖² / gap` ≈ 1e-20 of the operator's); and a start of four
/// whose last is the first plus 1e-6 of the second, whose dependent
/// direction is dropped, returns after one iteration at the same values
/// too, its four start products alone: had the direction been kept, V
/// would not be orthonormal and the Ritz values would move. A start of a
/// zero column and the three Ritz vectors returns after one iteration at
/// the same values, its three products alone: the zero column is no
/// candidate. A start of two Ritz vectors and the first plus 1e-6 of the
/// second spans two directions for three pairs, and a solver whose
/// subspace is its block of four collapses with no room for a correction:
/// each refused `Numerical`, naming the step.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_start_from_converged_vectors_takes_one_iteration() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        a: operator(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let solves = plan.output(Probe).solves.clone();
    let [cold, warm, dependent, led] = &solves[..] else {
        panic!("four solves, not {}", solves.len())
    };
    assert!(cold.iterations > 1, "the cold solve: {cold:?}");
    for (what, s, width) in [
        ("warm", warm, PAIRS),
        ("dependent", dependent, K),
        ("zero-led", led, PAIRS),
    ] {
        assert_eq!(s.iterations, 1, "the {what} solve: {s:?}");
        assert_eq!(s.products, width, "the {what} solve: {s:?}");
        for (v, c) in s.values.iter().zip(&cold.values) {
            assert!(
                (v - c).abs() < 1e-12,
                "the {what} solve: {s:?} against {cold:?}"
            );
        }
    }
    let refusals = &plan.output(Probe).refusals;
    let [short, stagnated] = &refusals[..] else {
        panic!("two refusals, not {refusals:?}")
    };
    for (error, says) in [
        (short, "span 2 directions, fewer than the 3 pairs"),
        (stagnated, "stagnated"),
    ] {
        assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
        assert!(
            error.message.contains(Probe::NAME) && error.message.contains(says),
            "{error}"
        );
    }
}
