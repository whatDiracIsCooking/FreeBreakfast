//! `fb_recipes::davidson`'s `solve_within` on GPU 0 (tier 4), in a step of
//! its own, since the Davidson runs on a step's guards: an operator of two
//! blocks whose products leak from the first into the second, as rounding
//! does, the second holding the lower eigenvalues. Kept in the first
//! block, the solve finds its lowest pairs, as the host's Jacobi does.

#![expect(
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::sync::Arc;

use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, OP_N, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_recipes::davidson::{Davidson, Within};

/// The operator's order, and its first block's.
const N: usize = 60;
const HEAD: usize = 40;
/// The subspace.
const SUBSPACE: usize = 16;
/// The most iterations.
const ITERATIONS: usize = 100;
/// The residuals' bar.
const TOLERANCE: f64 = 1e-10;
/// The shifted denominators' floor.
const FLOOR: f64 = 1e-3;
/// The pairs asked for.
const PAIRS: usize = 2;

/// The operator, column-major: the first block's diagonal over `[1, 40]`,
/// the second's over `[−5, 1]`, each block's off-diagonal 0.1 of a uniform,
/// and the products' leak into the second, 1e-13 of one, which is no
/// part of a symmetric operator.
fn operator() -> Vec<f64> {
    let mut state = Seeded::splitmix64(7429);
    let mut a = vec![0.0; N * N];
    for c in 0..N {
        for r in 0..=c {
            let v = match (r < HEAD, c < HEAD) {
                _ if r == c && r < HEAD => 1.0 + c as f64,
                _ if r == c => -5.0 + 6.0 * (c - HEAD) as f64 / (N - HEAD) as f64,
                (true, false) => 0.0,
                _ => 0.1 * state.next_f64(),
            };
            a[r + N * c] = v;
            a[c + N * r] = v;
        }
    }
    for c in 0..HEAD {
        for r in HEAD..N {
            a[r + N * c] = 1e-13 * state.next_f64();
        }
    }
    a
}

/// The first block's eigenvalues ascending, by the host's Jacobi.
fn spectrum(a: &[f64]) -> Vec<f64> {
    let mut d: Vec<f64> = (0..HEAD * HEAD)
        .map(|e| a[e % HEAD + N * (e / HEAD)])
        .collect();
    let mut v = vec![0.0; HEAD * HEAD];
    jacobi(&mut d, &mut v, HEAD);
    let order = ascending(&d, HEAD);
    order.iter().map(|&i| d[i + HEAD * i]).collect()
}

/// What the solve gave: its values, residuals and vectors.
#[derive(Clone, Debug, Default)]
struct Solve {
    values: Vec<f64>,
    residuals: Vec<f64>,
    vectors: Vec<f64>,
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
    start: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    davidson: Option<Davidson>,
    solve: Solve,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "davidson within probe";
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
        let davidson = Davidson::new(&mut device, &mut pinned, N, PAIRS, SUBSPACE, lwork)?
            .shifted(&mut device, &mut pinned);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Solved {
            a: budget.device(0, N * N),
            start: budget.device(0, N * PAIRS),
            vectors: budget.device(0, N * PAIRS),
            staging: Some(budget.pinned(0, N * N)),
            davidson: Some(davidson),
            solve: Solve::default(),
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
        // The first block's two lowest unit vectors.
        staging[..N * PAIRS].fill(0.0);
        (staging[0], staging[N + 1]) = (1.0, 1.0);
        let stream = held.gpu(0).stream();
        staging = stream.upload(&mut out.start, staging)?.sync()?;
        let diagonal: Vec<f64> = (0..N).map(|i| a[i + N * i]).collect();
        let (ad, n) = (&out.a, N as i32);
        let mut solver = out.davidson.take().expect("home").carve(scratch);
        // The first block's share of each vector: the second's zeroed.
        let keep = |gpu: &GpuResources, x: &mut PartMut<'_, f64>| {
            for v in 0..x.len() / N {
                gpu.stream()
                    .zero(&mut part_mut(x, N * v + HEAD, N - HEAD))?;
            }
            Ok(())
        };
        let (mut values, mut residuals) = (vec![0.0; PAIRS], vec![0.0; PAIRS]);
        solver.solve_within(
            held,
            &Within {
                step: Self::NAME,
                diagonal: &diagonal,
                floor: FLOOR,
                keep: &keep,
                start: part(&out.start, 0, N * PAIRS),
                tolerance: TOLERANCE,
                max_iterations: ITERATIONS,
            },
            &mut values,
            &mut residuals,
            &mut out.vectors,
            |held: &mut Held<'_>, input: &Part<'_, f64>, output: &mut PartMut<'_, f64>| {
                let m = input.len() / N;
                held.gpu(0).gemm(
                    OP_N, OP_N, n, m as i32, n, 1.0, ad, n, input, n, 0.0, output, n,
                )
            },
        )?;
        let stream = held.gpu(0).stream();
        staging = stream.download(staging, &out.vectors)?.sync()?;
        out.solve = Solve {
            values,
            residuals,
            vectors: staging[..N * PAIRS].to_vec(),
        };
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The kept solve converges on the first block's two lowest pairs, 1e-12
/// of the host's: a value is within `‖r‖² / gap`, ~1e-20 over a gap near
/// 1, and the leak's 1e-13 a product moves it by no more. Its
/// vectors have nothing in the second block, exactly: every direction is
/// zeroed there before it joins the subspace, whose span they are.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_kept_solve_finds_the_subspaces_lowest_pairs() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let a = operator();
    let exact = spectrum(&a);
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
    let solve = &plan.output(Probe).solve;
    for (j, (v, r)) in solve.values.iter().zip(&solve.residuals).enumerate() {
        assert!(*r <= TOLERANCE, "pair {j}: residual {r:e}");
        assert!(
            (v - exact[j]).abs() < 1e-12,
            "pair {j}: {v} against {}",
            exact[j]
        );
    }
    for vector in solve.vectors.chunks(N) {
        assert_eq!(vector[HEAD..], [0.0; N - HEAD]);
    }
}
