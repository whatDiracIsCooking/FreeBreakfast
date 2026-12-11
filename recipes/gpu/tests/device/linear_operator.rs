//! `fb_recipes::LinearOperator` on GPU 0 (tier 4): a closure and a
//! hand-written type, each applied through `&mut impl LinearOperator`, give
//! the same product of a seeded matrix.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use std::sync::Arc;

use common::uniform;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, PinnedBuf};
use fb_core_gpu::device::{Part, PartMut, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_recipes::LinearOperator;

/// The order of A.
const N: usize = 16;
/// The columns the product is over, their original indices.
const COLUMNS: [usize; 3] = [0, 2, 5];
/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;

/// A and X on the host, column-major, `N × N` and `N × COLUMNS.len()`.
struct Case {
    a: Vec<f64>,
    x: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    case: Case,
    probe: Slot<Applied>,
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

/// The probe's buffers, and the two products on the host with the
/// arguments each operator was handed.
struct Applied {
    a: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    by_closure: DeviceBuf<f64>,
    by_type: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    products: [Vec<f64>; 2],
    handed: [Vec<(Vec<usize>, bool)>; 2],
}

/// A by its columns, one `gemv` each: another route through BLAS than the
/// closure's one `gemm`.
struct ByColumns<'a> {
    a: &'a DeviceBuf<f64>,
    handed: Vec<(Vec<usize>, bool)>,
}

impl LinearOperator for ByColumns<'_> {
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        columns: &[usize],
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
        fp32: bool,
    ) -> Status {
        self.handed.push((columns.to_vec(), fp32));
        let n = N as i32;
        for j in 0..columns.len() {
            let x = part(input, j * N, N);
            let mut y = part_mut(output, j * N, N);
            held.gpu(0)
                .gemv(OP_N, n, n, 1.0, self.a, n, &x, 0.0, &mut y)?;
        }
        Ok(())
    }
}

/// `op`'s product of `x` into `y`, through the trait alone.
fn product(
    op: &mut impl LinearOperator,
    held: &mut Held<'_>,
    x: &DeviceBuf<f64>,
    y: &mut DeviceBuf<f64>,
) -> Status {
    let len = N * COLUMNS.len();
    op.apply(
        held,
        &COLUMNS,
        &part(x, 0, len),
        &mut part_mut(y, 0, len),
        false,
    )
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "linear operator probe";
    type Output = Applied;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Applied> {
        &bus.probe
    }

    fn placement(_: &Case) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(_: &Case, budget: &Budget<'_>) -> Result<Applied> {
        let k = COLUMNS.len();
        budget.locks([LockId::Gpu(0)]);
        Ok(Applied {
            a: budget.device(0, N * N),
            x: budget.device(0, N * k),
            by_closure: budget.device(0, N * k),
            by_type: budget.device(0, N * k),
            staging: Some(budget.pinned(0, N * N)),
            products: [Vec::new(), Vec::new()],
            handed: [Vec::new(), Vec::new()],
        })
    }

    fn compute(
        out: &mut Applied,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        for (dst, src) in [(&mut out.a, &case.a), (&mut out.x, &case.x)] {
            staging[..src.len()].copy_from_slice(src);
            staging = held.gpu(0).stream().upload(dst, staging)?.sync()?;
        }
        let (a, handed) = (&out.a, &mut out.handed[0]);
        let n = N as i32;
        let mut closure = |held: &mut Held<'_>,
                           columns: &[usize],
                           input: &Part<'_, f64>,
                           output: &mut PartMut<'_, f64>,
                           fp32: bool| {
            handed.push((columns.to_vec(), fp32));
            let m = columns.len() as i32;
            held.gpu(0)
                .gemm(OP_N, OP_N, n, m, n, 1.0, a, n, input, n, 0.0, output, n)
        };
        product(&mut closure, held, &out.x, &mut out.by_closure)?;
        let mut by_columns = ByColumns {
            a,
            handed: Vec::new(),
        };
        product(&mut by_columns, held, &out.x, &mut out.by_type)?;
        out.handed[1] = by_columns.handed;
        let len = N * COLUMNS.len();
        for (i, y) in [&out.by_closure, &out.by_type].into_iter().enumerate() {
            staging = held.gpu(0).stream().download(staging, y)?.sync()?;
            out.products[i] = staging[..len].to_vec();
        }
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

/// A closure and a hand-written type, each applied through
/// `&mut impl LinearOperator` to the same seeded A and X, are handed the
/// same columns and fp32 flag and give the same product, each within
/// `1e-13 (|A| |X|)` of the host's elementwise: a dot of N = 16 terms in
/// fp64 is within `N ε (|A| |X|) ≈ 3.6e-15 (|A| |X|)` of the exact one,
/// whatever order BLAS sums it in, so the bar holds both routes with room
/// and either one's off-by-a-term product breaks it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_closure_and_a_type_give_the_same_product() {
    let k = COLUMNS.len();
    let mut state = 2869;
    let a: Vec<f64> = (0..N * N).map(|_| uniform(&mut state)).collect();
    let x: Vec<f64> = (0..N * k).map(|_| uniform(&mut state)).collect();
    let (mut exact, mut scale) = (vec![0.0; N * k], vec![0.0; N * k]);
    for j in 0..k {
        for i in 0..N {
            for l in 0..N {
                exact[i + j * N] += a[i + l * N] * x[l + j * N];
                scale[i + j * N] += (a[i + l * N] * x[l + j * N]).abs();
            }
        }
    }

    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        case: Case { a, x },
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(Probe);

    let want = vec![(COLUMNS.to_vec(), false)];
    for (route, handed) in ["closure", "type"].iter().zip(&out.handed) {
        assert_eq!(handed, &want, "the {route} was handed other arguments");
    }
    for (route, y) in ["closure", "type"].iter().zip(&out.products) {
        for e in 0..N * k {
            let error = (y[e] - exact[e]).abs();
            assert!(
                error <= 1e-13 * scale[e],
                "the {route}'s element {e}: {} against {}, off {error:e}, bar {:e}",
                y[e],
                exact[e],
                1e-13 * scale[e]
            );
        }
    }
}
