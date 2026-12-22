//! `fb_recipes::pcg`'s flexible solve on GPU 0 (tier 4): the outer on a
//! dense SPD A by a GEMM, its preconditioner the lockstep PCG on a
//! perturbed `Ã = A + δ S`, against a host Cholesky solve of A; and the
//! counts of a diagonal case by hand.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use std::sync::Arc;

use common::uniform;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{Part, PartMut, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_recipes::pcg::{FlexibleCounts, Pcg};

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// The outer's absolute tolerance on each column's recurrence `‖r‖`.
const TOL: f64 = 1e-10;
/// The inner's stop, relative to its right-hand side's norm: the CPHF's
/// inner-outer solve's.
const RELATIVE: f64 = 1e-2;

/// What the probe solves: A and Ã, `n × n` column-major, B `n × k`, the
/// preconditioner's diagonal, and whether the inner is asked in fp32.
struct Case {
    n: usize,
    k: usize,
    a: Vec<f64>,
    a_inner: Vec<f64>,
    b: Vec<f64>,
    diagonal: Vec<f64>,
    fp32: bool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    case: Case,
    probe: Slot<Solved>,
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

/// Each operator's calls: the columns it was handed and whether fp32.
type Trace = Vec<(Vec<usize>, bool)>;

/// The probe's buffers, and on the host what the two solves left: the
/// flexible solve's result, X, true residuals and each operator's trace,
/// and the inner operator's plain solve's X.
struct Solved {
    a: DeviceBuf<f64>,
    a_inner: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    diagonal: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    result: Option<Result<FlexibleCounts>>,
    x_host: Vec<f64>,
    residuals: Vec<f64>,
    exact: Trace,
    inner: Trace,
    alone: Vec<f64>,
}

/// The solve's layouts: the plain solve's and the flexible's.
fn layouts(case: &Case) -> (Layout, Layout, Pcg) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let pcg = Pcg::new(&mut device, &mut pinned, case.n, case.k).flexible(&mut device);
    (device, pinned, pcg)
}

/// `output = by input` over `columns`, the call traced.
fn product(
    held: &mut Held<'_>,
    n: usize,
    by: &DeviceBuf<f64>,
    (input, output): (&Part<'_, f64>, &mut PartMut<'_, f64>),
    (columns, fp32, trace): (&[usize], bool, &mut Trace),
) -> Status {
    trace.push((columns.to_vec(), fp32));
    let (ni, m) = (n as i32, columns.len() as i32);
    held.gpu(0).gemm(
        OP_N, OP_N, ni, m, ni, 1.0, by, ni, input, ni, 0.0, output, ni,
    )
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "flexible pcg probe";
    type Output = Solved;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.probe
    }

    fn placement(_: &Case) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Solved> {
        let (device, pinned, _) = layouts(case);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        let (n, k) = (case.n, case.k);
        Ok(Solved {
            a: budget.device(0, n * n),
            a_inner: budget.device(0, n * n),
            b: budget.device(0, n * k),
            diagonal: budget.device(0, n),
            x: budget.device(0, n * k),
            staging: Some(budget.pinned(0, n * n)),
            result: None,
            x_host: Vec::new(),
            residuals: vec![0.0; k],
            exact: Vec::new(),
            inner: Vec::new(),
            alone: Vec::new(),
        })
    }

    fn compute(
        out: &mut Solved,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let (n, k) = (case.n, case.k);
        let mut staging = out.staging.take().expect("the staging is home");
        for (dst, src) in [
            (&mut out.a, &case.a),
            (&mut out.a_inner, &case.a_inner),
            (&mut out.b, &case.b),
            (&mut out.diagonal, &case.diagonal),
        ] {
            staging[..src.len()].copy_from_slice(src);
            staging = held.gpu(0).stream().upload(dst, staging)?.sync()?;
        }
        let (_, _, pcg) = layouts(case);
        let mut solver = pcg.carve(scratch);
        let (a, a_inner) = (&out.a, &out.a_inner);
        let (exact, inner) = (&mut out.exact, &mut out.inner);
        out.result = Some(solver.solve_flexible(
            held,
            Probe::NAME,
            (&out.b, &out.diagonal),
            &mut out.x,
            (TOL, 50),
            (RELATIVE, 200, case.fp32),
            &mut out.residuals,
            (
                &mut |held: &mut Held<'_>,
                      columns: &[usize],
                      input: &Part<'_, f64>,
                      output: &mut PartMut<'_, f64>,
                      fp32: bool| {
                    product(held, n, a, (input, output), (columns, fp32, exact))
                },
                &mut |held: &mut Held<'_>,
                      columns: &[usize],
                      input: &Part<'_, f64>,
                      output: &mut PartMut<'_, f64>,
                      fp32: bool| {
                    product(held, n, a_inner, (input, output), (columns, fp32, inner))
                },
            ),
        ));
        staging = held.gpu(0).stream().download(staging, &out.x)?.sync()?;
        out.x_host = staging[..n * k].to_vec();

        // The inner operator alone: the plain solve on Ã to the same
        // tolerance.
        let mut ignored = Vec::new();
        let mut residuals = vec![0.0; k];
        solver.solve(
            held,
            Probe::NAME,
            (&out.b, &out.diagonal),
            &mut out.x,
            (TOL, 1000, false),
            &mut residuals,
            &mut |held: &mut Held<'_>,
                  columns: &[usize],
                  input: &Part<'_, f64>,
                  output: &mut PartMut<'_, f64>,
                  fp32: bool| {
                product(
                    held,
                    n,
                    a_inner,
                    (input, output),
                    (columns, fp32, &mut ignored),
                )
            },
        )?;
        staging = held.gpu(0).stream().download(staging, &out.x)?.sync()?;
        out.alone = staging[..n * k].to_vec();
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

/// What the two solves of `case` left on device 0.
struct Left {
    result: Result<FlexibleCounts>,
    x: Vec<f64>,
    residuals: Vec<f64>,
    exact: Trace,
    inner: Trace,
    alone: Vec<f64>,
}

fn solve(case: Case) -> Left {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        case,
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(Probe);
    Left {
        result: out.result.clone().unwrap(),
        x: out.x_host.clone(),
        residuals: out.residuals.clone(),
        exact: out.exact.clone(),
        inner: out.inner.clone(),
        alone: out.alone.clone(),
    }
}

/// `A x − b`'s norm on the host, `A` of order `n`.
fn residual(a: &[f64], x: &[f64], b: &[f64]) -> f64 {
    let n = b.len();
    (0..n)
        .map(|i| {
            let ax: f64 = (0..n).map(|l| a[i + l * n] * x[l]).sum();
            (ax - b[i]).powi(2)
        })
        .sum::<f64>()
        .sqrt()
}

/// `A x = b` by a host Cholesky factor `A = L Lᵀ`, `A` of order `n`.
fn cholesky_solve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let d = a[j + n * j] - (0..j).map(|p| l[j + n * p] * l[j + n * p]).sum::<f64>();
        l[j + n * j] = d.sqrt();
        for i in j + 1..n {
            let s = a[i + n * j] - (0..j).map(|p| l[i + n * p] * l[j + n * p]).sum::<f64>();
            l[i + n * j] = s / l[j + n * j];
        }
    }
    let mut y = b.to_vec();
    for i in 0..n {
        y[i] = (y[i] - (0..i).map(|p| l[i + n * p] * y[p]).sum::<f64>()) / l[i + n * i];
    }
    for i in (0..n).rev() {
        y[i] = (y[i] - (i + 1..n).map(|p| l[p + n * i] * y[p]).sum::<f64>()) / l[i + n * i];
    }
    y
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|e| e * e).sum::<f64>().sqrt()
}

/// The order of the dense case.
const N: usize = 300;
/// Its condition number; its smallest eigenvalue is 1.
const KAPPA: f64 = 100.0;
/// The perturbation of the inner operator, `Ã = A + δ S`, S symmetric
/// with entries in [−1, 1): `‖δ S‖` about `δ 2 √N`, 3.5e-3, under A's
/// smallest eigenvalue 1, so Ã is SPD and its solution is off A's by
/// about that relative.
const DELTA: f64 = 1e-4;

/// A dense SPD system of 300 unknowns, `A = H Λ H`, H a Householder
/// reflector and Λ geometric from 1 to 100, with four right-hand sides
/// of norms 1, 0.1, 0 and 1, and an inner operator A perturbed by
/// `δ S` (`DELTA`), asked in fp32. Its bars, by analysis, one run:
///
/// - The flexible solve's true residual by A is at most the tolerance
///   plus the recurrence's drift, `N ε κ ‖b‖` (3.3e-12 at ‖b‖ = 1).
/// - Its X is within `2 τ / λ_min` of a host Cholesky solve of A a
///   column: the error is at most the true residual over λ_min = 1,
///   and the reference's own, `N ε κ ‖x‖`, is under the second τ.
/// - The inner operator alone, the plain solve on Ã to τ, stops at Ã's
///   solution, whose residual by A is `δ S x`, about 1e-3 ‖x‖ and at
///   least 1e-6 at these norms: over a hundred τ in every column with a
///   right-hand side.
/// - The counts are the operators' traces: the exact product-columns
///   every exact call's columns, each fp64; the inner's every inner
///   call's, each fp32, a sweep a call; the outer sweeps the exact
///   calls but the closing one, the zero column in that one alone.
///
/// Catches a fixed preconditioner's β where the inner varies, a
/// preconditioner handed the wrong columns, a stop that never reaches
/// A's tolerance, and a count off by a closing product or a level.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_outer_reaches_the_tolerance_the_inner_alone_cannot() {
    let k = 4;
    let mut state = 3558;
    let v: Vec<f64> = (0..N).map(|_| uniform(&mut state)).collect();
    let vv: f64 = v.iter().map(|e| e * e).sum();
    let h = |r: usize, c: usize| f64::from(u8::from(r == c)) - 2.0 * v[r] * v[c] / vv;
    let lambda: Vec<f64> = (0..N)
        .map(|i| KAPPA.powf(i as f64 / (N - 1) as f64))
        .collect();
    // H Λ H = Λ − 2 v (Λv)ᵀ/vv − 2 (Λv) vᵀ/vv + 4 (vᵀΛv) v vᵀ / vv².
    let lv: Vec<f64> = (0..N).map(|i| lambda[i] * v[i]).collect();
    let vlv: f64 = (0..N).map(|i| v[i] * lv[i]).sum();
    let mut a = vec![0.0; N * N];
    for c in 0..N {
        for r in 0..N {
            a[r + N * c] = f64::from(u8::from(r == c)) * lambda[r]
                - 2.0 * (v[r] * lv[c] + lv[r] * v[c]) / vv
                + 4.0 * vlv * v[r] * v[c] / (vv * vv);
        }
    }
    // The closed form is H Λ H: one element by the product, as a check.
    let direct: f64 = (0..N).map(|i| h(3, i) * lambda[i] * h(7, i)).sum();
    assert!((direct - a[3 + N * 7]).abs() < 1e-12, "A is not H Λ H");
    let mut a_inner = a.clone();
    for c in 0..N {
        for r in 0..=c {
            let e = DELTA * uniform(&mut state);
            a_inner[r + N * c] += e;
            if r != c {
                a_inner[c + N * r] += e;
            }
        }
    }
    let diagonal = (0..N).map(|i| 1.0 / a[i + N * i]).collect();
    let scales = [1.0, 0.1, 0.0, 1.0];
    let mut b = Vec::new();
    for scale in scales {
        let col: Vec<f64> = (0..N).map(|_| uniform(&mut state)).collect();
        let norm = norm2(&col);
        b.extend(col.iter().map(|e| e * scale / norm));
    }

    let left = solve(Case {
        n: N,
        k,
        a: a.clone(),
        a_inner,
        b: b.clone(),
        diagonal,
        fp32: true,
    });
    let counts = left.result.expect("the flexible solve converges");
    let drift = N as f64 * f64::EPSILON * KAPPA;
    for j in 0..k {
        let (bj, xj) = (&b[j * N..][..N], &left.x[j * N..][..N]);
        let bar = TOL + drift * scales[j];
        assert!(
            left.residuals[j] <= bar,
            "column {j}'s true residual {:.3e} over {bar:.3e}",
            left.residuals[j]
        );
        let reference = cholesky_solve(&a, bj);
        let error: Vec<f64> = xj.iter().zip(&reference).map(|(x, r)| x - r).collect();
        assert!(
            norm2(&error) <= 2.0 * TOL,
            "column {j} is {:.3e} from the Cholesky solve, over 2 τ / λ_min = {:.1e}",
            norm2(&error),
            2.0 * TOL
        );
        if scales[j] > 0.0 {
            let alone = residual(&a, &left.alone[j * N..][..N], bj);
            assert!(
                alone > 100.0 * TOL,
                "the inner alone reaches A's tolerance in column {j}: {alone:.3e}"
            );
        }
    }

    let columns = |trace: &Trace| trace.iter().map(|(c, _)| c.len()).sum::<usize>();
    assert!(
        left.exact.iter().all(|(_, fp32)| !fp32),
        "an exact fp32 call"
    );
    assert!(
        left.inner.iter().all(|(_, fp32)| *fp32),
        "an inner fp64 call"
    );
    assert_eq!(
        counts.exact,
        columns(&left.exact),
        "the exact product-columns"
    );
    assert_eq!(counts.inner_fp32, columns(&left.inner), "the inner's");
    assert_eq!(counts.inner_fp64, 0, "the inner's fp64 product-columns");
    assert_eq!(counts.sweeps, left.exact.len() - 1, "the outer sweeps");
    assert_eq!(counts.inner_sweeps, left.inner.len(), "the inner sweeps");
    let (closing, sweeps) = left.exact.split_last().unwrap();
    assert_eq!(closing.0, (0..k).collect::<Vec<_>>(), "the closing product");
    for (c, _) in sweeps.iter().chain(&left.inner) {
        assert!(!c.contains(&2), "the zero column is asked for: {c:?}");
    }
    assert!(
        counts.sweeps >= 2,
        "the outer took one sweep: the inner was not inexact"
    );
}

/// `A = diag(1, 2, 3, 4)`, the preconditioner its exact inverse and the
/// inner operator A itself, so every solve takes one sweep, and three
/// right-hand sides, the second zero. By hand: the inner solves the two
/// nonzero columns in one sweep, two fp64 product-columns; the outer
/// steps them to A⁻¹ b in one sweep, two exact product-columns, both
/// drop under the tolerance and ask the inner for nothing more; the
/// closing product takes all three. Exact: [0, 2], then [0, 1, 2], five
/// product-columns; inner: [0, 2], the outer's indices, two.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_counts_of_a_diagonal_case_are_the_hand_counts() {
    let (n, k) = (4, 3);
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i + n * i] = (i + 1) as f64;
    }
    let b = vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let left = solve(Case {
        n,
        k,
        a: a.clone(),
        a_inner: a,
        b,
        diagonal: (0..n).map(|i| 1.0 / (i + 1) as f64).collect(),
        fp32: false,
    });
    let counts = left.result.expect("the flexible solve converges");
    assert_eq!(
        counts,
        FlexibleCounts {
            sweeps: 1,
            inner_sweeps: 1,
            exact: 5,
            inner_fp64: 2,
            inner_fp32: 0,
        }
    );
    let handed = |trace: &Trace| trace.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>();
    assert_eq!(handed(&left.exact), [vec![0, 2], vec![0, 1, 2]]);
    assert_eq!(handed(&left.inner), [vec![0, 2]]);
    assert!(
        left.residuals.iter().all(|&r| r <= TOL),
        "{:?}",
        left.residuals
    );
}
