//! The solve on gpu0 (tier 4), its operator a GEMM by a dense matrix A
//! on the device: `A = H Λ H`, H a Householder reflector, so its
//! eigenvalues are Λ's exactly, from `λ_min = 1` to `κ = 100`, the
//! preconditioner the inverse of A's diagonal. A probe step on a bus of
//! its own uploads the case, solves and downloads X.
//!
//! **The bar, by analysis, one run.** A column's error is at most its
//! true residual over `λ_min`, and the true residual is the recurrence's
//! stopping `‖r‖ ≤ TOL` plus its drift, at most `n ε κ ‖b‖`; the host
//! Cholesky reference is backward stable, so its own error is at most
//! `n ε κ ‖x‖`. Each column is held within `TOL / λ_min` plus those two.
#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its results back, outside any step's body"
)]
#![allow(
    clippy::disallowed_macros,
    reason = "a test's host data, outside any step's body"
)]

use super::*;
use std::sync::Arc;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Ledger, LockId, PinnedBuf};
use fb_core_gpu::flow::{Bus, Dag, Executor, Locks, Placement, Slot, Step, StepStreams, View};

/// The order of A.
const N: usize = 300;
/// The right-hand sides.
const K: usize = 8;
/// The absolute tolerance on each column's residual norm.
const TOL: f64 = 1e-10;
/// A's condition number; its smallest eigenvalue is 1.
const KAPPA: f64 = 100.0;

/// What the probe solves.
struct Case {
    /// A, `N × N`, column-major.
    a: Vec<f64>,
    /// B, `N × k`.
    b: Vec<f64>,
    /// The preconditioner's diagonal.
    diagonal: Vec<f64>,
    k: usize,
    max_iterations: usize,
    /// The operator the fp32 products are by, A perturbed, `N × N`:
    /// empty when the solve allows none.
    fp32: Vec<f64>,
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

/// The probe's buffers and what the solve left.
struct Solved {
    a: DeviceBuf<f64>,
    a_fp32: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    diagonal: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    /// The sweeps and the fp32 sweeps, or the solve's error.
    result: Option<Result<(usize, usize)>>,
    /// X on the host, as the solve left it.
    x_host: Vec<f64>,
    residuals: Vec<f64>,
    /// The columns of each product, the last the true residuals'.
    trace: Vec<Vec<usize>>,
    /// Whether each product was asked in fp32.
    fp32: Vec<bool>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The solve's layouts for `k` columns.
fn layouts(k: usize) -> (Layout, Layout, Pcg) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let pcg = Pcg::new(&mut device, &mut pinned, N, k);
    (device, pinned, pcg)
}

impl Step<Run> for Probe {
    const NAME: &'static str = "pcg probe";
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
        let (device, pinned, _) = layouts(case.k);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(Solved {
            a: budget.device(GPU0, N * N),
            a_fp32: budget.device(GPU0, if case.fp32.is_empty() { 1 } else { N * N }),
            b: budget.device(GPU0, N * case.k),
            diagonal: budget.device(GPU0, N),
            x: budget.device(GPU0, N * case.k),
            staging: Some(budget.pinned(GPU0, N * N)),
            result: None,
            x_host: Vec::new(),
            residuals: vec![0.0; case.k],
            trace: Vec::new(),
            fp32: Vec::new(),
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
        let k = case.k;
        let mut staging = out.staging.take().expect("the staging is home");
        for (dst, src) in [
            (&mut out.a, &case.a),
            (&mut out.a_fp32, &case.fp32),
            (&mut out.b, &case.b),
            (&mut out.diagonal, &case.diagonal),
        ] {
            if src.is_empty() {
                continue;
            }
            staging[..src.len()].copy_from_slice(src);
            staging = held.gpu(GPU0).stream().upload(dst, staging)?.sync()?;
        }
        let (_, _, pcg) = layouts(k);
        let (a, a_fp32) = (&out.a, &out.a_fp32);
        let (trace, asked) = (&mut out.trace, &mut out.fp32);
        let ni = N as i32;
        out.result = Some(pcg.carve(scratch).solve(
            held,
            Probe::NAME,
            (&out.b, &out.diagonal),
            &mut out.x,
            (TOL, case.max_iterations, !case.fp32.is_empty()),
            &mut out.residuals,
            &mut |held: &mut Held<'_>,
                  columns: &[usize],
                  input: &Part<'_, f64>,
                  output: &mut PartMut<'_, f64>,
                  fp32: bool| {
                trace.push(columns.to_vec());
                asked.push(fp32);
                let m = columns.len() as i32;
                let by = if fp32 { a_fp32 } else { a };
                held.gpu(GPU0).gemm(
                    OP_N, OP_N, ni, m, ni, 1.0, by, ni, input, ni, 0.0, output, ni,
                )
            },
        ));
        let staging = held.gpu(GPU0).stream().download(staging, &out.x)?.sync()?;
        out.x_host = staging[..N * k].to_vec();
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

/// What a solve left: its sweeps and fp32 sweeps or error, X, the true
/// residuals, the columns of each product and whether each was asked
/// in fp32.
type Left = (
    Result<(usize, usize)>,
    Vec<f64>,
    Vec<f64>,
    Vec<Vec<usize>>,
    Vec<bool>,
);

/// The solve of `case` on device 0.
fn solve(case: Case) -> Left {
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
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
    (
        out.result.clone().unwrap(),
        out.x_host.clone(),
        out.residuals.clone(),
        out.trace.clone(),
        out.fp32.clone(),
    )
}

/// A fixed pseudo-random vector of `len`, from `seed`.
fn noise(len: usize, seed: f64) -> Vec<f64> {
    (0..len)
        .map(|i| (seed + 1.618 * i as f64).sin() + 0.5 * (seed * 2.3 + 0.37 * i as f64).cos())
        .collect()
}

/// The Householder reflector `H = I − 2 v vᵀ / vᵀv`, column-major.
fn reflector() -> Vec<f64> {
    let v = noise(N, 0.7);
    let vv: f64 = v.iter().map(|e| e * e).sum();
    let mut h = vec![0.0; N * N];
    for c in 0..N {
        for r in 0..N {
            h[r + N * c] = f64::from(u8::from(r == c)) - 2.0 * v[r] * v[c] / vv;
        }
    }
    h
}

/// `H diag(lambda) H`, exactly symmetric.
fn operator(h: &[f64], lambda: &[f64]) -> Vec<f64> {
    let mut a = vec![0.0; N * N];
    for c in 0..N {
        for r in 0..=c {
            let e: f64 = (0..N)
                .map(|i| h[r + N * i] * lambda[i] * h[c + N * i])
                .sum();
            a[r + N * c] = e;
            a[c + N * r] = e;
        }
    }
    a
}

/// The SPD case: Λ geometric from 1 to κ, the inverse of A's diagonal,
/// and the `K` right-hand sides, column j of norm `10⁻ʲ`.
fn spd(max_iterations: usize) -> Case {
    let lambda: Vec<f64> = (0..N)
        .map(|i| KAPPA.powf(i as f64 / (N - 1) as f64))
        .collect();
    let a = operator(&reflector(), &lambda);
    let diagonal = (0..N).map(|i| 1.0 / a[i + N * i]).collect();
    let mut b = Vec::new();
    for j in 0..K {
        let col = noise(N, 3.1 + j as f64);
        let scale = 10f64.powi(-(j as i32)) / col.iter().map(|e| e * e).sum::<f64>().sqrt();
        b.extend(col.iter().map(|e| e * scale));
    }
    Case {
        a,
        b,
        diagonal,
        k: K,
        max_iterations,
        fp32: Vec::new(),
    }
}

/// `A x = b` by a host Cholesky factor `A = L Lᵀ`, column-major.
fn cholesky_solve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut l = vec![0.0; N * N];
    for j in 0..N {
        let d = a[j + N * j] - (0..j).map(|p| l[j + N * p] * l[j + N * p]).sum::<f64>();
        l[j + N * j] = d.sqrt();
        for i in j + 1..N {
            let s = a[i + N * j] - (0..j).map(|p| l[i + N * p] * l[j + N * p]).sum::<f64>();
            l[i + N * j] = s / l[j + N * j];
        }
    }
    let mut y = b.to_vec();
    for i in 0..N {
        y[i] = (y[i] - (0..i).map(|p| l[i + N * p] * y[p]).sum::<f64>()) / l[i + N * i];
    }
    for i in (0..N).rev() {
        y[i] = (y[i] - (i + 1..N).map(|p| l[p + N * i] * y[p]).sum::<f64>()) / l[i + N * i];
    }
    y
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|e| e * e).sum::<f64>().sqrt()
}

/// The sweeps column `j` was active in: the products it took, the true
/// residuals' left out.
fn sweeps_of(trace: &[Vec<usize>], j: usize) -> usize {
    trace[..trace.len() - 1]
        .iter()
        .filter(|c| c.contains(&j))
        .count()
}

/// Eight columns of a dense SPD system of 300 unknowns, their norms
/// from 1 down to 1e-7, against a host Cholesky solve, each within the
/// tolerance over the smallest eigenvalue (the module's bar). The
/// easier columns stop in fewer sweeps, and each stopped column is
/// bitwise what a solve capped at its last sweep leaves it: nothing
/// writes it after it stops. That cap's solve, and a cap of one sweep,
/// return the iteration error naming the step. Catches a wrong α or β,
/// a column stepped by another's scalars after a gather, a stopped
/// column still written, and a sweep cap not enforced. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lockstep_columns_match_a_host_cholesky_solve_and_stop_untouched() {
    let case = spd(1000);
    let reference: Vec<Vec<f64>> = (0..K)
        .map(|j| cholesky_solve(&case.a, &case.b[j * N..(j + 1) * N]))
        .collect();
    let b_norms: Vec<f64> = (0..K).map(|j| norm2(&case.b[j * N..(j + 1) * N])).collect();
    let (result, x, residuals, trace, fp32) = solve(case);
    assert!(
        !fp32.contains(&true),
        "no fp32 product when none is allowed"
    );
    let (sweeps, fp32_sweeps) = result.unwrap();
    assert_eq!(fp32_sweeps, 0, "none is reported");
    let eps = f64::EPSILON;
    for j in 0..K {
        let col = &x[j * N..(j + 1) * N];
        let off: Vec<f64> = col.iter().zip(&reference[j]).map(|(a, b)| a - b).collect();
        let error = norm2(&off);
        let drift = N as f64 * eps * KAPPA * b_norms[j];
        let bar = TOL + drift + N as f64 * eps * KAPPA * norm2(&reference[j]);
        println!(
            "column {j}: |b| {:.1e}, {} sweeps, true |r| {:.2e}, |x - x_ref| {error:.2e} \
             against {bar:.2e}",
            b_norms[j],
            sweeps_of(&trace, j),
            residuals[j]
        );
        assert!(
            residuals[j] <= TOL + drift,
            "column {j}: true |r| {}",
            residuals[j]
        );
        assert!(
            error <= bar,
            "column {j}: |x - x_ref| {error:e} against {bar:e}"
        );
    }

    // The easiest column stops first; cap a solve at its last sweep.
    let easy = sweeps_of(&trace, K - 1);
    let hard = sweeps_of(&trace, 0);
    println!("{sweeps} sweeps; the easiest column took {easy}, the hardest {hard}");
    assert!(easy < hard, "easy {easy}, hard {hard}, sweeps {sweeps}");
    let (capped, x_capped, _, _, _) = solve(spd(easy));
    let error = capped.unwrap_err();
    assert_eq!(error.kind, ErrorKind::MaxIterationsExceeded, "{error}");
    assert!(error.message.starts_with(Probe::NAME), "{error}");
    for j in (0..K).filter(|&j| sweeps_of(&trace, j) <= easy) {
        let (full, at_stop) = (&x[j * N..(j + 1) * N], &x_capped[j * N..(j + 1) * N]);
        assert!(
            full.iter()
                .zip(at_stop)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "column {j}, stopped at sweep {}, moved after it",
            sweeps_of(&trace, j)
        );
    }

    let (once, _, _, trace, _) = solve(spd(1));
    let error = once.unwrap_err();
    assert_eq!(error.kind, ErrorKind::MaxIterationsExceeded, "{error}");
    assert!(error.message.starts_with(Probe::NAME), "{error}");
    assert_eq!(
        trace.len(),
        1,
        "one sweep's product, and no true residuals'"
    );
}

/// The SPD case's eight columns with fp32 sweeps allowed, the bound ρ
/// the solve's ([`FP32_UNTIL`]), their products by A perturbed,
/// `H diag(λ (1 + 1e-4 sin i)) H`, an fp32 product's stand-in whose
/// error is about 1e-4 of A's: the fp32
/// recurrence's `r` tracks A perturbed's residual, which is about
/// 1e-4 ‖b‖ off A's. The solve asks fp32 products first and fp64
/// ones after, the first of these over every column (the restart from
/// x), the true residuals' fp64; and each column's true residual is
/// within the plain solve's bar, `TOL` plus `n ε κ ‖b‖`, which the
/// perturbation's 1e-4 ‖b‖ would break without the restart. The
/// check of `docs/rules/scf.md`'s row for the CPHF's fp32 sweeps. Needs a
/// GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn fp32_sweeps_finish_in_fp64_from_a_restart() {
    let mut case = spd(1000);
    let lambda: Vec<f64> = (0..N)
        .map(|i| KAPPA.powf(i as f64 / (N - 1) as f64) * (1.0 + 1e-4 * (i as f64).sin()))
        .collect();
    case.fp32 = operator(&reflector(), &lambda);
    let b_norms: Vec<f64> = (0..K).map(|j| norm2(&case.b[j * N..(j + 1) * N])).collect();
    let (result, _, residuals, trace, fp32) = solve(case);
    let (sweeps, fp32_sweeps) = result.unwrap();
    let first = fp32.iter().position(|f| !f).expect("an fp64 product");
    assert_eq!(
        fp32_sweeps, first,
        "the fp32 sweeps reported are those asked"
    );
    println!(
        "{sweeps} sweeps, {first} fp32 products, then {} fp64 ones",
        fp32.len() - first
    );
    assert!(first >= 1, "the first sweeps' products are fp32");
    assert!(
        fp32[first..].iter().all(|f| !f),
        "no fp32 product after the first fp64 one"
    );
    assert_eq!(
        trace[first],
        (0..K).collect::<Vec<_>>(),
        "the restart's product is over every column"
    );
    for j in 0..K {
        let bar = TOL + N as f64 * f64::EPSILON * KAPPA * b_norms[j];
        println!(
            "column {j}: |b| {:.1e}, true |r| {:.2e} against {bar:.2e}",
            b_norms[j], residuals[j]
        );
        assert!(residuals[j] <= bar, "column {j}: true |r| {}", residuals[j]);
    }
}

/// An indefinite A, one eigenvalue −1, its eigenvector the first
/// right-hand side and the preconditioner the identity: that column's
/// first direction has `p·Ap = −‖b‖²`, and the solve returns the
/// divergence error naming the step and the column. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_indefinite_operator_is_a_divergence() {
    let mut lambda: Vec<f64> = (0..N).map(|i| 1.0 + i as f64).collect();
    lambda[0] = -1.0;
    let h = reflector();
    let mut b = h[..N].to_vec();
    b.extend(noise(N, 5.0));
    let case = Case {
        a: operator(&h, &lambda),
        b,
        diagonal: vec![1.0; N],
        k: 2,
        max_iterations: 100,
        fp32: Vec::new(),
    };
    let (result, _, _, trace, _) = solve(case);
    let error = result.unwrap_err();
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Divergence, "{error}");
    assert!(
        error.message.starts_with(Probe::NAME) && error.message.contains("column 0 at sweep 1"),
        "{error}"
    );
    assert_eq!(trace.len(), 1, "it stops at the first sweep's p·Ap");
}
