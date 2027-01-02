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

#![expect(clippy::float_cmp, reason = "a test module")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its results back, outside any step's body"
)]

use std::sync::Arc;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Ledger, LockId, PinnedBuf};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};

use super::*;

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
    /// The order of A: `N` but for the grouped solve's systems.
    n: usize,
    /// A, `n × n`, column-major.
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
    /// The columns of each group of a grouped solve
    /// ([`Solver::solve_grouped`]), whose A and diagonal are the group's,
    /// `a` and `diagonal` holding them one after another; `None` for a
    /// plain solve.
    group: Option<usize>,
    /// A deflated grouped solve's W and AW, every group's m vectors, and
    /// m ([`Pcg::deflating`]); with AW empty, a harvest into W's place,
    /// appended to the X the probe returns ([`Deflation::Harvest`]);
    /// `None` for none.
    deflation: Option<(Vec<f64>, Vec<f64>, usize)>,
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
    /// The deflation's W and AW, one double each when there is none.
    w: DeviceBuf<f64>,
    /// A harvest's counts, a group each.
    harvested: Vec<usize>,
    aw: DeviceBuf<f64>,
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

/// The solve's layouts for the case's columns, deflated over its groups
/// when it is.
fn layouts(case: &Case) -> (Layout, Layout, Pcg) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let mut pcg = Pcg::new(&mut device, &mut pinned, case.n, case.k);
    if let Some((w, _, m)) = &case.deflation {
        pcg = pcg.deflating(&mut device, &mut pinned, *m, w.len() / (case.n * m));
    }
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
        let (device, pinned, _) = layouts(case);
        let spaces = case.deflation.as_ref().map_or(1, |(w, _, _)| w.len());
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(Solved {
            a: budget.device(GPU0, case.a.len()),
            a_fp32: budget.device(
                GPU0,
                if case.fp32.is_empty() {
                    1
                } else {
                    case.n * case.n
                },
            ),
            b: budget.device(GPU0, case.n * case.k),
            diagonal: budget.device(GPU0, case.diagonal.len()),
            x: budget.device(GPU0, case.n * case.k),
            w: budget.device(GPU0, spaces),
            harvested: vec![0; case.k],
            aw: budget.device(GPU0, spaces),
            staging: Some(budget.pinned(GPU0, case.a.len().max(spaces))),
            result: None,
            x_host: Vec::new(),
            residuals: vec![0.0; case.k],
            trace: Vec::new(),
            fp32: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's solves in the order its buffers are written"
    )]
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
        let none = Vec::new();
        let (w, aw) = case
            .deflation
            .as_ref()
            .map_or((&none, &none), |(w, aw, _)| (w, aw));
        for (dst, src) in [
            (&mut out.a, &case.a),
            (&mut out.a_fp32, &case.fp32),
            (&mut out.b, &case.b),
            (&mut out.diagonal, &case.diagonal),
            (&mut out.w, w),
            (&mut out.aw, aw),
        ] {
            if src.is_empty() {
                continue;
            }
            staging[..src.len()].copy_from_slice(src);
            staging = held.gpu(GPU0).stream().upload(dst, staging)?.sync()?;
        }
        let (_, _, pcg) = layouts(case);
        let harvesting = case
            .deflation
            .as_ref()
            .is_some_and(|(_, aw, _)| aw.is_empty());
        let (mut w_out, w_all, aw_all);
        let deflation = match &case.deflation {
            None => None,
            Some(_) if harvesting => {
                w_out = part_mut(&mut out.w, 0, w.len());
                Some(Deflation::Harvest(&mut w_out, &mut out.harvested))
            }
            Some(_) => {
                (w_all, aw_all) = (part(&out.w, 0, w.len()), part(&out.aw, 0, aw.len()));
                Some(Deflation::By(&w_all, &aw_all))
            }
        };
        let (a, a_fp32) = (&out.a, &out.a_fp32);
        let (trace, asked) = (&mut out.trace, &mut out.fp32);
        let n = case.n;
        let ni = n as i32;
        if let Some(width) = case.group {
            let of = |j: usize| j / width;
            out.result = Some(
                pcg.carve(scratch)
                    .solve_grouped(
                        held,
                        Self::NAME,
                        (&out.b, &out.diagonal, &of),
                        &mut out.x,
                        (TOL, case.max_iterations),
                        (&mut out.residuals, deflation),
                        &mut |held: &mut Held<'_>,
                              columns: &[usize],
                              input: &Part<'_, f64>,
                              output: &mut PartMut<'_, f64>,
                              _: bool| {
                            trace.push(columns.to_vec());
                            // A run of the columns of one group a GEMM by
                            // its A, as a solve of the group alone takes.
                            let mut begin = 0;
                            while begin < columns.len() {
                                let g = of(columns[begin]);
                                let end = (begin..columns.len())
                                    .find(|&i| of(columns[i]) != g)
                                    .unwrap_or(columns.len());
                                let (at, len) = (begin * n, (end - begin) * n);
                                held.gpu(GPU0).gemm(
                                    OP_N,
                                    OP_N,
                                    ni,
                                    (end - begin) as i32,
                                    ni,
                                    1.0,
                                    &part(a, g * n * n, n * n),
                                    ni,
                                    &part(input, at, len),
                                    ni,
                                    0.0,
                                    &mut part_mut(output, at, len),
                                    ni,
                                )?;
                                begin = end;
                            }
                            Ok(())
                        },
                    )
                    .map(|sweeps| (sweeps, 0)),
            );
            let staging = held.gpu(GPU0).stream().download(staging, &out.x)?.sync()?;
            out.x_host = staging[..n * k].to_vec();
            let mut staging = staging;
            if harvesting {
                staging = held.gpu(GPU0).stream().download(staging, &out.w)?.sync()?;
                out.x_host.extend_from_slice(&staging[..w.len()]);
                // The counts after W, as doubles.
                out.x_host.extend(out.harvested.iter().map(|&c| c as f64));
            }
            out.staging = Some(staging);
            return Ok(());
        }
        out.result = Some(pcg.carve(scratch).solve(
            held,
            Self::NAME,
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
        out.x_host = staging[..n * k].to_vec();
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
        n: N,
        a,
        b,
        diagonal,
        k: K,
        max_iterations,
        fp32: Vec::new(),
        group: None,
        deflation: None,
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
        n: N,
        a: operator(&h, &lambda),
        b,
        diagonal: vec![1.0; N],
        k: 2,
        max_iterations: 100,
        fp32: Vec::new(),
        group: None,
        deflation: None,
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

/// The order of the grouped solve's systems: past the inner dimension
/// from which `GpuResources` takes a dot or a few-column product as
/// gemvs, a column at a time, so a product's arithmetic on a column is
/// the same whatever the columns beside it.
const GROUPED_N: usize = 1024;

/// A seeded random SPD system of order [`GROUPED_N`]: `H Λ H`, H the
/// reflector of a random vector, Λ random in `[1, κ]`, the inverse of its
/// diagonal, and `width` random right-hand sides of random norms in
/// `[10⁻⁶, 1]`.
fn random_system(seed: u64, width: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = GROUPED_N;
    let mut state = Seeded::splitmix64(seed);
    let v: Vec<f64> = (0..n).map(|_| state.next_f64()).collect();
    let vv: f64 = v.iter().map(|e| e * e).sum();
    let lambda: Vec<f64> = (0..n)
        .map(|_| 1.0 + (KAPPA - 1.0) * 0.5 * (1.0 + state.next_f64()))
        .collect();
    // H Λ H = Λ − (2 / vᵀv) (Λ v vᵀ + v vᵀ Λ) + (4 vᵀΛv / (vᵀv)²) v vᵀ.
    let vlv: f64 = (0..n).map(|i| v[i] * lambda[i] * v[i]).sum();
    let (two, four) = (2.0 / vv, 4.0 * vlv / (vv * vv));
    let mut a = vec![0.0; n * n];
    for c in 0..n {
        for r in 0..=c {
            let e = f64::from(u8::from(r == c)) * lambda[r]
                - two * (lambda[r] + lambda[c]) * v[r] * v[c]
                + four * v[r] * v[c];
            a[r + n * c] = e;
            a[c + n * r] = e;
        }
    }
    let diagonal = (0..n).map(|i| 1.0 / a[i + n * i]).collect();
    let mut b = Vec::new();
    for _ in 0..width {
        let col: Vec<f64> = (0..n).map(|_| state.next_f64()).collect();
        let size = 10f64.powf(-3.0 * (1.0 + state.next_f64()));
        let scale = size / norm2(&col);
        b.extend(col.iter().map(|e| e * scale));
    }
    (a, diagonal, b)
}

/// Three seeded random SPD systems, each its own A and diagonal and
/// three right-hand sides, solved together by one grouped solve
/// ([`Solver::solve_grouped`]) and each alone by [`Solver::solve`]: every
/// column is bitwise the lone solve's, x and its true residual, and
/// the grouped solve's sweeps are the most of the lone ones', so its
/// host reads are a lone solve's and not their sum. Each group's
/// operator is a GEMM by its A over a run of its columns, the
/// arithmetic a lone solve's product takes, so any difference is the
/// solve's: a column preconditioned by another group's diagonal, or
/// stepped by another column's scalars. The check of
/// `docs/rules/core.md`'s row for the grouped solve. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_grouped_solve_is_each_groups_solve_column_by_column() {
    const GROUPS: usize = 3;
    const WIDTH: usize = 3;
    let systems: Vec<_> = (0..GROUPS)
        .map(|g| random_system(4188 + 97 * g as u64, WIDTH))
        .collect();
    let grouped = Case {
        n: GROUPED_N,
        a: systems.iter().flat_map(|s| s.0.clone()).collect(),
        diagonal: systems.iter().flat_map(|s| s.1.clone()).collect(),
        b: systems.iter().flat_map(|s| s.2.clone()).collect(),
        k: GROUPS * WIDTH,
        max_iterations: 1000,
        fp32: Vec::new(),
        group: Some(WIDTH),
        deflation: None,
    };
    let (result, x, residuals, trace, _) = solve(grouped);
    let sweeps = result.unwrap().0;
    let mut most = 0;
    for (g, (a, diagonal, b)) in systems.into_iter().enumerate() {
        let alone = Case {
            n: GROUPED_N,
            a,
            diagonal,
            b,
            k: WIDTH,
            max_iterations: 1000,
            fp32: Vec::new(),
            group: None,
            deflation: None,
        };
        let (lone, x_lone, residuals_lone, trace_lone, _) = solve(alone);
        let lone = lone.unwrap().0;
        most = most.max(lone);
        for i in 0..WIDTH {
            let j = g * WIDTH + i;
            println!(
                "group {g} column {i}: {} sweeps grouped, {} alone; true |r| {:.2e}, alone {:.2e}",
                sweeps_of(&trace, j),
                sweeps_of(&trace_lone, i),
                residuals[j],
                residuals_lone[i]
            );
            assert_eq!(
                sweeps_of(&trace, j),
                sweeps_of(&trace_lone, i),
                "group {g} column {i}: its sweeps"
            );
            assert!(
                residuals[j] <= TOL,
                "group {g} column {i}: true |r| {}",
                residuals[j]
            );
            let n = GROUPED_N;
            let (with, without) = (&x[j * n..][..n], &x_lone[i * n..][..n]);
            assert!(
                with.iter()
                    .zip(without)
                    .all(|(u, v)| u.to_bits() == v.to_bits()),
                "group {g} column {i}: x differs from its lone solve's"
            );
            assert_eq!(
                residuals[j].to_bits(),
                residuals_lone[i].to_bits(),
                "group {g} column {i}: true |r| {} against {} alone",
                residuals[j],
                residuals_lone[i]
            );
        }
    }
    println!("{sweeps} sweeps grouped, the most alone {most}");
    assert_eq!(
        sweeps, most,
        "the grouped solve runs its slowest group's sweeps"
    );
}

/// [`ritz_values`] from a host conjugate gradient's α and β on a
/// diagonal A of order 6, M the identity, b all ones: after 6 sweeps the
/// Krylov space is the whole space, so the Ritz values are A's
/// eigenvalues, to rounding over a condition of 32 (1e-12 of the largest).
#[test]
fn ritz_values_of_a_whole_krylov_space_are_the_eigenvalues() {
    let a = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
    let (mut x, mut r) = ([0.0; 6], [1.0; 6]);
    let mut p = r;
    let dot = |u: &[f64; 6], v: &[f64; 6]| u.iter().zip(v).map(|(s, t)| s * t).sum::<f64>();
    let mut rs = dot(&r, &r);
    let (mut alphas, mut betas) = (Vec::new(), Vec::new());
    for sweep in 0..6 {
        let ap: [f64; 6] = std::array::from_fn(|i| a[i] * p[i]);
        let alpha = rs / dot(&p, &ap);
        alphas.push(alpha);
        for i in 0..6 {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if sweep == 5 {
            break;
        }
        let next = dot(&r, &r);
        betas.push(next / rs);
        for i in 0..6 {
            p[i] = r[i] + (next / rs) * p[i];
        }
        rs = next;
    }
    let values = ritz_values(&alphas, &betas);
    assert_eq!(values.len(), 6);
    for (value, want) in values.iter().zip(a) {
        assert!(
            (value - want).abs() <= 1e-12 * 32.0,
            "{value} against {want}"
        );
    }
}

/// The CG bound on the sweeps to bring a residual from `start` to
/// `stop` at condition κ: `‖r_k‖ ≤ 2 √κ q^k ‖r_0‖`,
/// `q = (√κ − 1) / (√κ + 1)` (the A-norm bound, times √κ for the
/// residual).
fn cg_bound(kappa: f64, start: f64, stop: f64) -> usize {
    let root = kappa.sqrt();
    let q = (root - 1.0) / (root + 1.0);
    ((2.0 * root * start / stop).ln() / -q.ln()).ceil() as usize
}

/// A deflated grouped solve: two groups, A = H Λ_g H with four
/// eigenvalues of each Λ_g far under the rest, M the identity, W_g the
/// four eigenvectors H e_i of those and AW_g = W_g Λ. Deflated, each
/// column meets the CG bound of the spectrum without the four,
/// κ = λ_max / λ_5, its true residual its stop and its x the host
/// Cholesky solve's within the plain solve's bar; and it takes fewer
/// sweeps than the same solve undeflated. A W whose WᵀAW is singular, a
/// vector twice, is a `Divergence` naming the group.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one system with its known spectrum, then the plain and the deflated solve's bars"
)]
fn a_deflated_solve_meets_the_bound_without_the_deflated_spectrum() {
    const GROUPS: usize = 2;
    const WIDTH: usize = 2;
    const M: usize = 4;
    let h = reflector();
    let spectra: Vec<Vec<f64>> = (0..GROUPS)
        .map(|g| {
            (0..N)
                .map(|i| {
                    if i < M {
                        1e-3 * (1 + i + g) as f64
                    } else {
                        KAPPA.powf((i - M) as f64 / (N - 1 - M) as f64)
                    }
                })
                .collect()
        })
        .collect();
    let (mut a, mut b, mut w, mut aw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (g, lambda) in spectra.iter().enumerate() {
        a.extend(operator(&h, lambda));
        for i in 0..WIDTH {
            let col = noise(N, 7.3 + (g * WIDTH + i) as f64);
            let scale = 1.0 / norm2(&col);
            b.extend(col.iter().map(|e| e * scale));
        }
        for i in 0..M {
            w.extend_from_slice(&h[i * N..(i + 1) * N]);
            aw.extend(h[i * N..(i + 1) * N].iter().map(|e| e * lambda[i]));
        }
    }
    let case = |deflation| Case {
        n: N,
        a: a.clone(),
        b: b.clone(),
        diagonal: vec![1.0; N * GROUPS],
        k: GROUPS * WIDTH,
        max_iterations: 1000,
        fp32: Vec::new(),
        group: Some(WIDTH),
        deflation,
    };
    let (plain, _, _, plain_trace, _) = solve(case(None));
    plain.unwrap();
    let (result, x, residuals, trace, _) = solve(case(Some((w.clone(), aw.clone(), M))));
    let sweeps = result.unwrap().0;
    let eps = f64::EPSILON;
    for j in 0..GROUPS * WIDTH {
        let g = j / WIDTH;
        let a_g = &a[g * N * N..][..N * N];
        let column = &b[j * N..][..N];
        let reference = cholesky_solve(a_g, column);
        let error = norm2(
            &x[j * N..][..N]
                .iter()
                .zip(&reference)
                .map(|(u, v)| u - v)
                .collect::<Vec<_>>(),
        );
        // The plain solve's bar at the whole spectrum's condition, whose
        // λ_min is λ_1 here: the error is the residual over λ_1.
        let kappa = spectra[g][N - 1] / spectra[g][0];
        let drift = N as f64 * eps * kappa;
        let bar = (TOL + drift) / spectra[g][0] + N as f64 * eps * kappa * norm2(&reference);
        let deflated_kappa = spectra[g][N - 1] / spectra[g][M];
        let bound = cg_bound(deflated_kappa, 1.0, TOL);
        let (with, without) = (sweeps_of(&trace, j), sweeps_of(&plain_trace, j));
        println!(
            "group {g} column {j}: {with} sweeps deflated (bound {bound} at κ {deflated_kappa:.0}), \
             {without} plain; true |r| {:.2e}, |x - x_ref| {error:.2e} against {bar:.2e}",
            residuals[j]
        );
        assert!(
            with <= bound,
            "column {j}: {with} sweeps past the bound {bound}"
        );
        assert!(
            with < without,
            "column {j}: {with} deflated, {without} plain"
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
    println!("{sweeps} sweeps deflated");

    // Group 1's W with its first vector twice: WᵀAW is singular.
    let mut twice = w.clone();
    twice.copy_within(N * M..N * (M + 1), N * (M + 1));
    let mut twice_aw = aw.clone();
    twice_aw.copy_within(N * M..N * (M + 1), N * (M + 1));
    let (singular, _, _, trace, _) = solve(case(Some((twice, twice_aw, M))));
    let error = singular.unwrap_err();
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Divergence, "{error}");
    assert!(
        error.message.starts_with(Probe::NAME) && error.message.contains("group 1"),
        "{error}"
    );
    assert!(trace.is_empty(), "it refuses before any product");
}

/// A harvest: the plain grouped solve of
/// [`a_deflated_solve_meets_the_bound_without_the_deflated_spectrum`]'s
/// two groups, each harvesting four Ritz vectors of `M A` (M the
/// identity) from its first column; then the same solve deflated by the
/// harvest's W and its AW (A W on the host). A harvest that spans the
/// four outliers' eigenvectors to the solve's own accuracy deflates as
/// the exact W does: each column within the CG bound of the spectrum
/// without them, κ = λ_max / λ_5, its true residual at its stop and its
/// x the host Cholesky solve's within the plain solve's bar; and each
/// harvested vector's Rayleigh quotient is its outlier's eigenvalue
/// within 1e-6 relative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the harvesting solve, then the one its vectors deflate, over the same system"
)]
fn a_harvested_space_deflates_the_next_solve() {
    const GROUPS: usize = 2;
    const WIDTH: usize = 2;
    const M: usize = 4;
    let h = reflector();
    let spectra: Vec<Vec<f64>> = (0..GROUPS)
        .map(|g| {
            (0..N)
                .map(|i| {
                    if i < M {
                        1e-3 * (1 + i + g) as f64
                    } else {
                        KAPPA.powf((i - M) as f64 / (N - 1 - M) as f64)
                    }
                })
                .collect()
        })
        .collect();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for (g, lambda) in spectra.iter().enumerate() {
        a.extend(operator(&h, lambda));
        for i in 0..WIDTH {
            let col = noise(N, 11.9 + (g * WIDTH + i) as f64);
            let scale = 1.0 / norm2(&col);
            b.extend(col.iter().map(|e| e * scale));
        }
    }
    let case = |deflation| Case {
        n: N,
        a: a.clone(),
        b: b.clone(),
        diagonal: vec![1.0; N * GROUPS],
        k: GROUPS * WIDTH,
        max_iterations: 1000,
        fp32: Vec::new(),
        group: Some(WIDTH),
        deflation,
    };
    let (plain, x, _, plain_trace, _) =
        solve(case(Some((vec![0.0; N * M * GROUPS], Vec::new(), M))));
    plain.unwrap();
    let w = x[N * GROUPS * WIDTH..][..N * M * GROUPS].to_vec();
    let counts = &x[N * GROUPS * WIDTH + N * M * GROUPS..][..GROUPS];
    assert!(
        counts.iter().all(|&c| c == M as f64),
        "each group harvests {M}: {counts:?}"
    );
    let mut aw = Vec::new();
    for g in 0..GROUPS {
        let a_g = &a[g * N * N..][..N * N];
        for c in 0..M {
            let v = &w[(g * M + c) * N..][..N];
            let av: Vec<f64> = (0..N)
                .map(|r| (0..N).map(|l| a_g[r + N * l] * v[l]).sum())
                .collect();
            let quotient = v.iter().zip(&av).map(|(p, q)| p * q).sum::<f64>()
                / v.iter().map(|e| e * e).sum::<f64>();
            let want = spectra[g][c];
            println!(
                "group {g} vector {c}: Rayleigh quotient {quotient:.9e}, eigenvalue {want:.9e}"
            );
            assert!(
                (quotient - want).abs() <= 1e-6 * want,
                "group {g} vector {c}: {quotient:e} against {want:e}"
            );
            aw.extend(av);
        }
    }
    let (result, x, residuals, trace, _) = solve(case(Some((w, aw, M))));
    result.unwrap();
    let eps = f64::EPSILON;
    for j in 0..GROUPS * WIDTH {
        let g = j / WIDTH;
        let reference = cholesky_solve(&a[g * N * N..][..N * N], &b[j * N..][..N]);
        let error = norm2(
            &x[j * N..][..N]
                .iter()
                .zip(&reference)
                .map(|(u, v)| u - v)
                .collect::<Vec<_>>(),
        );
        let kappa = spectra[g][N - 1] / spectra[g][0];
        let drift = N as f64 * eps * kappa;
        let bar = (TOL + drift) / spectra[g][0] + N as f64 * eps * kappa * norm2(&reference);
        let bound = cg_bound(spectra[g][N - 1] / spectra[g][M], 1.0, TOL);
        let (with, without) = (sweeps_of(&trace, j), sweeps_of(&plain_trace, j));
        println!(
            "group {g} column {j}: {with} sweeps deflated by the harvest (bound {bound}), \
             {without} harvesting; true |r| {:.2e}, |x - x_ref| {error:.2e} against {bar:.2e}",
            residuals[j]
        );
        assert!(
            with <= bound,
            "column {j}: {with} sweeps past the bound {bound}"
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
}
