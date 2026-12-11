//! `fb_recipes::davidson`'s nonsymmetric solve
//! (`Eigensolver::solve_nonsymmetric`) on GPU 0 (tier 4), in a step of its
//! own, since the Davidson runs on a step's guards; and its layout's
//! refusal of a subspace past the kernel's order, which needs no device.
//!
//! **The case.** `A = diag(1..n) + 1e-2 N`, N a fixed dense strictly upper
//! triangular matrix, n = 500: A is triangular, so its spectrum is `1..n`
//! exactly and no reference solver is needed. The lowest four pairs, from
//! the unit vectors at the four smallest diagonal entries each plus 1e-2
//! of a uniform vector (the unit vectors alone span the right problem's
//! invariant subspace, where it converges at once), preconditioned
//! by an approximate diagonal, A's plus 0.1, shifted by each pair's Ritz
//! value, `(d − θ)⁻¹`, as EOM-CCSD's (`docs/eom_ccsd.md`, "The solver"); the left problem is the
//! same solve over Aᵀ's product.
//!
//! **The bars, by analysis.** A Ritz value of a Galerkin projection is
//! within `‖r‖ ‖s‖ / |lᵀx|` of its eigenvalue to first order, r and s the
//! right and left residuals of the subspace's Ritz pair and `|lᵀx|` the
//! cosine between the unit left and right eigenvectors, one over the
//! eigenvalue's condition, here `1 − O(1e-4)`. `‖r‖ ≤ 1e-8`, the
//! tolerance. V is built for the right vectors, so its left Ritz vector is
//! only as close to the left eigenvector as V spans it: within the left
//! and right vectors' difference, the 1e-2 of N over gaps of 1 and more,
//! so `‖s‖ ≲ 1e-2` and the error is under `1e-8 · 1e-2 = 1e-10`, the bar
//! (the runs measure up to about 1e-11). A converged right vector is its
//! eigenvector to `‖r‖ / gap ≤ 1e-8` and so is a left one, so `l_iᵀ r_j`,
//! `i ≠ j`, zero for the exact pairs, is at most about `2e-8` of unit
//! vectors: the bar 1e-7.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::sync::Arc;

use common::uniform;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, sync_meter, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_recipes::FB_HESSENBERG_QR_MAX_ORDER;
use fb_recipes::davidson::{Davidson, Preconditioner, Start};

/// The operator's order.
const N: usize = 500;
/// The pairs.
const K: usize = 4;
/// The subspace of the main case: 8 vectors a pair, `[eom] space`'s default.
const SPACE: usize = 8 * K;
/// The most iterations.
const ITERATIONS: usize = 100;
/// The residuals' bar.
const TOLERANCE: f64 = 1e-8;
/// The shifted denominators' floor.
const FLOOR: f64 = 1e-8;
/// The preconditioner's diagonal less A's: an approximate diagonal, as
/// EOM-CCSD's `ε_a − ε_i` is. A's exact one makes `d_j − θ_j` vanish as
/// pair j converges, so its correction is its own Ritz vector, already in
/// V, and the solve falls back on its residuals.
const OFFSET: f64 = 0.1;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// `diag(1..n) + 1e-2 N`, column-major, N strictly upper triangular and
/// uniform in [−1, 1).
fn triangular() -> Vec<f64> {
    let mut state = 3504;
    let mut a = vec![0.0; N * N];
    for c in 0..N {
        for r in 0..c {
            a[r + N * c] = 1e-2 * uniform(&mut state);
        }
        a[c + N * c] = (c + 1) as f64;
    }
    a
}

/// The triangular case with its leading 2 × 2 block `[[1, 1], [−1, 2]]`:
/// its lowest pair `3/2 ± i √3/2` is complex.
fn complex() -> Vec<f64> {
    let mut a = triangular();
    a[1] = -1.0;
    a[N] = 1.0;
    a
}

/// The start: the unit vectors at the four smallest diagonal entries,
/// each plus 1e-2 of a uniform vector, side by side.
fn start() -> Vec<f64> {
    let mut state = 3483;
    let mut v: Vec<f64> = (0..N * K).map(|_| 1e-2 * uniform(&mut state)).collect();
    for j in 0..K {
        v[j + N * j] += 1.0;
    }
    v
}

/// The case a run solves.
struct Case {
    a: Vec<f64>,
    /// The start's vectors, or the unit vectors alone.
    start: Option<Vec<f64>>,
    /// A fixed preconditioner `1 / d` on the device, not the shifted one.
    fixed: bool,
    /// The products solved over, in turn: A's (the right problem) and
    /// Aᵀ's (the left one).
    ops: &'static [wwr_blas_operation],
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

/// One solve's iterations, values, residuals, host waits and vectors, or
/// its error.
#[derive(Clone, Debug)]
struct Solve {
    iterations: usize,
    values: Vec<f64>,
    residuals: Vec<f64>,
    waits: u64,
    vectors: Vec<f64>,
}

struct Solved {
    a: DeviceBuf<f64>,
    diagonal: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    davidson: Option<Davidson>,
    /// The right solve's, then the left one's.
    solves: Vec<std::result::Result<Solve, Error>>,
}

/// The probe at a subspace of `S` vectors.
#[derive(Clone, Copy)]
struct Probe<const S: usize>;

impl<const S: usize> Step<Run> for Probe<S> {
    const NAME: &'static str = "nonsymmetric davidson probe";
    type Output = Solved;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.probe
    }

    fn placement(_: &Case) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(_: &Case, budget: &Budget<'_>) -> Result<Solved> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let davidson = Davidson::nonsymmetric(&mut device, &mut pinned, N, K, S)?
            .shifted(&mut device, &mut pinned);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Solved {
            a: budget.device(0, N * N),
            diagonal: budget.device(0, N),
            vectors: budget.device(0, N * K),
            start: budget.device(0, N * K),
            staging: Some(budget.pinned(0, N * N)),
            davidson: Some(davidson),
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
        let case = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&case.a);
        staging = held.gpu(0).stream().upload(&mut out.a, staging)?.sync()?;
        // The preconditioner's diagonal: A's off by OFFSET, as EOM's
        // orbital-energy differences approximate its Jacobian's.
        let d: Vec<f64> = (0..N).map(|i| case.a[i + N * i] + OFFSET).collect();
        for (to, di) in staging[..N].iter_mut().zip(&d) {
            *to = 1.0 / di;
        }
        staging = held
            .gpu(0)
            .stream()
            .upload(&mut out.diagonal, staging)?
            .sync()?;
        if let Some(start) = &case.start {
            staging[..N * K].copy_from_slice(start);
            staging = held
                .gpu(0)
                .stream()
                .upload(&mut out.start, staging)?
                .sync()?;
        }
        let mut solver = out.davidson.take().expect("home").carve(scratch);
        let (ad, n) = (&out.a, N as i32);
        let units: Vec<usize> = (0..K).collect();
        for &op_a in case.ops {
            let (mut values, mut residuals) = (vec![0.0; K], vec![0.0; K]);
            let fixed = Preconditioner::Fixed(part(&out.diagonal, 0, N));
            let preconditioner = match case.fixed {
                true => fixed,
                false => Preconditioner::Shifted(&d, FLOOR),
            };
            let (before, _) = sync_meter();
            let solved = solver.solve_nonsymmetric(
                held,
                "nonsymmetric davidson probe",
                preconditioner,
                match case.start {
                    Some(_) => Start::Vectors(part(&out.start, 0, N * K)),
                    None => Start::Units(&units, None),
                },
                (TOLERANCE, ITERATIONS),
                (&mut values, &mut residuals),
                &mut out.vectors,
                |held: &mut Held<'_>, input: &Part<'_, f64>, output: &mut PartMut<'_, f64>| {
                    let m = (input.len() / N) as i32;
                    held.gpu(0)
                        .gemm(op_a, OP_N, n, m, n, 1.0, ad, n, input, n, 0.0, output, n)
                },
            );
            let waits = sync_meter().0 - before;
            out.solves.push(match solved {
                Ok(iterations) => {
                    let back = held
                        .gpu(0)
                        .stream()
                        .download(staging, &part(&out.vectors, 0, N * K))?;
                    staging = back.sync()?;
                    Ok(Solve {
                        iterations,
                        values,
                        residuals,
                        waits,
                        vectors: staging[..N * K].to_vec(),
                    })
                }
                Err(e) => Err(e),
            });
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

/// The case's solves at a subspace of `S`, on GPU 0.
fn run<const S: usize>(case: Case) -> Vec<std::result::Result<Solve, Error>> {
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
    dag.add(Probe::<S>);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan.output(Probe::<S>).solves.clone()
}

/// Each pair's residual at the tolerance and its value the triangle's
/// `j + 1` within 1e-10 (the module doc's bar).
fn assert_spectrum(solve: &Solve) {
    for (j, (v, r)) in solve.values.iter().zip(&solve.residuals).enumerate() {
        assert!(*r <= TOLERANCE, "pair {j}: {solve:?}");
        let exact = (j + 1) as f64;
        assert!(
            (v - exact).abs() < 1e-10,
            "pair {j}: {v} against {exact}, |error| {:.3e}",
            (v - exact).abs()
        );
    }
}

/// The lowest four of the triangle are 1 to 4 within 1e-10, and the
/// transpose's product gives the same four; the left and right vectors are
/// biorthogonal, `LᵀR` diagonal to 1e-7 off the diagonal. The right
/// solve reads its start's Gram matrix once, then twice an unconverged
/// shifted iteration, its corrections' turn after the iteration's, and
/// once the last (`fb_recipes::davidson`'s module doc, "One turn an
/// iteration").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triangles_lowest_four_and_their_left_vectors() {
    let solves = run::<SPACE>(Case {
        a: triangular(),
        start: Some(start()),
        fixed: false,
        ops: &[OP_N, OP_T],
    });
    let [Ok(right), Ok(left)] = &solves[..] else {
        panic!("two converged solves: {solves:?}")
    };
    println!(
        "right: {} iterations, {} waits, {:?} at |r| {:?}\nleft: {} iterations, {:?} at |r| {:?}",
        right.iterations,
        right.waits,
        right.values,
        right.residuals,
        left.iterations,
        left.values,
        left.residuals
    );
    assert_spectrum(right);
    assert_spectrum(left);
    assert_eq!(
        right.waits,
        2 * right.iterations as u64,
        "the start's Gram matrix, then two waits an unconverged shifted iteration and one the last"
    );
    let mut largest: f64 = 0.0;
    for i in 0..K {
        for j in 0..K {
            let l = &left.vectors[N * i..N * (i + 1)];
            let r = &right.vectors[N * j..N * (j + 1)];
            let dot: f64 = l.iter().zip(r).map(|(a, b)| a * b).sum();
            if i == j {
                assert!(dot.abs() > 0.5, "l_{i}ᵀ r_{i} = {dot}");
            } else {
                largest = largest.max(dot.abs());
            }
        }
    }
    println!("LᵀR's largest off-diagonal element {largest:.3e}");
    assert!(largest < 1e-7, "LᵀR off the diagonal: {largest:e}");
}

/// A subspace of `2k` vectors (`[eom] space = 2`) fills at the second
/// iteration and collapses to the Ritz vectors, orthonormalized, whenever
/// a new block would pass it, and the solve still converges on the same
/// four values. The left problem from the unit vectors: the right one's
/// unit vectors span its invariant subspace, and from the perturbed start
/// a block of four new directions an iteration falls behind the start's
/// error over all n.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_full_subspace_collapses_and_converges() {
    let solves = run::<{ 2 * K }>(Case {
        a: triangular(),
        start: None,
        fixed: false,
        ops: &[OP_T],
    });
    let [Ok(right)] = &solves[..] else {
        panic!("one converged solve: {solves:?}")
    };
    println!(
        "{} iterations: {:?} at |r| {:?}",
        right.iterations, right.values, right.residuals
    );
    assert!(
        right.iterations > 2,
        "{} iterations: the subspace never collapsed",
        right.iterations
    );
    assert_spectrum(right);
}

/// A fixed preconditioner's iteration is one turn, one host wait, after
/// the start's own read of its vectors' Gram matrix.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_iteration_is_one_host_read() {
    let solves = run::<SPACE>(Case {
        a: triangular(),
        start: Some(start()),
        fixed: true,
        ops: &[OP_N],
    });
    let [Ok(right)] = &solves[..] else {
        panic!("one converged solve: {solves:?}")
    };
    println!(
        "{} iterations, {} waits: {:?} at |r| {:?}",
        right.iterations, right.waits, right.values, right.residuals
    );
    assert_spectrum(right);
    assert_eq!(
        right.waits,
        right.iterations as u64 + 1,
        "the start's wait, then one an iteration"
    );
}

/// The lowest pair complex, `3/2 ± i √3/2`: the solve converges at once
/// (the start's unit vectors span the invariant block) and returns the
/// status naming the pair, not values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_complex_lowest_pair_is_a_status() {
    let solves = run::<SPACE>(Case {
        a: complex(),
        start: None,
        fixed: false,
        ops: &[OP_N],
    });
    let [Err(e)] = &solves[..] else {
        panic!("one solve, an error: {solves:?}")
    };
    println!("{e}");
    assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
    assert!(e.to_string().contains("pair 0 converged complex"), "{e}");
}

/// A subspace past `FB_HESSENBERG_QR_MAX_ORDER` is refused at the layout,
/// naming the cap.
#[test]
fn a_subspace_past_the_kernels_order_is_refused() {
    let cap = FB_HESSENBERG_QR_MAX_ORDER as usize;
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let refused = Davidson::nonsymmetric(&mut device, &mut pinned, 2 * cap, 4, cap + 1);
    let Err(e) = refused else {
        panic!("a subspace of {} is refused", cap + 1)
    };
    assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
    assert!(e.to_string().contains(&cap.to_string()), "{e}");
    assert!(Davidson::nonsymmetric(&mut device, &mut pinned, 2 * cap, 4, cap).is_ok());
}
