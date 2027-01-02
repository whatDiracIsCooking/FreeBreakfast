//! The first-order amplitudes' solve, `fb_cc::ccsd::hessian::amplitudes`,
//! on a card (tier 4, `docs/ccsd_hessian.md`, "The first-order
//! quantities", "The bars"), at the first-order harness's points
//! (`common::harness`, `ccsd_hessian_harness_reference.py`): the water
//! with every electron and the skew formaldehyde with its cores frozen,
//! two coordinates each, at the CCSD iteration's amplitudes over the
//! rows' committed MO stores (`common::ccsd`, `[ccsd]
//! amplitude_tolerance` 1e-10 as `eom_ccsd.json` records), the harness's
//! ξ^x the right-hand side, `tolerance` 1e-9 and the `[ccsd]` defaults of
//! 100 turns and 8 pairs, a bus of one step whose body is the solve.
//!
//! **t^x against the harness's dense t^x, 1e-7 in the largest element**:
//! the harness's own bar on its t^x against a central difference of its
//! amplitudes. The solve's update of 1e-9 over a denominator of order 0.1
//! Eh leaves t^x within about 1e-8, and the amplitudes' 1e-10 moves t^x
//! at first order through A's condition, under it.
//!
//! **The true residual `‖A t^x + ξ^x‖∞`, 1e-8**: the tolerance ten times
//! over, the update times the denominators' least that the last turn left
//! unapplied, A by a second bus's sigma at the returned t^x.
//!
//! **Two logical GPUs of one card against the plain run, 1e-8** in the
//! largest element: each placement's solve stops independently, each
//! within its own update of 1e-9 times A's condition of the solution.
//! And a column past `max_iterations` is `MaxIterationsExceeded` naming
//! it.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's own bus and host data: it builds its inputs on the plain heap and reads its results back, the harness waits"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use std::sync::Arc;

use fb_cc::ccsd::hessian::amplitudes::{self, Batch, Options};
use fb_cc::ccsd::iteration::Cut;
use fb_cc::eom::solve::{Context, Phases, Sigma, Work, tenants};
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Lease, Ledger, LockId};
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, GpuStreams, Held, Locks, Placement, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::turn_read;

/// The `[ccsd] diis_space` default, the ring's pairs.
const SPACE: usize = common::SPACE;

/// What a run reads: the row's cut, the orbital energies, the MO store,
/// the amplitudes, the columns of ξ^x (`[ξ2, ξ1]`), the stopping rule,
/// and for the residual's bus the solved t^x.
struct Case {
    cut: Cut,
    eps: Vec<f64>,
    store: [Vec<f64>; 3],
    t1: Vec<f64>,
    t2: Vec<f64>,
    xi: Vec<f64>,
    t_x: Vec<f64>,
    options: Options,
}

impl Case {
    fn context(&self, phases: Phases) -> Context<'_> {
        Context {
            cut: self.cut,
            phases,
            eps: &self.eps,
            store: [&self.store[0], &self.store[1], &self.store[2]],
            t1: &self.t1,
            t2: &self.t2,
        }
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    case: Case,
    solved: Slot<Solved>,
    residual: Slot<Solved>,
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

/// How a solve ended: what it found, or its error's kind and message.
type Ended = std::result::Result<amplitudes::Converged, (ErrorKind, String)>;

/// A step's result: the solve's t^x and how it ended, or `A t^x + ξ^x`'s
/// columns; and the sigma's host buffers.
struct Solved {
    phases: Phases,
    columns: Vec<f64>,
    ended: Option<Ended>,
    work: Work,
}

/// The ring stream of every GPU, gpu0 first.
fn rings(streams: &StepStreams) -> Result<Vec<&ForkStream>> {
    (streams.gpus().iter())
        .map(|its: &GpuStreams| its.streams().first())
        .collect::<Option<_>>()
        .ok_or_else(|| Error::config("a ring stream a GPU"))
}

/// The sigma's tenants on each of the budget's GPUs, gpu0's whole layout
/// `gpu0` bytes and `pinned0` pinned, the rest the sigma's common ones.
fn declare(budget: &Budget<'_>, t: &fb_cc::eom::solve::Tenants, gpu0: (usize, usize)) {
    for gpu in 0..budget.gpus() {
        let (device, pinned) = if gpu == 0 {
            gpu0
        } else {
            (t.device_common, t.pinned_common)
        };
        budget.scratch(gpu, Kind::Device, device);
        budget.scratch(gpu, Kind::Pinned, pinned);
    }
    budget.locks((0..budget.gpus()).map(LockId::Gpu));
}

/// A step whose body is the solve, as `ccsd_hessian_amplitudes`' is.
#[derive(Clone, Copy)]
struct Solve;

impl Step<Run> for Solve {
    const NAME: &'static str = "first-order amplitudes";
    const STREAMS: usize = 1;
    type Output = Solved;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.solved
    }

    fn placement(_: &Case) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Solved> {
        let c = &case.cut;
        let phases = amplitudes::phases(c, u64::MAX, SPACE)?;
        let t = amplitudes::layout(c, &phases, SPACE).tenants;
        declare(budget, &t, (t.device.bytes(), t.pinned.bytes()));
        Ok(Solved {
            phases,
            columns: vec![f64::NAN; case.xi.len()],
            ended: None,
            work: Work::budget(Work::lens(c, &phases), budget),
        })
    }

    fn compute(
        out: &mut Solved,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let (c, p) = (case.cut, out.phases);
        let n = streams.gpus().len();
        let gpus = (0..n).map(|k| tenants(&c, &p).carve(scratch, k)).collect();
        let zero = tenants(&c, &p).carve_gpu0(scratch);
        let mut solver = amplitudes::layout(&c, &p, SPACE).carve(scratch);
        let rings = rings(streams)?;
        let ctx = case.context(p);
        let mut sigma = Sigma::new(&ctx, gpus, zero, &mut out.work);
        sigma.start(held, &rings)?;
        let ended = amplitudes::solve(
            &ctx,
            held,
            &rings,
            &mut sigma,
            &mut solver,
            Batch {
                xi: &case.xi,
                t: &mut out.columns,
            },
            &case.options,
        );
        out.ended = Some(ended.map_err(|e| (e.kind, e.to_string())));
        Ok(())
    }

    fn load(
        _: &mut Solved,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Solved,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A step whose body is EOM's sigma at each column of the case's t^x,
/// `A t^x` plus ξ^x on the host: the true residual.
#[derive(Clone, Copy)]
struct Residual;

impl Step<Run> for Residual {
    const NAME: &'static str = "the true residual";
    const STREAMS: usize = 1;
    type Output = Solved;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Solved> {
        &bus.residual
    }

    fn placement(_: &Case) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Solved> {
        let c = &case.cut;
        let phases = Phases::new(c, u64::MAX)?;
        let mut t = tenants(c, &phases);
        let _ = (
            t.device.span::<f64>(c.column()),
            t.device.span::<f64>(c.column()),
        );
        let _ = t.pinned.span::<f64>(c.column());
        declare(budget, &t, (t.device.bytes(), t.pinned.bytes()));
        Ok(Solved {
            phases,
            columns: vec![f64::NAN; case.xi.len()],
            ended: None,
            work: Work::budget(Work::lens(c, &phases), budget),
        })
    }

    fn compute(
        out: &mut Solved,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let (c, p) = (case.cut, out.phases);
        let column = c.column();
        let n = streams.gpus().len();
        let gpus = (0..n).map(|k| tenants(&c, &p).carve(scratch, k)).collect();
        let zero = tenants(&c, &p).carve_gpu0(scratch);
        let mut t = tenants(&c, &p);
        let (r, s) = (t.device.span::<f64>(column), t.device.span::<f64>(column));
        let h = t.pinned.span::<f64>(column);
        let (mut r, mut s, mut h) = (
            scratch.device(0, r),
            scratch.device(0, s),
            Some(scratch.pinned(0, h)),
        );
        let rings = rings(streams)?;
        let ctx = case.context(p);
        let mut sigma = Sigma::new(&ctx, gpus, zero, &mut out.work);
        sigma.start(held, &rings)?;
        for ((t_x, xi), got) in (case.t_x.chunks_exact(column))
            .zip(case.xi.chunks_exact(column))
            .zip(out.columns.chunks_exact_mut(column))
        {
            let mut staged = h.take().expect("home");
            staged.copy_from_slice(t_x);
            let up = held.gpu(0).stream().upload(&mut r, staged)?;
            h = Some(turn_read!(up)?);
            sigma.apply(held, &rings, &r, &mut s)?;
            let down = held.gpu(0).stream().download(h.take().expect("home"), &s)?;
            let sigma_t = turn_read!(down)?;
            for ((g, a), b) in got.iter_mut().zip(&sigma_t[..]).zip(xi) {
                *g = a + b;
            }
            h = Some(sigma_t);
        }
        Ok(())
    }

    fn load(
        _: &mut Solved,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Solved,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `step`'s columns and how it ended over `gpus` logical GPUs of card 0.
fn run<S: Step<Run, Output = Solved> + Copy>(
    step: S,
    case: Case,
    gpus: usize,
) -> (Vec<f64>, Option<Ended>) {
    let devices = vec![0; gpus];
    // Not fb_core_gpu::testing::ledger: every buffer NaN-filled.
    let caps = Caps::read(&devices, &vec![None; gpus], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.clone(), true),
        locks: Locks::new(&devices),
        case,
        solved: Slot::new(),
        residual: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(step);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let out = plan.output(step);
    (out.columns.clone(), out.ended.clone())
}

/// A harness column, t1 `[i, a]` then t2, in the amplitudes' `[t2, t1]`.
fn column(x: &[f64], ov: usize) -> Vec<f64> {
    [&x[ov..], &x[..ov]].concat()
}

/// ξ2 with the pair symmetry exact, `½ (ξ_ij^ab + ξ_ji^ba)`, as the
/// sigma takes R2.
fn symmetric(x: &mut [f64], o: usize, v: usize) {
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    for i in 0..o {
        for j in 0..=i {
            for a in 0..v {
                for b in 0..v {
                    let (p, q) = (at(i, j, a, b), at(j, i, b, a));
                    let mean = 0.5 * (x[p] + x[q]);
                    (x[p], x[q]) = (mean, mean);
                }
            }
        }
    }
}

/// The harness row `row` at the energy case `name`: the case with the
/// harness's ξ^x as its columns, and the harness's dense t^x, each in the
/// amplitudes' layout.
fn case(row: &str, name: &str, options: Options) -> (Case, Vec<f64>) {
    let energy = common::eom_ccsd_case(name);
    let (ended, _, (t1, t2)) = common::ccsd(row, &energy, 100);
    ended.expect("the CCSD iteration converges");
    let (harness, points) = common::harness(row);
    let n = |key: &str| harness[key].as_u64().unwrap() as usize;
    let (f, o, v) = (n("frozen"), n("n_act"), n("n_vir"));
    let cut = Cut::extents(n("n_aux"), (f, o, v)).unwrap();
    let (store, eps, _) = common::ccsd_store(row);
    let mut xi = Vec::new();
    let mut want = Vec::new();
    for p in &points {
        let mut x = column(&p.xi, o * v);
        symmetric(&mut x[..cut.l2()], o, v);
        xi.extend(x);
        want.extend(column(&p.t, o * v));
    }
    let case = Case {
        cut,
        eps,
        store,
        t1,
        t2,
        t_x: Vec::new(),
        xi,
        options,
    };
    (case, want)
}

/// `[ccsd_hessian_amplitudes]`' defaults.
const OPTIONS: Options = Options {
    tolerance: 1e-9,
    max_iterations: 100,
    first: 0,
};

/// The largest magnitude of `a − b`, every element of `a` finite.
fn largest(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.iter().all(|x| x.is_finite()), "an element not written");
    max_abs_diff(a, b)
}

/// Each row's t^x against the harness's dense t^x within 1e-7, and its
/// true residual within 1e-8 (the module doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn t_x_at_the_harness_points_is_the_dense_solves_and_its_residual_is_under_the_bar() {
    for (row, name) in [
        ("ccsd_h2o_ccpvdz", "h2o_ccpvdz"),
        ("ccsd_h2co_skew_ccpvdz", "h2co_ccpvdz_fc"),
    ] {
        let start = std::time::Instant::now();
        let (case, want) = case(row, name, OPTIONS);
        let (columns, ended) = run(Solve, case.clone_inputs(), 1);
        let ended = ended.unwrap().expect("every column converges");
        let miss = largest(&columns, &want);
        let norm = max_abs(&want);
        let (residual, _) = run(
            Residual,
            Case {
                t_x: columns,
                ..case
            },
            1,
        );
        let worst = largest(&residual, &vec![0.0; residual.len()]);
        println!(
            "{row}: {} turns at most, last update {:.1e}; t^x off the dense by {miss:.1e} \
             (largest {norm:.2e}); ‖A t^x + ξ^x‖∞ {worst:.1e}; {:.1?}",
            ended.iterations,
            ended.update,
            start.elapsed()
        );
        assert!(ended.update < OPTIONS.tolerance);
        assert!(miss <= 1e-7, "{row}: t^x off the dense by {miss:e}");
        assert!(worst <= 1e-8, "{row}: the true residual {worst:e}");
    }
}

/// Two logical GPUs against the plain run within 1e-8, and a column past
/// `max_iterations` refused naming it (the module doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_match_the_plain_run_and_a_column_past_its_turns_is_named() {
    let (case, _) = case("ccsd_h2o_ccpvdz", "h2o_ccpvdz", OPTIONS);
    let (plain, ended) = run(Solve, case.clone_inputs(), 1);
    assert!(ended.unwrap().is_ok());
    let (two, ended) = run(Solve, case.clone_inputs(), 2);
    assert!(ended.unwrap().is_ok());
    let miss = largest(&two, &plain);
    println!("two logical GPUs off the plain run by {miss:.1e}");
    assert!(miss <= 1e-8, "{miss:e}");

    let short = Case {
        options: Options {
            max_iterations: 2,
            ..OPTIONS
        },
        ..case
    };
    let (kind, message) = run(Solve, short, 1).1.unwrap().unwrap_err();
    assert_eq!(kind, ErrorKind::MaxIterationsExceeded);
    assert!(message.contains("column 0"), "{message}");
}

impl Case {
    /// The case again, its inputs copied.
    fn clone_inputs(&self) -> Self {
        Self {
            cut: self.cut,
            eps: self.eps.clone(),
            store: self.store.clone(),
            t1: self.t1.clone(),
            t2: self.t2.clone(),
            xi: self.xi.clone(),
            t_x: self.t_x.clone(),
            options: self.options,
        }
    }
}
