//! DF-CCSD's right sigma over several columns at once, and the first-order
//! amplitudes' solve `A t^x = −ξ^x` over it, each column with its own DIIS
//! ring and its own stop (#7910). The page is `ccsd_columns.md`.
//!
//! - `ccsd_columns sigma <dir> <ms>`: at seeded random R, each σ of the m
//!   columns against `Sigma::apply`'s; then the sigma's seconds, flops,
//!   launches and device bytes against m, and today's.
//! - `ccsd_columns solve <dir> <variants> <columns>`: the columns (`all`, or
//!   a list) by each variant (a list): `today`, `amplitudes::solve`, or an m.
//!
//! `<dir>` is what `ccsd_solves xi` writes.

#![allow(
    clippy::disallowed_methods,
    reason = "a prototype's own waits; it reads its results back"
)]

#[allow(dead_code, reason = "the levers' own half of the module")]
#[path = "../ccsd_solves/levers.rs"]
mod levers;
mod sigma;
mod solver;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_cc::ccsd::hessian::amplitudes::{self, Batch, Options};
use fb_cc::ccsd::iteration::{Cut, home};
use fb_cc::eom::solve::{Context, Phases, Sigma as Today, Work, tenants};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, LockId, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    ForkStream, GpuResources, OP_N, part, part_mut, split_at_mut, sync_meter,
};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_hessian_levers::provenance;

use crate::levers::Input;
use crate::sigma::{Sigma, Source};
use crate::solver::Solver;

/// `[ccsd] diis_space`'s default and the step's own tolerance.
const SPACE: usize = 8;
const TOLERANCE: f64 = 1e-9;
/// Today's solve's grant, past where the sigma holds both slabs.
const GRANT: u64 = 2 << 30;
/// Timed sigmas a row, after one untimed.
const TIMED: usize = 3;

enum Task {
    Sigma,
    /// 0 is today's.
    Solve(Vec<usize>, Vec<usize>),
}

struct Job {
    input: Input,
    case: String,
    what: Task,
    /// The sigma's widths.
    ms: Vec<usize>,
}

impl Job {
    fn widest(&self) -> usize {
        self.ms.iter().copied().max().unwrap_or(1).max(1)
    }
}

struct Alone {
    ledger: Ledger,
    locks: Locks,
    job: Job,
    out: Slot<Out>,
}

impl Bus for Alone {
    type Shared = Job;
    fn shared(&self) -> &Job {
        &self.job
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

struct Out {
    phases: Phases,
    work: Work,
    text: Mutex<String>,
}

/// Every tenant: today's solve, this sigma and this solve at the widest m,
/// and a column pair and its pinned end for the checks.
struct All {
    today: amplitudes::Layout,
    sigma: sigma::Plan,
    solver: solver::Plan,
    mine: [Span<f64>; 2],
    host: Span<f64>,
    device: usize,
    pinned: usize,
}

fn all(cut: &Cut, phases: &Phases, m: usize) -> Result<All> {
    let mut today = amplitudes::layout(cut, phases, SPACE);
    let (device, pinned) = (&mut today.tenants.device, &mut today.tenants.pinned);
    let sigma = sigma::plan(cut, m, device, pinned)?;
    let solver = solver::plan(cut, m, SPACE, device, pinned);
    let mine = [(); 2].map(|()| device.span(m * cut.column()));
    let host = pinned.span(m * cut.column());
    let (device, pinned) = (device.bytes(), pinned.bytes());
    Ok(All {
        today,
        sigma,
        solver,
        mine,
        host,
        device,
        pinned,
    })
}

#[derive(Clone, Copy)]
struct Columns;

impl Step<Alone> for Columns {
    const NAME: &'static str = "ccsd_columns";
    type Output = Out;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Alone) -> &Slot<Out> {
        &bus.out
    }

    fn placement(_: &Job) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(job: &Job, budget: &Budget<'_>) -> Result<Out> {
        let cut = &job.input.cut;
        let phases = amplitudes::phases(cut, GRANT, SPACE)?;
        let l = all(cut, &phases, job.widest())?;
        budget.scratch(0, Kind::Device, l.device);
        budget.scratch(0, Kind::Pinned, l.pinned);
        budget.locks([LockId::Gpu(0)]);
        Ok(Out {
            phases,
            work: Work::budget(Work::lens(cut, &phases), budget),
            text: Mutex::new(String::new()),
        })
    }

    fn compute(
        out: &mut Out,
        view: &View<'_, Alone, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let text = run(view.shared(), out, held, streams, scratch)?;
        *out.text.lock().expect("no writer failed") = text;
        Ok(())
    }

    fn load(
        _: &mut Out,
        _: &View<'_, Alone, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("this bus loads no step")
    }

    fn write(
        _: &Out,
        _: &View<'_, Alone, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The device bytes of the sigma over m columns (the amplitudes' blocks,
/// then a turn's) and of the solve's places.
fn bytes(cut: &Cut, m: usize) -> Result<[usize; 3]> {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let sigma = sigma::plan(cut, m, &mut device, &mut pinned)?;
    let before = device.bytes();
    let _ = solver::plan(cut, m, SPACE, &mut device, &mut pinned);
    Ok([
        sigma.bytes[0],
        sigma.bytes[1] - sigma.bytes[0],
        device.bytes() - before,
    ])
}

const MIB: f64 = (1 << 20) as f64;

/// The flops of `Sigma::apply`'s gemms but the first-order dress's: the
/// ladder's (`cc/gpu/src/ccsd/ladder/run.rs`, `slice`) and the right
/// phase's with Φᴿ (`cc/gpu/src/eom/right.rs`, `task_specs`, `block_specs`
/// and `phi_specs`, as `right/task.rs` runs them).
fn todays_flops(cut: &Cut, p: &Phases) -> [f64; 2] {
    let (q, o, v) = (cut.q as f64, cut.o as f64, cut.v as f64);
    let mut pairs = 0.0;
    let w = p.ladder.width();
    for a in (0..cut.v).step_by(w) {
        for b in (0..=a).step_by(w) {
            pairs += (w.min(cut.v - a) * w.min(cut.v - b)) as f64;
        }
    }
    let ladder = pairs * v * v * (3.0 * 2.0 * q + 2.0 * 2.0 * o * o);
    let (ov, oo, vv) = (o * v, o * o, v * v);
    let right = 2.0
        * (15.0 * ov * ov * ov
            + 3.0 * ov * ov
            + 2.0 * oo * ov * q
            + 3.0 * ov * oo * v
            + 3.0 * ov * ov * q
            + 2.0 * ov * v * q
            + 3.0 * oo * vv * q
            + 2.0 * ov * ov * q
            + 3.0 * oo * oo * q
            + 4.0 * oo * oo * vv
            + 2.0 * ov * ov * q
            + 2.0 * oo * v * vv
            + 2.0 * oo * o * vv
            + 2.0 * (vv * v * oo + oo * o * vv));
    [ladder, right]
}

fn run(
    job: &Job,
    out: &mut Out,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Result<String> {
    let (input, cut) = (&job.input, job.input.cut);
    let phases = out.phases;
    let rings: Vec<&ForkStream> = vec![&streams.gpus()[0].streams()[0]];
    let on = vec![tenants(&cut, &phases).carve(scratch, 0)];
    let zero = tenants(&cut, &phases).carve_gpu0(scratch);
    let l = all(&cut, &phases, job.widest())?;
    let mut theirs = l.today.carve(scratch);
    let mut mine = Sigma::new(&cut, l.sigma, scratch);
    let mut solver = Solver::new(scratch, l.solver, &cut, &input.eps, held.gpu(0))?;
    let store = [&input.store[0][..], &input.store[1], &input.store[2]];
    let ctx = Context {
        cut,
        phases,
        eps: &input.eps,
        store,
        t1: &input.t1,
        t2: &input.t2,
    };
    let mut today = Today::new(&ctx, on, zero, &mut out.work);
    let clock = Instant::now();
    today.start(held, &rings)?;
    held.gpu(0).stream().sync()?;
    let todays = clock.elapsed().as_secs_f64();
    let source = Source {
        eps: &input.eps,
        store,
        t1: &input.t1,
        t2: &input.t2,
    };
    let clock = Instant::now();
    mine.start(held.gpu(0), rings[0], &source)?;
    held.gpu(0).stream().sync()?;
    println!(
        "{}: q {}, f {}, o {}, v {}; today's slabs held {}, ladder blocks of {}, right blocks of \
         {}; the start {todays:.3} s today, {:.3} s here, {:.2e} flops",
        job.case,
        cut.q,
        cut.f,
        cut.o,
        cut.v,
        phases.held,
        phases.ladder.width(),
        phases.right.width(),
        clock.elapsed().as_secs_f64(),
        mine.meter.flops.get(),
    );
    let mut checks = Checks {
        pair: l.mine.map(|s| scratch.device(0, s)),
        host: Some(scratch.pinned(0, l.host)),
        cut,
    };
    match &job.what {
        Task::Sigma => {
            let rate = dgemm_rate(held.gpu(0), &mut solver)?;
            checks.sigmas(job, held, &rings, &mut today, &mut mine, rate)
        }
        Task::Solve(variants, columns) => {
            let xi: Vec<&[f64]> = (columns.iter())
                .map(|&x| &input.xi[x * cut.column()..][..cut.column()])
                .collect();
            let mut first: Option<Vec<f64>> = None;
            let mut text = String::from(
                "| m | Device, MiB | Sigma-columns | a column | Sigmas | Columns a sigma | \
                 Restarts | Seconds | Seconds a sigma-column | Waits | Blocked, s | Host, s | \
                 Moved, MB | Largest |r/D| | Largest |r| | Under 1e-9 | Error |\n",
            );
            for &m in variants {
                let mut t = vec![0.0; xi.len() * cut.column()];
                let mut mib = 0.0;
                let found = if m == 0 {
                    let (clock, before) = (Instant::now(), sync_meter());
                    let mut found = solver::Solved::default();
                    for ((&x, xi), t) in
                        (columns.iter().zip(&xi)).zip(t.chunks_exact_mut(cut.column()))
                    {
                        let options = Options {
                            tolerance: TOLERANCE,
                            max_iterations: 100,
                            first: x,
                        };
                        let batch = Batch { xi, t };
                        let one = amplitudes::solve(
                            &ctx,
                            held,
                            &rings,
                            &mut today,
                            &mut theirs,
                            batch,
                            &options,
                        )?;
                        found.turns.push(one.iterations);
                        found.columns += one.iterations - 1;
                    }
                    let after = sync_meter();
                    found.sigmas = found.columns;
                    found.seconds = clock.elapsed().as_secs_f64();
                    found.waits = after.0 - before.0;
                    found.blocked = (after.1 - before.1).as_secs_f64();
                    mib += amplitudes::layout(&cut, &phases, SPACE)
                        .tenants
                        .device
                        .bytes() as f64;
                    found
                } else {
                    mib += bytes(&cut, m)?.iter().sum::<usize>() as f64;
                    solver.solve(held.gpu(0), &mut mine, m, TOLERANCE, &xi, &mut t)?
                };
                println!("m {m}: turns {:?}", found.turns);
                let (mut worst, mut met) = ((0.0_f64, 0.0_f64), 0);
                let d_inv = input.inverse_d();
                for (xi, t) in xi.iter().zip(t.chunks_exact(cut.column())) {
                    let s = checks.todays_sigma(held, &rings, &mut today, t)?;
                    let most = (s.iter().zip(*xi).zip(&d_inv)).fold(
                        (0.0_f64, 0.0_f64),
                        |most, ((s, x), d)| {
                            let r = s + x;
                            (most.0.max((r * d).abs()), most.1.max(r.abs()))
                        },
                    );
                    worst = (worst.0.max(most.0), worst.1.max(most.1));
                    met += usize::from(most.0 < TOLERANCE);
                }
                let error = first
                    .as_ref()
                    .map_or("—".into(), |f| format!("{:.1e}", relative_diff(&t, f)));
                let (n, c) = (found.columns as f64, xi.len() as f64);
                let unread = |x: String| if m == 0 { "—".into() } else { x };
                let row = format!(
                    "| {} | {:.1} | {} | {:.2} | {} | {:.2} | {} | {:.3} | {:.4} | {} | {:.2} | \
                     {} | {} | {:.2e} | {:.2e} | {met} of {} | {error} |\n",
                    if m == 0 {
                        "today".into()
                    } else {
                        m.to_string()
                    },
                    mib / MIB,
                    found.columns,
                    n / c,
                    found.sigmas,
                    n / found.sigmas as f64,
                    unread(found.restarts.to_string()),
                    found.seconds,
                    found.seconds / n,
                    found.waits,
                    found.blocked,
                    unread(format!("{:.2}", found.host)),
                    unread(format!("{:.0}", found.moved as f64 / 1e6)),
                    worst.0,
                    worst.1,
                    xi.len(),
                );
                print!("{row}");
                text += &row;
                first.get_or_insert(t);
            }
            Ok(text)
        }
    }
}

/// This card's large fp64 gemm, flops a second.
fn dgemm_rate(gpu: &GpuResources, solver: &mut Solver<'_>) -> Result<f64> {
    let (n, [a, c]) = solver.work();
    let i = i32::try_from(n).map_err(|_| Error::config("past an i32"))?;
    let mut seconds = 0.0;
    for turn in 0..3 {
        gpu.stream().sync()?;
        let clock = Instant::now();
        gpu.gemm(OP_N, OP_N, i, i, i, 1.0, a, i, a, i, 0.0, c, i)?;
        gpu.stream().sync()?;
        if turn > 0 {
            seconds += clock.elapsed().as_secs_f64() / 2.0;
        }
    }
    let rate = 2.0 * (n as f64).powi(3) / seconds;
    println!("dgemm of order {n}: {:.1} GF/s", rate / 1e9);
    Ok(rate)
}

/// `fb_core::testing`'s splitmix64 stream, uniform in [-1, 1), which a
/// dependent sees only under the crate's `test-support`.
struct Seeded(u64);

impl Seeded {
    fn uniform(&mut self, len: usize) -> Vec<f64> {
        let mut next = || {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        };
        (0..len).map(|_| next()).collect()
    }
}

/// The largest difference over `want`'s largest element; infinite at a NaN.
fn relative_diff(got: &[f64], want: &[f64]) -> f64 {
    let most = got.iter().zip(want).fold(0.0_f64, |most, (x, y)| {
        let d = (x - y).abs();
        if d.is_nan() {
            f64::INFINITY
        } else {
            most.max(d)
        }
    });
    most / max_abs(want)
}

/// What the checks hold: m columns of R and of σ, and their pinned end.
struct Checks<'l> {
    pair: [DeviceScratch<'l, f64>; 2],
    host: Option<PinnedScratch<'l, f64>>,
    cut: Cut,
}

impl Checks<'_> {
    /// `Sigma::apply`'s σ at the host's `r`.
    fn todays_sigma(
        &mut self,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        today: &mut Today<'_, '_>,
        r: &[f64],
    ) -> Result<Vec<f64>> {
        let column = self.cut.column();
        let [a, b] = &mut self.pair;
        let mut h = home(&mut self.host)?;
        h[..column].copy_from_slice(r);
        h = (held.gpu(0).stream())
            .upload(&mut part_mut(a, 0, column), h)?
            .sync()?;
        today.apply(
            held,
            rings,
            &part(a, 0, column),
            &mut part_mut(b, 0, column),
        )?;
        let down = held.gpu(0).stream().download(h, &part(b, 0, column))?;
        let h = down.sync()?;
        let out = h[..column].to_vec();
        self.host = Some(h);
        Ok(out)
    }

    /// The m-column sigma against today's, and both timed.
    fn sigmas(
        &mut self,
        job: &Job,
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        today: &mut Today<'_, '_>,
        mine: &mut Sigma<'_>,
        rate: f64,
    ) -> Result<String> {
        let (column, l2, o, v) = (self.cut.column(), self.cut.l2(), self.cut.o, self.cut.v);
        let ov = o * v;
        let mut seeded = Seeded(7910);
        let mut r = Vec::new();
        for _ in 0..job.widest() {
            let x = seeded.uniform(l2);
            r.extend((0..l2).map(|at| {
                let (ij, ab) = (at / (v * v), at % (v * v));
                let (i, j, a, b) = (ij / o, ij % o, ab / v, ab % v);
                0.5 * (x[at] + x[((j * o + i) * v + b) * v + a])
            }));
            r.extend(seeded.uniform(ov));
        }
        let mut want = Vec::new();
        for r in r.chunks_exact(column) {
            want.push(self.todays_sigma(held, rings, today, r)?);
        }
        let [ladder, right] = todays_flops(&self.cut, &job_phases(&self.cut)?);
        let (seconds, waits, blocked) = {
            let [a, b] = &mut self.pair;
            let (a, mut b) = (part(a, 0, column), part_mut(b, 0, column));
            timed(held, |held| today.apply(held, rings, &a, &mut b))?
        };
        let flops = ladder + right;
        let mut text = String::from(
            "| m | Device, MiB (at t + a turn) | Flops a column | Gemms | Permutes | Seconds a \
             column | At the dgemm rate | Without gemms | Waits | Error |\n",
        );
        text += &format!(
            "| today | {:.1} | {flops:.3e} (ladder {ladder:.2e}) | — | — | {seconds:.4} | \
             {:.4} | — | {waits} ({blocked:.4} s) | — |\n",
            tenants(&self.cut, &job_phases(&self.cut)?).device.bytes() as f64 / MIB,
            flops / rate,
        );
        for &m in &job.ms {
            let [a, b] = &mut self.pair;
            let mut h = home(&mut self.host)?;
            for (x, r) in r.chunks_exact(column).take(m).enumerate() {
                h[x * l2..][..l2].copy_from_slice(&r[..l2]);
                h[m * l2 + x * ov..][..ov].copy_from_slice(&r[l2..]);
            }
            let gpu0 = held.gpu(0).stream();
            h = gpu0.upload(&mut part_mut(a, 0, m * column), h)?.sync()?;
            let (r2, r1) = (part(a, 0, m * l2), part(a, m * l2, m * ov));
            let (mut s2, mut rest) = split_at_mut(b, m * l2);
            let mut s1 = part_mut(&mut rest, 0, m * ov);
            let (seconds, waits, _) = timed(held, |held| {
                mine.meter.reset();
                mine.apply(held.gpu(0), m, [&r2, &r1], [&mut s2, &mut s1])
            })?;
            let down = held.gpu(0).stream().download(h, &part(b, 0, m * column))?;
            let h = down.sync()?;
            let mut error = 0.0_f64;
            for (x, want) in want.iter().take(m).enumerate() {
                let mut got = h[x * l2..][..l2].to_vec();
                got.extend_from_slice(&h[m * l2 + x * ov..][..ov]);
                error = error.max(relative_diff(&got, want));
                // The singles by their own largest element too.
                let singles = relative_diff(&got[l2..], &want[l2..]);
                println!(
                    "m {m}, column {x}: {:.2e}; its singles alone {singles:.2e}; |σ| {:.2e}",
                    relative_diff(&got, want),
                    max_abs(want)
                );
            }
            self.host = Some(h);
            let (flops, gemms, permutes) = (
                mine.meter.flops.get(),
                mine.meter.gemms.get(),
                mine.meter.permutes.get(),
            );
            let permuted = mine.meter.permuted.get();
            mine.meter.dry.set(true);
            let (mut s2, mut rest) = split_at_mut(b, m * l2);
            let mut s1 = part_mut(&mut rest, 0, m * ov);
            let (dry, ..) = timed(held, |held| {
                mine.apply(held.gpu(0), m, [&r2, &r1], [&mut s2, &mut s1])
            })?;
            mine.meter.dry.set(false);
            let [fixed, turn, _] = bytes(&self.cut, m)?;
            let m = m as f64;
            text += &format!(
                "| {m} | {:.1} + {:.1} | {:.3e} | {gemms} | {permutes} ({:.0} MB) | {:.4} | \
                 {:.4} | {:.4} | {waits} | {error:.1e} |\n",
                fixed as f64 / MIB,
                turn as f64 / MIB,
                flops / m,
                permuted * 8e-6,
                seconds / m,
                flops / m / rate,
                dry / m,
            );
        }
        Ok(text)
    }
}

fn job_phases(cut: &Cut) -> Result<Phases> {
    amplitudes::phases(cut, GRANT, SPACE)
}

/// A sigma's seconds to the device's end, its waits and the seconds in them,
/// the mean of [`TIMED`] after one untimed; the last sync is not counted.
fn timed(
    held: &mut Held<'_>,
    mut sigma: impl FnMut(&mut Held<'_>) -> Status,
) -> Result<(f64, u64, f64)> {
    sigma(held)?;
    let (mut seconds, mut waits, mut blocked) = (0.0, 0, 0.0);
    for _ in 0..TIMED {
        held.gpu(0).stream().sync()?;
        let (clock, before) = (Instant::now(), sync_meter());
        sigma(held)?;
        let after = sync_meter();
        held.gpu(0).stream().sync()?;
        seconds += clock.elapsed().as_secs_f64() / TIMED as f64;
        waits = after.0 - before.0;
        blocked += (after.1 - before.1).as_secs_f64() / TIMED as f64;
    }
    Ok((seconds, waits, blocked))
}

fn launch(job: Job) -> Status {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        job,
        out: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Columns);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let out = plan.output(Columns);
    println!(
        "{}\n{}",
        provenance()?,
        out.text.lock().expect("no writer failed")
    );
    Ok(())
}

fn numbers(list: &str) -> Result<Vec<usize>> {
    (list.split(','))
        .map(|m| match m {
            "today" => Some(0),
            m => m.parse().ok(),
        })
        .collect::<Option<_>>()
        .ok_or_else(|| Error::config(format!("'{list}' is no list")))
}

fn main() -> Status {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (dir, what, ms) = match args[..] {
        ["sigma", dir, ms] => (dir, Task::Sigma, numbers(ms)?),
        ["solve", dir, variants, columns] => {
            let variants = numbers(variants)?;
            let columns = if columns == "all" {
                Vec::new()
            } else {
                numbers(columns)?
            };
            (dir, Task::Solve(variants.clone(), columns), variants)
        }
        _ => {
            return Err(Error::config(
                "ccsd_columns sigma <dir> <ms> | solve <dir> <variants> <columns>",
            ));
        }
    };
    let dir = Path::new(dir);
    let input = Input::read(dir)?;
    let count = input.xi.len() / input.cut.column();
    let what = match what {
        Task::Solve(variants, columns) if columns.is_empty() => {
            Task::Solve(variants, (0..count).collect())
        }
        Task::Solve(_, ref columns) if columns.iter().any(|x| *x >= count) => {
            return Err(Error::config(format!("a column past {count}")));
        }
        what => what,
    };
    launch(Job {
        case: dir
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        input,
        what,
        ms,
    })
}
