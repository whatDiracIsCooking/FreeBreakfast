//! DF-CCSD's first-order amplitude solves `A t^x = −ξ^x` under the three
//! levers together (#7912): several columns a sigma, fp32 sigmas with one
//! fp64 one a column, and a start and a longer DIIS history. The page is
//! `ccsd_combined.md`.
//!
//! - `ccsd_combined sigma <dir> <ms>`: at seeded random R, each precision's
//!   σ of m columns against `Sigma::apply`'s, its seconds, flops, launches
//!   and bytes.
//! - `ccsd_combined solve <dir> <variants> <columns>`: the columns (`all`, or
//!   a list) by each variant (a list): `today`, `amplitudes::solve`, or
//!   `fp64:<m>:<history>` or `fp32:<m>:<history>`. With `all` the last
//!   atom's three columns come last, started from the others' sum.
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
use fb_recipes::cast;
use rayon::prelude::*;

use crate::levers::Input;
use crate::sigma::{Gpu, Meter, Real, Sigma, Source, Temps};
use crate::solver::{How, Sigmas, Solved, Solver};

/// `[ccsd] diis_space`'s default and the step's own tolerance.
const SPACE: usize = 8;
const TOLERANCE: f64 = 1e-9;
/// Today's solve's grant, past where the sigma holds both slabs.
const GRANT: u64 = 2 << 30;
/// Timed sigmas a row, after one untimed.
const TIMED: usize = 3;

enum Task {
    Sigma(Vec<usize>),
    /// A variant is `None` for today's.
    Solve {
        variants: Vec<(String, Option<How>)>,
        columns: Vec<usize>,
        /// The last of `columns`, started from the others' sum.
        started: usize,
    },
}

struct Job {
    input: Input,
    case: String,
    what: Task,
    /// The widest sigma and the longest history the task takes.
    widest: How,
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
    sigma: sigma::Plan<f64>,
    single: sigma::Plan<f32>,
    start: sigma::StartPlan,
    solver: solver::Plan,
    mine: [Span<f64>; 2],
    narrow: [Span<f32>; 2],
    host: Span<f64>,
    device: usize,
    pinned: usize,
}

fn all(cut: &Cut, phases: &Phases, how: &How) -> Result<All> {
    let m = how.m;
    let mut today = amplitudes::layout(cut, phases, SPACE);
    let (device, pinned) = (&mut today.tenants.device, &mut today.tenants.pinned);
    let sigma = sigma::plan(cut, m, device)?;
    let single = sigma::plan(cut, m, device)?;
    let start = sigma::start_plan(cut, m, pinned)?;
    let solver = solver::plan(cut, how, device, pinned);
    let mine = [(); 2].map(|()| device.span(m * cut.column()));
    let narrow = [(); 2].map(|()| device.span(m * cut.column()));
    let host = pinned.span(m * cut.column());
    let (device, pinned) = (device.bytes(), pinned.bytes());
    Ok(All {
        today,
        sigma,
        single,
        start,
        solver,
        mine,
        narrow,
        host,
        device,
        pinned,
    })
}

#[derive(Clone, Copy)]
struct Columns;

impl Step<Alone> for Columns {
    const NAME: &'static str = "ccsd_combined";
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
        let l = all(cut, &phases, &job.widest)?;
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

/// A solve's device bytes: each sigma's blocks at t and its turn, fp64 then
/// fp32, and the places.
fn bytes(cut: &Cut, how: &How) -> Result<[usize; 5]> {
    let mut l = Layout::new();
    let double = sigma::plan::<f64>(cut, how.m, &mut l)?.bytes;
    let single = if how.single {
        sigma::plan::<f32>(cut, how.m, &mut l)?.bytes
    } else {
        [0, 0]
    };
    let mut places = Layout::new();
    let _ = solver::plan(cut, how, &mut places, &mut Layout::new());
    let [a, b] = double;
    let [c, d] = single;
    Ok([a, b, c, d, places.bytes()])
}

const MIB: f64 = (1 << 20) as f64;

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
    let l = all(&cut, &phases, &job.widest)?;
    let mut theirs = l.today.carve(scratch);
    let mut double = Sigma::new(&cut, l.sigma, scratch);
    let mut single = Sigma::new(&cut, l.single, scratch);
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
    double.start(held.gpu(0), rings[0], l.start, scratch, &source)?;
    held.gpu(0).stream().sync()?;
    let formed = clock.elapsed().as_secs_f64();
    single.cast_from(held.gpu(0), &double)?;
    held.gpu(0).stream().sync()?;
    println!(
        "{}: q {}, f {}, o {}, v {}; today's slabs held {}, ladder blocks of {}, right blocks of \
         {}; the start {todays:.3} s today, {formed:.3} s here and {:.4} s its cast, {:.2e} flops",
        job.case,
        cut.q,
        cut.f,
        cut.o,
        cut.v,
        phases.held,
        phases.ladder.width(),
        phases.right.width(),
        clock.elapsed().as_secs_f64() - formed,
        double.meter.flops.get(),
    );
    let mut checks = Checks {
        pair: l.mine.map(|s| scratch.device(0, s)),
        narrow: l.narrow.map(|s| scratch.device(0, s)),
        host: Some(scratch.pinned(0, l.host)),
        cut,
    };
    let mut sigmas = Sigmas {
        double: &mut double,
        single: &mut single,
    };
    let (variants, columns, started) = match &job.what {
        Task::Sigma(ms) => {
            dgemm_rate(held.gpu(0), &mut solver)?;
            return checks.sigmas(ms, held, &rings, &mut today, &mut sigmas);
        }
        Task::Solve {
            variants,
            columns,
            started,
        } => (variants, columns, *started),
    };
    let column = cut.column();
    let xi: Vec<&[f64]> = (columns.iter())
        .map(|&x| &input.xi[x * column..][..column])
        .collect();
    let d_inv = input.inverse_d();
    let mut first: Option<Vec<f64>> = None;
    let mut text = String::from(
        "| Variant | Device, MiB | fp32 sigma-columns a column | fp64 | Sigmas, fp32 | fp64 | \
         Restarts | Flops fp32 | fp64 | DIIS Gram | Waits | Blocked, s | Host, s | Moved, MB | \
         Seconds | Largest |r/D| | Largest |r| | Under 1e-9 | Error | Largest |Δt| |\n",
    );
    for (name, how) in variants {
        let mut t = vec![0.0; xi.len() * column];
        sigmas.double.meter.reset();
        sigmas.single.meter.reset();
        let clock = Instant::now();
        let mut found = Solved::default();
        let mib = if let Some(how) = how {
            let (own, last) = xi.split_at(xi.len() - started);
            let (t_own, t_last) = t.split_at_mut(own.len() * column);
            let gpu = held.gpu(0);
            found.add(solver.solve(gpu, &mut sigmas, how, own, t_own, false)?);
            if started > 0 {
                let from = Instant::now();
                // Σ_A ξ^{A,k} = 0: minus the sum over the other atoms, whose
                // columns come before the field's.
                for (k, t) in t_last.chunks_exact_mut(column).enumerate() {
                    let nuclear = &t_own[..(own.len() - 3) * column];
                    for other in nuclear.chunks_exact(column).skip(k).step_by(3) {
                        t.par_iter_mut().zip(other).for_each(|(t, x)| *t -= x);
                    }
                }
                let took = from.elapsed().as_secs_f64();
                found.add(solver.solve(gpu, &mut sigmas, how, last, t_last, true)?);
                found.host += took;
                println!("{name}: the starts' sums {took:.3} s");
            }
            let each = bytes(&cut, how)?;
            println!("{name}: bytes {:?} MiB", each.map(|b| b as f64 / MIB));
            each.iter().sum::<usize>() as f64
        } else {
            for ((&x, xi), t) in (columns.iter().zip(&xi)).zip(t.chunks_exact_mut(column)) {
                let options = Options {
                    tolerance: TOLERANCE,
                    max_iterations: 100,
                    first: x,
                };
                let (batch, to) = (Batch { xi, t }, &mut theirs);
                let one = amplitudes::solve(&ctx, held, &rings, &mut today, to, batch, &options)?;
                found.turns.push(one.iterations);
                found.columns[1] += one.iterations - 1;
                found.sigmas[1] += one.iterations - 1;
            }
            let layout = amplitudes::layout(&cut, &phases, SPACE);
            layout.tenants.device.bytes() as f64
        };
        let seconds = clock.elapsed().as_secs_f64();
        println!("{name}: turns {:?}", found.turns);
        let (mut worst, mut met) = ((0.0_f64, 0.0_f64), 0);
        for (xi, t) in xi.iter().zip(t.chunks_exact(column)) {
            let s = checks.todays_sigma(held, &rings, &mut today, t)?;
            let most =
                (s.iter().zip(*xi).zip(&d_inv)).fold((0.0_f64, 0.0_f64), |m, ((s, x), d)| {
                    let r = s + x;
                    (m.0.max((r * d).abs()), m.1.max(r.abs()))
                });
            worst = (worst.0.max(most.0), worst.1.max(most.1));
            met += usize::from(most.0 < TOLERANCE);
        }
        let (error, off) = first.as_ref().map_or(("—".into(), "—".into()), |f| {
            let e = relative_diff(&t, f);
            (format!("{e:.1e}"), format!("{:.1e}", e * max_abs(f)))
        });
        let n = xi.len() as f64;
        let flops = [&sigmas.single.meter, &sigmas.double.meter].map(|m: &Meter| m.flops.get());
        let row = format!(
            "| {name} | {:.1} | {:.2} | {:.2} | {} | {} | {} | {:.3e} | {:.3e} | {:.2e} | {} | \
             {:.2} | {:.2} | {:.0} | {seconds:.3} | {:.2e} | {:.2e} | {met} of {n} | {error} | \
             {off} |\n",
            mib / MIB,
            found.columns[0] as f64 / n,
            found.columns[1] as f64 / n,
            found.sigmas[0],
            found.sigmas[1],
            found.restarts,
            flops[0],
            flops[1],
            found.diis,
            found.waits,
            found.blocked,
            found.host,
            found.moved as f64 / 1e6,
            worst.0,
            worst.1,
        );
        print!("{row}");
        text += &row;
        first.get_or_insert(t);
    }
    Ok(text)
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
    narrow: [DeviceScratch<'l, f32>; 2],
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

    /// A sigma over the m columns in the pair of its precision.
    fn apply(
        &mut self,
        gpu: &GpuResources,
        sigmas: &mut Sigmas<'_, '_>,
        m: usize,
        single: bool,
    ) -> Status {
        let (l2, ov) = (self.cut.l2(), self.cut.o * self.cut.v);
        if single {
            let temps = sigmas.double.lend();
            sigmas.single.meter.reset();
            let on = Gpu {
                on: gpu,
                temps: &temps,
            };
            columns(on, sigmas.single, &mut self.narrow, m, [l2, ov])
        } else {
            sigmas.double.meter.reset();
            let on = Gpu {
                on: gpu,
                temps: &Temps::none(),
            };
            columns(on, sigmas.double, &mut self.pair, m, [l2, ov])
        }
    }

    /// The m-column sigma at both precisions against today's, and timed.
    fn sigmas(
        &mut self,
        ms: &[usize],
        held: &mut Held<'_>,
        rings: &[&ForkStream],
        today: &mut Today<'_, '_>,
        sigmas: &mut Sigmas<'_, '_>,
    ) -> Result<String> {
        let (column, l2, o, v) = (self.cut.column(), self.cut.l2(), self.cut.o, self.cut.v);
        let ov = o * v;
        let mut seeded = Seeded(7912);
        let mut r = Vec::new();
        for _ in 0..ms.iter().copied().max().unwrap_or(1) {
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
        let (seconds, waits, _) = {
            let [a, b] = &mut self.pair;
            let (a, mut b) = (part(a, 0, column), part_mut(b, 0, column));
            timed(held, |held| today.apply(held, rings, &a, &mut b))?
        };
        let mut text = format!(
            "| m | Precision | Device, MiB (at t + a turn) | Flops a column | Gemms | Permutes | \
             Casts | Seconds a column | Without gemms | Waits | Error, σ2 | σ1 |\n| today | fp64 \
             | — | — | — | — | — | {seconds:.4} | — | {waits} | — | — |\n",
        );
        for &m in ms {
            let how = How {
                single: true,
                m,
                space: SPACE,
                tolerance: TOLERANCE,
            };
            let each = bytes(&self.cut, &how)?.map(|b| b as f64 / MIB);
            for single in [false, true] {
                let all = m * column;
                let mut h = home(&mut self.host)?;
                for (x, r) in r.chunks_exact(column).take(m).enumerate() {
                    h[x * l2..][..l2].copy_from_slice(&r[..l2]);
                    h[m * l2 + x * ov..][..ov].copy_from_slice(&r[l2..]);
                }
                let [a, _] = &mut self.pair;
                let [na, _] = &mut self.narrow;
                let stream = held.gpu(0).stream();
                h = stream.upload(&mut part_mut(a, 0, all), h)?.sync()?;
                cast(held.gpu(0), &part(a, 0, all), &mut part_mut(na, 0, all))?;
                let (seconds, waits, _) =
                    timed(held, |held| self.apply(held.gpu(0), sigmas, m, single))?;
                let [_, b] = &mut self.pair;
                let [_, nb] = &self.narrow;
                if single {
                    cast(held.gpu(0), &part(nb, 0, all), &mut part_mut(b, 0, all))?;
                }
                let h = (held.gpu(0).stream())
                    .download(h, &part(b, 0, all))?
                    .sync()?;
                let mut error = [0.0_f64; 2];
                for (x, want) in want.iter().take(m).enumerate() {
                    let (s2, s1) = (&h[x * l2..][..l2], &h[m * l2 + x * ov..][..ov]);
                    error[0] = error[0].max(relative_diff(s2, &want[..l2]));
                    error[1] = error[1].max(relative_diff(s1, &want[l2..]));
                }
                self.host = Some(h);
                let meters = [&sigmas.double.meter, &sigmas.single.meter];
                let meter = meters[usize::from(single)];
                let counts = [&meter.gemms, &meter.permutes, &meter.casts].map(|c| c.get());
                let flops = meter.flops.get();
                meter.dry.set(true);
                let (dry, ..) = timed(held, |held| self.apply(held.gpu(0), sigmas, m, single))?;
                [&sigmas.double.meter, &sigmas.single.meter][usize::from(single)]
                    .dry
                    .set(false);
                let (precision, at) = if single { ("fp32", 2) } else { ("fp64", 0) };
                let n = m as f64;
                text += &format!(
                    "| {m} | {precision} | {:.1} + {:.1} | {:.3e} | {} | {} | {} | {:.5} | {:.5} \
                     | {waits} | {:.1e} | {:.1e} |\n",
                    each[at],
                    each[at + 1],
                    flops / n,
                    counts[0],
                    counts[1],
                    counts[2],
                    seconds / n,
                    dry / n,
                    error[0],
                    error[1],
                );
            }
        }
        Ok(text)
    }
}

/// `b = A a` over the m columns of `a`, the doubles first.
fn columns<T: Real>(
    gpu: Gpu<'_, '_>,
    sigma: &mut Sigma<'_, T>,
    [a, b]: &mut [DeviceScratch<'_, T>; 2],
    m: usize,
    [l2, ov]: [usize; 2],
) -> Status {
    let (r2, r1) = (part(a, 0, m * l2), part(a, m * l2, m * ov));
    let (mut s2, mut rest) = split_at_mut(b, m * l2);
    let mut s1 = part_mut(&mut rest, 0, m * ov);
    sigma.apply(gpu, m, [&r2, &r1], [&mut s2, &mut s1])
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
        .map(|m| m.parse().ok())
        .collect::<Option<_>>()
        .ok_or_else(|| Error::config(format!("'{list}' is no list")))
}

fn variant(name: &str) -> Result<(String, Option<How>)> {
    let how = match name.split(':').collect::<Vec<_>>()[..] {
        ["today"] => None,
        [precision @ ("fp32" | "fp64"), m, space] => Some(How {
            single: precision == "fp32",
            m: numbers(m)?[0],
            space: numbers(space)?[0],
            tolerance: TOLERANCE,
        }),
        _ => return Err(Error::config(format!("no variant '{name}'"))),
    };
    Ok((name.into(), how))
}

fn main() -> Status {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (["sigma", dir, _] | ["solve", dir, _, _]) = args[..] else {
        return Err(Error::config(
            "ccsd_combined sigma <dir> <ms> | solve <dir> <variants> <columns>",
        ));
    };
    let dir = Path::new(dir);
    let input = Input::read(dir)?;
    let count = input.xi.len() / input.cut.column();
    let mut widest = How {
        single: true,
        m: 1,
        space: SPACE,
        tolerance: TOLERANCE,
    };
    let what = if args[0] == "sigma" {
        let ms = numbers(args[2])?;
        widest.m = ms.iter().copied().max().unwrap_or(1);
        Task::Sigma(ms)
    } else {
        let variants: Vec<_> = (args[2].split(',')).map(variant).collect::<Result<_>>()?;
        for how in variants.iter().filter_map(|v| v.1) {
            (widest.m, widest.space) = (widest.m.max(how.m), widest.space.max(how.space));
        }
        let all = args[3] == "all";
        let columns = if all {
            // The last atom's three after the field's.
            (0..count - 6)
                .chain(count - 3..count)
                .chain(count - 6..count - 3)
                .collect()
        } else {
            numbers(args[3])?
        };
        if columns.iter().any(|x| *x >= count) {
            return Err(Error::config(format!("a column past {count}")));
        }
        Task::Solve {
            variants,
            columns,
            started: if all { 3 } else { 0 },
        }
    };
    launch(Job {
        case: dir
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        input,
        what,
        widest,
    })
}
