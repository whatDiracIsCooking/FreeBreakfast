//! DF-CCSD's first-order amplitude solves `A t^x = −ξ^x` with fp32 sigmas
//! early and an fp64 finish (#7911). The page is `ccsd_fp32.md`.
//!
//! `<dir>` is what `ccsd_solves xi <xyz> <dir>` wrote.
//!
//! - `ccsd_fp32 sigma <dir>` applies each sigma to one seeded random R and
//!   compares it with `Sigma::apply`: error, flops, seconds, bytes.
//! - `ccsd_fp32 solve <dir> <variants> <columns>` solves the columns (`all`,
//!   or a list) by each variant (a list): `today`, `amplitudes::solve`;
//!   `copy`, the copied loop; `switch<bar>`, `refine<bar>` and `carry<bar>`
//!   ([`Scheme`]); `own-` before one of the last four takes this binary's
//!   sigma at fp64 in place of today's.

#![allow(
    clippy::disallowed_methods,
    reason = "a prototype's own waits; it reads its results back"
)]

mod dressed;
#[path = "../ccsd_solves/levers.rs"]
#[allow(dead_code, reason = "its reader alone is used here")]
mod levers;
mod sigma;
mod solver;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_cc::ccsd::hessian::amplitudes::{self, Batch, Options};
use fb_cc::ccsd::iteration::Cut;
use fb_cc::eom::solve::{Context, Phases, Sigma, Work, tenants};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, LockId, Span,
};
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_hessian_levers::{Row, provenance, table};

use crate::dressed::Dressed;
use crate::levers::Input;
use crate::sigma::{FixedSpans, Right, WorkSpans};
use crate::solver::{Double, Scheme, Sigmas, Solved, Solver, spans};

/// `[ccsd] diis_space`'s default, the step's own tolerance, and the sigma's
/// grant, `[ccsd] mem_per_gpu`'s default: both slabs held.
const SPACE: usize = 8;
const TOLERANCE: f64 = 1e-9;
const GRANT: u64 = 2 << 30;

#[derive(Clone, Debug)]
struct Variant {
    name: String,
    today: bool,
    own: bool,
    scheme: Scheme,
}

impl Variant {
    fn parse(name: &str) -> Result<Variant> {
        let word = name.strip_prefix("own-").unwrap_or(name);
        let bar = |from: &str| word.strip_prefix(from).and_then(|x| x.parse::<f64>().ok());
        let scheme = match word {
            "today" | "copy" => Scheme::Fp64,
            _ => (bar("switch").map(Scheme::Switch))
                .or(bar("refine").map(Scheme::Refine))
                .or(bar("carry").map(Scheme::Carry))
                .ok_or_else(|| Error::config(format!("no variant '{name}'")))?,
        };
        Ok(Variant {
            name: name.into(),
            today: word == "today",
            own: word != name,
            scheme,
        })
    }
}

enum Task {
    Sigma,
    Solve(Vec<Variant>, Vec<usize>),
}

struct Job {
    input: Input,
    dressed: Dressed,
    case: String,
    task: Task,
}

struct Alone {
    ledger: Ledger,
    locks: Locks,
    job: Job,
    solves: Slot<Out>,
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
    bytes: Bytes,
    work: Work,
    text: Mutex<String>,
}

/// Device bytes: today's solve whole; a fixed and a working set at fp64 and
/// at fp32; the loop's own two columns and the sigma's one.
#[derive(Clone, Copy, Debug)]
struct Bytes {
    today: u64,
    pinned: u64,
    fixed: [u64; 2],
    work: [u64; 2],
    columns: u64,
}

/// This binary's tenants after today's.
struct Mine {
    solver: solver::Spans,
    temp: Span<f64>,
    more: Span<f64>,
    upload: Span<f64>,
    tile: Span<f64>,
    double: (FixedSpans<f64>, WorkSpans<f64>),
    single: (FixedSpans<f32>, WorkSpans<f32>),
}

impl Mine {
    fn new(cut: &Cut, device: &mut Layout, pinned: &mut Layout) -> Mine {
        Mine {
            solver: spans(cut, SPACE, device, pinned),
            temp: device.span(cut.column()),
            more: device.span(cut.column()),
            upload: pinned.span(cut.vv_len().max(cut.column())),
            tile: device.span(cut.v * cut.v * cut.v),
            double: (FixedSpans::new(cut, device), WorkSpans::new(cut, device)),
            single: (FixedSpans::new(cut, device), WorkSpans::new(cut, device)),
        }
    }
}

fn bytes(cut: &Cut, today: u64, pinned: u64) -> Bytes {
    let of = |f: &dyn Fn(&mut Layout)| {
        let mut l = Layout::new();
        f(&mut l);
        l.bytes() as u64
    };
    Bytes {
        today,
        pinned,
        fixed: [
            of(&|l| {
                let _ = FixedSpans::<f64>::new(cut, l);
            }),
            of(&|l| {
                let _ = FixedSpans::<f32>::new(cut, l);
            }),
        ],
        work: [
            of(&|l| {
                let _ = WorkSpans::<f64>::new(cut, l);
            }),
            of(&|l| {
                let _ = WorkSpans::<f32>::new(cut, l);
            }),
        ],
        columns: 3 * 8 * cut.column() as u64,
    }
}

#[derive(Clone, Copy)]
struct Solves;

impl Step<Alone> for Solves {
    const NAME: &'static str = "ccsd_fp32";
    type Output = Out;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Alone) -> &Slot<Out> {
        &bus.solves
    }

    fn placement(_: &Job) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(job: &Job, budget: &Budget<'_>) -> Result<Out> {
        let cut = &job.input.cut;
        let phases = amplitudes::phases(cut, GRANT, SPACE)?;
        let mut l = amplitudes::layout(cut, &phases, SPACE);
        let bytes = bytes(
            cut,
            l.tenants.device.bytes() as u64,
            l.tenants.pinned.bytes() as u64,
        );
        let _ = Mine::new(cut, &mut l.tenants.device, &mut l.tenants.pinned);
        budget.scratch(0, Kind::Device, l.tenants.device.bytes());
        budget.scratch(0, Kind::Pinned, l.tenants.pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        Ok(Out {
            phases,
            bytes,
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

fn run(
    job: &Job,
    out: &mut Out,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Result<String> {
    let (input, cut, bytes) = (&job.input, job.input.cut, out.bytes);
    let phases = out.phases;
    let rings: Vec<&ForkStream> = vec![&streams.gpus()[0].streams()[0]];
    let on = vec![tenants(&cut, &phases).carve(scratch, 0)];
    let zero = tenants(&cut, &phases).carve_gpu0(scratch);
    let mut l = amplitudes::layout(&cut, &phases, SPACE);
    let mine = Mine::new(&cut, &mut l.tenants.device, &mut l.tenants.pinned);
    let mut theirs = l.carve(scratch);
    let mut solver = Solver::new(scratch, mine.solver, cut, &input.eps, held)?;
    let ctx = Context {
        cut,
        phases,
        eps: &input.eps,
        store: [&input.store[0], &input.store[1], &input.store[2]],
        t1: &input.t1,
        t2: &input.t2,
    };
    let mut today = Sigma::new(&ctx, on, zero, &mut out.work);
    let clock = Instant::now();
    today.start(held, &rings)?;
    held.gpu(0).stream().sync()?;
    let started = clock.elapsed().as_secs_f64();

    let mut temp: DeviceScratch<'_, f64> = scratch.device(0, mine.temp);
    let mut more: DeviceScratch<'_, f64> = scratch.device(0, mine.more);
    let mut tile: DeviceScratch<'_, f64> = scratch.device(0, mine.tile);
    let mut staging = Some(scratch.pinned(0, mine.upload));
    let mut fixed = mine.double.0.carve(scratch);
    let gpu = held.gpu(0);
    let clock = Instant::now();
    fixed.form(
        gpu,
        &cut,
        &job.dressed,
        &input.t2,
        [&mut temp, &mut more],
        &mut tile,
        |from, to| {
            let mut h = staging.take().expect("each upload hands it back");
            h[..from.len()].copy_from_slice(from);
            staging = Some(gpu.stream().upload(to, h)?.sync()?);
            Ok(())
        },
    )?;
    let formed = clock.elapsed().as_secs_f64();
    let mut narrow = mine.single.0.carve(scratch);
    narrow.cast_from(gpu, &fixed)?;
    gpu.stream().sync()?;
    let mut double = Right::new(cut, fixed, mine.double.1.carve(scratch));
    let mut single = Right::new(cut, narrow, mine.single.1.carve(scratch));
    println!(
        "{}: {cut:?}; slabs held {}, ladder blocks of {}, right blocks of {}\n{bytes:?}\n\
         today's start {started:.3} s, the fixed set {formed:.3} s and its cast {:.3} s",
        job.case,
        phases.held,
        phases.ladder.width(),
        phases.right.width(),
        clock.elapsed().as_secs_f64() - formed
    );

    match &job.task {
        Task::Sigma => {
            let r = random(&cut);
            let (want, seconds) =
                solver.sigma_at(held, &r, 3, |held, r, s| today.apply(held, &rings, r, s))?;
            println!(
                "Sigma::apply: {seconds:.4} s, largest {:.3e}",
                max_abs(&want)
            );
            let mut flops = 0.0;
            let own = solver.sigma_at(held, &r, 3, |held, r, s| {
                flops = double.apply(held.gpu(0), r, s, &mut temp)?;
                Ok(())
            })?;
            compare("fp64", &own, &want, flops, &cut);
            let own = solver.sigma_at(held, &r, 3, |held, r, s| {
                flops = single.apply(held.gpu(0), r, s, &mut temp)?;
                Ok(())
            })?;
            compare("fp32", &own, &want, flops, &cut);
            Ok(String::new())
        }
        Task::Solve(variants, columns) => {
            let column = cut.column();
            let d_inv = input.inverse_d();
            let mut rows: Vec<Row> = Vec::new();
            let mut first: Option<Vec<f64>> = None;
            for variant in variants {
                let mut all = vec![0.0; columns.len() * column];
                let mut sum = Solved::default();
                let (mut by_d, mut plain, mut met) = (0.0_f64, 0.0_f64, 0);
                for (&x, t) in columns.iter().zip(all.chunks_mut(column)) {
                    let xi = &input.xi[x * column..][..column];
                    let solved = if variant.today {
                        let clock = Instant::now();
                        let options = Options {
                            tolerance: TOLERANCE,
                            max_iterations: 100,
                            first: x,
                        };
                        let batch = Batch { xi, t: &mut *t };
                        let (sigma, to) = (&mut today, &mut theirs);
                        let found =
                            amplitudes::solve(&ctx, held, &rings, sigma, to, batch, &options)?;
                        Solved {
                            turns: found.iterations,
                            sigmas: [0, found.iterations - 1],
                            seconds: clock.elapsed().as_secs_f64(),
                            updates: vec![found.update],
                            ..Solved::default()
                        }
                    } else {
                        let mut sigmas = Sigmas {
                            double: if variant.own {
                                Double::Own(&mut double)
                            } else {
                                Double::Today(&mut today)
                            },
                            single: &mut single,
                            temp: &mut temp,
                        };
                        let how = (variant.scheme, TOLERANCE);
                        solver.column(held, &rings, &mut sigmas, how, xi, t)?
                    };
                    let (s, _) = solver
                        .sigma_at(held, t, 1, |held, r, s| today.apply(held, &rings, r, s))?;
                    let (d, r) = (s.iter().zip(xi).zip(&d_inv)).fold(
                        (0.0_f64, 0.0_f64),
                        |m, ((s, x), d)| {
                            let r = s + x;
                            (m.0.max((r * d).abs()), m.1.max(r.abs()))
                        },
                    );
                    let trace: Vec<String> =
                        solved.updates.iter().map(|u| format!("{u:.1e}")).collect();
                    println!(
                        "{} {x}: turns {} sigmas fp32 {} fp64 {} {:.3} s; true |r/D| {d:.2e} \
                         |r| {r:.2e}; restarts at {:?}\n    {}",
                        variant.name,
                        solved.turns,
                        solved.sigmas[0],
                        solved.sigmas[1],
                        solved.seconds,
                        solved.restarts,
                        trace.join(" ")
                    );
                    sum.turns += solved.turns;
                    for p in 0..2 {
                        sum.sigmas[p] += solved.sigmas[p];
                        sum.sigma_seconds[p] += solved.sigma_seconds[p];
                    }
                    sum.seconds += solved.seconds;
                    sum.restarts.extend(solved.restarts);
                    met += usize::from(d < TOLERANCE);
                    (by_d, plain) = (by_d.max(d), plain.max(r));
                }
                let n = columns.len() as f64;
                let each = |p: usize| sum.sigma_seconds[p] / sum.sigmas[p].max(1) as f64;
                println!(
                    "{}: a column fp32 {:.2} fp64 {:.2} sigmas; a sigma fp32 {:.4} fp64 {:.4} s; \
                     {:.3} s; worst |r/D| {by_d:.2e} |r| {plain:.2e}; {met} of {} under\n",
                    variant.name,
                    sum.sigmas[0] as f64 / n,
                    sum.sigmas[1] as f64 / n,
                    each(0),
                    each(1),
                    sum.seconds,
                    columns.len()
                );
                let error = first.as_ref().map(|f| {
                    let most = (f.iter().zip(&all)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
                    most / max_abs(f)
                });
                let fp32 = variant.scheme != Scheme::Fp64;
                let mut device = bytes.today;
                if fp32 {
                    device += bytes.fixed[1] + bytes.work[1] + bytes.columns;
                }
                if variant.own {
                    device += bytes.fixed[0] + bytes.work[0];
                }
                rows.push(Row {
                    case: format!("{}, {} columns", job.case, columns.len()),
                    variant: variant.name.clone(),
                    device: (0, device),
                    host: bytes.pinned,
                    counts: vec![
                        ("fp32 sigmas", sum.sigmas[0] as f64),
                        ("fp64 sigmas", sum.sigmas[1] as f64),
                        ("restarts", sum.restarts.len() as f64),
                    ],
                    seconds: sum.seconds,
                    error,
                });
                first.get_or_insert(all);
            }
            Ok(table(&rows))
        }
    }
}

/// `own` against `want`, σ2 and σ1 apart, each over its own largest.
fn compare(name: &str, own: &(Vec<f64>, f64), want: &[f64], flops: f64, cut: &Cut) {
    let off = |from: usize, to: usize| {
        let (x, y) = (&own.0[from..to], &want[from..to]);
        let most = (x.iter().zip(y)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        most / max_abs(y)
    };
    println!(
        "own at {name}: {:.4} s, {flops:.4e} flops; doubles off {:.2e}, singles {:.2e}",
        own.1,
        off(0, cut.l2()),
        off(cut.l2(), cut.column())
    );
}

/// A uniform R in `[-1, 1)`, R2 with the pair symmetry (splitmix64).
fn random(cut: &Cut) -> Vec<f64> {
    let mut state = 7911_u64;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    };
    let mut r: Vec<f64> = (0..cut.column()).map(|_| next()).collect();
    let (o, v) = (cut.o, cut.v);
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let (x, y) = (at(i, j, a, b), at(j, i, b, a));
                    if x < y {
                        r[y] = r[x];
                    }
                }
            }
        }
    }
    r
}

fn work(job: Job) -> Status {
    fb_core_gpu::check_library().map_err(Error::config)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Alone {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        job,
        solves: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Solves);
    let plan: Plan<Alone> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let out = plan.output(Solves);
    println!(
        "{}\n{}",
        provenance()?,
        out.text.lock().expect("no writer failed")
    );
    Ok(())
}

fn main() -> Status {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (dir, rest) = match args[..] {
        ["sigma", dir] => (dir, None),
        ["solve", dir, variants, columns] => (dir, Some((variants, columns))),
        _ => {
            return Err(Error::config(
                "ccsd_fp32 sigma <dir> | solve <dir> <variants> <columns>",
            ));
        }
    };
    let input = Input::read(Path::new(dir))?;
    let count = input.xi.len() / input.cut.column();
    let task = match rest {
        None => Task::Sigma,
        Some((variants, columns)) => {
            let columns = match columns {
                "all" => (0..count).collect(),
                list => (list.split(','))
                    .map(|x| x.parse().ok().filter(|x| *x < count))
                    .collect::<Option<Vec<usize>>>()
                    .ok_or_else(|| Error::config(format!("columns '{list}' of {count}")))?,
            };
            let variants = variants.split(',').map(Variant::parse);
            Task::Solve(variants.collect::<Result<_>>()?, columns)
        }
    };
    let clock = Instant::now();
    let dressed = Dressed::new(&input);
    println!(
        "the dressed blocks on the host: {:.3} s",
        clock.elapsed().as_secs_f64()
    );
    work(Job {
        case: Path::new(dir)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        input,
        dressed,
        task,
    })
}
