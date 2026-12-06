//! A host-only model of the step DAG on rustflow's executor, built to answer
//! the refactor's probe (`.temp/refactor_261205.html`, "Sequence"): can
//! `fan_out`'s scoped std threads become rustflow tasks, how wide must the
//! executor be when its workers block on a device sync, and what does an
//! inner graph (a subflow) cost a step.
//!
//! The model keeps what decides those questions and drops the rest:
//!
//! - A GPU lock is a blocking `std::sync::Mutex`, as the wrapper's `take`
//!   (`core/gpu/src/flow/wrapper.rs`) is, held for the whole step body.
//! - A device sync blocks the calling thread for a fixed time: a sleep
//!   (blocking sync) or a spin (the driver's spin-wait), `--sync`.
//! - A step is a runtime task, so a fan-out can reach `Runtime::scope`.
//!
//! The three fan-outs:
//!
//! - `threads`: today's `fan_out`, one scoped std thread per GPU, joined.
//! - `corun`: one `Scope::spawn` per GPU under `Runtime::scope`. The parent
//!   waits by corun, so it runs any ready job while it waits, on its own
//!   stack.
//! - `latch`: the same spawns, but the parent blocks on a latch the children
//!   count down before the scope's join, so it never runs another job while
//!   it holds its locks.
//!
//! One GPU runs inline in all three, as `fan_out` does today.
//!
//! `subflow-probe sweep` runs every case, each configuration in a child
//! process with a timeout, so a hang is a reported result and not a wedged
//! sweep. `subflow-probe run ...` is one configuration; `subflow-probe
//! overhead` is the subflow cost alone.

#![allow(
    clippy::disallowed_methods,
    reason = "the probe models today's fan_out (scoped threads) and runs a watchdog thread; it is no step"
)]

use std::process::{Command, ExitCode, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rustflow::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fan {
    Threads,
    Corun,
    Latch,
}

impl Fan {
    fn parse(s: &str) -> Fan {
        match s {
            "threads" => Fan::Threads,
            "corun" => Fan::Corun,
            "latch" => Fan::Latch,
            _ => panic!("--fan is threads, corun or latch, not {s}"),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Fan::Threads => "threads",
            Fan::Corun => "corun",
            Fan::Latch => "latch",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SyncMode {
    Sleep,
    Spin,
}

fn spin(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

fn device_sync(d: Duration, mode: SyncMode) {
    match mode {
        SyncMode::Sleep => std::thread::sleep(d),
        SyncMode::Spin => spin(d),
    }
}

/// A count-down latch: the `latch` fan-out's wait, which runs nothing else.
struct Latch {
    left: Mutex<usize>,
    done: Condvar,
}

impl Latch {
    fn new(n: usize) -> Latch {
        Latch {
            left: Mutex::new(n),
            done: Condvar::new(),
        }
    }
    fn count_down(&self) {
        let mut left = self.left.lock().unwrap();
        *left -= 1;
        if *left == 0 {
            self.done.notify_all();
        }
    }
    fn wait(&self) {
        let mut left = self.left.lock().unwrap();
        while *left > 0 {
            left = self.done.wait(left).unwrap();
        }
    }
}

/// `body` once per GPU of `gpus`, by `fan`, joined before it returns.
fn fan_out(fan: Fan, rt: &mut Runtime<'_>, gpus: usize, body: &(dyn Fn(usize) + Sync)) {
    if gpus <= 1 {
        (0..gpus).for_each(body);
        return;
    }
    match fan {
        Fan::Threads => std::thread::scope(|s| {
            for g in 0..gpus {
                s.spawn(move || body(g));
            }
        }),
        Fan::Corun => rt.scope(|s| {
            for g in 0..gpus {
                s.spawn(move || body(g));
            }
        }),
        Fan::Latch => {
            let latch = Latch::new(gpus);
            let latch = &latch;
            rt.scope(|s| {
                for g in 0..gpus {
                    s.spawn(move || {
                        body(g);
                        latch.count_down();
                    });
                }
                latch.wait();
            });
        }
    }
}

#[derive(Clone, Debug)]
enum Kind {
    /// CPU work with no lock, a host step.
    Host { work: Duration },
    /// gpu0's lock, `turns` syncs of `sync` each, a library step.
    Gpu0 { turns: u32, sync: Duration },
    /// Every GPU's lock, `turns` fan-outs each followed by a host read; GPU
    /// `g`'s sync is `sync · (1 + g · skew)`.
    AllGpu {
        turns: u32,
        sync: Duration,
        skew: f64,
    },
}

#[derive(Clone, Debug)]
struct StepSpec {
    name: &'static str,
    kind: Kind,
    deps: Vec<usize>,
}

fn ms(x: u64) -> Duration {
    Duration::from_millis(x)
}

fn step(name: &'static str, kind: Kind, deps: &[usize]) -> StepSpec {
    StepSpec {
        name,
        kind,
        deps: deps.to_vec(),
    }
}

/// The plans. `run` is shaped like a DF-RHF gradient run's DAG: host
/// integrals beside one another, the orthogonalizer and the ERI, the SCF's
/// turns, `hessian_shell`-like work beside it on gpu0, a gradient, a write.
fn plan(name: &str) -> Vec<StepSpec> {
    use Kind::*;
    match name {
        "run" => vec![
            step("overlap", Host { work: ms(40) }, &[]),
            step("core_hamiltonian", Host { work: ms(60) }, &[]),
            step("metric", Host { work: ms(80) }, &[]),
            step(
                "orthogonalizer",
                Gpu0 {
                    turns: 1,
                    sync: ms(20),
                },
                &[0],
            ),
            step(
                "eri",
                AllGpu {
                    turns: 1,
                    sync: ms(100),
                    skew: 0.2,
                },
                &[2],
            ),
            step("guess", Host { work: ms(30) }, &[1]),
            step(
                "scf",
                AllGpu {
                    turns: 10,
                    sync: ms(30),
                    skew: 0.2,
                },
                &[3, 4, 5],
            ),
            step(
                "shell_beside",
                Gpu0 {
                    turns: 3,
                    sync: ms(40),
                },
                &[0],
            ),
            step(
                "gradient",
                AllGpu {
                    turns: 2,
                    sync: ms(50),
                    skew: 0.2,
                },
                &[6, 7],
            ),
            step("write", Host { work: ms(50) }, &[6]),
        ],
        // An all-GPU step whose GPUs finish unevenly, so its waiting worker
        // is free while a sibling GPU is not, and gpu0 steps ready beside
        // it that want a lock it holds.
        "deadlock" => vec![
            step(
                "all_gpu",
                AllGpu {
                    turns: 1,
                    sync: ms(10),
                    skew: 9.0,
                },
                &[],
            ),
            step(
                "gpu0_a",
                Gpu0 {
                    turns: 1,
                    sync: ms(5),
                },
                &[],
            ),
            step(
                "gpu0_b",
                Gpu0 {
                    turns: 1,
                    sync: ms(5),
                },
                &[],
            ),
            step(
                "gpu0_c",
                Gpu0 {
                    turns: 1,
                    sync: ms(5),
                },
                &[],
            ),
        ],
        // An all-GPU step beside a long lock-free host step that becomes
        // ready while it waits (two, after a short one: a finished task keeps
        // one successor on its own worker and leaves the other to steal); its
        // successor is what
        // the delay reaches.
        "inversion" => vec![
            step(
                "all_gpu",
                AllGpu {
                    turns: 1,
                    sync: ms(10),
                    skew: 4.0,
                },
                &[],
            ),
            step("short_host", Host { work: ms(15) }, &[]),
            step("long_a", Host { work: ms(400) }, &[1]),
            step("long_b", Host { work: ms(400) }, &[1]),
            step("next", Host { work: ms(1) }, &[0]),
        ],
        _ => panic!("--plan is run, deadlock or inversion, not {name}"),
    }
}

struct Ctx {
    fan: Fan,
    gpus: usize,
    sync: SyncMode,
    locks: Vec<Mutex<()>>,
    /// Which thread holds each lock, to name a re-lock before it blocks.
    holders: Vec<Mutex<Option<std::thread::ThreadId>>>,
    t0: Mutex<Instant>,
    /// Per step: start and end, ms from the trial's start.
    spans: Vec<Mutex<(f64, f64)>>,
}

fn build(ctx: &Arc<Ctx>, steps: &[StepSpec]) -> Taskflow {
    let mut flow = Taskflow::new();
    let tasks: Vec<Task> = steps
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let ctx = Arc::clone(ctx);
            let spec = spec.clone();
            flow.emplace_runtime(move |rt: &mut Runtime<'_>| {
                run_step_at(&ctx, &spec, i, rt);
            })
        })
        .collect();
    for (i, spec) in steps.iter().enumerate() {
        for &d in &spec.deps {
            flow.task(tasks[d]).precede([tasks[i]]);
        }
    }
    flow
}

fn run_step_at(ctx: &Ctx, spec: &StepSpec, i: usize, rt: &mut Runtime<'_>) {
    let t0 = *ctx.t0.lock().unwrap();
    let start = t0.elapsed().as_secs_f64() * 1e3;
    run_body(ctx, spec, rt);
    let end = t0.elapsed().as_secs_f64() * 1e3;
    *ctx.spans[i].lock().unwrap() = (start, end);
}

fn run_body(ctx: &Ctx, spec: &StepSpec, rt: &mut Runtime<'_>) {
    match &spec.kind {
        Kind::Host { work } => spin(*work),
        Kind::Gpu0 { turns, sync } => {
            let _gpu0 = take(ctx, 0, spec.name);
            for _ in 0..*turns {
                device_sync(*sync, ctx.sync);
            }
        }
        Kind::AllGpu { turns, sync, skew } => {
            // Rank order, as the wrapper takes them.
            let _held: Vec<_> = (0..ctx.locks.len())
                .map(|g| take(ctx, g, spec.name))
                .collect();
            let (sync, skew, mode) = (*sync, *skew, ctx.sync);
            for _ in 0..*turns {
                fan_out(ctx.fan, rt, ctx.gpus, &|g| {
                    device_sync(sync.mul_f64(1.0 + g as f64 * skew), mode)
                });
                spin(Duration::from_micros(200));
            }
        }
    }
}

/// A held GPU lock that clears its holder on drop.
struct Held<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
    holder: &'a Mutex<Option<std::thread::ThreadId>>,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        *self.holder.lock().unwrap() = None;
    }
}

/// gpu `g`'s lock for `step`; says so first when this thread already holds
/// it, which is the corun fan-out's deadlock: a job picked up while waiting
/// runs on the waiting frame, below which the lock is held.
fn take<'a>(ctx: &'a Ctx, g: usize, step: &str) -> Held<'a> {
    let me = std::thread::current().id();
    if *ctx.holders[g].lock().unwrap() == Some(me) {
        println!(
            "relock step={step} gpu={g}: this thread already holds it, further down its own stack"
        );
    }
    let guard = ctx.locks[g].lock().unwrap();
    *ctx.holders[g].lock().unwrap() = Some(me);
    Held {
        _guard: guard,
        holder: &ctx.holders[g],
    }
}

fn arg<'a>(args: &'a [String], key: &str, default: &'a str) -> &'a str {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .map_or(default, String::as_str)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// One configuration, `trials` times: prints one `key=value` line. A trial
/// past `--hang-ms` prints `hung` and exits 3, since a hung executor cannot
/// be dropped.
fn run_config(args: &[String]) -> ExitCode {
    let plan_name = arg(args, "--plan", "run").to_string();
    let fan = Fan::parse(arg(args, "--fan", "threads"));
    let gpus: usize = arg(args, "--gpus", "2").parse().unwrap();
    let width: usize = arg(args, "--width", "4").parse().unwrap();
    let trials: usize = arg(args, "--trials", "20").parse().unwrap();
    let hang_ms: u64 = arg(args, "--hang-ms", "5000").parse().unwrap();
    let sync = match arg(args, "--sync", "sleep") {
        "sleep" => SyncMode::Sleep,
        "spin" => SyncMode::Spin,
        s => panic!("--sync is sleep or spin, not {s}"),
    };
    let steps = plan(&plan_name);
    let ctx = Arc::new(Ctx {
        fan,
        gpus,
        sync,
        locks: (0..gpus.max(1)).map(|_| Mutex::new(())).collect(),
        holders: (0..gpus.max(1)).map(|_| Mutex::new(None)).collect(),
        t0: Mutex::new(Instant::now()),
        spans: steps.iter().map(|_| Mutex::new((0.0, 0.0))).collect(),
    });
    let flow = build(&ctx, &steps);
    let executor = Executor::new(width);

    let head = format!(
        "plan={plan_name} fan={} gpus={gpus} width={width} sync={}",
        fan.name(),
        if sync == SyncMode::Sleep {
            "sleep"
        } else {
            "spin"
        }
    );
    let mut makespans = Vec::new();
    // Per step, its duration over the trials.
    let mut durations: Vec<Vec<f64>> = steps.iter().map(|_| Vec::new()).collect();
    for trial in 0..trials {
        *ctx.t0.lock().unwrap() = Instant::now();
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let watchdog = {
            let finished = Arc::clone(&finished);
            let head = head.clone();
            std::thread::spawn(move || {
                let (done, cv) = &*finished;
                let guard = done.lock().unwrap();
                let (guard, timeout) = cv
                    .wait_timeout_while(guard, Duration::from_millis(hang_ms), |d| !*d)
                    .unwrap();
                if timeout.timed_out() && !*guard {
                    println!("{head} hung_at_trial={trial} clean_trials={trial}");
                    std::process::exit(3);
                }
            })
        };
        let t = Instant::now();
        executor.run(&flow).wait().expect("no step panicked");
        makespans.push(t.elapsed().as_secs_f64() * 1e3);
        {
            let (done, cv) = &*finished;
            *done.lock().unwrap() = true;
            cv.notify_all();
        }
        watchdog.join().unwrap();
        for (i, span) in ctx.spans.iter().enumerate() {
            let (s, e) = *span.lock().unwrap();
            durations[i].push(e - s);
        }
    }
    let max = makespans.iter().copied().fold(0.0, f64::max);
    let mut line = format!(
        "{head} trials={trials} makespan_med_ms={:.1} makespan_max_ms={max:.1}",
        median(makespans.clone())
    );
    for (spec, d) in steps.iter().zip(durations) {
        let dmax = d.iter().copied().fold(0.0, f64::max);
        line += &format!(" {}_med={:.1}/max={dmax:.1}", spec.name, median(d));
    }
    println!("{line}");
    ExitCode::SUCCESS
}

/// The subflow's cost: N empty or host-heavy parts inline, under a
/// runtime scope, and as an emplaced subflow joined by the executor.
fn overhead(args: &[String]) -> ExitCode {
    let reps: usize = arg(args, "--reps", "200").parse().unwrap();
    for &width in &[1usize, 2, 4, 8] {
        let executor = Executor::new(width);
        for &(n, work_us) in &[(8usize, 0u64), (64, 0), (1024, 0), (8, 5000), (32, 1000)] {
            let work = Duration::from_micros(work_us);
            let part = move || {
                if work_us > 0 {
                    spin(work)
                } else {
                    std::hint::black_box(());
                }
            };
            let reps = if work_us > 0 { 10 } else { reps };

            // Inline, on one worker.
            let mut inline = Taskflow::new();
            inline.emplace(move || (0..n).for_each(|_| part()));
            // Under Runtime::scope, borrowing nothing but the closure.
            let mut scoped = Taskflow::new();
            scoped.emplace_runtime(move |rt: &mut Runtime<'_>| {
                rt.scope(|s| {
                    for _ in 0..n {
                        s.spawn(part);
                    }
                })
            });
            // An emplaced subflow, joined by the executor.
            let mut sub = Taskflow::new();
            sub.emplace_subflow(move |sf: &mut Subflow<'_>| {
                for _ in 0..n {
                    sf.emplace(part);
                }
            });
            let mut line = format!("overhead width={width} parts={n} part_us={work_us}");
            for (label, flow) in [("inline", &inline), ("scope", &scoped), ("subflow", &sub)] {
                executor.run(flow).wait().unwrap();
                let t = Instant::now();
                for _ in 0..reps {
                    executor.run(flow).wait().unwrap();
                }
                let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                line += &format!(" {label}_us={us:.1}");
            }
            println!("{line}");
        }
    }
    ExitCode::SUCCESS
}

/// Every case, each configuration in a child process.
fn sweep(args: &[String]) -> ExitCode {
    let me = std::env::current_exe().unwrap();
    let trials = arg(args, "--trials", "5").to_string();
    let mut configs: Vec<Vec<String>> = Vec::new();
    let mut add = |plan: &str, fan: Fan, gpus: usize, width: usize, sync: &str, trials: &str| {
        configs.push(
            [
                "run",
                "--plan",
                plan,
                "--fan",
                fan.name(),
                "--gpus",
                &gpus.to_string(),
                "--width",
                &width.to_string(),
                "--sync",
                sync,
                "--trials",
                trials,
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        );
    };
    let fans = [Fan::Threads, Fan::Corun, Fan::Latch];
    // Deadlock: many trials, since it is a race.
    for fan in fans {
        for width in [2, 3, 4] {
            add("deadlock", fan, 2, width, "sleep", "300");
        }
    }
    // Inversion.
    for fan in fans {
        for width in [2, 3, 4] {
            add("inversion", fan, 2, width, "sleep", &trials);
        }
    }
    // Width against blocking workers, on the run-shaped plan.
    for sync in ["sleep", "spin"] {
        for gpus in [1, 2, 4, 8] {
            for fan in fans {
                for width in [1, 2, 3, 4, 6, 8, 12] {
                    add("run", fan, gpus, width, sync, &trials);
                }
            }
        }
    }
    for config in configs {
        let child = Command::new(&me)
            .args(&config)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let out = child.wait_with_output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        match out.status.code() {
            Some(0) | Some(3) => print!("{text}"),
            code => println!("{} failed code={code:?} {text}", config.join(" ")),
        }
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => run_config(&args),
        Some("overhead") => overhead(&args),
        Some("sweep") => sweep(&args),
        _ => {
            eprintln!(
                "usage: subflow-probe sweep [--trials N] | run [--plan run|deadlock|inversion] [--fan threads|corun|latch] [--gpus G] [--width W] [--sync sleep|spin] [--trials N] | overhead [--reps N]"
            );
            ExitCode::FAILURE
        }
    }
}
