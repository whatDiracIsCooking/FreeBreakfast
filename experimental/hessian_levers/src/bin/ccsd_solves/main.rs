//! DF-CCSD's first-order amplitude solves `A t^x = −ξ^x` with a better
//! start, a stronger preconditioner and no DIIS restart (#7859). The page
//! is `ccsd_solves.md`.
//!
//! - `ccsd_solves xi <xyz> <dir>` builds ξ^x of every column and what a
//!   solve reads, as `.npy` ([`xi`]).
//! - `ccsd_solves solve <dir> <variants> <columns> [<donors>] [<save>]`
//!   solves the columns (`all`, or a list) by each variant (a list): `today`,
//!   `amplitudes::solve`; `copy`, the copied loop; or levers joined by `+`:
//!   `gram`, `start`, `phi`, `coulomb`, `exchange`, `ring`, `space<n>`. `<donors>` is
//!   an earlier run's `<save>`, `-` for none: a `start` then takes the
//!   columns before its own that it holds as solved, and no column of this
//!   run. `<save>` is where the last variant's t^x go, a row a column of
//!   ξ^x, with the donors' beside them and 0 where neither solved one.

#![allow(
    clippy::disallowed_methods,
    reason = "a prototype's own waits; it reads its results back"
)]

mod levers;
mod solver;
mod xi;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_cc::ccsd::hessian::amplitudes::{self, Batch, Options};
use fb_cc::ccsd::iteration::Cut;
use fb_cc::eom::solve::{Context, Phases, Sigma, Work, tenants};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Lease, Ledger, LockId};
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_hessian_levers::{Row, provenance, table};

use crate::levers::{Diagonal, Donors, Input, read};
use crate::solver::{Levers, Preconditioner, Solved, Solver, spans};

/// `[ccsd] diis_space`'s default, and the widest ring a variant takes.
const SPACE: usize = 8;
const WIDEST: usize = 24;
/// The step's own tolerance and the sigma's grant, `[ccsd] mem_per_gpu`'s
/// default.
const TOLERANCE: f64 = 1e-9;
const GRANT: u64 = 2 << 30;

/// The solve's bytes: `SIGMA_MIB`, at least the solve's least, or [`GRANT`].
fn grant(cut: &Cut) -> u64 {
    (std::env::var("SIGMA_MIB").ok())
        .and_then(|mib| mib.parse::<u64>().ok())
        .map_or(GRANT, |mib| (mib << 20).max(amplitudes::least(cut, SPACE)))
}

/// A variant by its name.
#[derive(Clone, Debug)]
struct Variant {
    name: String,
    today: bool,
    start: bool,
    diagonal: Diagonal,
    levers: Levers,
}

impl Variant {
    fn parse(name: &str) -> Result<Variant> {
        let mut out = Variant {
            name: name.into(),
            today: name == "today",
            start: false,
            diagonal: Diagonal::default(),
            levers: Levers {
                scaled: false,
                space: SPACE,
                by: Preconditioner::D,
            },
        };
        for word in name.split('+').filter(|w| !["today", "copy"].contains(w)) {
            match word {
                "gram" => out.levers.scaled = true,
                "start" => out.start = true,
                "phi" => out.diagonal.phi = true,
                "coulomb" => out.diagonal.coulomb = true,
                "ring" => out.levers.by = Preconditioner::ParticleHole,
                "exchange" => out.diagonal.exchange = true,
                _ => {
                    out.levers.space = (word.strip_prefix("space"))
                        .and_then(|n| n.parse().ok())
                        .filter(|n| (1..=WIDEST).contains(n))
                        .ok_or_else(|| Error::config(format!("no lever '{word}'")))?;
                }
            }
        }
        if out.diagonal != Diagonal::default() {
            out.levers.by = Preconditioner::Diagonal;
        }
        Ok(out)
    }
}

struct Job {
    input: Input,
    case: String,
    variants: Vec<Variant>,
    columns: Vec<usize>,
    donors: Option<Vec<f64>>,
    save: Option<PathBuf>,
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
    bytes: (u64, u64),
    work: Work,
    text: Mutex<String>,
}

#[derive(Clone, Copy)]
struct Solves;

impl Step<Alone> for Solves {
    const NAME: &'static str = "ccsd_solves";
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
        let phases = amplitudes::phases(cut, grant(cut), SPACE)?;
        let mut l = amplitudes::layout(cut, &phases, SPACE);
        // Today's solve, then the copied loop's own tenants.
        let bytes = (
            l.tenants.device.bytes() as u64,
            l.tenants.pinned.bytes() as u64,
        );
        let _ = spans(cut, WIDEST, &mut l.tenants.device, &mut l.tenants.pinned);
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

/// Every variant over the columns; the page's table.
fn run(
    job: &Job,
    out: &mut Out,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Result<String> {
    let (input, cut) = (&job.input, job.input.cut);
    let (column, phases) = (cut.column(), out.phases);
    let rings: Vec<&ForkStream> = vec![&streams.gpus()[0].streams()[0]];
    let on = vec![tenants(&cut, &phases).carve(scratch, 0)];
    let zero = tenants(&cut, &phases).carve_gpu0(scratch);
    let mut l = amplitudes::layout(&cut, &phases, SPACE);
    let mine = spans(&cut, WIDEST, &mut l.tenants.device, &mut l.tenants.pinned);
    let mut theirs = l.carve(scratch);
    let mut solver = Solver::new(scratch, mine, cut, &input.eps, held)?;
    let ctx = Context {
        cut,
        phases,
        eps: &input.eps,
        store: [&input.store[0], &input.store[1], &input.store[2]],
        t1: &input.t1,
        t2: &input.t2,
    };
    let mut sigma = Sigma::new(&ctx, on, zero, &mut out.work);
    sigma.start(held, &rings)?;
    println!(
        "cut {cut:?}: slabs held {}, ladder blocks of {}, right blocks of {}; {} of {} columns",
        phases.held,
        phases.ladder.width(),
        phases.right.width(),
        job.columns.len(),
        input.xi.len() / column
    );

    let d_inv = input.inverse_d();
    let xi_of = |x: usize| &input.xi[x * column..][..column];
    let mut rows: Vec<Row> = Vec::new();
    let mut first: Option<Vec<f64>> = None;
    for variant in &job.variants {
        let clock = Instant::now();
        match variant.levers.by {
            Preconditioner::D => {}
            Preconditioner::Diagonal => {
                solver.set_diagonal(held, &input.inverse(&variant.diagonal))?;
            }
            Preconditioner::ParticleHole => {
                let least = solver.set_particle_hole(held, &input.particle_hole())?;
                println!("M's least eigenvalue: {least:.4}");
            }
        }
        let setup = clock.elapsed().as_secs_f64();
        let mut donors = Donors::new(&d_inv);
        let mut all = vec![0.0; job.columns.len() * column];
        let (mut turns, mut sigmas, mut restarts, mut seconds) = (0, 0, 0, 0.0);
        let (mut by_d, mut plain, mut guessing, mut met) = (0.0_f64, 0.0_f64, 0.0, 0);
        for (&x, t) in job.columns.iter().zip(all.chunks_mut(column)) {
            let xi = xi_of(x);
            let clock = Instant::now();
            if let Some(from) = job.donors.as_ref().filter(|_| variant.start) {
                donors = Donors::new(&d_inv);
                for (y, t) in from.chunks(column).enumerate().take(x) {
                    if t.iter().all(|t| *t == 0.0) {
                        continue;
                    }
                    let guess = donors.guess(xi_of(y));
                    donors.keep(xi_of(y), &guess, t);
                }
            }
            let guess = variant.start.then(|| donors.guess(xi));
            let took = clock.elapsed().as_secs_f64();
            let solved = if variant.today {
                let clock = Instant::now();
                let options = Options {
                    tolerance: TOLERANCE,
                    max_iterations: 100,
                    first: x,
                };
                let batch = Batch { xi, t: &mut *t };
                let found = amplitudes::solve(
                    &ctx,
                    held,
                    &rings,
                    &mut sigma,
                    &mut theirs,
                    batch,
                    &options,
                )?;
                Solved {
                    turns: found.iterations,
                    sigmas: found.iterations - 1,
                    seconds: clock.elapsed().as_secs_f64(),
                    updates: vec![found.update],
                    ..Solved::default()
                }
            } else {
                let how = (variant.levers, TOLERANCE);
                solver.column(held, &rings, &mut sigma, how, &d_inv, xi, guess.as_ref(), t)?
            };
            let solved_before = donors.len();
            if let Some(guess) = guess.as_ref().filter(|_| job.donors.is_none()) {
                donors.keep(xi, guess, t);
            }
            let (d, r) = solver.residual(held, &rings, &mut sigma, &d_inv, xi, t)?;
            println!(
                "{} {x}: turns {} sigmas {} {:.3} s; |r/D| {d:.2e} |r| {r:.2e}{}",
                variant.name,
                solved.turns,
                solved.sigmas,
                solved.seconds,
                guess.map_or(String::new(), |g| format!(
                    "; of {} donors left {:.2e}, {took:.3} s",
                    solved_before, g.left
                )),
            );
            for r in &solved.restarts {
                println!(
                    "    restart at turn {} of {} pairs: |dt| {:.2e}, the largest held {:.2e}; \
                     least pivot {:.1e}, at unit norms {:.1e}",
                    r.turn, r.held, r.norm, r.largest, r.pivots[0], r.pivots[1]
                );
            }
            let trace: Vec<String> = solved.updates.iter().map(|u| format!("{u:.1e}")).collect();
            println!("    {}", trace.join(" "));
            turns += solved.turns;
            sigmas += solved.sigmas;
            restarts += solved.restarts.len();
            seconds += solved.seconds;
            guessing += took;
            met += usize::from(d < TOLERANCE);
            (by_d, plain) = (by_d.max(d), plain.max(r));
        }
        let error = first.as_ref().map(|f| {
            let most = f
                .iter()
                .zip(&all)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            most / max_abs(f)
        });
        // The ring as wide as the variant's; the preconditioner's columns.
        let ring = (variant.levers.space * (2 * column + variant.levers.space)) as i64;
        let today = (SPACE * (2 * column + SPACE)) as i64;
        let columns = match variant.levers.by {
            Preconditioner::D => 0,
            Preconditioner::Diagonal => 1,
            Preconditioner::ParticleHole => 2,
        };
        let more = 8 * (ring - today + columns * column as i64);
        let kept = if variant.start {
            8 * donors.len() * column
        } else {
            0
        };
        rows.push(Row {
            case: format!("{}, {} columns", job.case, job.columns.len()),
            variant: variant.name.clone(),
            device: (0, out.bytes.0.saturating_add_signed(more)),
            host: out.bytes.1 + kept as u64,
            counts: vec![
                ("sigmas", sigmas as f64),
                ("turns", turns as f64),
                ("restarts", restarts as f64),
            ],
            seconds: seconds + guessing + setup,
            error,
        });
        println!(
            "{}: {:.2} sigmas a column; the starts {guessing:.3} s, the preconditioner \
             {setup:.3} s; worst |r/D| {by_d:.2e}, |r| {plain:.2e}; {met} under the tolerance\n",
            variant.name,
            sigmas as f64 / job.columns.len() as f64
        );
        if let Some(save) = &job.save {
            let mut whole = (job.donors.clone()).unwrap_or_else(|| vec![0.0; input.xi.len()]);
            for (&x, t) in job.columns.iter().zip(all.chunks(column)) {
                whole[x * column..][..column].copy_from_slice(t);
            }
            fb_io::npy::write_npy_c(save, &[input.xi.len() / column, column], &whole)?;
        }
        first.get_or_insert(all);
    }
    Ok(table(&rows))
}

fn solve(job: Job) -> Status {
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
    match args[..] {
        ["xi", xyz, dir] => xi::build(Path::new(xyz), Path::new(dir)),
        ["solve", dir, variants, columns, ref rest @ ..] => {
            let dir = Path::new(dir);
            let input = Input::read(dir)?;
            let count = input.xi.len() / input.cut.column();
            let columns = match columns {
                "all" => (0..count).collect(),
                list => (list.split(','))
                    .map(|x| x.parse().ok().filter(|x| *x < count))
                    .collect::<Option<Vec<usize>>>()
                    .ok_or_else(|| Error::config(format!("columns '{list}' of {count}")))?,
            };
            let given = |at: usize| rest.get(at).filter(|p| **p != "-").map(Path::new);
            solve(Job {
                case: dir
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                variants: variants
                    .split(',')
                    .map(Variant::parse)
                    .collect::<Result<_>>()?,
                donors: given(0).map(read).transpose()?.map(|(_, t)| t),
                save: given(1).map(Path::to_owned),
                input,
                columns,
            })
        }
        _ => Err(Error::config(
            "ccsd_solves xi <xyz> <dir> | solve <dir> <variants> <columns> [<donors>] [<save>]",
        )),
    }
}
