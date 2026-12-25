//! Spawning on ethylene, SA-2-CASSCF(2,2)/6-31G*, or with `--system` on a
//! config file's molecule: one TBF on S1 from `spawning::beside_seam`, run by `fb_aims::run::start`, its elements at
//! the centroid or the TBFs' centres (README, "Spawning on ethylene").
//!
//! ```text
//! cargo run --release --locked --bin spawn -- [--dt 10] [--time 100]
//!     [--mode vector] [--direction coupling] [--elements centroid] [--threads 2]
//!     [--out spawn-run] [--every 10] [--resume] [--refine-levels 3] [--refine-energy 1]
//!     [--refine-least 0] [--refine-coupling 0] [--selection none]
//!     [--selection-epsilon 1e-4] [--seed 5191] [--substeps 1]
//!     [--no-repeated] [--propagator midpoint] [--cut 1e-6] [--frame F]
//!     [--curvature HESSIAN] [--refuse-by basis] [--swarm 1] [--swarm-scale 0.4] [--stop P]
//!     [--tested spawn] [--parent-floor X] [--flip refuse] [--prune-population 1e-3]
//!     [--prune-time 200]
//!     [--workers 1] [--wall S] [--stop-file F] [--norm-step X] [--norm-run X]
//!     [--system CONFIG] [--index I]
//! ```
//!
//! `--mode` is `vector`, `overlap` or `crude`, `--direction` `coupling`,
//! `gradient-difference` or `momentum`, `--elements` `centroid` or `centres`
//! (`spawning::mode`, `spawning::direction`, `spawning::elements`); a
//! resumed run takes its checkpoint's. Any
//! `--refine-*` flag refines each step (`fb_aims::refine`, #5426), the
//! flags not given at `Refine::default()`'s values (`spawning::refine`).
//! `--selection` is `none`, `energy` or `decoherence` at
//! `--selection-epsilon` (`spawning::selection`, #5431), its draws seeded
//! by `--seed` on stream 0.
//! `--substeps` is the amplitude step's substeps (`Settings::substeps`, at
//! least 1) and `--no-repeated` turns repeated spawning off (one child a
//! region); a resumed run takes its checkpoint's of both too.
//! `--propagator` (`midpoint` or `orthonormal` at `--cut`) and `--frame`
//! (`space` or `follow`) are `spawning::propagator` and `spawning::frame`,
//! and `--curvature` the Hessian file whose matrix mode `crude` takes as the
//! curvature common to every state (none by default: this start is not
//! sampled from a Hessian), and `--refuse-by` (`basis` or `state`) what it
//! refuses an overlapping child by (`spawning::refuse_by`). `--swarm N` starts from N TBFs
//! (`spawning::members`: the packet and N − 1 draws about it at
//! `--swarm-scale`, by `--seed`), the packet projected onto them. A resumed
//! run takes its checkpoint's of all these. `--stop P` stops at point P
//! after its checkpoint. `--workers K` spreads the evaluations over K
//! processes, `--threads` divided among them (`fb_aims_pyscf::pool`).
//!
//! `--tested` (`spawn`, `entry` or `path`), `--parent-floor` (none by
//! default) and `--flip` (`refuse` or `follow`) are `spawning::tested`,
//! `parent_floor` and `flip`; either `--prune-*` flag removes TBFs that carry
//! nothing, the other at `Prune::default()`'s value (`spawning::prune`).
//!
//! `--wall S` stops the run after the first step that ends `S` seconds or more
//! after the process's start, and `--stop-file F` once `F` is there, each after a
//! checkpoint; the process then exits with 3 or 4 (`config::AT_LIMIT`,
//! `config::AT_FILE`), and `--resume` goes on. `--norm-step` and `--norm-run`
//! bound the norm's change over a step and over the run (`spawning::bound`; none
//! by default). `--siblings` and `--siblings-overlap` (`spawning::siblings`) are
//! refused: this run has no potential for them to go with.
//!
//! `--system CONFIG` takes the molecule from an `aims` config's `[system]`, and
//! the start, its state and its masses from its `[sampling]` and `[dynamics]`:
//! sample `--index`, the file's by default, as `aims run` starts it (README, "A
//! second molecule"). Every other setting stays this binary's own flag. A
//! resumed run names it again, and is refused another molecule than `--out`'s
//! `system.txt`.
//!
//! The run writes into `--out`: `populations.txt` (per point `t`, the norm
//! and each state's population over it), `tbfs.txt` and `amplitudes.txt`
//! (per point and TBF) and a checkpoint every `--every` points; `--resume`
//! continues the run there.
//! At the end it prints the spawns and refusals, the norm against its bound,
//! the populations, the evaluations made (`fb_aims::run::Counted`), the
//! warm starts retried cold, the substeps refused by trigger, the
//! selections that drew, and the wall time per step.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use fb_aims::basis::{Basis, CENTROID_SCREEN, Coupling, Elements, Propagator};
use fb_aims::gaussian::{Gaussian, Pair};
use fb_aims::hessian::Hessian;
use fb_aims::initial::{self, Widths};
use fb_aims::refine::Refine;
use fb_aims::run::{self, Counted, Ended, Files, Prune, StoppedBy};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Direction, Spawning, Tested};
use fb_aims::trajectory::Flip;
use fb_aims_pyscf::config::{self, Config, Start};
use fb_aims_pyscf::pool::{self, Backend};
use fb_aims_pyscf::spawning;
use fb_aims_pyscf::trajectory::per_coordinate;
use fb_aims_pyscf::{Converged, Frame, Pyscf, Settings, ethylene, hessian};

/// The file in `--out` that says whose run it is.
const SYSTEM: &str = "system.txt";

struct Args {
    dt: f64,
    time: f64,
    mode: Coupling,
    direction: Direction,
    elements: Elements,
    threads: usize,
    out: PathBuf,
    every: usize,
    resume: bool,
    refine: Option<Refine>,
    selection: Option<Selection>,
    substeps: usize,
    no_repeated: bool,
    propagator: Propagator,
    frame: Frame,
    curvature: Option<PathBuf>,
    span: bool,
    swarm: usize,
    swarm_scale: f64,
    seed: u64,
    stop: Option<usize>,
    tested: Tested,
    parent_floor: Option<f64>,
    flip: Flip,
    prune: Option<Prune>,
    workers: usize,
    wall: Option<f64>,
    stop_file: Option<PathBuf>,
    norm_step: Option<f64>,
    norm_run: Option<f64>,
    system: Option<PathBuf>,
    index: Option<u64>,
}

const USAGE: &str = "usage: spawn [--dt T] [--time T] [--mode vector|overlap|crude] \
    [--direction coupling|gradient-difference|momentum] [--elements centroid|centres] \
    [--threads N] [--out DIR] [--every N] [--resume] [--refine-levels N] [--refine-energy F] [--refine-least K] \
    [--refine-coupling K] [--selection none|energy|decoherence] [--selection-epsilon E] \
    [--seed S] [--substeps N] [--no-repeated] [--propagator midpoint|orthonormal] [--cut C] \
    [--frame space|follow] [--curvature HESSIAN] [--refuse-by basis|state] [--swarm N] [--swarm-scale X] [--stop P] \
    [--tested spawn|entry|path] [--parent-floor X] [--flip refuse|follow] [--prune-population X] [--prune-time T] \
    [--workers K] [--wall S] [--stop-file F] [--norm-step X] [--norm-run X] \
    [--system CONFIG] [--index I]";

fn parse() -> Result<Args, String> {
    let mut args = Args {
        dt: 10.0,
        time: 100.0,
        mode: Coupling::Vector,
        direction: Direction::Coupling,
        elements: Elements::Centroid,
        threads: 2,
        out: PathBuf::from("spawn-run"),
        every: 10,
        resume: false,
        refine: None,
        selection: None,
        substeps: 1,
        no_repeated: false,
        propagator: Propagator::default(),
        frame: Frame::Space,
        curvature: None,
        span: true,
        swarm: 1,
        swarm_scale: spawning::SWARM_SCALE,
        seed: 5191,
        stop: None,
        tested: Tested::default(),
        parent_floor: None,
        flip: Flip::default(),
        prune: None,
        workers: 1,
        wall: None,
        stop_file: None,
        norm_step: None,
        norm_run: None,
        system: None,
        index: None,
    };
    let mut siblings = None;
    let (mut selection, mut epsilon) = ("none".to_owned(), spawning::SELECTION_EPSILON);
    let (mut propagator, mut cut, mut frame) = ("midpoint".to_owned(), None, None);
    let mut refuse_by = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--resume" {
            args.resume = true;
            continue;
        }
        if flag == "--no-repeated" {
            args.no_repeated = true;
            continue;
        }
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let bad = |e: &dyn std::fmt::Display| format!("{flag} {value}: {e}");
        match flag.as_str() {
            "--dt" => args.dt = value.parse().map_err(|e| bad(&e))?,
            "--time" => args.time = value.parse().map_err(|e| bad(&e))?,
            "--mode" => args.mode = spawning::mode(&value).map_err(|e| format!("{flag} {e}"))?,
            "--direction" => {
                args.direction = spawning::direction(&value).map_err(|e| format!("{flag} {e}"))?;
            }
            "--elements" => {
                args.elements = spawning::elements(&value).map_err(|e| format!("{flag} {e}"))?;
            }
            "--threads" => args.threads = value.parse().map_err(|e| bad(&e))?,
            "--out" => args.out = PathBuf::from(value),
            "--every" => args.every = value.parse().map_err(|e| bad(&e))?,
            "--refine-levels" => {
                args.refine.get_or_insert_default().levels = value.parse().map_err(|e| bad(&e))?;
            }
            "--refine-energy" => {
                args.refine.get_or_insert_default().energy = value.parse().map_err(|e| bad(&e))?;
            }
            "--refine-least" => {
                args.refine.get_or_insert_default().least = value.parse().map_err(|e| bad(&e))?;
            }
            "--refine-coupling" => {
                args.refine.get_or_insert_default().coupling =
                    value.parse().map_err(|e| bad(&e))?;
            }
            "--selection" => selection = value,
            "--selection-epsilon" => epsilon = value.parse().map_err(|e| bad(&e))?,
            "--seed" => args.seed = value.parse().map_err(|e| bad(&e))?,
            "--propagator" => propagator = value,
            "--cut" => cut = Some(value.parse().map_err(|e| bad(&e))?),
            "--frame" => frame = Some(value),
            "--curvature" => args.curvature = Some(PathBuf::from(value)),
            "--refuse-by" => refuse_by = Some(value),
            "--swarm" => args.swarm = value.parse().map_err(|e| bad(&e))?,
            "--swarm-scale" => args.swarm_scale = value.parse().map_err(|e| bad(&e))?,
            "--stop" => args.stop = Some(value.parse().map_err(|e| bad(&e))?),
            "--tested" => {
                args.tested = spawning::tested(&value).map_err(|e| format!("{flag} {e}"))?;
            }
            "--parent-floor" => args.parent_floor = Some(value.parse().map_err(|e| bad(&e))?),
            "--flip" => args.flip = spawning::flip(&value).map_err(|e| format!("{flag} {e}"))?,
            "--prune-population" => {
                args.prune.get_or_insert_default().population =
                    value.parse().map_err(|e| bad(&e))?;
            }
            "--prune-time" => {
                args.prune.get_or_insert_default().time = value.parse().map_err(|e| bad(&e))?;
            }
            "--system" => args.system = Some(PathBuf::from(value)),
            "--index" => args.index = Some(value.parse().map_err(|e| bad(&e))?),
            "--workers" => args.workers = value.parse().map_err(|e| bad(&e))?,
            "--wall" => args.wall = Some(value.parse().map_err(|e| bad(&e))?),
            "--stop-file" => args.stop_file = Some(PathBuf::from(value)),
            "--norm-step" => args.norm_step = Some(value.parse().map_err(|e| bad(&e))?),
            "--norm-run" => args.norm_run = Some(value.parse().map_err(|e| bad(&e))?),
            "--siblings" => {
                siblings.get_or_insert(spawning::SIBLINGS).each_side =
                    value.parse().map_err(|e| bad(&e))?;
            }
            "--siblings-overlap" => {
                siblings.get_or_insert(spawning::SIBLINGS).overlap =
                    value.parse().map_err(|e| bad(&e))?;
            }
            "--substeps" => match value.parse() {
                Ok(n) if n >= 1 => args.substeps = n,
                Ok(_) => return Err(format!("{flag} {value}: not at least 1")),
                Err(e) => return Err(bad(&e)),
            },
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    if args.threads == 0
        || !(args.dt.is_finite() && args.dt > 0.0)
        || !(args.time.is_finite() && args.time >= 0.0)
    {
        return Err("threads and dt must be positive, time not negative".to_owned());
    }
    if let Some(r) = args.refine {
        spawning::refine(r).map_err(|e| format!("--refine-{e}"))?;
    }
    args.selection =
        spawning::selection(&selection, epsilon, args.seed, 0).map_err(|e| format!("--{e}"))?;
    let flag = |e: String| format!("--{e}");
    args.propagator = spawning::propagator(Some(&propagator), cut, args.mode).map_err(flag)?;
    args.frame = spawning::frame(frame.as_deref(), args.mode).map_err(flag)?;
    spawning::own_elements(args.mode, args.elements).map_err(flag)?;
    spawning::curvature(args.curvature.as_ref().map(|_| true), args.mode).map_err(flag)?;
    args.span = spawning::refuse_by(refuse_by.as_deref(), args.mode)
        .map_err(|e| flag(e).replace("refuse_by", "refuse-by"))?;
    spawning::parent_floor(args.parent_floor)
        .map_err(|e| flag(e).replace("parent_floor", "parent-floor"))?;
    if let Some(p) = args.prune {
        spawning::prune(p).map_err(|e| format!("--prune-{e}"))?;
    }
    spawning::bound("norm-step", args.norm_step).map_err(flag)?;
    spawning::bound("norm-run", args.norm_run).map_err(flag)?;
    spawning::siblings(siblings, false).map_err(flag)?;
    config::deadline(args.wall, Instant::now()).map_err(flag)?;
    pool::share(args.threads, args.workers, 1, pool::cores()).map_err(flag)?;
    if args.index.is_some() && args.system.is_none() {
        return Err("--index is a sample of --system's file".to_owned());
    }
    if args.swarm == 0 {
        return Err("--swarm 0: no TBF".to_owned());
    }
    if !(args.swarm_scale.is_finite() && args.swarm_scale > 0.0) {
        return Err(format!("--swarm-scale {}: not positive", args.swarm_scale));
    }
    Ok(args)
}

fn main() -> ExitCode {
    // The wall-time limit is counted from here.
    let start = Instant::now();
    // What a pool starts; not for a person.
    if std::env::args().nth(1).as_deref() == Some("worker") {
        return match pool::serve() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("spawn: worker: {err}");
                ExitCode::FAILURE
            }
        };
    }
    let args = match parse() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("spawn: {err}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match go(&args, start) {
        Ok(status) => ExitCode::from(status),
        Err(err) => {
            eprintln!("spawn: {err}");
            ExitCode::FAILURE
        }
    }
}

/// `args.swarm` TBFs on `state` of `states` about `packet`, which is projected onto them, at
/// the run's cut.
fn swarm(
    args: &Args,
    counted: &mut Counted<Backend>,
    packet: &Gaussian,
    (state, states): (usize, usize),
    masses: &[f64],
    settings: &run::Settings,
) -> Result<Basis<Converged>, Box<dyn std::error::Error>> {
    let cut = match args.propagator {
        Propagator::Orthonormal { cut } => cut,
        Propagator::Midpoint => spawning::CUT,
    };
    let members = spawning::members(packet, args.swarm, args.seed, args.swarm_scale);
    let overlaps: Vec<f64> = (members.iter())
        .map(|g| Pair::new(g, packet).overlap().norm())
        .collect();
    // No floor: the packet is a member, so all of it is held.
    let swarm = initial::swarm(packet, members, cut, 0.0)?;
    println!(
        "swarm: the packet and {} draws at scale {}, seed {}; |S^χ| with the packet {overlaps:.3?}; \
         {} directions above the cut; captured {:.6}, amplitudes {:.3?}",
        args.swarm - 1,
        args.swarm_scale,
        args.seed,
        swarm.directions,
        swarm.captured,
        swarm.amplitudes
    );
    let basis = run::swarm(counted, &swarm, state, masses, states, settings)?;
    Ok(basis.with_screen(CENTROID_SCREEN))
}

fn go(args: &Args, start: Instant) -> Result<u8, Box<dyn std::error::Error>> {
    let config = args.system.as_deref().map(Config::load).transpose()?;
    let problem = config
        .as_ref()
        .map_or_else(ethylene::problem, Config::problem);
    let (symbols, states) = (problem.symbols.clone(), problem.nstates);
    let kept = args.out.join(SYSTEM);
    let system = format!("{problem:?}\n");
    if args.resume {
        // The checkpoint fits any molecule of as many atoms and basis functions.
        // A run made before this file was has none.
        if let Ok(held) = std::fs::read_to_string(&kept)
            && held != system
        {
            let kept = kept.display();
            return Err(format!("--resume: {kept} is a run of {held}, not of {system}").into());
        }
    }
    let (name, state, drawn) = match (&args.system, &config) {
        (Some(path), Some(c)) => {
            let (index, state) = (
                args.index.unwrap_or(c.sampling.index),
                c.dynamics.initial_state,
            );
            let name = format!(
                "{}, {}, sample {index} on S{state}",
                path.display(),
                problem.level()
            );
            (name, state, Some(c.start(index)?))
        }
        _ => {
            let name = format!(
                "ethylene SA-2-CASSCF(2,2)/6-31G*, one TBF on S1 beside the seam (twist {}°, \
                 pyramidalisation {}°, at {} and {} °/a.u.)",
                spawning::TWIST,
                spawning::PYRAMIDALISATION,
                spawning::TWIST_RATE,
                spawning::PYRAMIDALISATION_RATE
            );
            (name, 1, None)
        }
    };
    let pyscf = Pyscf::new()?;
    let (gaussian, masses) = match drawn {
        Some(Start {
            gaussian, masses, ..
        }) => (gaussian, masses),
        None => {
            let masses = per_coordinate(&hessian::masses(&pyscf, &symbols)?);
            let widths = Widths::default().per_coordinate(&symbols)?;
            let (x0, p0) = spawning::beside_seam(&masses);
            (Gaussian::new(x0, p0, 0.0, widths), masses)
        }
    };
    let settings = spawning::settings(args.dt, args.time, args.mode, args.direction);
    let settings = run::Settings {
        elements: args.elements,
        refine: args.refine,
        selection: args.selection,
        substeps: args.substeps,
        propagator: args.propagator,
        prune: args.prune,
        flip: args.flip,
        norm_step: args.norm_step,
        norm_run: args.norm_run,
        spawning: Spawning {
            repeated: !args.no_repeated,
            span: args.span,
            tested: args.tested,
            parent_floor: args.parent_floor,
            ..settings.spawning
        },
        ..settings
    };
    let each = pool::share(args.threads, args.workers, 1, pool::cores())?;
    let backend = Backend::start(
        problem,
        Settings {
            threads: each,
            frame: args.frame,
            ..Settings::default()
        },
        args.workers,
    )?;
    let mut counted = Counted::new(backend);
    let files = Files {
        dir: args.out.clone(),
        every: args.every,
        stop: args.stop,
        deadline: config::deadline(args.wall, start)?,
        stop_file: args.stop_file.clone(),
    };
    println!(
        "{name}, mode {:?}, direction {:?}, elements {:?}, dt {} a.u. to t = {}, \
         refinement {:?}, selection {:?}, {} amplitude substeps, \
         repeated spawning {}, {} PySCF threads, into {}",
        args.mode,
        args.direction,
        args.elements,
        args.dt,
        args.time,
        args.refine,
        args.selection,
        args.substeps,
        if args.no_repeated { "off" } else { "on" },
        args.threads,
        args.out.display()
    );
    println!(
        "propagator {:?}, frame {:?}, common curvature {:?}, refusals by the span {}, {} \
         initial TBFs",
        args.propagator, args.frame, args.curvature, args.span, args.swarm
    );
    if (args.tested, args.parent_floor, args.flip, args.prune) != Default::default() {
        println!(
            "a first child tested {:?}, parent floor {:?}, root flips {:?}, pruning {:?}",
            args.tested, args.parent_floor, args.flip, args.prune
        );
    }
    if (args.norm_step, args.norm_run) != (None, None) {
        println!(
            "the norm's bounds: {:?} a step, {:?} the run",
            args.norm_step, args.norm_run
        );
    }
    if args.workers > 1 {
        println!("{} workers, {each} PySCF threads each", args.workers);
    }
    let began = Instant::now();
    let ended = if args.resume {
        let (ended, resumed) = run::resume_overlapping(&mut counted, &files)?;
        println!("resumed from {}", resumed.from.display());
        if let Some(refused) = resumed.refused {
            println!("  the latest was refused: {refused}");
        }
        ended
    } else {
        let on = (state, states);
        let mut basis = if args.swarm == 1 {
            run::alone(&mut counted, gaussian, state, &masses, states, &settings)?
                .with_screen(CENTROID_SCREEN)
        } else {
            swarm(args, &mut counted, &gaussian, on, &masses, &settings)?
        };
        if let Some(path) = &args.curvature {
            let k = Hessian::load(path)?;
            if k.symbols != symbols {
                return Err(format!("--curvature {}: another molecule's", path.display()).into());
            }
            basis = basis.with_curvature(k.matrix);
        }
        std::fs::create_dir_all(&args.out)?;
        std::fs::write(&kept, system)?;
        run::start_overlapping(&mut counted, basis, states, &settings, &files)?
    };
    let wall = began.elapsed().as_secs_f64();
    let outcome = match ended {
        Ended::Done(outcome) => outcome,
        Ended::Stopped { point, by } => {
            println!("stopped at point {point}, its checkpoint written; wall {wall:.1} s");
            if by != StoppedBy::Point {
                println!("stopped by the {by:?}, --resume goes on");
            }
            return Ok(config::status(by));
        }
    };
    let steps = (args.time / args.dt).round().max(1.0);
    for s in &outcome.spawns {
        println!(
            "spawn: t {} (joined {}), TBF {} -> {} on state {}, energy error {:.3e}; \
             back {} steps, excursion {:.3e} against its Verlet estimate {:.3e}",
            s.time,
            s.joined,
            s.parent,
            s.child,
            s.state,
            s.energy_error,
            s.back.steps,
            s.back.energy_excursion,
            s.back.verlet_bar
        );
    }
    for (t, r) in &outcome.refusals {
        println!("refused: t {t}: {r:?}");
    }
    for x in &outcome.selections {
        println!(
            "selected: t {}: kept {:?}, dropped {:?}, probability {:.6}, separated {:?}",
            x.time, x.kept, x.dropped, x.probability, x.separated
        );
    }
    for r in &outcome.removals {
        println!(
            "removed: t {}: kept {:?}, dropped {:?}, norm {:.6e}",
            r.time, r.kept, r.dropped, r.norm
        );
    }
    if !outcome.removals.is_empty() {
        println!(
            "pruned {:.6e}; with the norm {:.12}",
            outcome.pruned,
            outcome.basis.norm() + outcome.pruned
        );
    }
    let record = outcome.basis.record();
    println!(
        "{} TBFs; {} repeated spawns refused as overlapped; {} pair-ends screened",
        outcome.basis.tbfs().len(),
        outcome.overlapped,
        record.screened
    );
    println!(
        "norm {:.12} (drift {:.3e}, bound {:.3e}); populations over the norm {:?}",
        outcome.basis.norm(),
        outcome.norm_drift,
        outcome.norm_bound,
        outcome.populations(states)
    );
    println!(
        "largest centroid |d| {:.3e}; smallest eigenvalue of S {:.3e}",
        record.largest_coupling, record.smallest_eigenvalue
    );
    println!(
        "evaluations: {} ({} with a coupling); overlaps: {}; warm starts retried cold: {}",
        counted.count.total,
        counted.count.coupling,
        counted.count.overlaps,
        counted.inner.retries()
    );
    if !outcome.projected.is_empty() {
        let lost: f64 = outcome.projected.iter().map(|(_, p)| p.norm).sum();
        let most = outcome.projected.iter().map(|(_, p)| p.directions).max();
        println!(
            "directions under the cut: {} steps, at most {} left out, norm lost {lost:.3e}",
            outcome.projected.len(),
            most.unwrap_or(0)
        );
    }
    let r = outcome.rejections;
    println!(
        "substeps refused: {} not converged, {} by an overlap, {} by the energy, {} by a \
         coupling region opening, {} by the norm",
        r.not_converged, r.overlap, r.energy, r.coupling, r.norm
    );
    println!("wall: {wall:.1} s, {:.2} s per step", wall / steps);
    Ok(0)
}
