//! AIMS on SA-CASSCF from one configuration file (README, "The `aims`
//! binary").
//!
//! ```text
//! aims run <config> [--index I] [--threads N] [--resume] [--stop P]
//! aims ensemble <config> --samples N [--first I] [--jobs K] [--cores C]
//! aims average <dir>...
//! aims analyze <config> [<dir>...]
//! aims spectrum <config> --samples N [--first I] [--threads T] [--broadening W]
//! aims minimum <config> [--threads N] [--out FILE]
//! aims hessian <config> [--threads N] [--out FILE]
//! ```
//!
//! `run` and `ensemble` take besides `[--wall S] [--stop-file F] [--norm-step X]
//! [--norm-run X] [--siblings N] [--siblings-overlap X]`, each over the file's key
//! of its name.
//!
//! `run` runs one initial condition, sample `I` (the file's
//! `sampling.index` without `--index`), into `output.dir/sample-<I>`, from
//! the start or, with `--resume`, from its checkpoint; at the readout it
//! writes `outcome.txt` there, the selections that drew listed in it, and
//! under `[dynamics.prune]` the removals.
//! `ensemble` runs samples `I .. I + N`, one
//! process of `aims run` each, `K` at a time with `C / K` PySCF threads each
//! (`C` the machine's cores by default), each one's output in its
//! directory's `log.txt`: a sample with an `outcome.txt` is skipped, one
//! with a checkpoint resumed, so an ensemble stopped is continued by the
//! same command. A wall-time limit (`output.wall`, `--wall`, seconds) is the
//! whole invocation's: from the ensemble's start, each sample given what is left
//! and none started once it is past; the same command goes on. Either stopped by
//! it exits with 3, by the stop file with 4, on a failure with 1 and with 0 only
//! when nothing is left to do (`config::AT_LIMIT`, `config::AT_FILE`).
//!
//! `average` prints, per point, the runs that reached it and
//! each state's mean population and standard error, and with a run that
//! prunes the mean norm and what was pruned, over the run directories given (a directory with no populations file stands for its
//! `sample-*` directories). `analyze` prints, over the same directories
//! (`output.dir` with none given), the file's `[analysis]` coordinates by
//! point and state, where each spawn happened, and the initial state's
//! lifetime (`fb_aims_pyscf::analysis`). `spectrum` prints samples
//! `I .. I + N`'s excitation energies and oscillator strengths and their
//! absorption band, each transition a Gaussian of standard deviation `W`
//! hartree (`fb_aims_pyscf::spectrum`).
//!
//! `minimum` optimises state `minimum.state` from the geometry
//! `minimum.start` and writes `system.geometry` (`fb_aims_pyscf::minimum`),
//! and `hessian` differences that state's gradient there and writes
//! `sampling.hessian`, a mode with `ω² ≤ 0` an error naming it
//! (`fb_aims_pyscf::hessian`); `--out` writes elsewhere.
//!
//! With `[system] workers = k` each run spreads its evaluations over `k`
//! processes, this binary's `aims worker` (`fb_aims_pyscf::pool`), its
//! threads divided among them.
//!
//! With `[sampling] window`, `run` first solves the start's vertical
//! excitation: a sample the window does not take leaves `rejected.txt` in
//! its directory and is not run, and `ensemble` counts it and goes on.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use fb_aims::basis::Coupling;
use fb_aims::checkpoint::LATEST;
use fb_aims::run::{Ended, POPULATIONS, StoppedBy};
use fb_aims_pyscf::Pyscf;
use fb_aims_pyscf::Settings;
use fb_aims_pyscf::analysis::{self, OUTCOME};
use fb_aims_pyscf::config::{self, Begin, Config};
use fb_aims_pyscf::ensemble;
use fb_aims_pyscf::geometry;
use fb_aims_pyscf::hessian;
use fb_aims_pyscf::minimum::{self, Tolerance};
use fb_aims_pyscf::pool;
use fb_aims_pyscf::spectrum::{self, Choice};

/// The file a run started by `ensemble` writes its output to.
const LOG: &str = "log.txt";
/// The file a sample the window does not take leaves in its directory.
const REJECTED: &str = "rejected.txt";
/// `aims spectrum`'s broadening by default, hartree (0.054 eV).
const BROADENING: f64 = 2e-3;

const USAGE: &str = "usage:
  aims run <config> [--index I] [--threads N] [--resume] [--stop P]
  aims ensemble <config> --samples N [--first I] [--jobs K] [--cores C]
  aims average <dir>...
  aims analyze <config> [<dir>...]
  aims spectrum <config> --samples N [--first I] [--threads T] [--broadening W]
  aims minimum <config> [--threads N] [--out FILE]
  aims hessian <config> [--threads N] [--out FILE]
run and ensemble also: [--wall S] [--stop-file F] [--norm-step X] [--norm-run X]
  [--siblings N] [--siblings-overlap X]";

/// The flags of `run` and `ensemble` that stand for a key of the file ([`set`]).
const KEYS: [&str; 6] = [
    "--wall=",
    "--stop-file=",
    "--norm-step=",
    "--norm-run=",
    "--siblings=",
    "--siblings-overlap=",
];

fn main() -> ExitCode {
    // The wall-time limit is counted from here.
    let start = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = match args.first().map(String::as_str) {
        Some("run") => return exit(single(&args[1..], start)),
        Some("ensemble") => return exit(many(&args[1..], start)),
        Some("average") => mean(&args[1..]),
        Some("analyze") => analyze(&args[1..]),
        Some("spectrum") => spectrum(&args[1..]),
        Some("minimum") => stationary(&args[1..]),
        Some("hessian") => curvature(&args[1..]),
        // What a pool starts; not for a person.
        Some("worker") => pool::serve().map_err(|e| format!("worker: {e}")),
        _ => Err(format!(
            "a subcommand: run, ensemble, average, analyze, spectrum, minimum or hessian\n{USAGE}"
        )),
    };
    exit(done.map(|()| 0))
}

/// The process's status, or 1 and why it failed.
fn exit(done: Result<u8, String>) -> ExitCode {
    match done {
        Ok(status) => ExitCode::from(status),
        Err(e) => {
            eprintln!("aims: {e}");
            ExitCode::FAILURE
        }
    }
}

/// A flag and its value, `None` for a flag that takes none.
type Flag<'a> = (&'a str, Option<&'a str>);

/// The config path and the flags after it: `(flag, value)`, a value-less
/// flag's `None`, each flag one of `known` (`name` or `name=` for one
/// taking a value).
fn flags<'a>(args: &'a [String], known: &[&str]) -> Result<(&'a str, Vec<Flag<'a>>), String> {
    let (config, rest) = args
        .split_first()
        .ok_or_else(|| format!("no config file\n{USAGE}"))?;
    let mut out = vec![];
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        if known.contains(&flag.as_str()) {
            out.push((flag.as_str(), None));
        } else if known.contains(&format!("{flag}=").as_str()) {
            let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
            out.push((flag.as_str(), Some(v.as_str())));
        } else {
            return Err(format!("unknown flag {flag}\n{USAGE}"));
        }
    }
    Ok((config, out))
}

fn number<T: std::str::FromStr>(flag: &str, value: Option<&str>) -> Result<T, String> {
    let v = value.unwrap_or_default();
    v.parse().map_err(|_| format!("{flag} {v}: not a number"))
}

/// Puts one of [`KEYS`]' flags in its key's place; false for another flag. The
/// values are checked with the file's ([`Config::checked`]).
fn set(config: &mut Config, flag: &str, value: Option<&str>) -> Result<bool, String> {
    let (d, o) = (&mut config.dynamics, &mut config.output);
    match flag {
        "--wall" => o.wall = Some(number(flag, value)?),
        "--stop-file" => o.stop_file = value.map(PathBuf::from),
        "--norm-step" => d.norm_step = Some(number(flag, value)?),
        "--norm-run" => d.norm_run = Some(number(flag, value)?),
        "--siblings" => d.siblings.get_or_insert_default().each_side = number(flag, value)?,
        "--siblings-overlap" => d.siblings.get_or_insert_default().overlap = number(flag, value)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn single(args: &[String], start: Instant) -> Result<u8, String> {
    let known = [
        &["--index=", "--threads=", "--resume", "--stop="],
        &KEYS[..],
    ]
    .concat();
    let (path, flags) = flags(args, &known)?;
    let mut config = Config::load(Path::new(path)).map_err(|e| e.to_string())?;
    let (mut index, mut threads, mut begin, mut stop) =
        (config.sampling.index, 2, Begin::Start, None);
    for (flag, value) in flags {
        if set(&mut config, flag, value)? {
            continue;
        }
        match flag {
            "--index" => index = number(flag, value)?,
            "--threads" => threads = number(flag, value)?,
            "--stop" => stop = Some(number(flag, value)?),
            _ => begin = Begin::Resume,
        }
    }
    let config = config.checked().map_err(|e| e.to_string())?;
    if threads == 0 {
        return Err("--threads 0".into());
    }
    let each = config.share(threads, 1).map_err(|e| e.to_string())?;
    let dir = config.run_dir(index);
    println!(
        "sample {index} of seed {} from {} at {} K, frozen modes {:?}, on state {}, mode {:?}, \
         direction {:?}, elements {:?}, dt {} to t = {}, refinement {:?}, selection {} at epsilon {:e}, {threads} PySCF \
         threads, into {}",
        config.sampling.seed,
        config.sampling.hessian.display(),
        config.sampling.temperature,
        config.sampling.frozen,
        config.dynamics.initial_state,
        config.dynamics.mode,
        config.dynamics.direction,
        config.dynamics.elements,
        config.dynamics.dt,
        config.dynamics.time,
        config.dynamics.refine,
        config.dynamics.selection,
        config.dynamics.selection_epsilon,
        dir.display()
    );
    if config.dynamics.mode == Coupling::Crude {
        println!(
            "frame {:?}, propagator {:?}, curvature {:?}, refusals by the span {}",
            config.frame(),
            config.settings().propagator,
            config.dynamics.curvature,
            config.settings().spawning.span
        );
    }
    let d = &config.dynamics;
    let s = config.settings();
    if (s.spawning.tested, s.spawning.parent_floor, s.flip) != Default::default()
        || s.prune.is_some()
    {
        println!(
            "a first child tested {:?}, parent floor {:?}, root flips {:?}, pruning {:?}",
            d.tested, d.parent_floor, d.flip, d.prune
        );
    }
    if (d.norm_step, d.norm_run) != (None, None) {
        println!(
            "the norm's bounds: {:?} a step, {:?} the run",
            d.norm_step, d.norm_run
        );
    }
    if let Some(s) = d.siblings {
        println!("{s:?}: of no effect here, no child of this backend is made by a potential");
    }
    if (&config.output.wall, &config.output.stop_file) != (&None, &None) {
        println!(
            "stopped {:?} s after the start, or by the file {:?}",
            config.output.wall, config.output.stop_file
        );
    }
    if config.system.workers > 1 {
        println!(
            "{} workers, {each} PySCF threads each",
            config.system.workers
        );
    }
    if let Some(f) = &config.field {
        println!(
            "under {f:?}, a child where it is above {:?} of the gap",
            config.settings().spawning.potential_threshold
        );
    }
    let _ = fs::remove_file(dir.join(OUTCOME));
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    if begin == Begin::Start && rejected(&config, index, &settings, &dir)? {
        return Ok(0);
    }
    let began = Instant::now();
    let ran =
        config::run(&config, index, settings, begin, stop, start).map_err(|e| e.to_string())?;
    let wall = began.elapsed().as_secs_f64();
    if let Some(r) = &ran.resumed {
        println!("resumed from {}", r.from.display());
        if let Some(refused) = &r.refused {
            println!("  the latest was refused: {refused}");
        }
    }
    let counts = ran.backend.count;
    let retries = ran.backend.inner.retries();
    let outcome = match ran.ended {
        Ended::Stopped { point, by } => {
            let by_what = match by {
                StoppedBy::Point => "",
                StoppedBy::Deadline => " by the wall-time limit",
                StoppedBy::File => " by the stop file",
            };
            println!("stopped{by_what} at point {point}, its checkpoint written; wall {wall:.1} s");
            return Ok(config::status(by));
        }
        Ended::Done(outcome) => outcome,
    };
    let states = config.system.states;
    let mut text = format!(
        "populations {:?}\nnorm {:e}\nnorm_drift {:e}\nnorm_bound {:e}\ntbfs {}\nspawns {}\n\
         refusals {}\nevaluations {}\ncoupling_evaluations {}\ncold_retries {}\n\
         rejected_not_converged {}\nrejected_overlap {}\nrejected_energy {}\nrejected_coupling {}\n\
         rejected_norm {}\nwall {wall:.1}\n",
        outcome.populations(states),
        outcome.basis.norm(),
        outcome.norm_drift,
        outcome.norm_bound,
        outcome.basis.tbfs().len(),
        outcome.spawns.len(),
        outcome.refusals.len(),
        counts.total,
        counts.coupling,
        retries,
        outcome.rejections.not_converged,
        outcome.rejections.overlap,
        outcome.rejections.energy,
        outcome.rejections.coupling,
        outcome.rejections.norm,
    );
    if outcome.basis.mode() == Coupling::Crude {
        text += &format!("overlaps {}\n", counts.overlaps);
    }
    for s in &outcome.spawns {
        text += &format!("{}\n", analysis::spawn_line(s));
    }
    text += &format!("selections {}\n", outcome.selections.len());
    for x in &outcome.selections {
        text += &format!(
            "selection t {:e} kept {:?} dropped {:?} probability {:e} separated {:?}\n",
            x.time, x.kept, x.dropped, x.probability, x.separated
        );
    }
    // The run's own columns: a resumed one prunes as its checkpoint says.
    let prunes = ensemble::populations(&dir)?
        .first()
        .is_some_and(|x| x.pruned.is_some());
    if prunes {
        text += &format!(
            "pruned {:e}\nremovals {}\n",
            outcome.pruned,
            outcome.removals.len()
        );
        for r in &outcome.removals {
            text += &format!("{}\n", analysis::removal_line(r));
        }
    }
    fs::write(dir.join(OUTCOME), &text).map_err(|e| format!("{}: {e}", dir.display()))?;
    print!("{text}");
    Ok(0)
}

/// Whether the window leaves sample `index` out, saying so in `dir`. A
/// directory that holds a run already is refused, not left beside the word.
fn rejected(config: &Config, index: u64, settings: &Settings, dir: &Path) -> Result<bool, String> {
    let file = dir.join(REJECTED);
    let _ = fs::remove_file(&file);
    if config.sampling.window.is_none() {
        return Ok(false);
    }
    let start = config.start(index).map_err(|e| e.to_string())?;
    let pyscf = Pyscf::new().map_err(|e| format!("PySCF: {e}"))?;
    let v = spectrum::vertical(&pyscf, &config.problem(), settings, &start.gaussian.centre)
        .map_err(|e| format!("the vertical excitation: {e}"))?;
    let choice = config.choice(index, &v).map_err(|e| e.to_string())?;
    let (gap, f) = v.transitions[config.dynamics.initial_state - 1];
    let text = format!("{choice:?} gap {gap:e} strength {f:e}\n");
    print!("window: {text}");
    if choice == Choice::Accepted {
        return Ok(false);
    }
    if dir.join(POPULATIONS).exists() {
        return Err(format!(
            "{}: holds a run of a sample the window does not take",
            dir.display()
        ));
    }
    fs::create_dir_all(dir)
        .and_then(|()| fs::write(&file, text))
        .map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(true)
}

fn spectrum(args: &[String]) -> Result<(), String> {
    let known = ["--samples=", "--first=", "--threads=", "--broadening="];
    let (path, flags) = flags(args, &known)?;
    let config = Config::load(Path::new(path)).map_err(|e| e.to_string())?;
    let (mut samples, mut first, mut threads, mut broadening) = (0, 0, 2, BROADENING);
    for (flag, value) in flags {
        match flag {
            "--samples" => samples = number(flag, value)?,
            "--first" => first = number(flag, value)?,
            "--threads" => threads = number(flag, value)?,
            _ => broadening = number(flag, value)?,
        }
    }
    if samples == 0 {
        return Err("--samples is needed, 1 or more".into());
    }
    if threads == 0 {
        return Err("--threads 0".into());
    }
    if !(broadening.is_finite() && broadening > 0.0) {
        return Err(format!("--broadening {broadening}: not a positive number"));
    }
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    let text = spectrum::report(&config, &settings, first, samples, broadening)?;
    print!("{text}");
    Ok(())
}

/// The config of `minimum` or `hessian`, PySCF's threads and `--out`.
fn on_a_geometry(args: &[String]) -> Result<(Config, usize, Option<PathBuf>), String> {
    let (path, flags) = flags(args, &["--threads=", "--out="])?;
    let config = Config::load(Path::new(path)).map_err(|e| e.to_string())?;
    let (mut threads, mut out) = (2, None);
    for (flag, value) in flags {
        match flag {
            "--threads" => threads = number(flag, value)?,
            _ => out = value.map(PathBuf::from),
        }
    }
    if threads == 0 {
        return Err("--threads 0".into());
    }
    Ok((config, threads, out))
}

/// Refuses an `out` whose directory is not there, before the work for it.
fn writable(out: &Path) -> Result<(), String> {
    let dir = out.parent().filter(|d| !d.as_os_str().is_empty());
    if dir.is_some_and(|d| !d.is_dir()) || out.is_dir() {
        return Err(format!("{}: no file can be written there", out.display()));
    }
    Ok(())
}

/// `minimum` and `hessian`'s first line.
fn on_state(config: &Config, threads: usize) -> String {
    let s = &config.system;
    format!(
        "state {} of {}, charge {}, SA-{}-CASSCF({},{})/{}, {threads} PySCF threads",
        config.minimum.state,
        s.atoms.concat(),
        s.charge,
        s.states,
        s.nelecas,
        s.ncas,
        s.basis
    )
}

fn stationary(args: &[String]) -> Result<(), String> {
    let (config, threads, out) = on_a_geometry(args)?;
    let start = config.minimum_start().map_err(|e| e.to_string())?;
    let out = out
        .or_else(|| config.system.geometry.clone())
        .ok_or("system.geometry is needed, or --out: the file the minimum is written to")?;
    writable(&out)?;
    let pyscf = Pyscf::new().map_err(|e| format!("PySCF: {e}"))?;
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    let on = on_state(&config, threads);
    let tolerance = Tolerance::default();
    println!("{on}, to {tolerance:?}");
    println!("call, energy (hartree), largest gradient on an atom (hartree/bohr):");
    let began = Instant::now();
    let state = config.minimum.state;
    let each = |n: usize, e: f64, g: f64| println!("{n:>4} {e:>18.10} {g:>10.2e}");
    let problem = config.problem();
    let found = minimum::of_state(&pyscf, &problem, &settings, &start, state, tolerance, each)
        .map_err(|e| e.to_string())?;
    let at = format!(
        "energies {:?} hartree, largest gradient on an atom {:.2e} hartree/bohr",
        found.energies, found.gradient
    );
    let comment = format!("aims minimum: {on}\n{at}\nbohr");
    let text = geometry::write(&config.system.atoms, &found.geometry, &comment);
    fs::write(&out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    println!(
        "from the RHF there: {at}\n{} gradient calls, wall {:.1} s; written to {}",
        found.calls,
        began.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

fn curvature(args: &[String]) -> Result<(), String> {
    let (config, threads, out) = on_a_geometry(args)?;
    let at = config.geometry().map_err(|e| e.to_string())?;
    let out = out.unwrap_or_else(|| config.sampling.hessian.clone());
    writable(&out)?;
    let pyscf = Pyscf::new().map_err(|e| format!("PySCF: {e}"))?;
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    println!(
        "{}, h = {:e} bohr, {} gradient calls",
        on_state(&config, threads),
        hessian::STEP,
        1 + 2 * at.len()
    );
    let began = Instant::now();
    let (problem, state) = (config.problem(), config.minimum.state);
    let made = hessian::of_state(&pyscf, &problem, &settings, &at, state, hessian::STEP)
        .map_err(|e| e.to_string())?;
    print!(
        "wall {:.1} s\n{}",
        began.elapsed().as_secs_f64(),
        made.report()
    );
    let modes = made.save(&out)?;
    println!(
        "{} real modes; written to {}",
        modes.frequencies().len(),
        out.display()
    );
    Ok(())
}

fn many(args: &[String], start: Instant) -> Result<u8, String> {
    let known = [
        &["--samples=", "--first=", "--jobs=", "--cores="],
        &KEYS[..],
    ]
    .concat();
    let (path, flags) = flags(args, &known)?;
    let mut config = Config::load(Path::new(path)).map_err(|e| e.to_string())?;
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let (mut samples, mut first, mut jobs, mut cores) = (None, 0_u64, 1_usize, cores);
    // What each sample's run is given as it is; the limit is what is left of it.
    let mut given: Vec<&str> = vec![];
    for (flag, value) in flags {
        if set(&mut config, flag, value)? {
            if flag != "--wall" {
                given.extend([flag, value.unwrap_or_default()]);
            }
            continue;
        }
        match flag {
            "--samples" => samples = Some(number::<u64>(flag, value)?),
            "--first" => first = number(flag, value)?,
            "--jobs" => jobs = number(flag, value)?,
            _ => cores = number(flag, value)?,
        }
    }
    let config = config.checked().map_err(|e| e.to_string())?;
    let limit = config::deadline(config.output.wall, start)?;
    let samples = samples.ok_or("--samples is needed")?;
    if jobs == 0 || cores < jobs {
        return Err(format!(
            "--jobs {jobs} with --cores {cores}: 1 ≤ jobs ≤ cores"
        ));
    }
    let threads = cores / jobs;
    config.share(threads, jobs).map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    println!(
        "samples {first} to {}, {jobs} at a time, {threads} PySCF threads each, into {}",
        first + samples - 1,
        config.output.dir.display()
    );
    let began = Instant::now();
    let mut queue = first..first + samples;
    let mut running: Vec<(u64, Child, Instant)> = vec![];
    let (mut ok, mut failed, mut skipped, mut outside) = (0, vec![], 0, 0);
    // Stopped by the limit, by the file, and not started by either.
    let (mut stopped, mut filed, mut waiting) = (vec![], vec![], vec![]);
    let mut by_file = false;
    loop {
        while running.len() < jobs {
            let Some(index) = queue.next() else { break };
            let dir = config.run_dir(index);
            if dir.join(OUTCOME).exists() || dir.join(REJECTED).exists() {
                skipped += 1;
                continue;
            }
            let left = limit.map(|l| l.saturating_duration_since(Instant::now()));
            let file = config.output.stop_file.as_ref().is_some_and(|f| f.exists());
            if file || left.is_some_and(|l| l.is_zero()) {
                waiting.push(index);
                by_file |= file;
                continue;
            }
            fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let resume = dir.join(LATEST).exists();
            let log = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join(LOG))
                .map_err(|e| format!("{}: {e}", dir.display()))?;
            let err = log.try_clone().map_err(|e| e.to_string())?;
            let mut command = Command::new(&exe);
            command
                .args(["run", path, "--index", &index.to_string()])
                .args(["--threads", &threads.to_string()])
                .args(resume.then_some("--resume"))
                .args(&given)
                .args(left.iter().flat_map(|l| {
                    let left = l.as_secs_f64().max(1e-3);
                    ["--wall".to_owned(), format!("{left:.3}")]
                }))
                .env("OMP_NUM_THREADS", threads.to_string())
                .stdin(Stdio::null())
                .stdout(log)
                .stderr(err);
            let child = command
                .spawn()
                .map_err(|e| format!("{}: {e}", exe.display()))?;
            println!(
                "sample {index}: {}",
                if resume { "resumed" } else { "started" }
            );
            running.push((index, child, Instant::now()));
        }
        if running.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(500));
        let mut k = 0;
        while k < running.len() {
            let (index, child, since) = &mut running[k];
            match child.try_wait().map_err(|e| e.to_string())? {
                None => k += 1,
                Some(status) => {
                    let wall = since.elapsed().as_secs_f64();
                    if status.success() && config.run_dir(*index).join(REJECTED).exists() {
                        outside += 1;
                        println!("sample {index}: not taken by the window, {wall:.1} s");
                    } else if status.code() == Some(config::AT_LIMIT.into()) {
                        stopped.push(*index);
                        println!("sample {index}: stopped by the wall-time limit, {wall:.1} s");
                    } else if status.code() == Some(config::AT_FILE.into()) {
                        filed.push(*index);
                        println!("sample {index}: stopped by the stop file, {wall:.1} s");
                    } else if status.success() {
                        ok += 1;
                        println!("sample {index}: done in {wall:.1} s");
                    } else {
                        println!(
                            "sample {index}: failed ({status}) after {wall:.1} s, see {}",
                            config.run_dir(*index).join(LOG).display()
                        );
                        failed.push(*index);
                    }
                    running.swap_remove(k);
                }
            }
        }
    }
    println!(
        "{ok} done, {outside} not taken by the window, {skipped} already done, {} failed \
         {failed:?}; wall {:.1} s",
        failed.len(),
        began.elapsed().as_secs_f64()
    );
    let by_file = by_file || !filed.is_empty();
    if by_file || !stopped.is_empty() || !waiting.is_empty() {
        stopped.extend(filed);
        let (what, then, status) = match by_file {
            true => ("stop file", " once the file is gone", config::AT_FILE),
            false => ("wall-time limit", "", config::AT_LIMIT),
        };
        println!(
            "stopped by the {what}: {stopped:?} resumable, {waiting:?} not started; the same \
             command goes on{then}"
        );
        return Ok(status);
    }
    if failed.is_empty() {
        Ok(0)
    } else {
        Err(format!("{} samples failed", failed.len()))
    }
}

/// The run directories `args` name: each one holding a populations file,
/// or else its `sample-*` directories that do, by index.
fn run_dirs(args: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut dirs: Vec<PathBuf> = vec![];
    for a in args {
        let dir = PathBuf::from(a);
        if dir.join(POPULATIONS).exists() {
            dirs.push(dir);
            continue;
        }
        let mut samples: Vec<(u64, PathBuf)> = fs::read_dir(&dir)
            .map_err(|e| format!("{a}: {e}"))?
            .filter_map(Result::ok)
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                let index = name.strip_prefix("sample-")?.parse().ok()?;
                Some((index, e.path()))
            })
            .filter(|(_, p)| p.join(POPULATIONS).exists())
            .collect();
        if samples.is_empty() {
            return Err(format!(
                "{a}: no {POPULATIONS}, and no sample-* directory with one"
            ));
        }
        samples.sort();
        dirs.extend(samples.into_iter().map(|(_, p)| p));
    }
    Ok(dirs)
}

fn analyze(args: &[String]) -> Result<(), String> {
    let (path, dirs) = args
        .split_first()
        .ok_or_else(|| format!("no config file\n{USAGE}"))?;
    let config = Config::load(Path::new(path)).map_err(|e| e.to_string())?;
    let dirs = if dirs.is_empty() {
        run_dirs(&[config.output.dir.display().to_string()])?
    } else {
        run_dirs(dirs)?
    };
    print!("{}", analysis::report(&config, &dirs)?);
    Ok(())
}

fn mean(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(format!("no run directory\n{USAGE}"));
    }
    let dirs = run_dirs(args)?;
    let rows = ensemble::average(&dirs)?;
    let states = rows.first().map_or(0, |r| r.mean.len());
    print!("# {} runs; t runs", dirs.len());
    for s in 0..states {
        print!(" mean[S{s}] error[S{s}]");
    }
    let prunes = rows.iter().any(|r| r.pruned.is_some());
    if prunes {
        print!(" norm pruned");
    }
    println!();
    for r in &rows {
        print!("{:e} {}", r.t, r.runs);
        for (m, e) in r.mean.iter().zip(&r.error) {
            print!(" {m:.6} {e:.6}");
        }
        if prunes {
            print!(" {:.6} {:.6e}", r.norm, r.pruned.unwrap_or(0.0));
        }
        println!();
    }
    Ok(())
}
