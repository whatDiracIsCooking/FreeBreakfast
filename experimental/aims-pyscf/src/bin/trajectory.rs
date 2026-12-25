//! One TBF on one adiabatic state of ethylene, SA-2-CASSCF(2,2)/6-31G*, or of
//! a config file's molecule, by velocity Verlet, each step warm from the last
//! (README, "One TBF").
//!
//! ```text
//! cargo run --release --locked --bin trajectory -- [--state 1] [--dt 10]
//!     [--steps 20] [--kinetic 0.01] [--seed 5189] [--threads 2]
//!     [--geometry <file>] [--width <symbol>=<alpha>]...
//!     [--system <config>] [--index I] [--pi 0,1]
//! ```
//!
//! The geometry is `hessian::ethylene_s0()` unless `--geometry` names a file
//! of 18 numbers, bohr, in `ethylene::geometry()`'s atom order; the masses
//! are `hessian::masses`'; the widths are `fb_aims::initial::Widths`'
//! table, an element's overridden by `--width`. The momentum is
//! `trajectory::momentum`'s, seeded, at `--kinetic` hartree. Per step it
//! prints the potential, kinetic and total energy, the CASSCF iterations,
//! the wall time and the smaller overlap diagonal; then the run's summary,
//! with a cold call at the last geometry for its iteration count.
//!
//! `--system` takes the molecule from an `aims` config's `[system]` (README, "A
//! second molecule"): the geometry is its `geometry` file's, the state and the
//! widths its `[dynamics]`', each under its own flag still. `--index I` starts
//! from sample `I` of its `[sampling]` instead, position and momentum, with the
//! Hessian file's masses (`--kinetic` and `--seed` then say nothing): the path of `aims run` up to its first child.
//! `--pi A,B` prints a step's least share of an active orbital in atoms A and B's π
//! p functions, the most beside it (`Pyscf::pi_share`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use fb_aims::electronic::{Electronic, Want};
use fb_aims::gaussian::Gaussian;
use fb_aims::initial::Widths;
use fb_aims_pyscf::config::Config;
use fb_aims_pyscf::electronic::SaCasscf;
use fb_aims_pyscf::trajectory::{advance, begin, momentum, per_coordinate};
use fb_aims_pyscf::{Converged, Pyscf, Settings, ethylene, hessian};

struct Args {
    state: Option<usize>,
    dt: f64,
    steps: usize,
    kinetic: f64,
    seed: u64,
    threads: usize,
    geometry: Option<String>,
    widths: Vec<(String, f64)>,
    system: Option<PathBuf>,
    index: Option<u64>,
    pi: Vec<usize>,
}

const USAGE: &str = "usage: trajectory [--state N] [--dt T] [--steps N] [--kinetic K] \
                     [--seed S] [--threads N] [--geometry FILE] [--width SYMBOL=ALPHA]... \
                     [--system CONFIG] [--index I] [--pi A,B]";

fn parse() -> Result<Args, String> {
    let mut args = Args {
        state: None,
        dt: 10.0,
        steps: 20,
        kinetic: 0.01,
        seed: 5189,
        threads: 2,
        geometry: None,
        widths: Vec::new(),
        system: None,
        index: None,
        pi: Vec::new(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let bad = |e: &dyn std::fmt::Display| format!("{flag} {value}: {e}");
        match flag.as_str() {
            "--state" => args.state = Some(value.parse().map_err(|e| bad(&e))?),
            "--dt" => args.dt = value.parse().map_err(|e| bad(&e))?,
            "--steps" => args.steps = value.parse().map_err(|e| bad(&e))?,
            "--kinetic" => args.kinetic = value.parse().map_err(|e| bad(&e))?,
            "--seed" => args.seed = value.parse().map_err(|e| bad(&e))?,
            "--threads" => args.threads = value.parse().map_err(|e| bad(&e))?,
            "--geometry" => args.geometry = Some(value),
            "--width" => {
                let (symbol, alpha) = value.split_once('=').ok_or_else(|| bad(&"not S=A"))?;
                let alpha: f64 = alpha.parse().map_err(|e| bad(&e))?;
                if !(alpha.is_finite() && alpha > 0.0) {
                    return Err(bad(&"not positive"));
                }
                args.widths.push((symbol.to_owned(), alpha));
            }
            "--system" => args.system = Some(PathBuf::from(value)),
            "--index" => args.index = Some(value.parse().map_err(|e| bad(&e))?),
            "--pi" => {
                args.pi = (value.split(',').map(str::parse))
                    .collect::<Result<_, _>>()
                    .map_err(|e| bad(&e))?;
            }
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    if args.threads == 0 || !(args.dt.is_finite() && args.dt > 0.0) || args.kinetic < 0.0 {
        return Err("threads and dt must be positive, kinetic not negative".to_owned());
    }
    if args.index.is_some() && (args.system.is_none() || args.geometry.is_some()) {
        return Err("--index is a sample of --system's file, and no --geometry's".to_owned());
    }
    Ok(args)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("trajectory: {err}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("trajectory: {err}");
            ExitCode::FAILURE
        }
    }
}

fn geometry(path: &str, atoms: usize) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let x = std::fs::read_to_string(path)?
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    let expected = 3 * atoms;
    if x.len() != expected {
        return Err(format!("{path}: {} numbers, not {expected}", x.len()).into());
    }
    Ok(x)
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let config = args.system.as_deref().map(Config::load).transpose()?;
    let problem = config
        .as_ref()
        .map_or_else(ethylene::problem, Config::problem);
    let atoms = problem.symbols.len();
    let in_file = config.as_ref().map(|c| c.dynamics.initial_state);
    let state = args.state.or(in_file).unwrap_or(1);
    if state >= problem.nstates || args.pi.iter().any(|&a| a >= atoms) {
        let of = format!("{} states, {atoms} atoms", problem.nstates);
        return Err(format!("--state {state}, --pi {:?}: not of {of}", args.pi).into());
    }
    // A sample, or a geometry the seeded momentum is given at.
    let sample = match (&config, args.index) {
        (Some(c), Some(index)) => Some(c.start(index)?),
        _ => None,
    };
    let x0 = match (&args.geometry, &sample, &config) {
        (Some(path), ..) => geometry(path, atoms)?,
        (_, Some(s), _) => s.gaussian.centre.clone(),
        (.., Some(c)) => c.geometry()?,
        _ => hessian::ethylene_s0(),
    };
    let mut widths = Widths::default();
    let in_file = config.iter().flat_map(|c| &c.dynamics.widths);
    for (symbol, alpha) in in_file.chain(args.widths.iter().map(|(s, a)| (s, a))) {
        widths.set(symbol, *alpha);
    }
    let widths = widths.per_coordinate(&problem.symbols)?;
    let pyscf = Pyscf::new()?;
    let (masses, p0, start) = match sample {
        Some(s) => {
            let index = args.index.unwrap_or_default();
            (s.masses, s.gaussian.momentum, format!("sample {index}"))
        }
        None => {
            let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols)?);
            let p0 = momentum(&masses, args.kinetic, args.seed);
            let start = format!("kinetic {} hartree (seed {})", args.kinetic, args.seed);
            (masses, p0, start)
        }
    };
    let settings = Settings {
        threads: args.threads,
        ..Settings::default()
    };
    let name = match &args.system {
        Some(path) => format!("{}, {}", path.display(), problem.level()),
        None => "ethylene SA-2-CASSCF(2,2)/6-31G*".to_owned(),
    };
    // The same interpreter; the backend takes the first.
    let (at, shares) = (problem.clone(), Pyscf::new()?);
    let share = |point: &Converged| -> Result<Option<(f64, f64)>, fb_aims_pyscf::Error> {
        let asked = !args.pi.is_empty();
        asked
            .then(|| shares.pi_share(&at, point, &args.pi))
            .transpose()
    };
    let mut backend = SaCasscf::new(pyscf, problem, settings);
    println!(
        "{name}, state {state}, dt {} a.u., {} steps, {start}, {} PySCF threads",
        args.dt, args.steps, args.threads
    );
    println!(
        "{:>5} {:>8} {:>18} {:>12} {:>18} {:>11} {:>4} {:>7} {:>9}{}",
        "step",
        "t",
        "potential",
        "kinetic",
        "total",
        "total-E0",
        "it",
        "wall",
        "min U_JJ",
        if args.pi.is_empty() {
            ""
        } else {
            "  pi least   most"
        }
    );
    let began = Instant::now();
    let gaussian = Gaussian::new(x0, p0, 0.0, widths);
    let (mut tbf, first) = begin(&mut backend, gaussian, state, &masses)?;
    let e0 = first.total();
    let print = |n: usize, r: &fb_aims_pyscf::trajectory::Record, pi: Option<(f64, f64)>| {
        let pi = pi.map_or(String::new(), |(a, b)| format!(" {a:>9.4} {b:>6.4}"));
        let u = r.overlap.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "{n:>5} {:>8.1} {:>18.10} {:>12.4e} {:>18.10} {:>11.3e} {:>4} {:>7.2} {:>9.6}{pi}",
            n as f64 * args.dt,
            r.potential,
            r.kinetic,
            r.total(),
            r.total() - e0,
            r.iterations,
            r.wall.as_secs_f64(),
            u
        );
    };
    let at_start = share(tbf.carried())?;
    print(0, &first, at_start);
    let mut least = at_start.map(|(a, _)| a);
    let (mut excursion, mut iterations, mut wall) = (0.0_f64, 0, 0.0);
    let mut smallest = f64::INFINITY;
    let mut last = first.clone();
    for n in 1..=args.steps {
        let r = advance(&mut backend, &mut tbf, args.dt)?;
        let pi = share(tbf.carried())?;
        print(n, &r, pi);
        least = least.zip(pi).map(|(a, (b, _))| a.min(b));
        excursion = excursion.max((r.total() - e0).abs());
        iterations += r.iterations;
        wall += r.wall.as_secs_f64();
        smallest = r.overlap.iter().copied().fold(smallest, f64::min);
        last = r;
    }
    let want = Want::default();
    backend.evaluate(&tbf.gaussian().centre, &want, None)?;
    let cold_last = backend.iterations().expect("a point was returned");
    let steps = args.steps.max(1) as f64;
    println!(
        "drift (last − first total): {:.3e} hartree",
        last.total() - e0
    );
    println!("largest |total − E0|: {excursion:.3e} hartree");
    println!(
        "iterations: cold {} at the start and {cold_last} at the last geometry; warm mean {:.2}",
        first.iterations,
        iterations as f64 / steps
    );
    println!("smallest overlap diagonal: {smallest:.6}");
    if let Some(least) = least {
        println!("least pi share of an active orbital: {least:.4}");
    }
    println!(
        "warm starts stalled and retried cold: {}",
        backend.retries()
    );
    println!(
        "wall: {:.1} s in all, {:.2} s per step, the cold start {:.2} s",
        began.elapsed().as_secs_f64(),
        wall / steps,
        first.wall.as_secs_f64()
    );
    Ok(())
}
