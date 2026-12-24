//! Spawning on ethylene, SA-2-CASSCF(2,2)/6-31G*: one TBF on S1 from
//! `spawning::beside_seam`, run by `fb_aims::run::start`, its elements at
//! the centroid or the TBFs' centres (README, "Spawning on ethylene").
//!
//! ```text
//! cargo run --release --locked --bin spawn -- [--dt 10] [--time 100]
//!     [--mode vector] [--direction coupling] [--elements centroid] [--threads 2]
//!     [--out spawn-run] [--every 10] [--resume] [--refine-levels 3] [--refine-energy 1]
//!     [--refine-least 0] [--refine-coupling 0] [--selection none]
//!     [--selection-epsilon 1e-4] [--seed 5191] [--substeps 1]
//!     [--no-repeated]
//! ```
//!
//! `--mode` is `vector` or `overlap`, `--direction` `coupling`,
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

use fb_aims::basis::{Coupling, Elements};
use fb_aims::gaussian::Gaussian;
use fb_aims::initial::Widths;
use fb_aims::refine::Refine;
use fb_aims::run::{self, Counted, Ended, Files};
use fb_aims::selection::Selection;
use fb_aims::spawn::{Direction, Spawning};
use fb_aims_pyscf::electronic::SaCasscf;
use fb_aims_pyscf::spawning::{self, STATES};
use fb_aims_pyscf::trajectory::per_coordinate;
use fb_aims_pyscf::{Pyscf, Settings, ethylene, hessian};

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
}

const USAGE: &str = "usage: spawn [--dt T] [--time T] [--mode vector|overlap] \
    [--direction coupling|gradient-difference|momentum] [--elements centroid|centres] \
    [--threads N] [--out DIR] [--every N] [--resume] [--refine-levels N] [--refine-energy F] [--refine-least K] \
    [--refine-coupling K] [--selection none|energy|decoherence] [--selection-epsilon E] \
    [--seed S] [--substeps N] [--no-repeated]";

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
    };
    let (mut selection, mut epsilon, mut seed) =
        ("none".to_owned(), spawning::SELECTION_EPSILON, 5191);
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
            "--seed" => seed = value.parse().map_err(|e| bad(&e))?,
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
        spawning::selection(&selection, epsilon, seed, 0).map_err(|e| format!("--{e}"))?;
    Ok(args)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("spawn: {err}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match go(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("spawn: {err}");
            ExitCode::FAILURE
        }
    }
}

fn go(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let problem = ethylene::problem();
    let pyscf = Pyscf::new()?;
    let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols)?);
    let widths = Widths::default().per_coordinate(&problem.symbols)?;
    let settings = spawning::settings(args.dt, args.time, args.mode, args.direction);
    let settings = run::Settings {
        elements: args.elements,
        refine: args.refine,
        selection: args.selection,
        substeps: args.substeps,
        spawning: Spawning {
            repeated: !args.no_repeated,
            ..settings.spawning
        },
        ..settings
    };
    let backend = SaCasscf::new(
        pyscf,
        problem,
        Settings {
            threads: args.threads,
            ..Settings::default()
        },
    );
    let mut counted = Counted::new(backend);
    let files = Files {
        dir: args.out.clone(),
        every: args.every,
        stop: None,
    };
    println!(
        "ethylene SA-2-CASSCF(2,2)/6-31G*, one TBF on S1 beside the seam (twist {}°, \
         pyramidalisation {}°, at {} and {} °/a.u.), mode {:?}, direction {:?}, elements {:?}, \
         dt {} a.u. to t = {}, refinement {:?}, selection {:?}, {} amplitude substeps, \
         repeated spawning {}, {} PySCF threads, into {}",
        spawning::TWIST,
        spawning::PYRAMIDALISATION,
        spawning::TWIST_RATE,
        spawning::PYRAMIDALISATION_RATE,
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
    let began = Instant::now();
    let ended = if args.resume {
        let (ended, resumed) = run::resume(&mut counted, &files)?;
        println!("resumed from {}", resumed.from.display());
        if let Some(refused) = resumed.refused {
            println!("  the latest was refused: {refused}");
        }
        ended
    } else {
        let (x0, p0) = spawning::beside_seam(&masses);
        let gaussian = Gaussian::new(x0, p0, 0.0, widths);
        let basis = spawning::basis(&mut counted, gaussian, 1, &masses, &settings)?;
        run::start(&mut counted, basis, STATES, &settings, &files)?
    };
    let Ended::Done(outcome) = ended else {
        return Err("the run stopped before its readout".into());
    };
    let wall = began.elapsed().as_secs_f64();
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
        outcome.populations(STATES)
    );
    println!(
        "largest centroid |d| {:.3e}; smallest eigenvalue of S {:.3e}",
        record.largest_coupling, record.smallest_eigenvalue
    );
    println!(
        "evaluations: {} ({} with a coupling); warm starts retried cold: {}",
        counted.count.total,
        counted.count.coupling,
        counted.inner.retries()
    );
    let r = outcome.rejections;
    println!(
        "substeps refused: {} not converged, {} by an overlap, {} by the energy, {} by a \
         coupling region opening",
        r.not_converged, r.overlap, r.energy, r.coupling
    );
    println!("wall: {wall:.1} s, {:.2} s per step", wall / steps);
    Ok(())
}
