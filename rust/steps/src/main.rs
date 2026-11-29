//! `free-breakfast <config.toml>`: read the config, run it through the
//! steps ([`fb_steps::run`]: setup, budget mode, execute mode), and write
//! the run's record and products ([`fb_steps::Run::write`]). `calculation`
//! picks the steps and the products ([`fb_steps::Calculation`]). `main` is
//! the one place an error is logged, and the process exits with its kind's
//! code (`docs/diagnostics.md`, "The one boundary").
//!
//! ```sh
//! cargo run -p fb-steps --release --bin free-breakfast -- examples/rhf.toml
//! cargo run -p fb-steps --release --bin free-breakfast -- steps/examples/gly10.toml --budget-only
//! ```
//!
//! `--output DIR` (default `fbf_output`, relative to the working
//! directory) is where the run's record, `budget.txt` (the table printed
//! here) and `timing.json`, and, unless `--budget-only`, its products go.
//!
//! `--budget-only` stops after budget mode with no device touched: the
//! dimensions setup counted and the table of what the plan would allocate.
//! Every length is a count, so it is exact but for each solver call's work
//! buffer, which needs a live handle to query and is reported as zero.
//!
//! That is the whole command line: every option of a calculation is a key
//! of the config (`[resources] devices` and `host_task_threads`, `[eri]
//! mem_per_gpu` in bytes, `[scf] stage_sync`, ...), so the config is the
//! full record of a run. Any other argument, a second path or an unknown
//! flag, is refused with the usage line (`InvalidConfig`).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use fb_core::error_handling::{Error, Status};
use fb_core::log::{self, LogLevel};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, EriStep, LocalizationStep, ScfStep, run};

/// The command line: the config, the output directory and `--budget-only`, the dry budget's flag.
#[derive(Default)]
struct Args {
    path: String,
    output: Option<PathBuf>,
    budget_only: bool,
}

fn args() -> Option<Args> {
    let mut out = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--budget-only" => out.budget_only = true,
            "--output" => out.output = Some(it.next()?.into()),
            _ if arg.starts_with("--") => return None,
            _ if out.path.is_empty() => out.path = arg,
            _ => return None,
        }
    }
    (!out.path.is_empty()).then_some(out)
}

/// The usage line, an `InvalidConfig` refusal.
const USAGE: &str = "usage: free-breakfast <config.toml> [--output DIR] [--budget-only]";

/// The run of the command line's config, its record and products written.
fn go() -> Status {
    let args = args().ok_or_else(|| Error::config(USAGE))?;
    let config = Config::read(Path::new(&args.path))?;
    let backing = if args.budget_only {
        Backing::Dry
    } else {
        Backing::Real
    };
    let (has_eri, has_scf) = (config.eri.is_some(), config.scf.is_some());
    let has_localization = config.localization.is_some();
    let run = run(config, backing)?;
    let output = args.output.unwrap_or_else(|| PathBuf::from("fbf_output"));
    run.write(&output)?;
    println!("wrote {}", output.display());
    let shared = run.plan.bus().shared();
    let dims = &shared.dims;
    println!(
        "{} AOs, {} shells, {} shell pairs, {} pair columns; {} aux functions, {} aux shells, \
         {} aux primitives; {} GPUs",
        dims.n_ao,
        dims.eri.n_shell,
        dims.eri.n_shell_pair,
        dims.eri.n_col,
        dims.eri.n_aux,
        dims.eri.n_aux_shell,
        dims.eri.n_aux_prim,
        shared.num_gpus()
    );
    for (step, reads) in run.plan.edges() {
        println!("{step} reads [{}]", reads.join(", "));
    }
    println!("{}", run.table);
    if args.budget_only {
        return Ok(());
    }
    println!(
        "setup {:.3?}, budget mode {:.3?}, execute mode {:.3?}",
        run.setup, run.budget, run.execute
    );
    for step in &run.steps {
        println!(
            "  {:<17} began {:>10.3?}  ended {:>10.3?}  run {:>10.3?}  wrapper sync {:>10.3?}",
            step.name, step.began, step.ended, step.run, step.sync
        );
    }
    if has_eri {
        let eri = run.plan.output(EriStep);
        println!(
            "eri: B is {} aux x {} pair columns on the host, built in {} pair batches of at \
             most {} columns; J/K passes in aux batches of {}",
            eri.n_aux(),
            eri.n_col(),
            eri.batches(),
            eri.width(),
            eri.jk_width()
        );
    }
    if has_scf {
        let scf = run.plan.output(ScfStep);
        println!(
            "scf: E = {:.12} Eh in {} iterations, |e| = {:.3e}; the guess's factor of rank {} \
             of {} AOs",
            scf.energy(),
            scf.iterations(),
            scf.residual(),
            scf.guess_rank(),
            run.plan.bus().shared().dims.n_ao
        );
        let meter = scf.meter();
        let builds = u32::try_from(scf.iterations().max(1)).unwrap_or(u32::MAX);
        println!(
            "scf: the loop took {:.3?}, {:.3?} per iteration; {} stream syncs, {:.3?} blocked \
             in them",
            meter.wall,
            meter.wall / builds,
            meter.syncs,
            meter.blocked
        );
        if let Some(stages) = meter.stages {
            // `[scf] stage_sync`: each stage's mean over the turns, and
            // the converged orbitals', once a loop.
            let turn: Vec<String> = stages
                .each()
                .iter()
                .filter(|(name, _)| *name != "publish")
                .map(|(name, time)| format!("{name} {:.3?}", *time / builds))
                .collect();
            println!(
                "scf: the turn by stage, the mean of {builds}: {}; publish {:.3?}, once",
                turn.join(", "),
                stages.publish
            );
        }
    }
    if has_localization {
        let local = run.plan.output(LocalizationStep);
        println!(
            "localization: L = {:.12} from {:.12} in {} sweeps",
            local.functional_after(),
            local.functional_before(),
            local.sweeps()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    // The logger and its panic hook: a panic is a critical line before the
    // release abort.
    log::init();
    let status = go();
    if let Err(error) = &status {
        log::log_at(LogLevel::Error, error.origin, format_args!("{error}"));
    }
    log::flush();
    println!(
        "completed: {} errors, {} warnings",
        log::error_count(),
        log::warning_count()
    );
    match status {
        Ok(()) => ExitCode::SUCCESS,
        // The codes are 1 to 8.
        Err(error) => ExitCode::from(error.kind.exit_code() as u8),
    }
}
