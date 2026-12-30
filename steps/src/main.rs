//! `fbf <config.toml>`: read the config, run it through the
//! steps ([`fb_steps::run`]: setup, budget mode, execute mode), and write
//! the run's record ([`fb_steps::Run::write`]; each step writes its own
//! files at its end), then print what
//! each step says ([`fb_steps::Run::report`]). The config's tables are
//! the request: they pick the steps and the products ([`fb_steps::plan`],
//! `docs/step_files.md`, "Config"). `main` is
//! the one place an error is logged, and the process exits with its kind's
//! code (`docs/diagnostics.md`, "The one boundary").
//!
//! ```sh
//! cargo run -p fb-steps --release --bin fbf -- examples/rhf.toml
//! cargo run -p fb-steps --release --bin fbf -- steps/examples/gly10.toml --budget-only
//! ```
//!
//! The run writes into the config's `output` directory (default
//! `fbf_output`, relative to the config's directory), which must not
//! exist: `budget.txt` (the table printed here) and copies of the config
//! and the xyz file once budget mode is done, a step's files at its own
//! end, then `timing.json`, `budget.txt` again with the execute's heap
//! growth, and the rest of the products after execute mode. There is no command-line override. Each step's line of times
//! says whether it `ran` or `loaded` its files ([`fb_steps::Run::loaded`]).
//!
//! `--budget-only` stops after budget mode, with no buffer allocated,
//! nothing run and nothing written to disk, so it can be repeated against
//! the same config: the dimensions setup counted and the table of what the plan
//! would allocate. Every length is a count. Where the runtime sees a card it
//! reads the cards `[resources] devices` names as a run does
//! ([`Backing::DryOnCards`]): their handles made, each defaulted device cap and
//! each solver call's work buffer read, so the table is the run's. With no
//! card visible it reads none ([`Backing::Dry`]): a defaulted device cap is
//! `none` and a work buffer zero. The table's `cards:` line says which.
//!
//! That is the whole command line: every option of a run is a key
//! of the config (`[resources] devices` and `host_task_threads`, `[eri]
//! mem_per_gpu` in bytes, `sync_stages`, ...), so the config is the
//! full record of a run, its verbosity included (`log_level`, set as the
//! config is read, before setup). Any other argument, a second path or an
//! unknown flag, is refused with the usage line (`InvalidConfig`).
//!
//! The binary installs the allocation record ([`AllocationRecord`]) to
//! measure alone, report-only: no step past its 1 MiB threshold fails, as
//! one does in the test tiers, and the execute's peak growth of Rust's heap
//! is `budget.txt`'s "heap, unbudgeted" row (`docs/memory.md`, "The
//! budget").

#![forbid(unsafe_code)]

use std::path::Path;
use std::process::ExitCode;

use fb_core::error_handling::{Error, Status};
use fb_core::log::{self, LogLevel};
use fb_core_gpu::budget::{AllocationRecord, Backing};
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, run};

/// The allocation record, report-only ([`AllocationRecord::report_only`]):
/// the execute's heap growth for the table, no step failed on it.
#[global_allocator]
static RECORD: AllocationRecord = AllocationRecord;

/// The command line: the config and `--budget-only`, the dry budget's flag.
#[derive(Default)]
struct Args {
    path: String,
    budget_only: bool,
}

fn args() -> Option<Args> {
    let mut out = Args::default();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--budget-only" => out.budget_only = true,
            _ if arg.starts_with("--") => return None,
            _ if out.path.is_empty() => out.path = arg,
            _ => return None,
        }
    }
    (!out.path.is_empty()).then_some(out)
}

/// The usage line, an `InvalidConfig` refusal.
const USAGE: &str = "usage: fbf <config.toml> [--budget-only]";

/// The run of the command line's config, its record and products written.
#[expect(
    clippy::print_stdout,
    clippy::use_debug,
    reason = "the binary's own summary on stdout, a Duration printed by its only form"
)]
fn go() -> Status {
    let args = args().ok_or_else(|| Error::config(USAGE))?;
    let config = Config::read(Path::new(&args.path))?;
    // The config's level, before setup and any step.
    log::set_level(config.log_level);
    let backing = if args.budget_only {
        // A dry budget: on the cards where the runtime sees one.
        if fb_core_gpu::device::device_count().is_ok_and(|n| n > 0) {
            Backing::DryOnCards
        } else {
            Backing::Dry
        }
    } else {
        Backing::Real
    };
    let run = run(config, backing)?;
    run.write()?;
    // The run's buffered lines first, so the summary follows them on
    // stdout rather than landing among them.
    log::flush();
    if let Some(output) = run.plan.bus().shared().config.output.as_ref()
        && !args.budget_only
    {
        println!("wrote {}", output.display());
    }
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
        let how = if run.loaded(step.name) {
            "loaded"
        } else {
            "ran"
        };
        println!(
            "  {:<17} {how:<6} began {:>10.3?}  ended {:>10.3?}  run {:>10.3?}  write {:>10.3?}  wrapper sync {:>10.3?}",
            step.name, step.began, step.ended, step.run, step.write, step.sync
        );
    }
    for line in run.report() {
        println!("{line}");
    }
    Ok(())
}

#[expect(clippy::print_stdout, reason = "the binary's own summary on stdout")]
fn main() -> ExitCode {
    // The logger and its panic hook: a panic is a critical line before the
    // release abort.
    log::init();
    // Measure the heap, never fail a step on it.
    AllocationRecord::report_only();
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
        Err(error) => ExitCode::from(u8::try_from(error.kind.exit_code()).unwrap_or(1)),
    }
}
