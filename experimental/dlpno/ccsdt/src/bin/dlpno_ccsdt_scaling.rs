//! The alkane scaling (#6257): all-trans propane, n-butane, n-octane and
//! n-dodecane at the defaults, one process each. Propane has a canonical
//! DF-CCSDT golden and its energy is the end-to-end test's; butane and octane
//! are mp2's committed molecules; dodecane's geometry is read from the
//! directory mp2's `reference/alkanes.py` writes, by default
//! `.temp/dlpno-alkanes` under the worktree root.
//!
//! `run` appends a JSON line to `--rows` as each stage and each residual
//! ends, so that a run that is killed leaves what it had. `--count` stops
//! after the triples are counted, with no block held. `table` prints the
//! README's tables, markdown, from the finished runs. From
//! `experimental/dlpno/ccsdt`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_ccsdt_scaling -- run octane --rows FILE
//!     [--dir DIR] [--blocks BYTES] [--history BYTES] [--count]
//! cargo run --release --locked --bin dlpno_ccsdt_scaling -- table --rows FILE
//! ```

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy as ccsd;
use fb_dlpno_ccsdt::energy::{
    Energy, IterationTimings, Limits, Progress, Storage, TERMS, TripleEnergy, correlate_watched,
};
use fb_dlpno_ccsdt::goldens;
use fb_dlpno_ccsdt::store::available_memory;
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use fb_dlpno_mp2::energy::orbitals;
use fb_dlpno_mp2::molecules::{self, TestMolecule};
use serde_json::{Value, json};

/// (name, carbons).
const ALKANES: [(&str, usize); 4] = [
    ("propane", 3),
    ("butane", 4),
    ("octane", 8),
    ("dodecane", 12),
];

struct Args {
    /// The molecule to run; `None` prints the tables.
    molecule: Option<String>,
    rows: PathBuf,
    dir: PathBuf,
    limits: Limits,
    count: bool,
}

fn args() -> Option<Args> {
    let mut given = std::env::args().skip(1);
    let molecule = match given.next()?.as_str() {
        "run" => Some(given.next()?),
        "table" => None,
        _ => return None,
    };
    let mut out = Args {
        molecule,
        rows: PathBuf::new(),
        dir: Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.temp/dlpno-alkanes"),
        limits: Limits::default(),
        count: false,
    };
    while let Some(flag) = given.next() {
        match flag.as_str() {
            "--rows" => out.rows = PathBuf::from(given.next()?),
            "--dir" => out.dir = PathBuf::from(given.next()?),
            "--blocks" => out.limits.blocks = Some(given.next()?.parse().ok()?),
            "--history" => out.limits.history = Some(given.next()?.parse().ok()?),
            "--count" => {
                out.count = true;
                out.limits.blocks = Some(0);
            }
            _ => return None,
        }
    }
    (!out.rows.as_os_str().is_empty()).then_some(out)
}

fn main() -> ExitCode {
    let Some(args) = args() else {
        eprintln!(
            "usage: dlpno_ccsdt_scaling run <molecule> --rows <file> [--dir <alkanes dir>] \
             [--blocks <bytes>] [--history <bytes>] [--count]\n       \
             dlpno_ccsdt_scaling table --rows <file>"
        );
        return ExitCode::FAILURE;
    };
    let done = match &args.molecule {
        Some(name) => run(name, &args),
        None => table(&args.rows),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_ccsdt_scaling: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The lines of one molecule's run.
struct Rows<'a> {
    file: std::fs::File,
    molecule: &'a str,
    begun: Instant,
}

impl Rows<'_> {
    /// Appends `value`, an object, under `stage`, with the time since the
    /// start and the memory left. A line that cannot be written stops the
    /// run: without it the run is for nothing.
    fn add(&mut self, stage: &str, mut value: Value) {
        value["molecule"] = self.molecule.into();
        value["stage"] = stage.into();
        value["since_start"] = seconds(self.begun.elapsed()).into();
        value["available"] = available_memory().into();
        let written = writeln!(self.file, "{value}").and_then(|()| self.file.sync_data());
        if let Err(e) = written {
            eprintln!("dlpno_ccsdt_scaling: cannot write a row: {e}");
            std::process::exit(1);
        }
    }
}

fn seconds(x: Duration) -> f64 {
    x.as_secs_f64()
}

/// The most memory this process had, bytes: `VmHWM`.
fn peak() -> usize {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = text.lines().find_map(|line| line.strip_prefix("VmHWM:"));
    let kib = line.and_then(|x| x.split_whitespace().next()?.parse::<usize>().ok());
    1024 * kib.unwrap_or(0)
}

fn load(name: &str, dir: &Path) -> Result<TestMolecule> {
    if name == "dodecane" {
        return molecules::load_in(dir, name).map_err(|e| {
            Error::config(format!(
                "{name}: {e} (write it with ../mp2/reference/alkanes.py, or pass --dir)"
            ))
        });
    }
    goldens::molecule(name)
}

fn of_ccsd(e: &ccsd::Energy) -> Value {
    let s = &e.storage;
    json!({
        "e_ccsd": e.correlation(),
        "scf": seconds(e.timings.scf),
        "seconds": seconds(e.timings.total()),
        "pairs": [e.count(true), e.count(false), e.pairs_dropped, e.pairs_prescreened],
        "bytes": s.half + s.pao_pairs + s.lmo_pairs + s.blocks + s.metrics + s.overlaps + s.doubles,
    })
}

fn of_triples(kept: &[TripleEnergy], dropped: usize) -> Value {
    let mean = |x: &dyn Fn(&TripleEnergy) -> usize, of: Option<bool>| {
        let which = kept.iter().filter(|t| of.is_none_or(|s| s == t.strong));
        let x: Vec<usize> = which.map(x).collect();
        x.iter().sum::<usize>() as f64 / x.len().max(1) as f64
    };
    json!({
        "listed": kept.len() + dropped,
        "dropped": dropped,
        "strong": kept.iter().filter(|t| t.strong).count(),
        "weak": kept.iter().filter(|t| !t.strong).count(),
        "empty": kept.iter().filter(|t| t.tnos == 0).count(),
        "tnos_strong": mean(&|t| t.tnos, Some(true)),
        "tnos_weak": mean(&|t| t.tnos, Some(false)),
        "paos": mean(&|t| t.paos, None),
        "aux": mean(&|t| t.aux, None),
    })
}

fn of_storage(s: &Storage) -> Value {
    json!({
        "held": s.held,
        "rebuilt": s.rebuilt,
        "blocks": s.blocks,
        "wanted": s.blocks_wanted,
        "blocks_peak": s.blocks_peak,
        "t3": s.t3,
        "vectors": s.vectors,
        "history": s.history,
    })
}

fn of_steps(t: &IterationTimings) -> Value {
    let terms = TERMS.iter().zip(&t.terms);
    let terms = terms.map(|(name, x)| ((*name).to_owned(), seconds(*x).into()));
    json!({
        "singles_doubles": seconds(t.singles_doubles),
        "pairs": seconds(t.pairs),
        "intermediates": seconds(t.intermediates),
        "triples": seconds(t.triples),
        "update": seconds(t.update),
        "terms": Value::Object(terms.collect()),
    })
}

fn of_energy(e: &Energy, nao: i64) -> Value {
    let cores = std::thread::available_parallelism().map_or(0, std::num::NonZero::get);
    json!({
        "cores": cores,
        "threads": rayon::current_num_threads(),
        "nao": nao,
        "energy": e.correlation(),
        "parts": [
            e.e_strong, e.e_weak, e.delta_e_pno, e.delta_e_crude, e.delta_e_dip,
            e.delta_e_tno, e.delta_e_screened,
        ],
        "e_t0": e.e_t0,
        "ccsd": of_ccsd(&e.ccsd),
        "triples": of_triples(&e.triples, e.triples_dropped),
        "storage": of_storage(&e.storage),
        "updates": e.iterations,
        "residual": e.residual,
        "t0": seconds(e.timings.t0),
        "blocks": seconds(e.timings.blocks),
        "iterations": seconds(e.timings.iterations),
        "steps": of_steps(&e.timings.steps),
        "peak": peak(),
    })
}

fn run(name: &str, args: &Args) -> Result<()> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.rows);
    let mut rows = Rows {
        file: file.map_err(|e| Error::io(format!("cannot open the rows: {e}")))?,
        molecule: name,
        begun: Instant::now(),
    };
    let molecule = load(name, &args.dir)?;
    rows.add("start", json!({}));
    let orbitals = orbitals(&molecule)?;
    let mut watch = |progress: Progress<'_>| match progress {
        Progress::Ccsd(e) => rows.add("ccsd", of_ccsd(e)),
        Progress::Triples { kept, dropped } => rows.add("t0", of_triples(kept, dropped)),
        Progress::Blocks(storage) => {
            rows.add("blocks", of_storage(storage));
            if args.count {
                std::process::exit(0);
            }
        }
        Progress::Residual {
            updates,
            e_strong,
            residual,
            timings,
        } => rows.add(
            "residual",
            json!({
                "updates": updates,
                "e_strong": e_strong,
                "residual": residual,
                "steps": of_steps(timings),
            }),
        ),
    };
    let thresholds = CcsdtThresholds::default();
    let energy = correlate_watched(&orbitals, &thresholds, &args.limits, &mut watch)?;
    let nao = i64::from(molecule.basis()?.nao_sphe());
    rows.add("done", of_energy(&energy, nao));
    Ok(())
}

/// `value` at a `/`-separated path, as a number.
fn number(value: &Value, path: &str) -> f64 {
    value.pointer(path).and_then(Value::as_f64).unwrap_or(0.0) + 0.0
}

/// The residuals of a finished run: one more than its updates.
fn residuals(r: &Value) -> f64 {
    number(r, "/updates") + 1.0
}

fn heading(first: &str, rest: &[&str]) {
    println!("\n| {first} | {} |", rest.join(" | "));
    println!("|---{}|", "|---".repeat(rest.len()));
}

/// A quantity's name and how a run prints it.
type Line<'a> = (&'a str, &'a dyn Fn(&Value) -> String);

/// A line for each of `what`, a cell for each alkane.
fn lines(rows: &[(usize, Value)], what: &[Line<'_>]) {
    for (name, cell) in what {
        let cells: Vec<String> = rows.iter().map(|(_, r)| cell(r)).collect();
        println!("| {name} | {} |", cells.join(" | "));
    }
}

/// The README's tables from the last finished run of each alkane.
fn table(path: &Path) -> Result<()> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let all: Vec<Value> = text
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let mut rows: Vec<(usize, Value)> = Vec::new();
    for (name, carbons) in ALKANES {
        let done = |r: &&Value| r["molecule"] == name && r["stage"] == "done";
        rows.extend(all.iter().rfind(done).map(|r| (carbons, r.clone())));
    }
    let names: Vec<String> = rows.iter().map(|(c, _)| format!("C{c}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let energy = |path: &'static str| move |r: &Value| format!("{:.8}", number(r, path));
    let small = |path: &'static str| move |r: &Value| format!("{:.2e}", number(r, path));
    let whole = |path: &'static str| move |r: &Value| format!("{:.0}", number(r, path));
    let tenth = |path: &'static str| move |r: &Value| format!("{:.1}", number(r, path));
    let gb = |path: &'static str| move |r: &Value| format!("{:.3}", number(r, path) / 1e9);

    heading("Energies (Eh)", &names);
    lines(
        &rows,
        &[
            ("AOs", &whole("/nao")),
            ("E_corr", &energy("/energy")),
            ("E_strong", &energy("/parts/0")),
            ("E_weak", &small("/parts/1")),
            ("ΔE_PNO", &small("/parts/2")),
            ("ΔE_crude", &small("/parts/3")),
            ("ΔE_DIP", &small("/parts/4")),
            ("ΔE_TNO", &small("/parts/5")),
            ("ΔE_screened", &small("/parts/6")),
            ("E(CCSD), the same run", &energy("/ccsd/e_ccsd")),
            ("E(T0)", &energy("/e_t0")),
            ("updates", &whole("/updates")),
        ],
    );
    heading("Triples", &names);
    lines(
        &rows,
        &[
            ("listed", &whole("/triples/listed")),
            ("dropped", &whole("/triples/dropped")),
            ("strong", &whole("/triples/strong")),
            ("weak", &whole("/triples/weak")),
            ("TNOs, strong", &tenth("/triples/tnos_strong")),
            ("TNOs, weak", &tenth("/triples/tnos_weak")),
            ("PAOs", &whole("/triples/paos")),
            ("fitting functions", &whole("/triples/aux")),
        ],
    );
    let total = |r: &Value| {
        let stages = ["/ccsd/seconds", "/t0", "/blocks", "/iterations"];
        stages.iter().map(|path| number(r, path)).sum::<f64>()
    };
    let one = |r: &Value| number(r, "/iterations") / residuals(r);
    heading("Wall seconds", &names);
    lines(
        &rows,
        &[
            ("CCSD", &tenth("/ccsd/seconds")),
            ("the list and (T0)", &tenth("/t0")),
            ("held blocks", &tenth("/blocks")),
            ("iterations", &tenth("/iterations")),
            ("— singles and doubles", &tenth("/steps/singles_doubles")),
            ("— the pairs' parts", &tenth("/steps/pairs")),
            ("— T3 intermediates", &tenth("/steps/intermediates")),
            ("— the loop over triples", &tenth("/steps/triples")),
            ("— update", &tenth("/steps/update")),
            ("total", &|r| format!("**{:.1}**", total(r))),
            ("one residual", &|r| format!("{:.1}", one(r))),
            ("(SCF)", &tenth("/ccsd/scf")),
        ],
    );
    let threads = |r: &Value| -> f64 {
        let terms = TERMS
            .iter()
            .map(|t| number(r, &format!("/steps/terms/{t}")));
        terms.sum()
    };
    heading("Thread seconds of that loop, a residual", &names);
    for term in TERMS {
        let path = format!("/steps/terms/{term}");
        let cell = |r: &Value| {
            let x = number(r, &path);
            let share = 100.0 * x / threads(r);
            format!("{:.2} ({share:.0}%)", x / residuals(r))
        };
        lines(&rows, &[(term, &cell)]);
    }
    heading("GB", &names);
    lines(
        &rows,
        &[
            ("CCSD's arrays", &gb("/ccsd/bytes")),
            ("blocks, all of them", &gb("/storage/wanted")),
            ("blocks held", &gb("/storage/blocks")),
            ("blocks, the most at once", &gb("/storage/blocks_peak")),
            ("T3", &gb("/storage/t3")),
            ("DIIS history", &gb("/storage/history")),
            ("the process at its largest", &gb("/peak")),
            ("triples held (a count)", &whole("/storage/held")),
            ("triples rebuilt (a count)", &whole("/storage/rebuilt")),
            ("T3 vectors (a count)", &whole("/storage/vectors")),
        ],
    );

    // y ~ N_AO^k from one length to another: neighbours, and C4 to C8 is one.
    let steps: Vec<String> = rows
        .windows(2)
        .map(|w| format!("C{} to C{}", w[0].0, w[1].0))
        .collect();
    let steps: Vec<&str> = steps.iter().map(String::as_str).collect();
    heading("k in N_AO^k", &steps);
    let exponents = |name: &str, y: &dyn Fn(&Value) -> f64| {
        let k = |w: &[(usize, Value)]| {
            let nao = number(&w[1].1, "/nao") / number(&w[0].1, "/nao");
            format!("{:.2}", (y(&w[1].1) / y(&w[0].1)).ln() / nao.ln())
        };
        let cells: Vec<String> = rows.windows(2).map(k).collect();
        println!("| {name} | {} |", cells.join(" | "));
    };
    let kept = |r: &Value| number(r, "/triples/strong") + number(r, "/triples/weak");
    exponents("kept triples", &kept);
    exponents("strong triples", &|r| number(r, "/triples/strong"));
    exponents("total time", &total);
    exponents("one residual", &one);
    exponents("the list and (T0)", &|r| number(r, "/t0"));
    exponents("a triple's share of a residual", &|r| {
        threads(r) / residuals(r) / kept(r)
    });
    exponents("all blocks, bytes", &|r| number(r, "/storage/wanted"));
    exponents("T3, bytes", &|r| number(r, "/storage/t3"));
    Ok(())
}
