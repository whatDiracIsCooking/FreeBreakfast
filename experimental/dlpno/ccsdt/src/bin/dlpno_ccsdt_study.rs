//! The accuracy study (#6256): DLPNO-CCSDT against the canonical goldens as
//! its thresholds move, what is left of `δ = E(CCSDT) − E(CCSD(T))`, and
//! where the error is.
//!
//! One invocation runs one molecule at one set of thresholds and prints one
//! line of JSON, so that a sweep can be stopped anywhere and no row is made
//! twice; `tables` turns the lines on stdin into the README's markdown. From
//! `experimental/dlpno/ccsdt`:
//!
//! ```text
//! dlpno_ccsdt_study ccsdt <molecule> [zero] [<threshold>=<value> ...]
//! dlpno_ccsdt_study t0    <molecule> [zero] [<threshold>=<value> ...]
//! dlpno_ccsdt_study tables < rows
//! ```
//!
//! each through `cargo run --release --locked --bin`. `ccsdt` is the whole
//! method, `t0` stops at the (T0) energy, which is minutes less. The
//! settings start from the defaults, or from `zero`; [`set`] has their names.
//! The seconds are wall time past the orbitals. `notes/study.md` has every
//! row's command.

use std::io::BufRead;
use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy as ccsd;
use fb_dlpno_ccsd::pno_integrals::Source;
use fb_dlpno_ccsdt::energy::{Limits, correlate};
use fb_dlpno_ccsdt::goldens::{self, CcsdtGolden};
use fb_dlpno_ccsdt::t0::t0;
use fb_dlpno_ccsdt::thresholds::{CcsdThresholds, CcsdtThresholds};
use fb_dlpno_ccsdt::triples::Triples;
use fb_dlpno_mp2::energy::{Orbitals, orbitals};
use serde_json::{Value, json};

/// The sweeps: what moves, and each point's name and settings, none for the
/// defaults'.
const SWEEPS: [(&str, &[(&str, &str)]); 5] = [
    (
        "t_cut_tno",
        &[
            ("1e-8", "t_cut_tno=1e-8"),
            ("1e-9", DEFAULTS),
            ("1e-10", "t_cut_tno=1e-10"),
        ],
    ),
    (
        "tno_strong_scale / tno_weak_scale",
        &[
            ("100 / 100", "tno_strong_scale=100"),
            ("10 / 100", DEFAULTS),
            ("1 / 100", "tno_strong_scale=1"),
            ("10 / 10", "tno_weak_scale=10"),
            ("10 / 1", "tno_weak_scale=1"),
            ("1 / 1", "tno_strong_scale=1 tno_weak_scale=1"),
        ],
    ),
    (
        "t_cut_triples",
        &[
            ("1e-5", "t_cut_triples=1e-5"),
            ("1e-6", "t_cut_triples=1e-6"),
            ("1e-7", DEFAULTS),
            ("1e-8", "t_cut_triples=1e-8"),
        ],
    ),
    (
        "t_cut_pno",
        &[
            ("1e-6", "t_cut_pno=1e-6"),
            ("3.33e-7", DEFAULTS),
            ("1e-7", "t_cut_pno=1e-7"),
        ],
    ),
    (
        "all together",
        &[
            ("defaults", DEFAULTS),
            ("tight", SETS[1].1),
            ("tighter", SETS[2].1),
        ],
    ),
];

/// The molecule of the sweeps.
const SWEPT: &str = "propane";

/// The settings of a row at the defaults.
const DEFAULTS: &str = "";

/// The sets compared, the tightest last. `tighter` has the pairs of ccsd's
/// Tight preset, and the triples' domains with them.
const SETS: [(&str, &str); 3] = [
    ("defaults", DEFAULTS),
    ("tight", "t_cut_pno=1e-7 t_cut_tno=1e-10"),
    (
        "tighter",
        "t_cut_pairs=1e-5 t_cut_pno=3.33e-8 t_cut_do=5e-3 t_cut_do_triples=5e-3 t_cut_tno=1e-10",
    ),
];

/// `name` of `t` set to `value`. `t_cut_pairs` moves the two cutoffs defined
/// by it too and comes before any other of ccsd's, which it resets.
fn set(t: &mut CcsdtThresholds, name: &str, value: f64) -> Result<()> {
    if name == "t_cut_pairs" {
        t.ccsd = CcsdThresholds::with_pairs(value);
        return Ok(());
    }
    let at = match name {
        "t_cut_tno" => &mut t.t_cut_tno,
        "tno_strong_scale" => &mut t.tno_strong_scale,
        "tno_weak_scale" => &mut t.tno_weak_scale,
        "t_cut_triples" => &mut t.t_cut_triples,
        "t_cut_tno_pre" => &mut t.t_cut_tno_pre,
        "t_cut_do_triples" => &mut t.t_cut_do_triples,
        "t_cut_mkn_triples" => &mut t.t_cut_mkn_triples,
        "t_cut_do" => &mut t.ccsd.mp2.t_cut_do,
        "t_cut_pno" => &mut t.ccsd.mp2.t_cut_pno,
        _ => return Err(Error::config(format!("no threshold is called {name}"))),
    };
    *at = value;
    Ok(())
}

fn thresholds(settings: &[String]) -> Result<CcsdtThresholds> {
    let mut t = CcsdtThresholds::default();
    for setting in settings {
        if setting == "zero" {
            t = CcsdtThresholds::zero();
            continue;
        }
        let bad = || Error::config(format!("{setting}: want zero or <threshold>=<value>"));
        let (name, value) = setting.split_once('=').ok_or_else(bad)?;
        set(&mut t, name, value.parse().map_err(|_| bad())?)?;
    }
    Ok(t)
}

/// The process's peak resident memory, GB, where the system tells it.
fn peak_memory() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024.0 / 1e9)
}

/// The whole method, as a row.
fn run_ccsdt(orbitals: &Orbitals, t: &CcsdtThresholds) -> Result<Value> {
    let e = correlate(orbitals, t, &Limits::default())?;
    Ok(json!({
        "e": e.correlation(),
        "e_ccsd": e.ccsd.correlation(),
        "e_t0": e.e_t0,
        "e_weak": e.e_weak,
        "delta_e_pno": e.delta_e_pno,
        "delta_e_crude": e.delta_e_crude,
        "delta_e_dip": e.delta_e_dip,
        "delta_e_tno": e.delta_e_tno,
        "delta_e_screened": e.delta_e_screened,
        "triples": [e.count(true), e.count(false), e.triples_dropped],
        "tnos": [e.mean_tnos(true), e.mean_tnos(false)],
        "iterations": e.iterations,
    }))
}

/// DLPNO-CCSD and the (T0) energy over it, as a row.
fn run_t0(orbitals: &Orbitals, t: &CcsdtThresholds) -> Result<Value> {
    let c = ccsd::converge(orbitals, &t.ccsd)?;
    let source = Source {
        metric: &orbitals.metric,
        slabs: &c.pairs.transformed.slabs,
        like: &c.like,
    };
    let listed = Triples::new(orbitals, &c.pairs, t)?;
    let bases = &c.equations.bases;
    let t0 = t0(&source, orbitals, bases, listed, &c.amplitudes, t)?;
    let of = |strong: bool| -> Vec<f64> {
        let each = t0.spaces.iter().zip(&t0.strong);
        each.filter(|(_, s)| **s == strong)
            .map(|(space, _)| space.len() as f64)
            .collect()
    };
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len().max(1) as f64;
    let (strong, weak) = (of(true), of(false));
    Ok(json!({
        "e_ccsd": c.energy.correlation(),
        "e_t0": t0.energy(),
        "delta_e_tno": t0.delta_e_tno(),
        "delta_e_screened": t0.delta_e_screened(),
        "triples": [strong.len(), weak.len(), t0.dropped.len()],
        "tnos": [mean(&strong), mean(&weak)],
    }))
}

fn run(kind: &str, molecule: &str, settings: &[String]) -> Result<()> {
    goldens::load(molecule)?;
    let t = thresholds(settings)?;
    let orbitals = orbitals(&goldens::molecule(molecule)?)?;
    let clock = Instant::now();
    let mut row = match kind {
        "ccsdt" => run_ccsdt(&orbitals, &t)?,
        _ => run_t0(&orbitals, &t)?,
    };
    row["seconds"] = json!(clock.elapsed().as_secs_f64());
    row["kind"] = json!(kind);
    row["molecule"] = json!(molecule);
    row["settings"] = json!(settings.join(" "));
    row["threads"] = json!(rayon::current_num_threads());
    row["peak_gb"] = json!(peak_memory());
    println!("{row}");
    Ok(())
}

/// The rows of earlier invocations.
struct Rows(Vec<Value>);

impl Rows {
    fn get(&self, kind: &str, molecule: &str, settings: &str) -> Option<Row<'_>> {
        let same = |r: &&Value| {
            r["kind"] == kind && r["molecule"] == molecule && r["settings"] == settings
        };
        self.0.iter().find(same).map(Row)
    }
}

#[derive(Clone, Copy)]
struct Row<'a>(&'a Value);

impl Row<'_> {
    fn number(&self, key: &str) -> f64 {
        self.0[key].as_f64().unwrap_or(f64::NAN)
    }

    /// Element `at` of the list `key`.
    fn of(&self, key: &str, at: usize) -> f64 {
        self.0[key][at].as_f64().unwrap_or(f64::NAN)
    }

    /// `E(CCSDT) − E(CCSD) − E(T0)`, DLPNO's δ.
    fn delta(&self) -> f64 {
        self.number("e") - self.number("e_ccsd") - self.number("e_t0")
    }
}

/// The canonical `E(CCSDT) − E(CCSD) − E((T))`.
fn canonical_delta(golden: &CcsdtGolden) -> f64 {
    golden.e_corr - golden.e_corr_ccsd - golden.e_t
}

fn header(columns: &[&str]) {
    println!("\n| {} |", columns.join(" | "));
    println!("|{}", "---|".repeat(columns.len()));
}

/// `x` to two decimals of its own magnitude, a zero without its sign.
fn short(x: f64) -> String {
    format!("{:.2e}", x + 0.0)
}

fn sweep_tables(rows: &Rows) -> Result<()> {
    let golden = goldens::load(SWEPT)?;
    for (name, points) in SWEEPS {
        header(&[
            name,
            "E_corr (Eh)",
            "Recovery",
            "E − canonical",
            "of it, CCSD",
            "E_weak",
            "ΔE_PNO",
            "ΔE_TNO",
            "ΔE_screened",
            "Triples strong / weak / dropped",
            "TNOs strong / weak",
            "Updates",
            "Seconds",
            "Peak GB",
        ]);
        for (point, settings) in points {
            let Some(row) = rows.get("ccsdt", SWEPT, settings) else {
                println!("| {point} | not run |");
                continue;
            };
            let e = row.number("e");
            println!(
                "| {point} | {e:.8} | {:.3}% | {} | {} | {} | {} | {} | {} \
                 | {} / {} / {} | {:.1} / {:.1} | {} | {:.0} | {:.1} |",
                100.0 * e / golden.e_corr,
                short(e - golden.e_corr),
                short(row.number("e_ccsd") - golden.e_corr_ccsd),
                short(row.number("e_weak")),
                short(row.number("delta_e_pno")),
                short(row.number("delta_e_tno")),
                short(row.number("delta_e_screened")),
                row.of("triples", 0),
                row.of("triples", 1),
                row.of("triples", 2),
                row.of("tnos", 0),
                row.of("tnos", 1),
                row.number("iterations"),
                row.number("seconds"),
                row.number("peak_gb"),
            );
        }
    }
    Ok(())
}

fn delta_tables(rows: &Rows) -> Result<()> {
    println!();
    for (label, settings) in &SETS[1..] {
        println!("- {label}: `{settings}`");
    }
    header(&[
        "Molecule",
        "Canonical E(CCSDT)",
        "E(CCSD)",
        "E((T))",
        "δ",
        "E(T0), nothing truncated",
        "E(T0) − E((T))",
    ]);
    for name in goldens::NAMES {
        let golden = goldens::load(name)?;
        let t0 = rows.get("t0", name, "zero");
        let t0 = t0.map_or(f64::NAN, |r| r.number("e_t0"));
        println!(
            "| {name} | {:.10} | {:.10} | {:.10} | {:.7} | {t0:.10} | {} |",
            golden.e_corr,
            golden.e_corr_ccsd,
            golden.e_t,
            canonical_delta(&golden),
            short(t0 - golden.e_t),
        );
    }
    header(&[
        "Molecule",
        "Thresholds",
        "δ, DLPNO",
        "δ, canonical",
        "Error of δ",
        "from (T0) for (T)",
        "from truncation",
        "that / \\|δ\\|",
        "Error of E(CCSDT)",
        "that / \\|δ\\|",
    ]);
    for name in goldens::NAMES {
        let golden = goldens::load(name)?;
        let delta = canonical_delta(&golden);
        let t0 = rows.get("t0", name, "zero");
        let neglect = golden.e_t - t0.map_or(f64::NAN, |r| r.number("e_t0"));
        for (label, settings) in SETS {
            let Some(row) = rows.get("ccsdt", name, settings) else {
                continue;
            };
            let (error, of_e) = (row.delta() - delta, row.number("e") - golden.e_corr);
            println!(
                "| {name} | {} | {:.7} | {delta:.7} | {} | {} | {} | {:.2} | {} | {:.2} |",
                label,
                row.delta(),
                short(error),
                short(neglect),
                short(error - neglect),
                (error - neglect).abs() / delta.abs(),
                short(of_e),
                of_e.abs() / delta.abs(),
            );
        }
    }
    interaction_table(rows)
}

/// The dimer less its rigid monomers, which are `h2o` to the digit, and less
/// the same two 60 bohr apart. Correlation energies alone, no counterpoise.
fn interaction_table(rows: &Rows) -> Result<()> {
    header(&[
        "Dimer less",
        "Thresholds",
        "E(CCSDT) part, canonical",
        "Error",
        "δ's part, canonical",
        "Error",
        "of it, truncation",
    ]);
    let dimer = goldens::load("h2o_dimer")?;
    for (apart, copies, what) in [
        ("h2o", 2.0, "2 `h2o`"),
        ("h2o_dimer_60", 1.0, "`h2o_dimer_60`"),
    ] {
        let golden = goldens::load(apart)?;
        let e = dimer.e_corr - copies * golden.e_corr;
        let delta = canonical_delta(&dimer) - copies * canonical_delta(&golden);
        let neglect = |name: &str, golden: &CcsdtGolden| {
            let t0 = rows.get("t0", name, "zero");
            golden.e_t - t0.map_or(f64::NAN, |r| r.number("e_t0"))
        };
        let neglect = neglect("h2o_dimer", &dimer) - copies * neglect(apart, &golden);
        for (label, settings) in SETS {
            let of = |name: &str| rows.get("ccsdt", name, settings);
            let (Some(near), Some(far)) = (of("h2o_dimer"), of(apart)) else {
                continue;
            };
            let error = near.delta() - copies * far.delta() - delta;
            println!(
                "| {what} | {} | {} | {} | {} | {} | {} |",
                label,
                short(e),
                short(near.number("e") - copies * far.number("e") - e),
                short(delta),
                short(error),
                short(error - neglect),
            );
        }
    }
    Ok(())
}

/// The error in parts that sum to it: the triples' is `E(CCSDT) − E(CCSD)`
/// against the canonical one. Then the (T0) energy, first with every TNO kept
/// and then with nothing truncated at all.
fn split_table(rows: &Rows) -> Result<()> {
    header(&[
        "Molecule",
        "Thresholds",
        "E − canonical",
        "CCSD",
        "triples",
        "dropped triples' ΔE",
    ]);
    for name in goldens::NAMES {
        let golden = goldens::load(name)?;
        for (label, settings) in SETS {
            let Some(row) = rows.get("ccsdt", name, settings) else {
                continue;
            };
            let all = row.number("e") - golden.e_corr;
            let ccsd = row.number("e_ccsd") - golden.e_corr_ccsd;
            println!(
                "| {name} | {} | {} | {} | {} | {} |",
                label,
                short(all),
                short(ccsd),
                short(all - ccsd),
                short(row.number("delta_e_screened")),
            );
        }
    }
    header(&[
        "(T0) energy of",
        "defaults",
        "error",
        "from the TNOs",
        "from the domains and the doubles",
        "nothing truncated",
    ]);
    for name in goldens::NAMES {
        let of = |settings: &str| {
            let row = rows.get("t0", name, settings);
            row.map_or(f64::NAN, |r| r.number("e_t0"))
        };
        let [defaults, all_tnos, zero] = [DEFAULTS, "t_cut_tno=0", "zero"].map(of);
        println!(
            "| {name} | {defaults:.8} | {} | {} | {} | {zero:.8} |",
            short(defaults - zero),
            short(defaults - all_tnos),
            short(all_tnos - zero),
        );
    }
    Ok(())
}

fn tables() -> Result<()> {
    let mut rows = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| Error::io(format!("stdin: {e}")))?;
        if line.starts_with('{') {
            let row = serde_json::from_str(&line);
            rows.push(row.map_err(|e| Error::io(format!("a row: {e}")))?);
        }
    }
    let rows = Rows(rows);
    println!("{SWEPT}, one threshold at a time");
    sweep_tables(&rows)?;
    println!("\nδ = E(CCSDT) − E(CCSD(T))");
    delta_tables(&rows)?;
    println!("\nWhere the error is");
    split_table(&rows)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = match &args[..] {
        [kind, molecule, settings @ ..] if kind == "ccsdt" || kind == "t0" => {
            run(kind, molecule, settings)
        }
        [mode] if mode == "tables" => tables(),
        _ => Err(Error::config(
            "want ccsdt|t0 <molecule> [zero] [<threshold>=<value> ...], or tables",
        )),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_ccsdt_study: {e}");
            ExitCode::FAILURE
        }
    }
}
