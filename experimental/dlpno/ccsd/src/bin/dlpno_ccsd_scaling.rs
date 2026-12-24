//! The alkane scaling (#5743): all-trans n-butane, n-octane, n-dodecane and
//! n-hexadecane at the defaults. Butane and octane are mp2's committed
//! molecules, with canonical DF-CCSD goldens here; dodecane's and
//! hexadecane's geometries are read from the directory mp2's
//! `reference/alkanes.py` writes (by default `.temp/dlpno-alkanes` under
//! the worktree root, untracked), and have no canonical energy.
//!
//! Per alkane: the energy and its parts, the pairs of each class, the mean
//! domains and PNOs, each stage's seconds and what is stored; then the exponent of the
//! total and of one iteration in the AO count, least squares in log–log
//! over C8 and up, and from the last two alkanes alone.
//!
//! The output is the README's tables, markdown, on stdout. From
//! `experimental/dlpno/ccsd`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_ccsd_scaling [-- --dir <alkanes dir>] [--to <carbons>]
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::{Energy, dlpno_ccsd};
use fb_dlpno_ccsd::goldens;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_mp2::molecules;

/// The alkanes: (name, carbons, committed with a golden).
const ALKANES: [(&str, usize, bool); 4] = [
    ("butane", 4, true),
    ("octane", 8, true),
    ("dodecane", 12, false),
    ("hexadecane", 16, false),
];

struct Row {
    carbons: usize,
    nao: usize,
    canonical: Option<f64>,
    energy: Energy,
}

struct Args {
    dir: PathBuf,
    to: usize,
}

fn args() -> Option<Args> {
    let mut out = Args {
        dir: Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.temp/dlpno-alkanes"),
        to: 16,
    };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next()?;
        match flag.as_str() {
            "--dir" => out.dir = PathBuf::from(value),
            "--to" => out.to = value.parse().ok()?,
            _ => return None,
        }
    }
    Some(out)
}

fn main() -> ExitCode {
    let Some(args) = args() else {
        eprintln!("usage: dlpno_ccsd_scaling [--dir <alkanes dir>] [--to <carbons>]");
        return ExitCode::FAILURE;
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_ccsd_scaling: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<()> {
    let mut rows = Vec::new();
    for (name, carbons, committed) in ALKANES {
        if carbons > args.to {
            continue;
        }
        let molecule = if committed {
            molecules::load(name)?
        } else {
            molecules::load_in(&args.dir, name).map_err(|e| {
                Error::config(format!(
                    "{name}: {e} (write it with ../mp2/reference/alkanes.py, or pass --dir)"
                ))
            })?
        };
        let energy = dlpno_ccsd(&molecule, &CcsdThresholds::default())?;
        eprintln!(
            "{name}: E {:.10} in {:.1} s",
            energy.correlation(),
            energy.timings.total().as_secs_f64()
        );
        rows.push(Row {
            carbons,
            nao: molecule.basis()?.nao_sphe() as usize,
            canonical: committed
                .then(|| goldens::load(name).map(|g| g.e_corr))
                .transpose()?,
            energy,
        });
    }
    print(&rows);
    Ok(())
}

/// The least-squares slope of `ln y` against `ln x`.
fn exponent(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let logs: Vec<(f64, f64)> = points.iter().map(|&(x, y)| (x.ln(), y.ln())).collect();
    let mean = |f: fn(&(f64, f64)) -> f64| logs.iter().map(f).sum::<f64>() / n;
    let (mx, my) = (mean(|p| p.0), mean(|p| p.1));
    let sxy: f64 = logs.iter().map(|&(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = logs.iter().map(|&(x, _)| (x - mx) * (x - mx)).sum();
    sxy / sxx
}

fn print(rows: &[Row]) {
    println!(
        "n-alkanes at the defaults; {} cores, {} rayon threads; release, one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    println!();
    println!(
        "| Alkane | AOs | E_corr (Eh) | Canonical (Eh) | Recovery | E_weak | ΔE_PNO | ΔE_crude \
         | ΔE_DIP | Iterations |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for r in rows {
        let e = &r.energy;
        let (canonical, recovery) = match r.canonical {
            Some(c) => (
                format!("{c:.8}"),
                format!("{:.3}%", 100.0 * e.correlation() / c),
            ),
            None => ("not run".into(), "—".into()),
        };
        println!(
            "| C{} | {} | {:.8} | {canonical} | {recovery} | {:.2e} | {:.2e} | {:.2e} \
             | {:.2e} | {} |",
            r.carbons,
            r.nao,
            e.correlation(),
            e.e_weak + 0.0,
            e.delta_e_pno + 0.0,
            e.delta_e_crude + 0.0,
            e.delta_e_dip + 0.0,
            e.iterations,
        );
    }
    println!();
    println!(
        "| Alkane | Strong | Weak | Dropped | Prescreened | PNOs strong / weak | Singles \
         | PAOs / pair | Aux / pair |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for r in rows {
        let e = &r.energy;
        println!(
            "| C{} | {} | {} | {} | {} | {:.1} / {:.1} | {:.1} | {:.0} | {:.0} |",
            r.carbons,
            e.count(true),
            e.count(false),
            e.pairs_dropped,
            e.pairs_prescreened,
            e.mean_pnos(true),
            e.mean_pnos(false),
            e.mean_singles,
            e.mean_paos,
            e.mean_aux,
        );
    }
    println!();
    println!("| Alkane | orbitals | pairs | transform | blocks | iterations | total | (SCF) |");
    println!("|---|---|---|---|---|---|---|---|");
    for r in rows {
        let t = &r.energy.timings;
        let stages = [t.orbitals, t.pairs, t.transform, t.blocks, t.iterations];
        let cells: Vec<String> = stages
            .iter()
            .map(|d| format!("{:.2}", d.as_secs_f64()))
            .collect();
        println!(
            "| C{} | {} | **{:.2}** | {:.2} |",
            r.carbons,
            cells.join(" | "),
            t.total().as_secs_f64(),
            t.scf.as_secs_f64()
        );
    }
    println!();
    println!(
        "| Alkane (GB) | `(i μ̃\\|K)` | `(μ̃ ν̃\\|K)` | `(i j\\|K)` | pair blocks | metric factors \
         | overlaps | doubles |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for r in rows {
        let s = &r.energy.storage;
        let stored = [
            s.half,
            s.pao_pairs,
            s.lmo_pairs,
            s.blocks,
            s.metrics,
            s.overlaps,
            s.doubles,
        ];
        let cells: Vec<String> = stored
            .iter()
            .map(|&bytes| format!("{:.3}", bytes as f64 / 1e9))
            .collect();
        println!("| C{} | {} |", r.carbons, cells.join(" | "));
    }
    let large: Vec<&Row> = rows.iter().filter(|r| r.carbons >= 8).collect();
    if large.len() < 2 {
        return;
    }
    println!();
    println!("| Wall time ~ N_AO^k | k, fitted over C8 and up | k, the last two alone |");
    println!("|---|---|---|");
    let fit = |name: &str, seconds: fn(&Row) -> f64| {
        let points: Vec<(f64, f64)> = large.iter().map(|r| (r.nao as f64, seconds(r))).collect();
        let last = &points[points.len() - 2..];
        println!(
            "| {name} | {:.2} | {:.2} |",
            exponent(&points),
            exponent(last)
        );
    };
    fit("total", |r| r.energy.timings.total().as_secs_f64());
    fit("one iteration", |r| {
        r.energy.timings.iterations.as_secs_f64() / r.energy.iterations as f64
    });
}
