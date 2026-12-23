//! The close-out's tables: what the DLPNO-MP2 gradient is made of, what it
//! costs beside one energy, and how far the gradient without the PNO
//! response is from it as `t_cut_pno` falls.
//!
//! The output is the README's tables, markdown, on stdout; progress on
//! stderr. From `experimental/dlpno/mp2_gradient`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_gradient_terms [-- terms | gap]
//! ```
//!
//! With no argument, both parts.

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::Result;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::Frozen;
use fb_dlpno_mp2_gradient::gradient::{Gradient, frozen_gradient};
use fb_dlpno_mp2_gradient::harness::{TestMolecule, load};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;

/// The stages of [`Gradient::seconds`] that are one frozen energy.
const ENERGY_STAGES: usize = 3;

/// The scan over `t_cut_pno`.
const T_CUT_PNOS: [f64; 5] = [1e-6, 1e-7, 1e-8, 1e-9, 1e-10];

/// The domains' redundancy cutoffs the scan is made at, the default first.
const S_CUTS: [f64; 4] = [1e-8, 1e-6, 1e-4, 1e-3];

/// The gradient at one set of frozen choices, with the PNO response and
/// without.
struct Run {
    name: String,
    /// The wall time of `Frozen::capture`, its DF-RHF included, seconds.
    capture: f64,
    /// The mean PNO count of a pair.
    pnos: f64,
    relaxed: Gradient,
    unrelaxed: Gradient,
}

impl Run {
    fn new(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<Run> {
        eprintln!("{}: t_cut_pno {:.0e}", molecule.name, thresholds.t_cut_pno);
        let start = Instant::now();
        let frozen = Frozen::capture(molecule, thresholds)?;
        let capture = start.elapsed().as_secs_f64();
        let scf = &frozen.reference;
        let relaxed = frozen_gradient(molecule, &frozen, scf, PnoResponse::Relaxed)?;
        let unrelaxed = frozen_gradient(molecule, &frozen, scf, PnoResponse::Unrelaxed)?;
        eprintln!("  both in {:.1} s", start.elapsed().as_secs_f64());
        let count: usize = frozen.pairs.iter().map(|p| p.count).sum();
        Ok(Run {
            name: molecule.name.clone(),
            capture,
            pnos: count as f64 / frozen.pairs.len() as f64,
            relaxed,
            unrelaxed,
        })
    }

    /// What the PNO response adds to the gradient.
    fn pno_response(&self) -> Vec<f64> {
        let (full, off) = (&self.relaxed.total, &self.unrelaxed.total);
        full.iter().zip(off).map(|(a, b)| a - b).collect()
    }

    /// The smallest difference of a kept and a dropped occupation over the
    /// pairs; infinite when nothing is dropped.
    fn smallest_gap(&self) -> f64 {
        let gaps = self.relaxed.diagnostics.iter().map(|d| d.occupation_gap);
        gaps.fold(f64::INFINITY, f64::min)
    }

    /// The pairs with a dropped PNO, and all.
    fn truncated(&self) -> (usize, usize) {
        let all = &self.relaxed.diagnostics;
        let finite = all.iter().filter(|d| d.occupation_gap.is_finite());
        (finite.count(), all.len())
    }

    fn energy_seconds(&self) -> f64 {
        let stages = &self.relaxed.seconds[..ENERGY_STAGES];
        stages.iter().map(|(_, s)| s).sum()
    }

    fn gradient_seconds(&self) -> f64 {
        self.relaxed.seconds.iter().map(|(_, s)| s).sum()
    }
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// One row of a table with a column per run.
fn row(label: &str, runs: &[Run], cell: impl Fn(&Run) -> String) {
    let cells: Vec<String> = runs.iter().map(cell).collect();
    println!("| {label} | {} |", cells.join(" | "));
}

fn header(label: &str, runs: &[Run]) {
    println!();
    row(label, runs, |r| r.name.clone());
    println!("|---|{}", "---|".repeat(runs.len()));
}

/// The terms' norms and the wall times, per molecule at the defaults.
fn terms() -> Result<()> {
    let defaults = Thresholds::default();
    let molecules = ["h2o_dimer", "butane", "octane"]
        .into_iter()
        .map(load)
        .collect::<Result<Vec<TestMolecule>>>()?;
    let runs = molecules
        .iter()
        .map(|m| Run::new(m, &defaults))
        .collect::<Result<Vec<Run>>>()?;
    let mut scf_seconds = Vec::new();
    for molecule in &molecules {
        let start = Instant::now();
        molecule.computed()?;
        scf_seconds.push(format!("{:.2}", start.elapsed().as_secs_f64()));
    }

    header("Norm over the 3N components (Eh/bohr)", &runs);
    row("**gradient**", &runs, |r| {
        format!("**{:.4e}**", norm(&r.relaxed.total))
    });
    row("its largest component", &runs, |r| {
        format!("{:.4e}", largest(&r.relaxed.total))
    });
    for (k, (name, _)) in runs[0].relaxed.terms().iter().enumerate() {
        row(name, &runs, |r| {
            format!("{:.3e}", norm(r.relaxed.terms()[k].1))
        });
    }
    row("overlap + energy-weighted", &runs, |r| {
        let (s, w) = (&r.relaxed.explicit.overlap, &r.relaxed.energy_weighted);
        let sum: Vec<f64> = s.iter().zip(w).map(|(s, w)| s + w).collect();
        format!("{:.3e}", norm(&sum))
    });
    row("the PNO response, inside the terms above", &runs, |r| {
        format!("{:.3e}", norm(&r.pno_response()))
    });

    header("The frozen choices at the defaults", &runs);
    row("E_iterated + ΔE_PNO (Eh)", &runs, |r| {
        format!("{:.8}", r.relaxed.energy)
    });
    row("PNOs / pair", &runs, |r| format!("{:.2}", r.pnos));
    row("pairs with a dropped PNO / all", &runs, |r| {
        let (some, all) = r.truncated();
        format!("{some} / {all}")
    });
    row("smallest kept-dropped occupation gap", &runs, |r| {
        format!("{:.2e}", r.smallest_gap())
    });
    row("z-vector Fock builds", &runs, |r| {
        r.relaxed.iterations.to_string()
    });

    header("Wall time (s)", &runs);
    println!("| the DF-RHF alone | {} |", scf_seconds.join(" | "));
    row("capture of the choices, a DF-RHF included", &runs, |r| {
        format!("{:.2}", r.capture)
    });
    for (k, (name, _)) in runs[0].relaxed.seconds.iter().enumerate() {
        row(name, &runs, |r| format!("{:.2}", r.relaxed.seconds[k].1));
        if k + 1 == ENERGY_STAGES {
            row("**one energy**, the three above", &runs, |r| {
                format!("**{:.2}**", r.energy_seconds())
            });
        }
    }
    row("**gradient**, its energy included", &runs, |r| {
        format!("**{:.2}**", r.gradient_seconds())
    });
    row("gradient / energy", &runs, |r| {
        format!("{:.1}", r.gradient_seconds() / r.energy_seconds())
    });
    Ok(())
}

/// The gradient without the PNO response against the full one, on butane:
/// at the defaults with how far the full one is from its value at the last
/// `t_cut_pno` beside it, then with the domains' near-redundant directions
/// cut harder.
fn gap() -> Result<()> {
    let molecule = load("butane")?;
    let scans = S_CUTS
        .iter()
        .map(|&s_cut| scan(&molecule, s_cut))
        .collect::<Result<Vec<Vec<Run>>>>()?;

    let runs = &scans[0];
    let points = self::points(runs);
    let tightest = &runs[runs.len() - 1].relaxed.total;
    println!();
    println!(
        "| t_cut_pno | PNOs / pair | Largest component of the gradient | Response off: largest \
         difference | Its norm | Slope from the row above | Full gradient: largest change from \
         the last row | Smallest occupation gap |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (k, (t_cut_pno, run)) in T_CUT_PNOS.iter().zip(runs).enumerate() {
        let difference = run.pno_response();
        let slope = match k {
            0 => "—".into(),
            _ => format!("{:.2}", slope(&points[k - 1..=k])),
        };
        let full = &run.relaxed.total;
        let change: Vec<f64> = full.iter().zip(tightest).map(|(a, b)| a - b).collect();
        println!(
            "| {t_cut_pno:.0e} | {:.2} | {:.4e} | {:.3e} | {:.3e} | {slope} | {:.1e} | {:.2e} |",
            run.pnos,
            largest(full),
            largest(&difference),
            norm(&difference),
            largest(&change),
            run.smallest_gap(),
        );
    }

    println!();
    let cuts: Vec<String> = S_CUTS.iter().map(|s| format!("s_cut {s:.0e}")).collect();
    println!(
        "| Response off: largest difference, t_cut_pno | {} |",
        cuts.join(" | ")
    );
    println!("|---|{}", "---|".repeat(scans.len()));
    for (k, t_cut_pno) in T_CUT_PNOS.iter().enumerate() {
        let cells: Vec<String> = scans
            .iter()
            .map(|runs| format!("{:.3e}", largest(&runs[k].pno_response())))
            .collect();
        println!("| {t_cut_pno:.0e} | {} |", cells.join(" | "));
    }
    let slopes: Vec<String> = scans
        .iter()
        .map(|runs| format!("**{:.2}**", slope(&self::points(runs))))
        .collect();
    println!("| **fitted slope** | {} |", slopes.join(" | "));
    Ok(())
}

/// A run per `t_cut_pno` of [`T_CUT_PNOS`].
fn scan(molecule: &TestMolecule, s_cut: f64) -> Result<Vec<Run>> {
    eprintln!("s_cut {s_cut:.0e}");
    T_CUT_PNOS
        .iter()
        .map(|&t_cut_pno| {
            let thresholds = Thresholds {
                t_cut_pno,
                s_cut,
                ..Thresholds::default()
            };
            Run::new(molecule, &thresholds)
        })
        .collect()
}

/// Per run of a scan, the logarithms of `t_cut_pno` and of the largest
/// component of the PNO response.
fn points(runs: &[Run]) -> Vec<(f64, f64)> {
    let largest = |run: &Run| largest(&run.pno_response()).log10();
    let runs = T_CUT_PNOS.iter().zip(runs);
    runs.map(|(t, run)| (t.log10(), largest(run))).collect()
}

/// The least-squares slope of y against x.
fn slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let x = points.iter().map(|p| p.0).sum::<f64>() / n;
    let y = points.iter().map(|p| p.1).sum::<f64>() / n;
    let xy: f64 = points.iter().map(|p| (p.0 - x) * (p.1 - y)).sum();
    let xx: f64 = points.iter().map(|p| (p.0 - x).powi(2)).sum();
    xy / xx
}

fn run(part: Option<&str>) -> Result<()> {
    println!(
        "{} cores, {} rayon threads; one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    if part != Some("gap") {
        terms()?;
    }
    if part != Some("terms") {
        gap()?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let part = std::env::args().nth(1);
    if !matches!(part.as_deref(), None | Some("terms" | "gap")) {
        eprintln!("usage: dlpno_gradient_terms [terms | gap]");
        return ExitCode::FAILURE;
    }
    match run(part.as_deref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_gradient_terms: {e}");
            ExitCode::FAILURE
        }
    }
}
