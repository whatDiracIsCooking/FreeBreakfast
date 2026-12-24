//! The active part's cost with the molecule's length (#6330): all-trans
//! 1-alkenes in cc-pVDZ, CAS(2,2), at the defaults, and beside each the
//! closed-shell method alone, [`dlpno_ccsd`] at the same thresholds on the
//! n-alkane of as many carbons.
//!
//! The orbitals are not committed. `reference/references.py`'s docstring
//! has how they are made; from the worktree root, into this binary's default
//! directory, one length:
//!
//! ```text
//! OMP_NUM_THREADS=4 uv run --group tools --python 3.13 python \
//!     experimental/dlpno/ic_mr_ccsd/reference/references.py \
//!     --out .temp/dlpno-alkenes alkene_c4 alkane_c4
//! ```
//!
//! The output is the README's tables, markdown, on stdout, a row for each
//! length. From `experimental/dlpno/ic_mr_ccsd`, by default every length:
//!
//! ```text
//! cargo run --release --locked --bin mr_scaling [-- [--dir <directory>] [<carbons> ...]]
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::energy::{Energy as ClosedShell, dlpno_ccsd};
use fb_dlpno_ic_mr_ccsd::energy::{Energy, dlpno_ic_mr_ccsd};
use fb_dlpno_ic_mr_ccsd::execute::{Sizes, Work};
use fb_dlpno_ic_mr_ccsd::goldens::load_in;
use fb_dlpno_ic_mr_ccsd::plan::committed;
use fb_dlpno_ic_mr_ccsd::residual::{WHOLE, program};
use fb_dlpno_ic_mr_ccsd::thresholds::MrThresholds;

const CARBONS: [usize; 4] = [4, 6, 8, 12];

struct Row {
    carbons: usize,
    nao: usize,
    alkene: Energy,
    /// The most memory the process had held by the end of the alkene's run.
    /// The lengths ascend, so an earlier run's is no larger.
    peak: Option<f64>,
    alkane: ClosedShell,
    /// What the active part does in an evaluation of the residual.
    work: Work,
}

fn args() -> Option<(PathBuf, Vec<usize>)> {
    let mut dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.temp/dlpno-alkenes");
    let mut carbons = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--dir" {
            dir = PathBuf::from(args.next()?);
        } else {
            carbons.push(arg.parse().ok().filter(|n| CARBONS.contains(n))?);
        }
    }
    if carbons.is_empty() {
        carbons = CARBONS.to_vec();
    }
    carbons.sort_unstable();
    Some((dir, carbons))
}

fn main() -> ExitCode {
    let Some((dir, carbons)) = args() else {
        eprintln!("usage: mr_scaling [--dir <directory>] [<carbons> ...], of {CARBONS:?}");
        return ExitCode::FAILURE;
    };
    match carbons.iter().map(|&n| run(&dir, n)).collect() {
        Ok(rows) => {
            print(rows);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("mr_scaling: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(dir: &Path, carbons: usize) -> Result<Row> {
    let thresholds = MrThresholds::default();
    let case = load_in(dir, &format!("alkene_c{carbons}"))?;
    let alkene = dlpno_ic_mr_ccsd(&case, &thresholds)?;
    let peak = peak_memory();
    eprintln!(
        "C{carbons} alkene: E_corr {:.10}, {} LMOs in the region, {:.1} s, {} GB",
        alkene.parts.correlation(),
        alkene.region.len(),
        seconds(alkene.timings.total()),
        gigabytes(peak),
    );
    let other = load_in(dir, &format!("alkane_c{carbons}"))?;
    let alkane = dlpno_ccsd(&other.molecule, &thresholds.ccsd)?;
    eprintln!(
        "C{carbons} alkane: E_corr {:.10}, {:.1} s",
        alkane.correlation(),
        seconds(alkane.timings.total()),
    );
    let sizes = Sizes {
        core: alkene.region.len(),
        active: case.n_active,
        virtuals: alkene.counts.region_virtuals,
    };
    let (electrons, naux) = (case.n_active_electrons, alkene.counts.region_aux);
    let work = program(&committed()?, sizes, electrons, naux, WHOLE)?.work();
    Ok(Row {
        carbons,
        nao: case.nao,
        alkene,
        peak,
        alkane,
        work,
    })
}

/// The process's largest resident set so far, GB, where `/proc` has it.
fn peak_memory() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|x| x.strip_prefix("VmHWM:"))?;
    let kib: f64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kib * 1024.0 / 1e9)
}

fn gigabytes(x: Option<f64>) -> String {
    x.map_or("—".into(), |x| format!("{x:.2}"))
}

fn seconds(x: Duration) -> f64 {
    x.as_secs_f64()
}

/// A table under `title`, its rows the lengths: the carbons, then `cells`.
fn table(title: &str, columns: &[&str], rows: &[Row], cells: impl Fn(&Row) -> Vec<String>) {
    println!("\n{title}\n\n| | {} |", columns.join(" | "));
    println!("|{}", "---|".repeat(columns.len() + 1));
    for r in rows {
        println!("| C{} | {} |", r.carbons, cells(r).join(" | "));
    }
}

fn print(rows: Vec<Row>) {
    let rows = &rows[..];
    println!(
        "1-alkenes, cc-pVDZ, CAS(2,2), the defaults; {} cores, {} rayon threads, one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    let hartree = |x: f64| format!("{x:.7}");
    // No negative zero.
    let small = |x: f64| format!("{:.1e}", x + 0.0);
    table(
        "The energy, hartree",
        &[
            "AOs",
            "`⟨0\\|H\\|0⟩`",
            "E_corr",
            "E_CCSD",
            "E_active",
            "E_weak",
            "ΔE_PNO",
            "ΔE_crude",
            "ΔE_DIP",
            "ΔE_active",
            "`\\|⟨c\\|c⁰⟩\\|`",
        ],
        rows,
        |r| {
            let (e, x) = (&r.alkene.parts, &r.alkene.parts.corrections);
            let mut cells = vec![r.nao.to_string()];
            cells.extend([e.e_ref, e.correlation(), e.e_ccsd, e.e_active].map(hartree));
            let corrections = [
                x.e_weak,
                x.delta_e_pno,
                x.delta_e_crude,
                x.delta_e_dip,
                x.delta_e_active,
            ];
            cells.extend(corrections.map(small));
            cells.push(format!("{:.6}", r.alkene.overlap));
            cells
        },
    );
    table(
        "The region and the pairs",
        &[
            "LMOs",
            "R",
            "n_R",
            "Aux of R",
            "Strong",
            "Weak",
            "Dropped",
            "Prescreened",
        ],
        rows,
        |r| {
            let n = &r.alkene.counts;
            [
                n.lmos,
                r.alkene.region.len(),
                n.region_virtuals,
                n.region_aux,
                n.strong,
                n.weak,
                n.dropped,
                n.prescreened,
            ]
            .map(|x| x.to_string())
            .to_vec()
        },
    );
    const SPACES: [&str; 7] = [
        "PNO(ij)",
        "PNO(ij), weak",
        "V(i)",
        "V(A)",
        "V(ij)",
        "W(i)",
        "W(A)",
    ];
    table(
        "The spaces' mean sizes, the largest in brackets",
        &SPACES,
        rows,
        |r| {
            let sizes = SPACES.map(|name| r.alkene.counts.spaces[name]);
            sizes
                .map(|x| format!("{:.1} ({})", x.mean, x.most))
                .to_vec()
        },
    );
    table(
        "Seconds by stage",
        &[
            "reference",
            "pairs",
            "first order",
            "spaces",
            "region",
            "transform",
            "blocks",
            "programs",
            "iterations",
            "total",
        ],
        rows,
        |r| {
            let t = &r.alkene.timings;
            let stages = [
                t.reference,
                t.pairs,
                t.first_order,
                t.spaces,
                t.region,
                t.transform,
                t.blocks,
                t.programs,
                t.iterations,
            ];
            let mut cells = stages.map(|x| format!("{:.2}", seconds(x))).to_vec();
            cells.push(format!("**{:.1}**", seconds(t.total())));
            cells
        },
    );
    table(
        "An iteration: seconds an evaluation of the residual",
        &[
            "Macro-iterations",
            "Evaluations",
            "closed-shell part",
            "active part",
            "the rest",
            "active part's share",
        ],
        rows,
        |r| {
            let (e, t) = (&r.alkene, &r.alkene.timings);
            let each = |x: Duration| format!("{:.2}", seconds(x) / e.evaluations as f64);
            vec![
                e.macros.len().to_string(),
                e.evaluations.to_string(),
                each(t.closed),
                each(t.active),
                each(t.iterations.saturating_sub(t.closed + t.active)),
                format!("{:.0}%", 100.0 * seconds(t.active) / seconds(t.iterations)),
            ]
        },
    );
    table(
        "The active part's program, an evaluation of the residual",
        &[
            "n_R",
            "Aux of R",
            "nodes",
            "matrix products",
            "flops",
            "flops a product",
        ],
        rows,
        |r| {
            // A multiplication and an addition each.
            let flops = 2.0 * r.work.multiplications as f64;
            vec![
                r.alkene.counts.region_virtuals.to_string(),
                r.alkene.counts.region_aux.to_string(),
                r.work.nodes.to_string(),
                r.work.products.to_string(),
                format!("{flops:.2e}"),
                format!("{:.1e}", flops / r.work.products as f64),
            ]
        },
    );
    table(
        "The closed-shell part beside `dlpno_ccsd` on the n-alkane, seconds alkene / alkane",
        &[
            "Strong pairs",
            "PNOs of one",
            "pairs",
            "transform",
            "blocks",
            "an evaluation",
            "the alkane's updates",
            "the alkane's total",
        ],
        rows,
        |r| {
            let (e, a) = (&r.alkene, &r.alkane);
            let (t, u) = (&e.timings, &a.timings);
            let both = |x: f64, y: f64| format!("{x:.2} / {y:.2}");
            let stage = |x: Duration, y: Duration| both(seconds(x), seconds(y));
            vec![
                format!("{} / {}", e.counts.strong, a.count(true)),
                format!(
                    "{:.1} / {:.1}",
                    e.counts.spaces["PNO(ij)"].mean,
                    a.mean_pnos(true)
                ),
                stage(t.pairs, u.pairs),
                stage(t.transform, u.transform),
                stage(t.blocks, u.blocks),
                // ccsd's last evaluation has no update after it.
                both(
                    seconds(t.closed) / e.evaluations as f64,
                    seconds(u.iterations) / (a.iterations + 1) as f64,
                ),
                a.iterations.to_string(),
                format!("{:.1}", seconds(u.total())),
            ]
        },
    );
    table(
        "Memory, GB",
        &[
            "`(i μ̃\\|K)`",
            "`(μ̃ ν̃\\|K)`",
            "`(i j\\|K)`",
            "pair blocks",
            "overlaps",
            "amplitudes",
            "B of R",
            "R's overlaps",
            "active, fixed",
            "active, peak",
            "process, peak",
        ],
        rows,
        |r| {
            let s = &r.alkene.storage;
            let stored = [
                s.half,
                s.pao_pairs,
                s.lmo_pairs,
                s.blocks,
                s.overlaps,
                s.closed + s.active,
                s.region,
                s.region_overlaps,
                s.fixed,
                s.peak,
            ];
            let mut cells = stored.map(|x| format!("{:.3}", x as f64 / 1e9)).to_vec();
            cells.push(gigabytes(r.peak));
            cells
        },
    );
}
