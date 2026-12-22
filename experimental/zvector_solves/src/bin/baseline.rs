//! Today's three solves a point: `baseline [--lrsb <dir>] [--scratch <dir>]`.
//!
//! Skew water and decapentaene always; L-RSB when `--lrsb` names its
//! `md_step` directory (`Spec::lrsb`), else skipped and said. Each point is
//! converged through `fb-steps` into `--scratch` (default a fresh
//! directory under the system's temporary one), then its H̃ built and its
//! three columns solved by `BlockTenants::solve`, one call a column, and
//! checked by the harness's own unreduced residual. Prints the table
//! `baseline.md` holds, and one acceptance line a column: `ok` when the
//! harness's residual is at or under the column's tolerance. Exits 1 if
//! one is not.

use std::path::{Path, PathBuf};

use fb_zvector_solves::{Results, Spec, converge, install_logger, run};

fn table(name: &str, r: &Results, casscf: (usize, f64, f64)) {
    println!(
        "\n### {name}\n\n{} pairs, {} determinants a root, {} roots; CASSCF {} macro iterations, \
         |g| {:.1e}, {:.1} s; H̃'s build {} J/K passes, {:.2} s\n",
        r.n_pairs,
        r.dim,
        r.solved.first().map_or(0, |s| s.ci.len() / r.dim.max(1)),
        casscf.0,
        casscf.1,
        casscf.2,
        r.build.0,
        r.build.1
    );
    println!(
        "| Column | Tolerance | Products of H̃ | Probe's | CI solves | Sweeps | Sigmas | J/K \
         passes | Host waits | Seconds | Solve's residual | Harness's residual (orbital, CI) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for ((c, s), res) in r.columns.iter().zip(&r.solved).zip(&r.residuals) {
        let k = &s.counts;
        println!(
            "| {} | {:.2e} | {} | {} | {} | {} | {} | {} | {} | {:.2} | {:.2e} | {:.2e} ({:.2e}, \
             {:.2e}) |",
            c.name,
            c.tolerance,
            s.products + s.probe,
            s.probe,
            k.solves,
            k.sweeps,
            k.solve_sigmas + k.derivative_sigmas,
            s.passes,
            s.waits,
            s.seconds,
            s.reported,
            res.total,
            res.orbital,
            res.ci
        );
    }
    let total = |f: &dyn Fn(&fb_zvector_solves::Solved) -> f64| r.solved.iter().map(f).sum::<f64>();
    println!(
        "| **all three** | | {} | {} | {} | {} | {} | {} | {} | {:.2} | | |",
        total(&|s| (s.products + s.probe) as f64),
        total(&|s| s.probe as f64),
        total(&|s| s.counts.solves as f64),
        total(&|s| s.counts.sweeps as f64),
        total(&|s| (s.counts.solve_sigmas + s.counts.derivative_sigmas) as f64),
        total(&|s| s.passes as f64),
        total(&|s| s.waits as f64),
        total(&|s| s.seconds),
    );
    let most = r.solved.last().map_or(0, |s| s.counts.most_sweeps);
    let rho: Vec<String> = r.solved.iter().map(|s| format!("{:.3e}", s.rho)).collect();
    println!(
        "\nMost sweeps of one CI solve: {most}; the probe's ρ a call: {}",
        rho.join(", ")
    );
}

fn main() {
    install_logger();
    let mut args = std::env::args().skip(1);
    let (mut lrsb, mut scratch) = (None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lrsb" => lrsb = args.next().map(PathBuf::from),
            "--scratch" => scratch = args.next().map(PathBuf::from),
            other => {
                eprintln!("usage: baseline [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-solves-{}", std::process::id()))
    });
    std::fs::create_dir_all(&scratch).expect("the scratch directory");
    let mut specs = vec![Spec::water(&root), Spec::decapentaene(&root)];
    match &lrsb {
        Some(dir) => specs.push(Spec::lrsb(dir).expect("the L-RSB inputs")),
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    let mut failed = false;
    for spec in &specs {
        let point = converge(spec, &scratch).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let casscf = (point.iterations, point.gradient_norm, point.seconds);
        println!(
            "{}: E {:?} at weights {:?}",
            point.name, point.energies, point.weights
        );
        let results = run(&point).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        table(&spec.name, &results, casscf);
        println!();
        for (c, res) in results.columns.iter().zip(&results.residuals) {
            let ok = res.total <= c.tolerance;
            failed |= !ok;
            println!(
                "acceptance: {} / {}: unreduced residual {:.3e} {} tolerance {:.3e}: {}",
                spec.name,
                c.name,
                res.total,
                if ok { "<=" } else { ">" },
                c.tolerance,
                if ok { "ok" } else { "FAIL" }
            );
        }
    }
    if failed {
        std::process::exit(1);
    }
}
