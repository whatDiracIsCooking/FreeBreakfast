//! The CI response's inner solves over a block of k columns:
//! `inner_block [--lrsb <dir>] [--scratch <dir>]`.
//!
//! Skew water and decapentaene always; L-RSB when `--lrsb` names its
//! `md_step` directory (`Spec::lrsb`), else skipped and said. Each point
//! is converged through `fb-steps` into `--scratch`, then its H̃ built,
//! the three columns' first products taken, and their inner solves run one
//! at a time (k = 1) and in one block (k = 3)
//! (`fb_zvector_solves::inner_block`). Prints `inner_block.md`'s tables
//! and the acceptance lines: each column's inner residual, by one more
//! sigma, at or under its inner tolerance τ_j, at k = 1 and k = 3; and
//! each column's block w within `2 τ_j max M / θ` of its single solve's.
//! Exits 1 if one fails.

use std::path::{Path, PathBuf};

use fb_zvector_solves::inner_block::{Inner, Pass, install_logger, run};
use fb_zvector_solves::{Spec, converge};

fn row(what: &str, p: &Pass, tolerances: &[f64]) {
    let worst = (p.residuals.iter().zip(tolerances))
        .map(|(r, t)| r / t)
        .fold(0.0, f64::max);
    println!(
        "| {what} | {} | {} | {} | {} | {:.3} | {:.2} |",
        p.calls, p.vectors, p.sweeps, p.waits, p.seconds, worst
    );
}

fn tables(name: &str, r: &Inner, casscf: (usize, f64, f64)) {
    println!(
        "\n#### {name}\n\n{} pairs, {} determinants a root ({} in H̃'s layout), {} roots; CASSCF \
         {} macro iterations, |g| {:.1e}, {:.1} s; H̃'s build {} J/K passes, {:.2} s; the \
         largest preconditioner value a root [{}]\n",
        r.n_pairs,
        r.dim,
        r.length,
        r.roots,
        casscf.0,
        casscf.1,
        casscf.2,
        r.build.0,
        r.build.1,
        (r.most_m.iter())
            .map(|m| format!("{m:.3e}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let tau: Vec<f64> = r.columns.iter().map(|c| c.2).collect();
    println!(
        "| Inner solves | Sigma calls | Sigma vectors | Sweeps | Host waits | Seconds | Worst \
         residual / τ |"
    );
    println!("|---|---|---|---|---|---|---|");
    for (j, p) in r.alone.iter().enumerate() {
        row(&format!("k = 1: {}", r.columns[j].0), p, &tau[j..=j]);
    }
    row("**k = 1, the three calls**", &r.alone_total(), &tau);
    row("**k = 3, one block**", &r.block, &tau);
    println!(
        "\n| Column | t_j | τ_j | Residual, k = 1 | Residual, k = 3 | θ (smallest Ritz of M A) | \
         ‖w_3 − w_1‖ | Bar 2 τ_j max M / θ |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (j, c) in r.columns.iter().enumerate() {
        println!(
            "| {} | {:.3e} | {:.1e} | {:.3e} | {:.3e} | {:.4e} | {:.3e} | {:.3e} |",
            c.0,
            c.1,
            c.2,
            r.alone[j].residuals[0],
            r.block.residuals[j],
            r.block.ritz[j].min(r.alone[j].ritz[0]),
            r.differences[j],
            r.bars[j]
        );
    }
    println!(
        "\n| Vectors | One call, one wait: s | a vector | A call a vector, a wait each: s | a \
         vector |"
    );
    println!("|---|---|---|---|---|");
    for t in &r.timings {
        let v = t.vectors as f64;
        println!(
            "| {} | {:.3e} | {:.3e} | {:.3e} | {:.3e} |",
            t.vectors,
            t.one_call,
            t.one_call / v,
            t.a_call_each,
            t.a_call_each / v
        );
    }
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
                eprintln!("usage: inner_block [--lrsb <dir>] [--scratch <dir>]; not {other}");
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
    let mut lines = Vec::new();
    for spec in &specs {
        let point = converge(spec, &scratch).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let casscf = (point.iterations, point.gradient_norm, point.seconds);
        println!(
            "{}: E {:?} at weights {:?}",
            point.name, point.energies, point.weights
        );
        let r = run(&point).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        tables(&spec.name, &r, casscf);
        for (j, c) in r.columns.iter().enumerate() {
            for (k, residual) in [(1, r.alone[j].residuals[0]), (3, r.block.residuals[j])] {
                let ok = residual <= c.2;
                failed |= !ok;
                lines.push(format!(
                    "acceptance: {} / {} / k = {k}: inner residual {residual:.3e} {} τ_j \
                     {:.1e}: {}",
                    spec.name,
                    c.0,
                    if ok { "<=" } else { ">" },
                    c.2,
                    if ok { "ok" } else { "FAIL" }
                ));
            }
            let (d, bar) = (r.differences[j], r.bars[j]);
            let ok = d <= bar;
            failed |= !ok;
            lines.push(format!(
                "acceptance: {} / {}: ‖w_3 − w_1‖ {d:.3e} {} 2 τ_j max M / θ {bar:.3e}: {}",
                spec.name,
                c.0,
                if ok { "<=" } else { ">" },
                if ok { "ok" } else { "FAIL" }
            ));
        }
    }
    println!();
    for line in &lines {
        println!("{line}");
    }
    if failed {
        std::process::exit(1);
    }
}
