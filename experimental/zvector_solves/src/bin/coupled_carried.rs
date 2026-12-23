//! The coupled PCG from a carried (x, δ) beside the block solve's carried
//! start and the coupled PCG cold, at `response_tolerance` 1e-6:
//! `coupled_carried [--lrsb <dir>] [--scratch <dir>]` (#5415).
//!
//! The cases are `path`'s (#4853) but water: decapentaene
//! (`experimental/step_redundancy/moved.xyz`) always; L-RSB when `--lrsb`
//! names its `md_step` directory, x₀ the converged run's geometry
//! (`<dir>/../261213/02_energy/out/LRSB_S1_trans.xyz`), x₁
//! `<dir>/lrsb_md.xyz`. At each of x_k = x₀ + k (x₁ − x₀), k = 0, 1, 2,
//! `coupled_carried::run`. Prints `coupled_carried.md`'s tables and the
//! `acceptance:` lines, and exits 1 if a gated one fails (L-RSB's are
//! said, not gated).

use std::path::{Path, PathBuf};

use fb_zvector_solves::coupled_carried::{Carry, Point, run};
use fb_zvector_solves::install_logger;
use fb_zvector_solves::path::{Along, points};
use fb_zvector_solves::{Solved, Spec};

/// ‖x − y‖ over a λ's orbital and CI rows together.
fn distance((xo, xc): (&[f64], &[f64]), y: &Solved) -> f64 {
    (xo.iter().zip(&y.orbital))
        .chain(xc.iter().zip(&y.ci))
        .map(|(p, q)| (p - q).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn verdict(ok: bool, gated: bool) -> &'static str {
    match (ok, gated) {
        (true, true) => "ok",
        (false, true) => "FAIL",
        (true, false) => "ok (not gated)",
        (false, false) => "over (not gated)",
    }
}

/// The point's table, and its acceptance lines into `lines`; whether a
/// gated one failed.
fn table(name: &str, along: &Along, r: &Point, gated: bool, lines: &mut Vec<String>) -> bool {
    let p = &along.point;
    let mut failed = false;
    println!(
        "\n#### k = {}\n\nCASSCF {} macro iterations, |g| {:.1e}, {:.1} s; {} pairs, {} \
         determinants a root; H̃'s build {} J/K passes, {:.2} s; ρ {:.4e}{}\n",
        along.k,
        p.iterations,
        p.gradient_norm,
        p.seconds,
        r.n_pairs,
        r.dim,
        r.build.0,
        r.build.1,
        r.rho,
        if along.k == 0 {
            " (the cold block solve's probe)"
        } else {
            " (handed over)"
        }
    );
    println!(
        "| Column | Solve | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | \
         Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for (j, column) in r.columns.iter().enumerate() {
        let (reference, res) = (&r.reference[j], &r.reference_residuals[j]);
        let t_ref = r.reference_columns[j].tolerance;
        let ok = res.total <= t_ref;
        failed |= gated && !ok;
        lines.push(format!(
            "acceptance: {name} / k = {} / {} / reference: unreduced residual {:.3e} {} \
             tolerance {t_ref:.3e}: {}",
            along.k,
            column.name,
            res.total,
            if ok { "<=" } else { ">" },
            verdict(ok, gated)
        ));
        let t = column.tolerance;
        let bar = 2.0 * t / r.rho;
        let mut carried_distance = None;
        for row in r.rows.iter().filter(|row| row.column == j) {
            let ok = row.residual.total <= t;
            let d = distance((&row.lambda.0, &row.lambda.1), reference);
            if row.name == "carried" {
                carried_distance = Some(d);
            }
            let near = d <= bar;
            failed |= gated && !(ok && near);
            lines.push(format!(
                "acceptance: {name} / k = {} / {} / {}: unreduced residual {:.3e} {} tolerance \
                 {t:.3e}: {}",
                along.k,
                column.name,
                row.name,
                row.residual.total,
                if ok { "<=" } else { ">" },
                verdict(ok, gated)
            ));
            lines.push(format!(
                "acceptance: {name} / k = {} / {} / {}: ‖λ − λ_ref‖ {d:.3e} {} 2 t / ρ {bar:.3e} \
                 (ρ {:.4e}){}: {}",
                along.k,
                column.name,
                row.name,
                if near { "<=" } else { ">" },
                r.rho,
                match (row.name, carried_distance) {
                    ("coupled_carried", Some(c)) =>
                        format!("; carried's {c:.3e}, ratio {:.3}", d / c),
                    _ => String::new(),
                },
                verdict(near, gated)
            ));
            let start = if row.start == 1.0 {
                "1".to_owned()
            } else {
                format!("{:.3e}", row.start)
            };
            println!(
                "| {} | {} | {start} | {} | {} | {} | {} | {} | {:.2} | {:.3} | {:.4} |",
                column.name,
                row.name,
                row.products,
                row.probe,
                row.sigmas,
                row.passes,
                row.waits,
                row.seconds,
                row.residual.total / t,
                d / bar
            );
        }
        println!(
            "| {} | reference (block, 1e-10, cold) | 1 | {} | {} | {} | {} | {} | {:.2} | {:.3} \
             of {t_ref:.2e} | |",
            column.name,
            reference.products + reference.probe,
            reference.probe,
            reference.counts.solve_sigmas + reference.counts.derivative_sigmas,
            reference.passes,
            reference.waits,
            reference.seconds,
            res.total / t_ref
        );
    }
    // The point's sums over both columns, a solve.
    let mut names: Vec<&str> = Vec::new();
    for row in &r.rows {
        if !names.contains(&row.name) {
            names.push(row.name);
        }
    }
    println!(
        "\n| Solve (both columns) | Products | J/K passes | Sigmas | Seconds |\n|---|---|---|---|---|"
    );
    for n in names {
        let rows: Vec<_> = r.rows.iter().filter(|row| row.name == n).collect();
        println!(
            "| {n} | {} | {} | {} | {:.2} |",
            rows.iter().map(|row| row.products).sum::<usize>(),
            rows.iter().map(|row| row.passes).sum::<usize>(),
            rows.iter().map(|row| row.sigmas).sum::<usize>(),
            rows.iter().map(|row| row.seconds).sum::<f64>()
        );
    }
    failed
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
                eprintln!("usage: coupled_carried [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-coupled-carried-{}", std::process::id()))
    });
    std::fs::create_dir_all(&scratch).expect("the scratch directory");
    let mut cases = vec![(
        Spec::decapentaene(&root),
        root.join("experimental/step_redundancy/moved.xyz"),
        "decapentaene",
        true,
    )];
    match &lrsb {
        Some(dir) => {
            let mut spec = Spec::lrsb(dir).expect("the L-RSB inputs");
            spec.xyz = dir.join("../261213/02_energy/out/LRSB_S1_trans.xyz");
            cases.push((spec, dir.join("lrsb_md.xyz"), "lrsb", false));
        }
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    let mut failed = false;
    let mut lines = Vec::new();
    for (spec, moved, short, gated) in &cases {
        let dir = scratch.join(short);
        std::fs::create_dir_all(&dir).expect("the case's scratch");
        let along = points(spec, moved, &dir).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        println!("\n### {}", spec.name);
        let mut carry: Vec<Carry> = Vec::new();
        for k in 0..along.len() {
            let r =
                run(&along, k, &carry).unwrap_or_else(|e| panic!("{}: {e}", along[k].point.name));
            failed |= table(&spec.name, &along[k], &r, *gated, &mut lines);
            let pick = |name: &str, fallback: &str| -> Vec<(Vec<f64>, Vec<f64>)> {
                let named: Vec<_> = (r.rows.iter())
                    .filter(|row| row.name == name)
                    .map(|row| row.lambda.clone())
                    .collect();
                if named.is_empty() {
                    (r.rows.iter())
                        .filter(|row| row.name == fallback)
                        .map(|row| row.lambda.clone())
                        .collect()
                } else {
                    named
                }
            };
            carry.push(Carry {
                block: pick("carried", "block, cold"),
                coupled: pick("coupled_carried", "coupled, cold"),
                rho: r.rho,
            });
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
