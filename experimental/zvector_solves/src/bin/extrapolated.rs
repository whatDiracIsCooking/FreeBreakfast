//! The carried start extrapolated over two points, 2 λ₁′ − λ₀′:
//! `extrapolated [--lrsb <dir>] [--scratch <dir>]` (#5414).
//!
//! The cases are `path`'s (#4853): skew water (x₁ its first hydrogen
//! moved +0.02 bohr along x) and decapentaene
//! (`experimental/step_redundancy/moved.xyz`) always; L-RSB when `--lrsb`
//! names its `md_step` directory, x₀ the converged run's geometry
//! (`<dir>/../261213/02_energy/out/LRSB_S1_trans.xyz`), x₁
//! `<dir>/lrsb_md.xyz`. When `lrsb_carried.toml`'s `input` names no
//! directory on this machine (it is the workstation's absolute path), the
//! run beside x₀ is taken. At each of x_k = x₀ + k (x₁ − x₀), k = 0, 1, 2,
//! `extrapolated::run`: the three physical columns cold at 1e-10, then at
//! 1e-6 cold, carried (k ≥ 1) and extrapolated (k = 2). Prints
//! `extrapolated.md`'s tables and the `acceptance:` lines, and exits 1 if
//! a gated one fails (L-RSB's are said, not gated).

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_zvector_solves::extrapolated::{Extrapolated, Lambdas, run};
use fb_zvector_solves::path::{Along, points};
use fb_zvector_solves::{Solved, Spec, install_logger};

/// Skew water's x₁: its first hydrogen moved +0.02 bohr along x (`path`'s).
fn water_moved(root: &Path, scratch: &Path) -> PathBuf {
    let text = std::fs::read_to_string(root.join("examples/water_cs.xyz")).expect("water_cs.xyz");
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let fields: Vec<String> = lines[3].split_whitespace().map(str::to_owned).collect();
    let x: f64 = fields[1].parse().expect("a coordinate");
    lines[1] = "examples/water_cs.xyz with its first H moved +0.02 bohr along x (Angstrom)".into();
    lines[3] = format!(
        "{} {:.9} {} {}",
        fields[0],
        x + 0.02 / BOHR_PER_ANGSTROM,
        fields[2],
        fields[3]
    );
    let to = scratch.join("water_moved.xyz");
    std::fs::write(&to, lines.join("\n") + "\n").expect("the moved water");
    to
}

/// ‖x − y‖ over a λ's orbital and CI rows together.
fn distance(x: &Solved, y: &Solved) -> f64 {
    (x.orbital.iter().zip(&y.orbital))
        .chain(x.ci.iter().zip(&y.ci))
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

fn cost(s: &Solved) -> String {
    format!(
        "{} | {} | {} | {} | {} | {:.2}",
        s.products + s.probe,
        s.probe,
        s.counts.solve_sigmas + s.counts.derivative_sigmas,
        s.passes,
        s.waits,
        s.seconds
    )
}

/// The point's table, and its acceptance lines into `lines`; whether a
/// gated one failed.
fn table(
    name: &str,
    along: &Along,
    e: &Extrapolated,
    gated: bool,
    lines: &mut Vec<String>,
) -> bool {
    let p = &along.point;
    let mut failed = false;
    println!(
        "\n#### k = {}\n\nCASSCF {} macro iterations, |g| {:.1e}, {:.1} s; {} pairs, {} \
         determinants a root; H̃'s build {} J/K passes, {:.2} s\n",
        along.k, p.iterations, p.gradient_norm, p.seconds, e.n_pairs, e.dim, e.build.0, e.build.1
    );
    println!(
        "| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host \
         waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    let rho = e.cold[0].rho;
    for (j, column) in e.columns.iter().enumerate() {
        let (cold, res) = (&e.cold[j], &e.residuals[j]);
        let t = column.tolerance;
        let ok = res.total <= t;
        failed |= gated && !ok;
        lines.push(format!(
            "acceptance: {name} / k = {} / {} / cold, 1e-10: unreduced residual {:.3e} {} \
             tolerance {t:.3e}: {}",
            along.k,
            column.name,
            res.total,
            if ok { "<=" } else { ">" },
            verdict(ok, gated)
        ));
        println!(
            "| {} | cold, 1e-10 | 1 | {} | {:.3} | |",
            column.name,
            cost(cold),
            res.total / t
        );
        for row in e.rows.iter().filter(|r| r.column == j) {
            let t = row.tolerance;
            let bar = 2.0 * t / rho;
            let ok = row.residual.total <= t;
            let d = distance(&row.solved, cold);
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
                "acceptance: {name} / k = {} / {} / {}: ‖λ − λ_cold‖ {d:.3e} {} 2 t / ρ \
                 {bar:.3e} (ρ {rho:.4e}): {}",
                along.k,
                column.name,
                row.name,
                if near { "<=" } else { ">" },
                verdict(near, gated)
            ));
            println!(
                "| {} | {} | {:.3e} | {} | {:.3} | {:.3} |",
                column.name,
                row.name,
                row.start,
                cost(&row.solved),
                row.residual.total / t,
                d / bar
            );
        }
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
                eprintln!("usage: extrapolated [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-extrapolated-{}", std::process::id()))
    });
    std::fs::create_dir_all(&scratch).expect("the scratch directory");
    let mut cases = vec![
        (
            Spec::water(&root),
            water_moved(&root, &scratch),
            "water",
            true,
        ),
        (
            Spec::decapentaene(&root),
            root.join("experimental/step_redundancy/moved.xyz"),
            "decapentaene",
            true,
        ),
    ];
    match &lrsb {
        Some(dir) => {
            let mut spec = Spec::lrsb(dir).expect("the L-RSB inputs");
            let beside = dir.join("../261213/02_energy/out");
            if spec.input.as_ref().is_none_or(|i| !i.is_dir()) {
                spec.input = Some(beside.clone());
            }
            spec.xyz = beside.join("LRSB_S1_trans.xyz");
            cases.push((spec, dir.join("lrsb_md.xyz"), "lrsb", false));
        }
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    let mut failed = false;
    let mut lines = Vec::new();
    let mut summary = Vec::new();
    for (spec, moved, short, gated) in &cases {
        let dir = scratch.join(short);
        std::fs::create_dir_all(&dir).expect("the case's scratch");
        let along = points(spec, moved, &dir).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        println!("\n### {}", spec.name);
        let mut before: Vec<Lambdas> = Vec::new();
        for k in 0..along.len() {
            let e =
                run(&along, k, &before).unwrap_or_else(|e| panic!("{}: {e}", along[k].point.name));
            failed |= table(&spec.name, &along[k], &e, *gated, &mut lines);
            // What a trajectory at 1e-6 writes: the carried row's λ, the
            // cold 1e-6 one at k = 0.
            let written = if k == 0 { "cold, 1e-6" } else { "carried" };
            before.push(
                (e.rows.iter())
                    .filter(|r| r.name == written)
                    .map(|r| (r.solved.orbital.clone(), r.solved.ci.clone()))
                    .collect(),
            );
            if k + 1 == along.len() {
                for (j, column) in e.columns.iter().enumerate() {
                    let of = |name: &str| {
                        e.rows
                            .iter()
                            .find(|r| r.column == j && r.name == name)
                            .map_or(0, |r| r.solved.products)
                    };
                    let passes = |name: &str| {
                        e.rows
                            .iter()
                            .find(|r| r.column == j && r.name == name)
                            .map_or(0, |r| r.solved.passes)
                    };
                    summary.push(format!(
                        "| {} | {} | {} | {} | {} | {} / {} / {} |",
                        spec.name,
                        column.name,
                        of("cold, 1e-6"),
                        of("carried"),
                        of("extrapolated"),
                        passes("cold, 1e-6"),
                        passes("carried"),
                        passes("extrapolated"),
                    ));
                }
            }
        }
    }
    println!(
        "\n### k = 2, products of H̃ a solve at 1e-6\n\n| Case | Column | Cold | Carried | \
         Extrapolated | J/K passes (cold / carried / extrapolated) |\n|---|---|---|---|---|---|"
    );
    for line in &summary {
        println!("{line}");
    }
    println!();
    for line in &lines {
        println!("{line}");
    }
    if failed {
        std::process::exit(1);
    }
}
