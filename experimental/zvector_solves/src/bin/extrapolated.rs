//! The carried start extrapolated over two points, 2 λ₁′ − λ₀′:
//! `extrapolated [--lrsb <dir>] [--verlet <dir>] [--scratch <dir>]`
//! (#5414, #5982).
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
//!
//! With `--verlet <dir>` (#5982) the path is curved: x₂ is
//! `<dir>/decapentaene_x2.xyz` and `<dir>/lrsb_x2.xyz`, one position-Verlet
//! step from x₀ and x₁ on root 1's gradient at x₁ (`verlet.py`), and water,
//! which has no such step, is not run; the binary prints |x₂ − (2 x₁ − x₀)|.
//! On either path, k = 2 runs one more row, the coupled PCG from the
//! extrapolated λ₀ (`coupled_carried`'s solve), and the binary prints each
//! case's sums over its three columns.

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_zvector_solves::extrapolated::{COUPLED_EXTRAPOLATED, Extrapolated, Lambdas, run};
use fb_zvector_solves::path::{Along, points, points_through, read_xyz};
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

/// |x₂ − (2 x₁ − x₀)| over every atom, and |x₁ − x₀|, in Ångström.
fn curvature(x0: &Path, x1: &Path, x2: &Path) -> (f64, f64) {
    let read = |p: &Path| read_xyz(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let (a, b, c) = (read(x0), read(x1), read(x2));
    assert!(
        a.len() == b.len() && b.len() == c.len(),
        "x0, x1 and x2: not the same atoms"
    );
    let (mut off, mut step) = (0.0, 0.0);
    for ((p, q), r) in a.iter().zip(&b).zip(&c) {
        for i in 0..3 {
            off += (r.1[i] - (2.0 * q.1[i] - p.1[i])).powi(2);
            step += (q.1[i] - p.1[i]).powi(2);
        }
    }
    (f64::sqrt(off), f64::sqrt(step))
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
    let (mut lrsb, mut verlet, mut scratch) = (None, None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lrsb" => lrsb = args.next().map(PathBuf::from),
            "--verlet" => verlet = args.next().map(PathBuf::from),
            "--scratch" => scratch = args.next().map(PathBuf::from),
            other => {
                eprintln!(
                    "usage: extrapolated [--lrsb <dir>] [--verlet <dir>] [--scratch <dir>]; \
                     not {other}"
                );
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
    let mut cases = Vec::new();
    if verlet.is_none() {
        cases.push((
            Spec::water(&root),
            water_moved(&root, &scratch),
            "water",
            true,
        ));
    }
    cases.extend([(
        Spec::decapentaene(&root),
        root.join("experimental/step_redundancy/moved.xyz"),
        "decapentaene",
        true,
    )]);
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
    let mut sums = Vec::new();
    for (spec, moved, short, gated) in &cases {
        let dir = scratch.join(short);
        std::fs::create_dir_all(&dir).expect("the case's scratch");
        let along = match &verlet {
            Some(v) => {
                let x2 = v.join(format!("{short}_x2.xyz"));
                let (off, step) = curvature(&spec.xyz, moved, &x2);
                println!(
                    "\n{}: x₂ {}; |x₂ − (2 x₁ − x₀)| {off:.4e} Å ({:.4e} bohr), |x₁ − x₀| \
                     {step:.4e} Å, ratio {:.3e}",
                    spec.name,
                    x2.display(),
                    off * BOHR_PER_ANGSTROM,
                    off / step
                );
                points_through(spec, &[moved.clone(), x2], &dir)
            }
            None => points(spec, moved, &dir),
        };
        let along = along.unwrap_or_else(|e| panic!("{}: {e}", spec.name));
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
                        "| {} | {} | {} | {} | {} | {} | {} / {} / {} / {} |",
                        spec.name,
                        column.name,
                        of("cold, 1e-6"),
                        of("carried"),
                        of("extrapolated"),
                        of(COUPLED_EXTRAPOLATED),
                        passes("cold, 1e-6"),
                        passes("carried"),
                        passes("extrapolated"),
                        passes(COUPLED_EXTRAPOLATED),
                    ));
                }
                for name in [
                    "cold, 1e-6",
                    "carried",
                    "extrapolated",
                    COUPLED_EXTRAPOLATED,
                ] {
                    let rows: Vec<_> = e.rows.iter().filter(|r| r.name == name).collect();
                    if !rows.is_empty() {
                        sums.push(format!(
                            "| {} | {name} | {} | {} | {:.2} |",
                            spec.name,
                            rows.iter().map(|r| r.solved.products).sum::<usize>(),
                            rows.iter().map(|r| r.solved.passes).sum::<usize>(),
                            rows.iter().map(|r| r.solved.seconds).sum::<f64>(),
                        ));
                    }
                }
            }
        }
    }
    println!(
        "\n### k = 2, products a solve at 1e-6\n\n| Case | Column | Cold | Carried | \
         Extrapolated | Coupled, extrapolated λ₀ | J/K passes (cold / carried / extrapolated / \
         coupled) |\n|---|---|---|---|---|---|---|"
    );
    for line in &summary {
        println!("{line}");
    }
    println!(
        "\n### k = 2, the three columns' sums\n\n| Case | Row | Products | J/K passes | Seconds \
         |\n|---|---|---|---|---|"
    );
    for line in &sums {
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
