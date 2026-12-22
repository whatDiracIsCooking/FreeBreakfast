//! λ carried from the last point as a residual correction, and its ρ
//! with no probe: `carried [--lrsb <dir>] [--scratch <dir>]` (#4858).
//!
//! The cases are `path`'s (#4853): skew water (x₁ its first hydrogen
//! moved +0.02 bohr along x) and decapentaene
//! (`experimental/step_redundancy/moved.xyz`) always; L-RSB when `--lrsb`
//! names its `md_step` directory, x₀ the converged run's geometry
//! (`<dir>/../261213/02_energy/out/LRSB_S1_trans.xyz`), x₁
//! `<dir>/lrsb_md.xyz`. At each of x_k = x₀ + k (x₁ − x₀), k = 0, 1, 2,
//! `carried::run`: the two physical columns cold, then from k = 1 the
//! carried λ (and from k = 2 its second order), the probe once, and the
//! carried ρ alone and with the carried λ. Prints `carried.md`'s tables
//! and the `acceptance:` lines, and exits 1 if a gated one fails (L-RSB's
//! are said, not gated).

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_zvector_solves::carried::{Carried, Carry, run};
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
    c: &Carried,
    handed: Option<f64>,
    gated: bool,
    lines: &mut Vec<String>,
) -> bool {
    let (p, r) = (&along.point, &c.results);
    let mut failed = false;
    println!(
        "\n#### k = {}\n\nCASSCF {} macro iterations, |g| {:.1e}, {:.1} s; {} pairs, {} \
         determinants a root; H̃'s build {} J/K passes, {:.2} s\n",
        along.k, p.iterations, p.gradient_norm, p.seconds, r.n_pairs, r.dim, r.build.0, r.build.1
    );
    println!(
        "| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host \
         waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for (j, column) in r.columns.iter().enumerate() {
        let (cold, res) = (&r.solved[j], &r.residuals[j]);
        let t = column.tolerance;
        let ok = res.total <= t;
        failed |= gated && !ok;
        lines.push(format!(
            "acceptance: {name} / k = {} / {} / cold: unreduced residual {:.3e} {} tolerance \
             {t:.3e}: {}",
            along.k,
            column.name,
            res.total,
            if ok { "<=" } else { ">" },
            verdict(ok, gated)
        ));
        println!(
            "| {} | cold | 1 | {} | {:.3} | |",
            column.name,
            cost(cold),
            res.total / t
        );
        let bar = 2.0 * t / cold.rho;
        for v in c.variants.iter().filter(|v| v.column == j) {
            let ok = v.residual.total <= t;
            let d = distance(&v.solved, cold);
            let near = d <= bar;
            failed |= gated && !(ok && near);
            lines.push(format!(
                "acceptance: {name} / k = {} / {} / {}: unreduced residual {:.3e} {} tolerance \
                 {t:.3e}: {}",
                along.k,
                column.name,
                v.name,
                v.residual.total,
                if ok { "<=" } else { ">" },
                verdict(ok, gated)
            ));
            lines.push(format!(
                "acceptance: {name} / k = {} / {} / {}: ‖λ − λ_cold‖ {d:.3e} {} 2 t / ρ \
                 {bar:.3e} (ρ {:.4e}): {}",
                along.k,
                column.name,
                v.name,
                if near { "<=" } else { ">" },
                cold.rho,
                verdict(near, gated)
            ));
            let start = if v.name == "carried ρ" {
                "1".to_owned()
            } else {
                format!("{:.3e}", v.start)
            };
            println!(
                "| {} | {} | {start} | {} | {:.3} | {:.3} |",
                column.name,
                v.name,
                cost(&v.solved),
                v.residual.total / t,
                d / bar
            );
        }
    }
    // `probe` counts its products as both `products` and `probe`.
    let pr = Solved {
        products: 0,
        ..c.probe.clone()
    };
    println!(
        "| (both) | probe, once (shared) | | {} | ρ_k {:.4e}{} |",
        cost(&pr),
        pr.rho,
        handed.map_or(String::new(), |h| format!(
            "; ρ_(k−1) handed over {h:.4e}, ρ_(k−1) / ρ_k {:.4}",
            h / pr.rho
        ))
    );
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
                eprintln!("usage: carried [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-carried-{}", std::process::id()))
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
            let c =
                run(&along, k, &carry).unwrap_or_else(|e| panic!("{}: {e}", along[k].point.name));
            let handed = carry.last().map(|h| h.rho);
            failed |= table(&spec.name, &along[k], &c, handed, *gated, &mut lines);
            carry.push(Carry {
                lambda: (c.results.solved.iter())
                    .map(|s| (s.orbital.clone(), s.ci.clone()))
                    .collect(),
                rho: c.probe.rho,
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
