//! Points along a step, and λ's transport between them:
//! `path [--lrsb <dir>] [--scratch <dir>]` (#4853).
//!
//! Skew water (`examples/water_cs.xyz`, x₁ its first hydrogen moved
//! +0.02 bohr along x) and decapentaene (x₁
//! `experimental/step_redundancy/moved.xyz`) always; L-RSB when `--lrsb`
//! names its `md_step` directory, x₀ the converged run's geometry
//! (`<dir>/../261213/02_energy/out/LRSB_S1_trans.xyz`), x₁
//! `<dir>/lrsb_md.xyz`. At each of x_k = x₀ + k (x₁ − x₀), k = 0, 1, 2:
//! the carried CASSCF, the two physical columns' baseline solves and their
//! unreduced residuals; then `transport` from each point to itself (the
//! identity) and to the next, and how far the carried λ is from the one
//! solved there. Prints `path.md`'s tables and the `acceptance:` lines,
//! and exits 1 if a gated one fails (L-RSB's are said, not gated).

use std::path::{Path, PathBuf};

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_zvector_solves::path::{Along, points, relative, root_overlaps, solve, transport};
use fb_zvector_solves::{Results, Spec, install_logger};

/// `transport(λ, k → k)` is the identity to this, relative to ‖λ‖.
const IDENTITY: f64 = 1e-12;

/// Skew water's x₁: its first hydrogen moved +0.02 bohr along x.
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

fn table(along: &Along, r: &Results) {
    let p = &along.point;
    println!(
        "\n#### k = {}\n\nCASSCF {} macro iterations, |g| {:.1e}, {:.1} s; E {:?}; {} pairs, {} \
         determinants a root; H̃'s build {} J/K passes, {:.2} s\n",
        along.k,
        p.iterations,
        p.gradient_norm,
        p.seconds,
        p.energies,
        r.n_pairs,
        r.dim,
        r.build.0,
        r.build.1
    );
    println!(
        "| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's \
         residual |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for ((c, s), res) in r.columns.iter().zip(&r.solved).zip(&r.residuals) {
        println!(
            "| {} | {:.2e} | {} | {} | {} | {} | {:.2} | {:.2e} |",
            c.name,
            c.tolerance,
            s.products + s.probe,
            s.probe,
            s.counts.solve_sigmas + s.counts.derivative_sigmas,
            s.passes,
            s.seconds,
            res.total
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
                eprintln!("usage: path [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-path-{}", std::process::id()))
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
        let mut solved = Vec::new();
        for at in &along {
            let results = solve(at).unwrap_or_else(|e| panic!("{}: {e}", at.point.name));
            table(at, &results);
            for (c, res) in results.columns.iter().zip(&results.residuals) {
                let ok = res.total <= c.tolerance;
                failed |= *gated && !ok;
                lines.push(format!(
                    "acceptance: {} / k = {} / {}: unreduced residual {:.3e} {} tolerance {:.3e}: \
                     {}",
                    spec.name,
                    at.k,
                    c.name,
                    res.total,
                    if ok { "<=" } else { ">" },
                    c.tolerance,
                    match (ok, gated) {
                        (true, true) => "ok",
                        (false, true) => "FAIL",
                        (true, false) => "ok (not gated)",
                        (false, false) => "over (not gated)",
                    }
                ));
            }
            solved.push(results);
        }

        // The transport: each point to itself, then to the next.
        println!(
            "\n| From k | Column | ‖T(λ, k → k) − λ‖ / ‖λ‖ | ‖λ_{{k+1}} − T(λ_k)‖ / ‖λ_{{k+1}}‖ | \
             ‖λ_{{k+1}} − λ_k‖ / ‖λ_{{k+1}}‖ | Roots' overlaps k, k + 1 |"
        );
        println!("|---|---|---|---|---|---|");
        for (k, at) in along.iter().enumerate() {
            for (j, c) in solved[k].columns.iter().enumerate() {
                // The coupling's column is bilinear in roots 0 and 1.
                let pair = (j == 1).then_some((0, 1));
                let s = &solved[k].solved[j];
                let lambda = (&s.orbital[..], &s.ci[..]);
                let same = transport(at, at, lambda, pair).expect("the identity's transport");
                let identity = relative((&same.0, &same.1), lambda);
                let ok = identity <= IDENTITY;
                failed |= *gated && !ok;
                lines.push(format!(
                    "acceptance: {} / k = {k} / {}: ‖transport(λ, k → k) − λ‖ / ‖λ‖ {identity:.3e} \
                     {} {IDENTITY:.0e}: {}",
                    spec.name,
                    c.name,
                    if ok { "<=" } else { ">" },
                    match (ok, gated) {
                        (true, true) => "ok",
                        (false, true) => "FAIL",
                        (true, false) => "ok (not gated)",
                        (false, false) => "over (not gated)",
                    }
                ));
                let (carried, raw, overlaps) = match along.get(k + 1) {
                    Some(next) => {
                        let t = &solved[k + 1].solved[j];
                        let there = (&t.orbital[..], &t.ci[..]);
                        let moved =
                            transport(at, next, lambda, pair).expect("the step's transport");
                        let o: Vec<String> = root_overlaps(at, next)
                            .iter()
                            .map(|v| format!("{v:.6}"))
                            .collect();
                        (
                            format!("{:.3e}", relative((&moved.0, &moved.1), there)),
                            format!("{:.3e}", relative(lambda, there)),
                            o.join(", "),
                        )
                    }
                    None => ("".into(), "".into(), "".into()),
                };
                println!(
                    "| {k} | {} | {identity:.2e} | {carried} | {raw} | {overlaps} |",
                    c.name
                );
            }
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
