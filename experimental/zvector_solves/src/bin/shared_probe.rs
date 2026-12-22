//! One probe a point against one a call: `shared_probe [--lrsb <dir>]
//! [--scratch <dir>]`.
//!
//! Each point as the `baseline` binary converges it, then in one plan
//! today's three `BlockTenants::solve` calls and `shared_probe`'s probe
//! once and three columns after it, on the same H̃. Prints the tables
//! `shared_probe.md` holds, and one acceptance line a column of the
//! shared-probe solve: `ok` when the harness's unreduced residual is at or
//! under the column's tolerance. Exits 1 if one is not.

use std::path::{Path, PathBuf};

use fb_zvector_solves::shared_probe::{Compared, run};
use fb_zvector_solves::{Solved, Spec, converge, install_logger};

fn sigmas(s: &Solved) -> usize {
    s.counts.solve_sigmas + s.counts.derivative_sigmas
}

fn relative(a: &Solved, b: &Solved) -> f64 {
    let (mut d, mut n) = (0.0, 0.0);
    for (x, y) in a
        .orbital
        .iter()
        .chain(&a.ci)
        .zip(b.orbital.iter().chain(&b.ci))
    {
        d += (x - y) * (x - y);
        n += y * y;
    }
    (d / n).sqrt()
}

fn row(what: &str, s: &Solved, products: usize, tail: &str) {
    println!(
        "| {what} | {products} | {} | {} | {} | {} | {:.2} | {tail} |",
        s.counts.sweeps,
        sigmas(s),
        s.passes,
        s.waits,
        s.seconds
    );
}

fn table(name: &str, c: &Compared, casscf: (usize, f64, f64)) {
    let b = &c.baseline;
    println!(
        "\n### {name}\n\n{} pairs, {} determinants a root; CASSCF {} macro iterations, |g| {:.1e}, \
         {:.1} s; H̃'s build {} J/K passes, {:.2} s\n",
        b.n_pairs, b.dim, casscf.0, casscf.1, casscf.2, b.build.0, b.build.1
    );
    println!(
        "| Column, solve | Products of H̃ (probe's) | Sweeps | Sigmas | J/K passes | Host waits | \
         Seconds | Unreduced residual / tolerance; ‖λ − λ_baseline‖ / ‖λ_baseline‖ |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    row(
        "probe, once (shared)",
        &c.probe,
        c.probe.products,
        &format!("ρ {:.3e}", c.probe.rho),
    );
    for (j, column) in b.columns.iter().enumerate() {
        let (was, now) = (&b.solved[j], &c.shared[j]);
        row(
            &format!("{}, baseline", column.name),
            was,
            was.products + was.probe,
            &format!(
                "{:.2e} / {:.2e} (probe {} products)",
                b.residuals[j].total, column.tolerance, was.probe
            ),
        );
        row(
            &format!("{}, shared probe", column.name),
            now,
            now.products,
            &format!(
                "{:.2e} / {:.2e}; {:.2e}",
                c.residuals[j].total,
                column.tolerance,
                relative(now, was)
            ),
        );
    }
    let sum = |solved: &mut dyn Iterator<Item = &Solved>, probe: bool| {
        solved.fold((0, 0, 0, 0, 0, 0.0), |t, s| {
            (
                t.0 + s.products + if probe { s.probe } else { 0 },
                t.1 + s.counts.sweeps,
                t.2 + sigmas(s),
                t.3 + s.passes,
                t.4 + s.waits,
                t.5 + s.seconds,
            )
        })
    };
    let was = sum(&mut b.solved.iter(), true);
    let now = sum(&mut std::iter::once(&c.probe).chain(&c.shared), false);
    for (what, t) in [("**all, baseline**", was), ("**all, shared probe**", now)] {
        println!(
            "| {what} | {} | {} | {} | {} | {} | {:.2} | |",
            t.0, t.1, t.2, t.3, t.4, t.5
        );
    }
    let probes: Vec<String> = b.solved.iter().map(|s| s.probe.to_string()).collect();
    println!(
        "\nThe probe's products: {} a call in the baseline ({} in all), {} once here.",
        probes.join(", "),
        b.solved.iter().map(|s| s.probe).sum::<usize>(),
        c.probe.products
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
                eprintln!("usage: shared_probe [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-shared-probe-{}", std::process::id()))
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
        let compared = run(&point).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        table(&spec.name, &compared, casscf);
        println!();
        for (c, res) in compared.baseline.columns.iter().zip(&compared.residuals) {
            let ok = res.total <= c.tolerance;
            failed |= !ok;
            println!(
                "acceptance: {} / {}: shared probe's unreduced residual {:.3e} {} tolerance \
                 {:.3e}: {}",
                spec.name,
                c.name,
                res.total,
                if ok { "<=" } else { ">" },
                c.tolerance,
                if ok { "ok" } else { "FAIL" }
            );
        }
        println!(
            "acceptance: {}: the probe's products once a point: {} (the baseline's {} over three \
             calls)",
            spec.name,
            compared.probe.products,
            compared
                .baseline
                .solved
                .iter()
                .map(|s| s.probe)
                .sum::<usize>()
        );
    }
    if failed {
        std::process::exit(1);
    }
}
