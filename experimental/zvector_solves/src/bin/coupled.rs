//! The coupled orbital–CI PCG beside the baseline:
//! `coupled [--lrsb <dir>] [--scratch <dir>]`.
//!
//! Each point is converged through `fb-steps` as the baseline's binary
//! converges it, then one plan builds its H̃, solves its three columns by
//! `BlockTenants::solve` (the baseline), takes the probe once and solves
//! the three again by `fb_zvector_solves::coupled::solve`, one call a
//! column, and checks every λ by the harness's own unreduced residual.
//! Prints `coupled.md`'s tables, the coupled PCG's Ritz values, and one
//! acceptance line a coupled column: `ok` when its unreduced residual is
//! at or under the column's tolerance. Exits 1 if one is not.

use std::path::{Path, PathBuf};

use fb_zvector_solves::coupled::{Results, install_logger, run};
use fb_zvector_solves::{Spec, converge};

fn norm(parts: &[&[f64]]) -> f64 {
    parts
        .iter()
        .flat_map(|p| p.iter())
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
}

#[allow(clippy::too_many_lines, reason = "the point's tables")]
fn table(name: &str, r: &Results, casscf: (usize, f64, f64)) {
    let roots = r.baseline.first().map_or(0, |s| s.ci.len() / r.dim.max(1));
    println!(
        "\n### {name}\n\n{} pairs, {} determinants a root, {roots} roots; CASSCF {} macro \
         iterations, |g| {:.1e}, {:.1} s; H̃'s build {} J/K passes, {:.2} s\n",
        r.n_pairs, r.dim, casscf.0, casscf.1, casscf.2, r.build.0, r.build.1
    );
    println!(
        "| Column | Solve | Iterations | Products | Sigmas | J/K passes | Host waits | Seconds | \
         Unreduced residual (orbital, CI) | Tolerance |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut before = [0.0; 6];
    let mut after = [0.0; 6];
    for (((c, s), k), (rb, rc)) in r
        .columns
        .iter()
        .zip(&r.baseline)
        .zip(&r.coupled)
        .zip(r.residuals.0.iter().zip(&r.residuals.1))
    {
        let sigmas = s.counts.solve_sigmas + s.counts.derivative_sigmas;
        let b = [
            s.products as f64,
            (s.products + s.probe) as f64,
            sigmas as f64,
            s.passes as f64,
            s.waits as f64,
            s.seconds,
        ];
        let a = [
            k.sweeps as f64,
            k.products as f64,
            k.sigmas as f64,
            k.passes as f64,
            k.waits as f64,
            k.seconds,
        ];
        for i in 0..6 {
            before[i] += b[i];
            after[i] += a[i];
        }
        println!(
            "| {} | baseline | {} | {} ({} probe's) | {sigmas} | {} | {} | {:.2} | {:.2e} ({:.2e}, \
             {:.2e}) | {:.2e} |",
            c.name,
            s.products,
            s.products + s.probe,
            s.probe,
            s.passes,
            s.waits,
            s.seconds,
            rb.total,
            rb.orbital,
            rb.ci,
            c.tolerance
        );
        println!(
            "| | coupled | {} | {} | {} | {} | {} | {:.2} | {:.2e} ({:.2e}, {:.2e}) | {:.2e} \
             (stop {:.2e}) |",
            k.sweeps,
            k.products,
            k.sigmas,
            k.passes,
            k.waits,
            k.seconds,
            rc.total,
            rc.orbital,
            rc.ci,
            c.tolerance,
            k.stop
        );
    }
    let p = &r.probe;
    let probe_sigmas = p.counts.solve_sigmas + p.counts.derivative_sigmas;
    println!(
        "| the probe, once | coupled | | {} | {probe_sigmas} | {} | {} | {:.2} | ρ {:.3e} | |",
        p.products, p.passes, p.waits, p.seconds, p.rho
    );
    println!(
        "| **all three** | baseline | {} | {} | {} | {} | {} | {:.2} | | |",
        before[0], before[1], before[2], before[3], before[4], before[5]
    );
    println!(
        "| **all three** | coupled, the probe's once | {} | {} | {} | {} | {} | {:.2} | | |",
        after[0],
        after[1] + p.products as f64,
        after[2] + probe_sigmas as f64,
        after[3] + p.passes as f64,
        after[4] + p.waits as f64,
        after[5] + p.seconds
    );
    println!(
        "\nThe baseline's iterations are its column's products of H̃ (`Lambda::products`), its \
         products those and its probe's; the coupled solve's are its PCG's sweeps and its \
         products of the coupled operator, the closing one's among them.\n"
    );
    println!("λ, coupled against baseline (‖Δλ‖ / ‖λ‖ over both parts, the solve's coordinates):");
    for ((c, s), k) in r.columns.iter().zip(&r.baseline).zip(&r.coupled) {
        let (o, ci) = &k.lambda[0];
        let d_o: Vec<f64> = o.iter().zip(&s.orbital).map(|(a, b)| a - b).collect();
        let d_c: Vec<f64> = ci.iter().zip(&s.ci).map(|(a, b)| a - b).collect();
        println!(
            "- {}: {:.3e} (orbital {:.3e}, CI {:.3e}); the coupled PCG's true residual {:.3e}",
            c.name,
            norm(&[&d_o, &d_c]) / norm(&[&s.orbital, &s.ci]),
            norm(&[&d_o]) / norm(&[&s.orbital]),
            norm(&[&d_c]) / norm(&[&s.ci]).max(f64::MIN_POSITIVE),
            k.residuals[0]
        );
    }
    println!("\nThe coupled PCG's Ritz values of M A (`fb_recipes::pcg`, at debug):");
    for (c, k) in r.columns.iter().zip(&r.coupled) {
        for line in &k.ritz {
            println!("- {}: {line}", c.name);
        }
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
                eprintln!("usage: coupled [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-coupled-{}", std::process::id()))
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
        for (c, res) in results.columns.iter().zip(&results.residuals.1) {
            let ok = res.total <= c.tolerance;
            failed |= !ok;
            println!(
                "acceptance: {} / {}: coupled unreduced residual {:.3e} {} tolerance {:.3e}: {}",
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
