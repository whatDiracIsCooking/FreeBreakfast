//! The coupled orbital–CI PCG at k columns beside #4799's three
//! single-column solves: `coupled_batched [--lrsb <dir>] [--scratch <dir>]`.
//!
//! Each point is converged through `fb-steps` as the baseline's binary
//! converges it, then one plan builds its H̃, solves its three columns by
//! `BlockTenants::solve` (the baseline), takes the probe once, solves the
//! three by `fb_zvector_solves::coupled::solve` one call a column (#4799),
//! then all three in one call at k = 3, and checks every λ by the
//! harness's own unreduced residual. Prints `coupled_batched.md`'s tables
//! and one acceptance line a column of the k = 3 call: `ok` when its
//! unreduced residual is at or under the column's tolerance. Exits 1 if
//! one is not.

use std::path::{Path, PathBuf};

use fb_zvector_solves::coupled::{BLOCK, Coupled, Results, install_logger, run_blocks};
use fb_zvector_solves::{Spec, converge};

fn norm(parts: &[&[f64]]) -> f64 {
    parts
        .iter()
        .flat_map(|p| p.iter())
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
}

/// ‖a − b‖ / ‖b‖ over both parts of a λ.
fn relative(a: (&[f64], &[f64]), b: (&[f64], &[f64])) -> f64 {
    let d_o: Vec<f64> = a.0.iter().zip(b.0).map(|(x, y)| x - y).collect();
    let d_c: Vec<f64> = a.1.iter().zip(b.1).map(|(x, y)| x - y).collect();
    norm(&[&d_o, &d_c]) / norm(&[b.0, b.1])
}

/// A total row: sweeps, products, sigmas, J/K passes, host waits, seconds.
fn total<'a>(calls: impl IntoIterator<Item = &'a Coupled>) -> [f64; 6] {
    calls.into_iter().fold([0.0; 6], |t, c| {
        [
            t[0] + c.sweeps as f64,
            t[1] + c.products as f64,
            t[2] + c.sigmas as f64,
            t[3] + c.passes as f64,
            t[4] + c.waits as f64,
            t[5] + c.seconds,
        ]
    })
}

#[allow(clippy::too_many_lines, reason = "the point's tables")]
fn table(name: &str, r: &Results, casscf: (usize, f64, f64)) {
    let roots = r.baseline.first().map_or(0, |s| s.ci.len() / r.dim.max(1));
    let (singles, batched) = r.coupled.split_at(r.columns.len());
    let batched = &batched[0];
    let (single_res, batched_res) = r.residuals.1.split_at(r.columns.len());
    println!(
        "\n### {name}\n\n{} pairs, {} determinants a root, {roots} roots; CASSCF {} macro \
         iterations, |g| {:.1e}, {:.1} s; H̃'s build {} J/K passes, {:.2} s\n",
        r.n_pairs, r.dim, casscf.0, casscf.1, casscf.2, r.build.0, r.build.1
    );
    println!(
        "| Column | Solve | Products | Sigmas | Unreduced residual (orbital, CI) | PCG's true \
         residual | Tolerance (stop) |"
    );
    println!("|---|---|---|---|---|---|---|");
    for (j, c) in r.columns.iter().enumerate() {
        let (s, rs) = (&singles[j], &single_res[j]);
        println!(
            "| {} | one column | {} | {} | {:.2e} ({:.2e}, {:.2e}) | {:.2e} | {:.2e} ({:.2e}) |",
            c.name,
            s.products,
            s.sigmas,
            rs.total,
            rs.orbital,
            rs.ci,
            s.residuals[0],
            c.tolerance,
            s.stop
        );
        let (products, rb) = (batched.column_products[j], &batched_res[j]);
        println!(
            "| | k = {} | {products} | {} | {:.2e} ({:.2e}, {:.2e}) | {:.2e} | {:.2e} ({:.2e}) |",
            r.columns.len(),
            2 * roots * products,
            rb.total,
            rb.orbital,
            rb.ci,
            batched.residuals[j],
            c.tolerance,
            batched.stops[j]
        );
    }
    println!(
        "\nA column's products are the columns of the coupled operator it was applied to, the \
         closing product's among them; its sigmas are two a root a product.\n"
    );
    println!(
        "| Solve | Iterations | Products | Sigmas | J/K passes | Host waits | Seconds | Products \
         a sweep |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let p = &r.probe;
    let probe_sigmas = (p.counts.solve_sigmas + p.counts.derivative_sigmas) as f64;
    let probe = [
        0.0,
        p.products as f64,
        probe_sigmas,
        p.passes as f64,
        p.waits as f64,
        p.seconds,
    ];
    println!(
        "| the probe, once | | {} | {probe_sigmas} | {} | {} | {:.2} | |",
        p.products, p.passes, p.waits, p.seconds
    );
    let base = r.baseline.iter().fold([0.0; 6], |t, s| {
        [
            t[0] + s.products as f64,
            t[1] + (s.products + s.probe) as f64,
            t[2] + (s.counts.solve_sigmas + s.counts.derivative_sigmas) as f64,
            t[3] + s.passes as f64,
            t[4] + s.waits as f64,
            t[5] + s.seconds,
        ]
    });
    // A row, and its coupled calls (none for the baseline's).
    for (label, row, calls) in [
        ("baseline, three calls", base, 0),
        (
            "coupled, three calls of one column",
            total(singles),
            singles.len(),
        ),
        ("coupled, one call of three", total([batched]), 1),
    ] {
        let probed = calls > 0;
        let row: Vec<f64> = (0..6)
            .map(|i| row[i] + if probed { probe[i] } else { 0.0 })
            .collect();
        let per_sweep = if probed {
            format!("{:.2}", (row[1] - probe[1]) / (row[0] + calls as f64))
        } else {
            String::new()
        };
        println!(
            "| {label} | {} | {} | {} | {} | {} | {:.2} | {per_sweep} |",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }
    println!(
        "\nThe coupled rows count the probe once. Iterations are the PCG's sweeps (the \
         baseline's: its columns' products of H̃); products a sweep are the coupled products \
         over the sweeps and each call's closing product.\n"
    );
    println!("λ of the k = 3 call (‖Δλ‖ / ‖λ‖ over both parts, the solve's coordinates):");
    for (j, c) in r.columns.iter().enumerate() {
        let (o, ci) = &batched.lambda[j];
        let (so, sc) = &singles[j].lambda[0];
        let b = &r.baseline[j];
        println!(
            "- {}: against the one-column call {:.3e}, against the baseline {:.3e}",
            c.name,
            relative((o, ci), (so, sc)),
            relative((o, ci), (&b.orbital, &b.ci)),
        );
    }
    println!("\nThe coupled PCG's Ritz values of M A (`fb_recipes::pcg`, at debug):");
    for (c, s) in r.columns.iter().zip(singles) {
        for line in &s.ritz {
            println!("- one column, {}: {line}", c.name);
        }
    }
    for line in &batched.ritz {
        println!("- k = {}: {line}", r.columns.len());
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
                eprintln!("usage: coupled_batched [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-coupled-batched-{}", std::process::id()))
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
        let results =
            run_blocks(&point, &[1, BLOCK]).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        table(&spec.name, &results, casscf);
        println!();
        let batched = &results.residuals.1[results.columns.len()..];
        for (c, res) in results.columns.iter().zip(batched) {
            let ok = res.total <= c.tolerance;
            failed |= !ok;
            println!(
                "acceptance: {} / {}: k = {BLOCK} unreduced residual {:.3e} {} tolerance {:.3e}: {}",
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
