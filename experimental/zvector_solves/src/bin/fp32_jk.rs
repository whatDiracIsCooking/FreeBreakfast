//! The coupled PCG with fp32 J/K in its early sweeps, finished in fp64,
//! beside `coupled_carried`'s fp64 solve from the same carried (x, δ), and
//! the fp32 sigma's bound: `fp32_jk [--lrsb <dir>] [--scratch <dir>]`
//! (#6024).
//!
//! The cases are `coupled_carried`'s: decapentaene
//! (`experimental/step_redundancy/moved.xyz`) always; L-RSB when `--lrsb`
//! names its `md_step` directory. At each of x_k, k = 0, 1, 2,
//! `fp32_jk::run`. Prints `fp32_jk.md`'s tables and the `acceptance:`
//! lines, and exits 1 if a gated one fails (L-RSB's are said, not gated).

use std::path::{Path, PathBuf};

use fb_zvector_solves::fp32_jk::{Carry, PORT_BAR, Point, install_logger, run};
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

/// The point's tables, and its acceptance lines into `lines`; whether a
/// gated one failed.
#[allow(clippy::too_many_lines, reason = "the point's tables and lines")]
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
    let (rows, cols, bytes, n_aux) = r.copy;
    println!(
        "B's fp32 copy on gpu0: {rows} of {n_aux} rows resident × {cols} columns × 4 bytes = \
         {bytes} bytes ({:.3} GiB)\n",
        bytes as f64 / f64::from(1u32 << 30)
    );
    let ok = r.port.0 <= PORT_BAR;
    failed |= gated && !ok;
    lines.push(format!(
        "acceptance: {name} / k = {} / the fp32 product's copy in fp64 against apply_coupled: \
         ‖Δ‖ / ‖y‖ {:.3e} {} {PORT_BAR:.0e} (fp32 J/K: {:.3e}): {}",
        along.k,
        r.port.0,
        if ok { "<=" } else { ">" },
        r.port.1,
        verdict(ok, gated)
    ));
    let [coupled, fp32, h64, h32] = r.timing;
    println!(
        "One product at the port check's x, a mean of 5: apply_coupled {:.1} ms; the fp32 J/K \
         product {:.1} ms; its H x_o alone {:.1} ms with fp64 J/K, {:.1} ms with fp32 J/K.\n",
        coupled * 1e3,
        fp32 * 1e3,
        h64 * 1e3,
        h32 * 1e3
    );
    println!(
        "| Column | Solve | ‖r₀‖ / ‖b‖ | Products | fp32 products | Sigmas | J/K passes | fp32 \
         J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t \
         / ρ) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut restarts = Vec::new();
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
        for row in r.rows.iter().filter(|row| row.column == j) {
            let ok = row.residual.total <= t;
            let d = distance((&row.lambda.0, &row.lambda.1), reference);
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
                 (ρ {:.4e}): {}",
                along.k,
                column.name,
                row.name,
                if near { "<=" } else { ">" },
                r.rho,
                verdict(near, gated)
            ));
            let start = if row.start == 1.0 {
                "1".to_owned()
            } else {
                format!("{:.3e}", row.start)
            };
            println!(
                "| {} | {} | {start} | {} | {} | {} | {} | {} | {} | {:.2} | {:.3} | {:.4} |",
                column.name,
                row.name,
                row.products,
                row.fp32_products,
                row.sigmas,
                row.passes,
                row.fp32_passes,
                row.waits,
                row.seconds,
                row.residual.total / t,
                d / bar
            );
            if let Some(line) = &row.restart {
                restarts.push(format!("- {} / {}: {line}", column.name, row.name));
            }
        }
        println!(
            "| {} | reference (block, 1e-10, cold) | 1 | {} | 0 | {} | {} | 0 | {} | {:.2} | \
             {:.3} of {t_ref:.2e} | |",
            column.name,
            reference.products + reference.probe,
            reference.counts.solve_sigmas + reference.counts.derivative_sigmas,
            reference.passes,
            reference.waits,
            reference.seconds,
            res.total / t_ref
        );
    }
    if !restarts.is_empty() {
        println!("\nWhere the fp32 phase ended (`fb_recipes::pcg`'s line):\n");
        for line in &restarts {
            println!("{line}");
        }
    }
    let mut names: Vec<&str> = Vec::new();
    for row in &r.rows {
        if !names.contains(&row.name) {
            names.push(row.name);
        }
    }
    println!(
        "\n| Solve (both columns) | Products | fp32 products | J/K passes | fp32 J/K passes | \
         Sigmas | Seconds |\n|---|---|---|---|---|---|---|"
    );
    for n in names {
        let rows: Vec<_> = r.rows.iter().filter(|row| row.name == n).collect();
        println!(
            "| {n} | {} | {} | {} | {} | {} | {:.2} |",
            rows.iter().map(|row| row.products).sum::<usize>(),
            rows.iter().map(|row| row.fp32_products).sum::<usize>(),
            rows.iter().map(|row| row.passes).sum::<usize>(),
            rows.iter().map(|row| row.fp32_passes).sum::<usize>(),
            rows.iter().map(|row| row.sigmas).sum::<usize>(),
            rows.iter().map(|row| row.seconds).sum::<f64>()
        );
    }
    if let Some(b) = &r.bound {
        let gathers64 = b.sigma64 - b.gemm64;
        let bound = b.gemm32 + gathers64 * b.gathers32 / b.gathers64;
        println!(
            "\nThe sigma's fp32 bound: {} rows, {} pairs, chunks of {} rows, {} links a row. \
             One fp64 sigma {:.3} ms; its gemm loop (D zeroed, then the gemm) {:.3} ms in fp64, \
             {:.3} ms in fp32; the gathers by difference {:.3} ms. The gathers' bytes {:.3e} in \
             fp64, {:.3e} in fp32 (ratio {:.3}). Bound: an fp32 sigma at least {:.3} ms, {:.0} % \
             of the fp64 one.",
            b.rows,
            b.pairs,
            b.chunk,
            b.links,
            b.sigma64 * 1e3,
            b.gemm64 * 1e3,
            b.gemm32 * 1e3,
            gathers64 * 1e3,
            b.gathers64,
            b.gathers32,
            b.gathers32 / b.gathers64,
            bound * 1e3,
            100.0 * bound / b.sigma64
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
                eprintln!("usage: fp32_jk [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-fp32-jk-{}", std::process::id()))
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
            let pick = |name: &str| -> Vec<(Vec<f64>, Vec<f64>)> {
                (r.rows.iter())
                    .filter(|row| row.name == name)
                    .map(|row| row.lambda.clone())
                    .collect()
            };
            let mut coupled = pick("coupled_carried");
            if coupled.is_empty() {
                coupled = pick("coupled, cold");
            }
            carry.push(Carry {
                coupled,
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
