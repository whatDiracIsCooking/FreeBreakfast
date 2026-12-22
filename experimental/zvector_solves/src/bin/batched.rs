//! Three right-hand sides in one block solve against three calls:
//! `batched [--lrsb <dir>] [--scratch <dir>]`.
//!
//! Each point as the `baseline` binary converges it, then in one plan on
//! the same H̃: today's three `BlockTenants::solve` calls, the probe once,
//! #4798's three calls after it (k = 1), the three columns in one block
//! (k = 3), and the fold, columns 2 and 3 summed at the gap, beside
//! column 1 (k = 2). Prints the tables `batched.md` holds, the J/K passes a
//! product at each k, and the acceptance lines: every block column's
//! unreduced residual at or under its tolerance, the fold's at or under
//! the tighter of columns 2 and 3's, and the fold's λ against the block's
//! `λ_2 + (E_1 − E_0) λ_3` within `2 t / ρ`. Exits 1 if one is not.

use std::path::{Path, PathBuf};

use fb_zvector_solves::batched::{Batched, run};
use fb_zvector_solves::shared_probe::Products;
use fb_zvector_solves::{Solved, Spec, converge, install_logger};

fn sigmas(s: &Solved) -> usize {
    s.counts.solve_sigmas + s.counts.derivative_sigmas
}

/// ‖a − b‖ over λ_o and λ_c, and ‖b‖.
fn apart(a: (&[f64], &[f64]), b: (&[f64], &[f64])) -> (f64, f64) {
    let (mut d, mut n) = (0.0, 0.0);
    for (x, y) in a.0.iter().chain(a.1).zip(b.0.iter().chain(b.1)) {
        d += (x - y) * (x - y);
        n += y * y;
    }
    (d.sqrt(), n.sqrt())
}

fn relative(a: &Solved, b: &Solved) -> f64 {
    let (d, n) = apart((&a.orbital, &a.ci), (&b.orbital, &b.ci));
    d / n
}

/// The mean J/K passes of the products over `k` columns, and how many.
fn passes(products: &Products, k: usize) -> (f64, usize) {
    let of: Vec<usize> = (products.iter())
        .filter(|(c, _)| *c == k)
        .map(|(_, p)| *p)
        .collect();
    let mean = of.iter().sum::<usize>() as f64 / of.len().max(1) as f64;
    (mean, of.len())
}

/// The table's line: products of H̃ (a column each a product holds),
/// block products, then the meters.
fn row(what: &str, s: &Solved, (products, calls): (usize, String), tail: &str) {
    println!(
        "| {what} | {products} | {calls} | {} | {} | {} | {} | {:.2} | {tail} |",
        s.counts.sweeps,
        sigmas(s),
        s.passes,
        s.waits,
        s.seconds
    );
}

/// The sum of the meters of `solved`, the products as a column's.
fn sum<'a>(solved: impl Iterator<Item = &'a Solved>) -> Solved {
    solved.fold(Solved::default(), |mut t, s| {
        t.products += s.products;
        t.counts.sweeps += s.counts.sweeps;
        t.counts.solve_sigmas += sigmas(s);
        t.passes += s.passes;
        t.waits += s.waits;
        t.seconds += s.seconds;
        t
    })
}

fn table(name: &str, b: &Batched, casscf: (usize, f64, f64)) {
    let base = &b.baseline;
    println!(
        "\n### {name}\n\n{} pairs, {} determinants a root; CASSCF {} macro iterations, |g| {:.1e}, \
         {:.1} s; H̃'s build {} J/K passes, {:.2} s\n",
        base.n_pairs, base.dim, casscf.0, casscf.1, casscf.2, base.build.0, base.build.1
    );
    println!(
        "| Column, solve | Products of H̃ | Block products | Sweeps | Sigmas | J/K passes | \
         Host waits | Seconds | Unreduced residual / tolerance; ‖λ − λ_k=1‖ / ‖λ_k=1‖; \
         ‖λ − λ_baseline‖ / ‖λ_baseline‖ |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let calls = |p: &Products| p.len().to_string();
    row(
        "probe, once (shared)",
        &b.probe,
        (b.probe.products, b.probe.products.to_string()),
        &format!("ρ {:.3e}", b.probe.rho),
    );
    let (block, columns) = &b.block;
    let (fold, folded) = &b.fold;
    for (j, column) in base.columns.iter().enumerate() {
        let (was, alone, now) = (&base.solved[j], &b.alone[j], &columns[j]);
        row(
            &format!("{}, baseline", column.name),
            was,
            (
                was.products + was.probe,
                (was.products + was.probe).to_string(),
            ),
            &format!("{:.2e} / {:.2e}", base.residuals[j].total, column.tolerance),
        );
        row(
            &format!("{}, k = 1", column.name),
            alone,
            (alone.products, alone.products.to_string()),
            &format!(
                "{:.2e} / {:.2e}; ; {:.2e}",
                b.residuals[j].total,
                column.tolerance,
                relative(alone, was)
            ),
        );
        println!(
            "| {}, k = 3 block | {} | | | | | | | {:.2e} / {:.2e}; {:.2e}; {:.2e} |",
            column.name,
            now.products,
            b.residuals[3 + j].total,
            column.tolerance,
            relative(now, alone),
            relative(now, was)
        );
    }
    row(
        "**block call, k = 3**",
        block,
        (block.products, calls(&b.products[1])),
        "",
    );
    for (j, (column, solved)) in [&base.columns[0], &b.folded]
        .into_iter()
        .zip(folded)
        .enumerate()
    {
        println!(
            "| {}, fold k = 2 | {} | | | | | | | {:.2e} / {:.2e} |",
            column.name,
            solved.products,
            b.residuals[6 + j].total,
            column.tolerance
        );
    }
    row(
        "**fold call, k = 2**",
        fold,
        (fold.products, calls(&b.products[2])),
        "",
    );
    let all_base = sum(base.solved.iter());
    let all_base_products = base.solved.iter().map(|s| s.products + s.probe).sum();
    let all_one = sum(std::iter::once(&b.probe).chain(&b.alone));
    let all_block = sum([&b.probe, block].into_iter());
    let all_fold = sum([&b.probe, fold].into_iter());
    let probe_calls = b.probe.products;
    for (what, t, products, calls) in [
        (
            "**all, baseline**",
            &all_base,
            all_base_products,
            all_base_products,
        ),
        (
            "**all, probe + three calls (k = 1)**",
            &all_one,
            all_one.products,
            probe_calls + b.products[0].len(),
        ),
        (
            "**all, probe + block (k = 3)**",
            &all_block,
            all_block.products,
            probe_calls + b.products[1].len(),
        ),
        (
            "**all, probe + fold (k = 2)**",
            &all_fold,
            all_fold.products,
            probe_calls + b.products[2].len(),
        ),
    ] {
        row(what, t, (products, calls.to_string()), "");
    }
    let (one, n1) = passes(&b.products[0], 1);
    let (three, n3) = passes(&b.products[1], 3);
    let (two, n2) = passes(&b.products[2], 2);
    println!(
        "\nJ/K passes a product: k = 1 {one:.2} (over {n1} products of the three calls), so three \
         products at k = 1 are {:.2}; a k = 3 block product {three:.2} (over {n3}); a k = 2 \
         product {two:.2} (over {n2}).",
        3.0 * one
    );
    for (what, products) in [("block", &b.products[1]), ("fold", &b.products[2])] {
        let mut by: Vec<String> = Vec::new();
        for k in (1..=3).rev() {
            let (mean, count) = passes(products, k);
            if count > 0 {
                by.push(format!("{count} at k = {k} ({mean:.2} J/K each)"));
            }
        }
        println!("The {what}'s products: {}.", by.join(", "));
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
                eprintln!("usage: batched [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-batched-{}", std::process::id()))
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
        let b = run(&point).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        table(&spec.name, &b, casscf);
        println!();
        let mut check = |what: String, value: f64, bar: f64| {
            let ok = value <= bar;
            failed |= !ok;
            println!(
                "acceptance: {} / {what}: {value:.3e} {} {bar:.3e}: {}",
                spec.name,
                if ok { "<=" } else { ">" },
                if ok { "ok" } else { "FAIL" }
            );
        };
        let columns = &b.baseline.columns;
        for (j, c) in columns.iter().enumerate() {
            check(
                format!(
                    "{}: k = 3 block's unreduced residual against its tolerance",
                    c.name
                ),
                b.residuals[3 + j].total,
                c.tolerance,
            );
        }
        check(
            format!(
                "{}: fold k = 2's unreduced residual against its tolerance",
                columns[0].name
            ),
            b.residuals[6].total,
            columns[0].tolerance,
        );
        let tight = columns[1].tolerance.min(columns[2].tolerance);
        check(
            format!(
                "{}: its unreduced residual against the tighter of columns 2 and 3's",
                b.folded.name
            ),
            b.residuals[7].total,
            tight,
        );
        let gap = point.energies[1] - point.energies[0];
        let (two, three) = (&b.block.1[1], &b.block.1[2]);
        let summed: Vec<Vec<f64>> = [(&two.orbital, &three.orbital), (&two.ci, &three.ci)]
            .into_iter()
            .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x + gap * y).collect())
            .collect();
        let fold = &b.fold.1[1];
        let (d, n) = apart((&fold.orbital, &fold.ci), (&summed[0], &summed[1]));
        check(
            format!(
                "{}: ‖λ_fold − (λ_2 + (E_1 − E_0) λ_3)‖ (k = 3's; ‖·‖ {n:.3e}, relative {:.2e}) \
                 against 2 × {tight:.2e} / ρ {:.3e}",
                b.folded.name,
                d / n,
                b.probe.rho
            ),
            d,
            2.0 * tight / b.probe.rho,
        );
        let (one, _) = passes(&b.products[0], 1);
        let (three, _) = passes(&b.products[1], 3);
        println!(
            "acceptance: {}: J/K passes a product: k = 1 {one:.2} (three products {:.2}), \
             k = 3 block {three:.2}",
            spec.name,
            3.0 * one
        );
    }
    if failed {
        std::process::exit(1);
    }
}
