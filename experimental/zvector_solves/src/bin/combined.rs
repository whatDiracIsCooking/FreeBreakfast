//! The verdict's run (#4802): every Z-vector variant of the milestone over
//! the same three columns at one point, in one process:
//! `combined [--lrsb <dir>] [--scratch <dir>]`.
//!
//! Each point is converged once, as the `baseline` binary converges it.
//! Then two plans run on it, one after the other, each building its own H̃:
//! `batched::run` (the baseline's three `BlockTenants::solve` calls, the
//! probe once, #4798's three calls after it, #4800's block of three and
//! its fold), and `coupled::run_blocks` at `[1, 3]` (the baseline again,
//! the probe once, #4799's three coupled calls and #4801's call of three).
//! Prints one table a point, a row a variant, every count counting the
//! probe once where the variant takes it once; a fit of each point's
//! seconds to its sigmas and J/K passes; and one acceptance line a column
//! a variant: `ok` when the harness's unreduced residual (one
//! `apply_coupled` at λ) is at or under the column's tolerance. Exits 1 if
//! one is not.

use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_zvector_solves::batched::{self, Batched};
use fb_zvector_solves::coupled::{self, BLOCK, Coupled};
use fb_zvector_solves::{Residual, Solved, Spec, converge};

/// A table's row: products (a column for each column a product holds),
/// operator calls, sigmas, J/K passes, host waits, seconds.
#[derive(Clone, Copy, Default)]
struct Row {
    products: usize,
    calls: usize,
    sigmas: usize,
    passes: usize,
    waits: u64,
    seconds: f64,
}

impl Row {
    fn add(self, o: Row) -> Row {
        Row {
            products: self.products + o.products,
            calls: self.calls + o.calls,
            sigmas: self.sigmas + o.sigmas,
            passes: self.passes + o.passes,
            waits: self.waits + o.waits,
            seconds: self.seconds + o.seconds,
        }
    }
}

/// A call of the block solve, or of #4798's or #4800's solves, its
/// products of H̃ `products` and its operator calls `calls`.
fn solved(s: &Solved, products: usize, calls: usize) -> Row {
    Row {
        products,
        calls,
        sigmas: s.counts.solve_sigmas + s.counts.derivative_sigmas,
        passes: s.passes,
        waits: s.waits,
        seconds: s.seconds,
    }
}

/// A coupled call: its operator calls are its sweeps and its closing
/// product.
fn coupled_row(c: &Coupled) -> Row {
    Row {
        products: c.products,
        calls: c.sweeps + 1,
        sigmas: c.sigmas,
        passes: c.passes,
        waits: c.waits,
        seconds: c.seconds,
    }
}

/// A variant: its row, and its columns' checks (name, residual,
/// tolerance).
struct Variant {
    name: &'static str,
    row: Row,
    checks: Vec<(String, f64, f64)>,
}

fn variants(b: &Batched, c: &coupled::Results) -> Vec<Variant> {
    let columns = &b.baseline.columns;
    let checks = |residuals: &[Residual]| -> Vec<(String, f64, f64)> {
        (columns.iter().zip(residuals))
            .map(|(c, r)| (c.name.to_owned(), r.total, c.tolerance))
            .collect()
    };
    let baseline = |solved: &[Solved]| {
        solved.iter().fold(Row::default(), |t, s| {
            let p = s.products + s.probe;
            t.add(self::solved(s, p, p))
        })
    };
    let probe = solved(&b.probe, b.probe.products, b.probe.products);
    let alone = (b.alone.iter()).fold(probe, |t, s| t.add(solved(s, s.products, s.products)));
    let block = probe.add(solved(&b.block.0, b.block.0.products, b.products[1].len()));
    let fold = probe.add(solved(&b.fold.0, b.fold.0.products, b.products[2].len()));
    let p = &c.probe;
    let coupled_probe = Row {
        products: p.products,
        calls: p.products,
        sigmas: p.counts.solve_sigmas + p.counts.derivative_sigmas,
        passes: p.passes,
        waits: p.waits,
        seconds: p.seconds,
    };
    let n = columns.len();
    let (singles, batched) = c.coupled.split_at(n);
    let singles_row = (singles.iter()).fold(coupled_probe, |t, s| t.add(coupled_row(s)));
    let batched_row = (batched.iter()).fold(coupled_probe, |t, s| t.add(coupled_row(s)));
    let tight = columns[1].tolerance.min(columns[2].tolerance);
    let fold_checks = vec![
        (
            columns[0].name.to_owned(),
            b.residuals[6].total,
            columns[0].tolerance,
        ),
        (b.folded.name.to_owned(), b.residuals[7].total, tight),
    ];
    vec![
        Variant {
            name: "baseline: three `BlockTenants::solve` calls",
            row: baseline(&b.baseline.solved),
            checks: checks(&b.baseline.residuals),
        },
        Variant {
            name: "shared probe (#4798): probe once + three calls",
            row: alone,
            checks: checks(&b.residuals[0..n]),
        },
        Variant {
            name: "batched (#4800): probe once + one block of three",
            row: block,
            checks: checks(&b.residuals[n..2 * n]),
        },
        Variant {
            name: "fold (#4800): probe once + column 1 beside columns 2 + gap · 3",
            row: fold,
            checks: fold_checks,
        },
        Variant {
            name: "baseline again, the coupled plan's",
            row: baseline(&c.baseline),
            checks: checks(&c.residuals.0),
        },
        Variant {
            name: "coupled (#4799): probe once + three coupled calls",
            row: singles_row,
            checks: checks(&c.residuals.1[0..n]),
        },
        Variant {
            name: "coupled block (#4801): probe once + one coupled call of three",
            row: batched_row,
            checks: checks(&c.residuals.1[n..2 * n]),
        },
    ]
}

/// The least-squares fit `seconds ≈ a sigmas + b passes` over `rows`:
/// (a, b, the largest relative misfit).
fn fit(rows: &[Row]) -> (f64, f64, f64) {
    let (mut ss, mut sp, mut pp, mut st, mut pt) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for r in rows {
        let (s, p, t) = (r.sigmas as f64, r.passes as f64, r.seconds);
        ss += s * s;
        sp += s * p;
        pp += p * p;
        st += s * t;
        pt += p * t;
    }
    let det = ss * pp - sp * sp;
    let a = (st * pp - pt * sp) / det;
    let b = (pt * ss - st * sp) / det;
    let misfit = (rows.iter())
        .map(|r| ((a * r.sigmas as f64 + b * r.passes as f64) - r.seconds).abs() / r.seconds)
        .fold(0.0, f64::max);
    (a, b, misfit)
}

fn table(name: &str, b: &Batched, c: &coupled::Results, casscf: (usize, f64, f64)) -> bool {
    let base = &b.baseline;
    println!(
        "\n### {name}\n\n{} pairs, {} determinants a root; CASSCF {} macro iterations, |g| {:.1e}, \
         {:.1} s; H̃'s build {} J/K passes, {:.2} s (batched plan), {} J/K passes, {:.2} s (coupled \
         plan); the probe's ρ {:.3e}\n",
        base.n_pairs,
        base.dim,
        casscf.0,
        casscf.1,
        casscf.2,
        base.build.0,
        base.build.1,
        c.build.0,
        c.build.1,
        b.probe.rho
    );
    println!(
        "| Variant | Products | Operator calls | Sigmas | J/K passes | Host waits | Seconds | \
         Worst residual / tolerance |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let all = variants(b, c);
    for v in &all {
        let worst = (v.checks.iter()).map(|(_, r, t)| r / t).fold(0.0, f64::max);
        let r = v.row;
        println!(
            "| {} | {} | {} | {} | {} | {} | {:.2} | {worst:.2} |",
            v.name, r.products, r.calls, r.sigmas, r.passes, r.waits, r.seconds
        );
    }
    let rows: Vec<Row> = all.iter().map(|v| v.row).collect();
    let (a, bb, misfit) = fit(&rows);
    println!(
        "\nFit over the rows, seconds ≈ a · sigmas + b · J/K passes: a = {:.3} ms a sigma, b = \
         {:.2} ms a J/K pass, a / b = {:.4}; largest misfit {:.0} %.",
        1e3 * a,
        1e3 * bb,
        a / bb,
        100.0 * misfit
    );
    let mut failed = false;
    println!();
    for v in &all {
        for (column, r, t) in &v.checks {
            let ok = r <= t;
            failed |= !ok;
            println!(
                "acceptance: {name} / {} / {column}: unreduced residual {r:.3e} {} tolerance \
                 {t:.3e}: {}",
                v.name,
                if ok { "<=" } else { ">" },
                if ok { "ok" } else { "FAIL" }
            );
        }
    }
    failed
}

fn main() {
    coupled::install_logger();
    let mut args = std::env::args().skip(1);
    let (mut lrsb, mut scratch) = (None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lrsb" => lrsb = args.next().map(PathBuf::from),
            "--scratch" => scratch = args.next().map(PathBuf::from),
            other => {
                eprintln!("usage: combined [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-combined-{}", std::process::id()))
    });
    std::fs::create_dir_all(&scratch).expect("the scratch directory");
    let mut specs = vec![Spec::water(&root), Spec::decapentaene(&root)];
    match &lrsb {
        Some(dir) => specs.push(Spec::lrsb(dir).expect("the L-RSB inputs")),
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    let mut failed = false;
    for spec in &specs {
        let clock = Instant::now();
        let point = converge(spec, &scratch).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let casscf = (point.iterations, point.gradient_norm, point.seconds);
        let b = batched::run(&point).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let c = coupled::run_blocks(&point, &[1, BLOCK])
            .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        failed |= table(&spec.name, &b, &c, casscf);
        println!(
            "\n{}: {:.1} s in all",
            spec.name,
            clock.elapsed().as_secs_f64()
        );
    }
    if failed {
        std::process::exit(1);
    }
}
