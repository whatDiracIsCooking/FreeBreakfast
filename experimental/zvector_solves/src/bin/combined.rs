//! The verdicts' run (#4802, #4860): every Z-vector variant of milestones
//! 90 and 91 in one process:
//! `combined [--lrsb <dir>] [--scratch <dir>]`.
//!
//! **One point** (#4802). Each point is converged once, as the `baseline`
//! binary converges it. Then two plans run on it, one after the other,
//! each building its own H̃: `batched::run` (the baseline's three
//! `BlockTenants::solve` calls, the probe once, #4798's three calls after
//! it, #4800's block of three and its fold), and `coupled::run_blocks` at
//! `[1, 3]` (the baseline again, the probe once, #4799's three coupled
//! calls and #4801's call of three). Prints one table a point, a row a
//! variant, every count counting the probe once where the variant takes
//! it once; a fit of each point's seconds to its sigmas and J/K passes;
//! and one acceptance line a column a variant: `ok` when the harness's
//! unreduced residual (one `apply_coupled` at λ) is at or under the
//! column's tolerance.
//!
//! **The carried step** (#4860). Over #4853's points x_k, k = 0, 1, 2
//! (`path::points`, `carried`'s x₀ and x₁): `carried::run` at each k (the
//! two physical columns cold, #4858's carried λ, its second order and the
//! carried ρ, alone and with λ, and the point's probe), and at k = 1 and 2
//! `inner_block::run` on the same point (#4854's inner CI solves of the
//! harness's three columns, one at a time and in one block). Prints one
//! table a k, a row a variant summed over its columns, and the acceptance
//! lines: each variant's unreduced residual at or under its column's
//! tolerance and its λ within 2 t / ρ of the cold λ, and each inner
//! solve's residual at or under its τ_j.
//!
//! `coupled`'s logger is the one installed. It fills the harness's probe
//! lines, which `carried` reads, but not `inner_block`'s Ritz lines, so
//! the inner solves' θ (and `inner_block`'s own ‖w_3 − w_1‖ bar) is not
//! read here. Water and decapentaene are gated; L-RSB's lines are said,
//! not gated. Exits 1 if a gated line fails.

use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_core::constants::BOHR_PER_ANGSTROM;
use fb_zvector_solves::batched::{self, Batched};
use fb_zvector_solves::carried::{self, Carried, Carry};
use fb_zvector_solves::coupled::{self, BLOCK, Coupled};
use fb_zvector_solves::inner_block::{self, Inner, Pass};
use fb_zvector_solves::path::{Along, points};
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

fn table(
    name: &str,
    b: &Batched,
    c: &coupled::Results,
    casscf: (usize, f64, f64),
    gated: bool,
) -> bool {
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
            failed |= gated && !ok;
            println!(
                "acceptance: {name} / {} / {column}: unreduced residual {r:.3e} {} tolerance \
                 {t:.3e}: {}",
                v.name,
                if ok { "<=" } else { ">" },
                verdict(ok, gated)
            );
        }
    }
    failed
}

fn verdict(ok: bool, gated: bool) -> &'static str {
    match (ok, gated) {
        (true, true) => "ok",
        (false, true) => "FAIL",
        (true, false) => "ok (not gated)",
        (false, false) => "over (not gated)",
    }
}

/// Skew water's x₁: its first hydrogen moved +0.02 bohr along x (`path`'s
/// and `carried`'s).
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

/// A carried-step solve's row: its products of H̃ with its probe's, each
/// one operator call.
fn carried_row(s: &Solved) -> Row {
    let products = s.products + s.probe;
    solved(s, products, products)
}

/// An inner pass's row: no products of H̃ or J/K passes, its sigma calls
/// and vectors.
fn inner_row(p: &Pass) -> Row {
    Row {
        products: 0,
        calls: p.calls,
        sigmas: p.vectors,
        passes: 0,
        waits: p.waits,
        seconds: p.seconds,
    }
}

/// A point's carried-step table (with its inner solves at k ≥ 1), and its
/// acceptance lines into `lines`; whether a gated one failed.
fn step_table(
    name: &str,
    along: &Along,
    c: &Carried,
    inner: Option<&Inner>,
    gated: bool,
    lines: &mut Vec<String>,
) -> bool {
    let (p, r) = (&along.point, &c.results);
    let mut failed = false;
    let mut check = |what: String, ok: bool| {
        failed |= gated && !ok;
        lines.push(format!(
            "acceptance: {name} / k = {} / {what}: {}",
            along.k,
            verdict(ok, gated)
        ));
    };
    // The cold solves, and each variant's, summed over the two columns:
    // (name, row, worst residual / tolerance, worst ‖λ − λ_cold‖ / bar).
    let mut rows: Vec<(String, Row, f64, f64)> = Vec::new();
    let mut cold = (Row::default(), 0.0_f64);
    for (j, column) in r.columns.iter().enumerate() {
        let t = column.tolerance;
        let res = r.residuals[j].total;
        cold = (cold.0.add(carried_row(&r.solved[j])), cold.1.max(res / t));
        check(
            format!(
                "{} / cold: unreduced residual {res:.3e} {} tolerance {t:.3e}",
                column.name,
                if res <= t { "<=" } else { ">" }
            ),
            res <= t,
        );
    }
    rows.push((
        "cold: two `BlockTenants::solve` calls".to_owned(),
        cold.0,
        cold.1,
        f64::NAN,
    ));
    let mut names: Vec<&'static str> = Vec::new();
    for v in &c.variants {
        if !names.contains(&v.name) {
            names.push(v.name);
        }
    }
    for name in names {
        let (mut row, mut worst, mut far) = (Row::default(), 0.0_f64, 0.0_f64);
        for v in c.variants.iter().filter(|v| v.name == name) {
            let column = &r.columns[v.column];
            let (t, res) = (column.tolerance, v.residual.total);
            let cold = &r.solved[v.column];
            let (d, bar) = (distance(&v.solved, cold), 2.0 * t / cold.rho);
            row = row.add(carried_row(&v.solved));
            worst = worst.max(res / t);
            far = far.max(d / bar);
            check(
                format!(
                    "{} / {name}: unreduced residual {res:.3e} {} tolerance {t:.3e}",
                    column.name,
                    if res <= t { "<=" } else { ">" }
                ),
                res <= t,
            );
            check(
                format!(
                    "{} / {name}: ‖λ − λ_cold‖ {d:.3e} {} 2 t / ρ {bar:.3e}",
                    column.name,
                    if d <= bar { "<=" } else { ">" }
                ),
                d <= bar,
            );
        }
        rows.push((name.to_owned(), row, worst, far));
    }
    // `probe` counts its products as both `products` and `probe`.
    let probe = Solved {
        products: 0,
        ..c.probe.clone()
    };
    let probe_row = carried_row(&probe);
    let Some(inner) = inner else {
        println!(
            "\n#### k = {}\n\nCASSCF {} macro iterations, |g| {:.1e}, {:.1} s; cold {} products, \
             {:.2} s; the probe once {} products, ρ {:.4e} (handed to k = 1)",
            along.k,
            p.iterations,
            p.gradient_norm,
            p.seconds,
            cold.0.products,
            cold.0.seconds,
            probe_row.products,
            c.probe.rho
        );
        return failed;
    };
    println!(
        "\n#### k = {}\n\nCASSCF {} macro iterations, |g| {:.1e}, {:.1} s; {} pairs, {} \
         determinants a root; H̃'s build {} J/K passes, {:.2} s (carried plan), {} J/K passes, \
         {:.2} s (inner plan); the probe's ρ {:.4e}\n",
        along.k,
        p.iterations,
        p.gradient_norm,
        p.seconds,
        r.n_pairs,
        r.dim,
        r.build.0,
        r.build.1,
        inner.build.0,
        inner.build.1,
        c.probe.rho
    );
    println!(
        "| Variant | Products of H̃ | Operator calls | Sigmas | J/K passes | Host waits | Seconds \
         | Against cold | Worst residual / tolerance | Worst ‖λ − λ_cold‖ / (2 t / ρ) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let base = cold.0;
    for (what, row, worst, far) in &rows {
        let against = if what.starts_with("cold") {
            String::new()
        } else {
            format!(
                "{:+} products, {:+.1} %",
                row.products as i64 - base.products as i64,
                100.0 * (row.seconds / base.seconds - 1.0)
            )
        };
        let far = if far.is_nan() {
            String::new()
        } else {
            format!("{far:.3}")
        };
        println!(
            "| {what} | {} | {} | {} | {} | {} | {:.2} | {against} | {worst:.3} | {far} |",
            row.products, row.calls, row.sigmas, row.passes, row.waits, row.seconds
        );
    }
    println!(
        "| this point's probe, once (no carried row's; a carried step skips it) | {} | {} | {} \
         | {} | {} | {:.2} | | | |",
        probe_row.products,
        probe_row.calls,
        probe_row.sigmas,
        probe_row.passes,
        probe_row.waits,
        probe_row.seconds
    );
    // The inner solves over the harness's three columns.
    let tau: Vec<f64> = inner.columns.iter().map(|c| c.2).collect();
    let alone = inner.alone_total();
    let worst = |residuals: &[f64]| {
        (residuals.iter().zip(&tau))
            .map(|(r, t)| r / t)
            .fold(0.0, f64::max)
    };
    let alone_residuals: Vec<f64> = inner.alone.iter().map(|p| p.residuals[0]).collect();
    let k1 = inner_row(&alone);
    let k3 = inner_row(&inner.block);
    println!(
        "| inner CI solves (#4854), the three columns' first products', k = 1 | | {} | {} | | {} \
         | {:.3} | | {:.3} | |",
        k1.calls,
        k1.sigmas,
        k1.waits,
        k1.seconds,
        worst(&alone_residuals)
    );
    println!(
        "| inner CI solves (#4854), the same, k = 3, one block | | {} | {} | | {} | {:.3} | {:+} \
         calls, {:+.1} % against k = 1 | {:.3} | |",
        k3.calls,
        k3.sigmas,
        k3.waits,
        k3.seconds,
        k3.calls as i64 - k1.calls as i64,
        100.0 * (k3.seconds / k1.seconds - 1.0),
        worst(&inner.block.residuals)
    );
    for (j, column) in inner.columns.iter().enumerate() {
        for (k, res) in [(1, alone_residuals[j]), (3, inner.block.residuals[j])] {
            check(
                format!(
                    "{} / inner, k = {k}: inner residual {res:.3e} {} τ_j {:.1e}",
                    column.0,
                    if res <= column.2 { "<=" } else { ">" },
                    column.2
                ),
                res <= column.2,
            );
        }
    }
    failed
}

/// The carried step over `spec`'s points (x₁ `moved`) in `dir`: its
/// tables, its acceptance lines into `lines`; whether a gated one failed.
fn step(spec: &Spec, moved: &Path, dir: &Path, gated: bool, lines: &mut Vec<String>) -> bool {
    std::fs::create_dir_all(dir).expect("the case's scratch");
    let clock = Instant::now();
    let along = points(spec, moved, dir).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
    println!("\n### {}, the carried step", spec.name);
    let mut carry: Vec<Carry> = Vec::new();
    let mut failed = false;
    for (k, at) in along.iter().enumerate() {
        let c =
            carried::run(&along, k, &carry).unwrap_or_else(|e| panic!("{}: {e}", at.point.name));
        let inner = (k >= 1).then(|| {
            inner_block::run(&at.point).unwrap_or_else(|e| panic!("{}: {e}", at.point.name))
        });
        failed |= step_table(&spec.name, at, &c, inner.as_ref(), gated, lines);
        carry.push(Carry {
            lambda: (c.results.solved.iter())
                .map(|s| (s.orbital.clone(), s.ci.clone()))
                .collect(),
            rho: c.probe.rho,
        });
    }
    println!(
        "\n{}, the carried step: {:.1} s in all",
        spec.name,
        clock.elapsed().as_secs_f64()
    );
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
        Some(dir) => cases.push((
            Spec::lrsb(dir).expect("the L-RSB inputs"),
            dir.join("lrsb_md.xyz"),
            "lrsb",
            false,
        )),
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    let mut failed = false;
    for (spec, moved, short, gated) in &mut cases {
        let clock = Instant::now();
        let point = converge(spec, &scratch).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let casscf = (point.iterations, point.gradient_norm, point.seconds);
        let b = batched::run(&point).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let c = coupled::run_blocks(&point, &[1, BLOCK])
            .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        failed |= table(&spec.name, &b, &c, casscf, *gated);
        println!(
            "\n{}: {:.1} s in all",
            spec.name,
            clock.elapsed().as_secs_f64()
        );
        // The carried step: x₀ the converged run's geometry on L-RSB
        // (`carried`'s), the spec's own elsewhere.
        if let (Some(dir), false) = (&lrsb, *gated) {
            spec.xyz = dir.join("../261213/02_energy/out/LRSB_S1_trans.xyz");
        }
        let mut lines = Vec::new();
        failed |= step(
            spec,
            moved,
            &scratch.join("step").join(short),
            *gated,
            &mut lines,
        );
        println!();
        for line in &lines {
            println!("{line}");
        }
    }
    if failed {
        std::process::exit(1);
    }
}
