//! The CI Davidson and the response's CG by the determinants' own diagonal
//! and by the mean over each spatial configuration: `averaged [--lrsb
//! <dir>] [--scratch <dir>]`.
//!
//! Decapentaene always; L-RSB when `--lrsb` names its `md_step` directory
//! (`Spec::lrsb`), else skipped and said. Each point as the `baseline`
//! binary converges it, then `averaged::run`'s solves in one plan. Prints
//! the tables `../sigma_split/averaged.md` holds, and one acceptance line a
//! check. Exits 1 if one fails.

use std::path::{Path, PathBuf};

use fb_zvector_solves::averaged::{Averaged, CG_TOLERANCE, SOLVES, STARTS, Solve, run};
use fb_zvector_solves::{Spec, converge, install_logger};

/// ‖a − b‖ of root `root`, `b` taken at a's sign.
fn distance(a: &Solve, b: &Solve, root: usize, l: usize) -> f64 {
    let (a, b) = (&a.x[root * l..][..l], &b.x[root * l..][..l]);
    let along: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - along.signum() * y).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn most(values: &[f64]) -> f64 {
    values.iter().copied().fold(0.0, f64::max)
}

fn table(what: &str, names: &[&str; 3], solves: &[[Solve; 2]; 3], sigma: f64, l: usize) {
    println!(
        "| {what} | Sweeps, today → averaged | Sigmas | Ratio | Seconds | Sigmas' share of \
         today's | ‖Δx‖, the larger root's | ⟨S²⟩, today / averaged |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (name, [own, mean]) in names.iter().zip(solves) {
        println!(
            "| {name} | {} → {} | {} → {} | {:.3} | {:.4} → {:.4} | {:.0} % | {:.1e} | {:.0e} / \
             {:.0e} |",
            own.sweeps,
            mean.sweeps,
            own.sigmas,
            mean.sigmas,
            mean.sigmas as f64 / own.sigmas as f64,
            own.median(),
            mean.median(),
            100.0 * own.sigmas as f64 * sigma / own.median(),
            distance(own, mean, 0, l).max(distance(own, mean, 1, l)),
            most(&own.spin),
            most(&mean.spin),
        );
    }
    println!();
}

/// One acceptance line: whether `value` is at or under `bar`.
fn holds(what: &str, value: f64, bar: f64) -> bool {
    let ok = value <= bar;
    println!(
        "acceptance: {what}: {value:.3e} {} {bar:.3e}: {}",
        if ok { "<=" } else { ">" },
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

/// The solves' checks: every residual at its bar, and each pair of
/// solutions within what two such residuals allow. An eigenvector is
/// within `bar / gap` of its root's, so two are within twice that; a CG's
/// x is within `tolerance / (E_2 − E_r)` of the solution, `E_2 − E_1` the
/// least eigenvalue of `P (H₀ − E_1) P`.
fn checks(name: &str, a: &Averaged) -> bool {
    let mut ok = true;
    let [below, above] = a.gaps;
    let largest = |s: &[[Solve; 2]; 3]| {
        most(
            &s.iter()
                .flatten()
                .flat_map(|s| s.residuals.clone())
                .collect::<Vec<_>>(),
        )
    };
    ok &= holds(
        &format!("{name}: the Davidsons' residuals"),
        largest(&a.davidson),
        a.bar,
    );
    // The closing product's residual, the recurrence's within a hundredth.
    ok &= holds(
        &format!("{name}: the CGs' residuals"),
        largest(&a.cg),
        1.01 * CG_TOLERANCE,
    );
    let apart = |s: &[[Solve; 2]; 3]| {
        most(
            &s.iter()
                .flat_map(|[x, y]| [0, 1].map(|root| distance(x, y, root, a.length)))
                .collect::<Vec<_>>(),
        )
    };
    ok &= holds(
        &format!("{name}: the Davidsons' vectors apart"),
        apart(&a.davidson),
        2.0 * a.bar / below.min(above),
    );
    ok &= holds(
        &format!("{name}: the CGs' solutions apart"),
        apart(&a.cg),
        2.0 * 1.01 * CG_TOLERANCE / above,
    );
    ok &= holds(
        &format!("{name}: a singlet over the averaged diagonal, <S^2>"),
        a.divided[1],
        1e-24,
    );
    let own = (a.davidson[0][0].sweeps, a.cg[1][0].sweeps);
    // Within 5 %: a block's kept directions can turn on rounding.
    let close = |a: usize, b: usize| 20 * a.abs_diff(b) <= b;
    let near = close(own.0, a.library.0) && close(own.1, a.library.1);
    println!(
        "acceptance: {name}: the crates' own counts: the Davidson {} iterations against {} here, \
         the CG {} sweeps and {} sigmas against {} and {}: {}",
        a.library.0,
        own.0,
        a.library.1,
        a.library.2,
        own.1,
        a.cg[1][0].sigmas,
        if near { "ok" } else { "FAIL" }
    );
    let moved = (a.davidson.iter().chain(&a.cg).flatten())
        .filter(|s| s.moved)
        .count();
    println!("{name}: {moved} of 12 solves took another count in a later round");
    ok & near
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
                eprintln!("usage: averaged [--lrsb <dir>] [--scratch <dir>]; not {other}");
                std::process::exit(2);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().expect("the repository");
    let scratch = scratch.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-zvector-averaged-{}", std::process::id()))
    });
    std::fs::create_dir_all(&scratch).expect("the scratch directory");
    let mut specs = vec![Spec::decapentaene(&root)];
    match &lrsb {
        Some(dir) => specs.push(Spec::lrsb(dir).expect("the L-RSB inputs")),
        None => println!("L-RSB: skipped (no --lrsb <dir>)"),
    }
    let mut ok = true;
    for spec in &specs {
        let point = converge(spec, &scratch).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        println!(
            "{}: E {:?}, {} macro iterations, |g| {:.1e}, {:.1} s",
            point.name, point.energies, point.iterations, point.gradient_norm, point.seconds
        );
        let a = match run(&point) {
            Ok(a) => a,
            Err(e) => {
                println!("{}: FAIL: {e}", spec.name);
                ok = false;
                continue;
            }
        };
        println!(
            "\n### {}\n\n{} packed determinants, {} configurations; a sigma {:.3} ms a vector; \
             E_1 − E_0 {:.4} and E_2 − E_1 {:.4} hartree; a seeded singlet over today's diagonal \
             has ⟨S²⟩ = {:.2e}, over the averaged one {:.1e}; the CG's right-hand sides {:.1e}\n",
            spec.name,
            a.length,
            a.configurations,
            1e3 * a.sigma,
            a.gaps[0],
            a.gaps[1],
            a.divided[0],
            a.divided[1],
            most(&a.rhs_spin)
        );
        table("The Davidson", &STARTS, &a.davidson, a.sigma, a.length);
        table("The CG", &SOLVES, &a.cg, a.sigma, a.length);
        ok &= checks(&spec.name, &a);
    }
    if !ok {
        std::process::exit(1);
    }
}
