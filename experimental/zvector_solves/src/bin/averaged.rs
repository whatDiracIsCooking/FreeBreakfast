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

use fb_zvector_solves::averaged::{
    Averaged, CG_TOLERANCE, KEPT, PUTS, Ran, SOLVES, STARTS, Solve, run,
};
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

/// The CGs by what each puts back, over both products; whether today's
/// product with everything put back takes no more sigmas than with nothing,
/// and every solve with everything put back is within `bar` of today's.
fn put_backs(name: &str, a: &Averaged, bar: f64) -> bool {
    println!(
        "| Product | Put back | The CG | Sweeps | Sigmas | ‖Δx‖ from nothing put back | Outside \
         the singlets, the most of a vector's norm / of b's |"
    );
    println!("|---|---|---|---|---|---|---|");
    let l = a.length;
    let apart = |x: &Ran, at: usize| match (x, &a.put_backs[0][0][at]) {
        (Ok(x), Ok(y)) => distance(x, y, 0, l).max(distance(x, y, 1, l)),
        _ => f64::INFINITY,
    };
    for (product, rows) in ["today's", "the pivots alone"].iter().zip(&a.put_backs) {
        for (put, row) in PUTS.iter().zip(rows) {
            for (at, (solve, ran)) in SOLVES.iter().zip(row).enumerate() {
                match ran {
                    Ok(s) => println!(
                        "| {product} | {put:?} | {solve} | {} | {} | {:.1e} | {:.0e} / {:.0e} |",
                        s.sweeps,
                        s.sigmas,
                        apart(ran, at),
                        s.outside[0],
                        s.outside[1]
                    ),
                    Err(e) => println!("| {product} | {put:?} | {solve} | {e} | | | |"),
                }
            }
        }
    }
    println!();
    let sigmas = |ran: &Ran| ran.as_ref().map_or(f64::INFINITY, |s| s.sigmas as f64);
    let mut ok = true;
    for (at, solve) in SOLVES.iter().enumerate() {
        let [today, kept] = [0, 2].map(|put| &a.put_backs[0][put][at]);
        ok &= holds(
            &format!("{name}: put back, {solve}: sigmas"),
            sigmas(kept),
            sigmas(today),
        );
        ok &= holds(
            &format!("{name}: put back, {solve}: solutions apart"),
            apart(kept, at),
            bar,
        );
        ok &= holds(
            &format!("{name}: put back, the pivots alone, {solve}: solutions apart"),
            apart(&a.put_backs[1][2][at], at),
            bar,
        );
    }
    ok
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
    ok &= put_backs(name, a, 2.0 * 1.01 * CG_TOLERANCE / above);
    ok &= holds(
        &format!("{name}: a singlet over the averaged diagonal, <S^2>"),
        a.divided[1],
        1e-24,
    );
    // Two energies at their residuals' bar are within `bar² / gap`, under
    // 1e-14 here: what is left is the products' roundoff over a few
    // hundred thousand elements of |E|, up to 1e3 hartree.
    let off = |kept: &Solve, own: &Solve| {
        (kept.values.iter().zip(&own.values)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    };
    let [cold, warm] = &a.kept;
    ok &= holds(
        &format!("{name}: the crate's energies against the penalty path's"),
        off(cold, &a.davidson[0][0]).max(off(warm, &a.davidson[2][0])),
        1e-9,
    );
    ok &= holds(
        &format!("{name}: the crate's roots, <S^2>"),
        most(&cold.spin).max(most(&warm.spin)),
        1e-12,
    );
    for (what, own, within, kept) in [
        ("cold", &a.davidson[0][0], &a.within[0], cold),
        ("warm", &a.davidson[2][0], &a.within[1], warm),
    ] {
        // The crate's solve is this module's by the second diagonal.
        let same = within[1].sweeps == kept.sweeps;
        ok &= same;
        println!(
            "acceptance: {name}: kept, {what}: {} iterations here, {} in the crate: {}",
            within[1].sweeps,
            kept.sweeps,
            if same { "ok" } else { "FAIL" }
        );
        for (by, solve) in KEPT.iter().zip(within) {
            let line = format!("{name}: kept, {what}, {by}");
            ok &= holds(
                &format!("{line}: sigmas over the penalty path's"),
                solve.sigmas as f64 / own.sigmas as f64,
                1.05,
            );
            ok &= holds(&format!("{line}: residuals"), most(&solve.residuals), a.bar);
            ok &= holds(
                &format!("{line}: vectors apart"),
                distance(own, solve, 0, a.length).max(distance(own, solve, 1, a.length)),
                2.0 * a.bar / below.min(above),
            );
            ok &= holds(
                &format!("{line}: energies apart from the first diagonal's"),
                off(solve, &within[0]),
                1e-9,
            );
        }
    }
    println!(
        "{name}: a put-back of four vectors {:.4} ms, a sigma of four {:.4} ms",
        1e3 * a.put_back,
        4e3 * a.sigma
    );
    println!("{name}: a right-hand side of <S^2> {:.2e}:", a.outside.0);
    for (what, solve) in ["today's", "averaged"].iter().zip(&a.outside.1) {
        match solve {
            Ok(s) => println!("  {what}: {} sweeps, residuals {:?}", s.sweeps, s.residuals),
            Err(e) => println!("  {what}: refused: {e}"),
        }
    }
    if let [Ok(own), Ok(mean)] = &a.outside.1[..] {
        let l = a.length;
        println!(
            "  apart {:.2e}",
            distance(own, mean, 0, l).max(distance(own, mean, 1, l))
        );
    }
    let mean = &a.cg[1][1];
    // Within 5 %: a block's kept directions can turn on rounding.
    let near = 20 * mean.sweeps.abs_diff(a.library.0) <= a.library.0;
    println!(
        "acceptance: {name}: the crate's CG's {} sweeps and {} sigmas against {} and {} at the \
         averaged diagonal: {}",
        a.library.0,
        a.library.1,
        mean.sweeps,
        mean.sigmas,
        if near { "ok" } else { "FAIL" }
    );
    let moved = (a.davidson.iter().chain(&a.cg).flatten().chain(&a.kept))
        .chain(a.within.iter().flatten())
        .filter(|s| s.moved)
        .count();
    println!("{name}: {moved} of 20 solves took another count in a later round");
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
        println!("| The Davidson | Iterations, today → the crate's | Seconds |\n|---|---|---|");
        for (name, own, kept) in [("cold", 0, 0), ("warm", 2, 1)] {
            let (own, kept) = (&a.davidson[own][0], &a.kept[kept]);
            println!(
                "| {name} | {} → {} | {:.4} → {:.4} |",
                own.sweeps,
                kept.sweeps,
                own.median(),
                kept.median()
            );
        }
        println!(
            "\n| The kept Davidson | By | Iterations | Sigmas | Seconds |\n|---|---|---|---|---|"
        );
        for (name, solves) in ["cold", "warm"].iter().zip(&a.within) {
            for (by, solve) in KEPT.iter().zip(solves) {
                println!(
                    "| {name} | {by} | {} | {} | {:.4} {:.4?} |",
                    solve.sweeps,
                    solve.sigmas,
                    solve.median(),
                    solve.seconds
                );
            }
        }
        println!();
        table("The CG", &SOLVES, &a.cg, a.sigma, a.length);
        ok &= checks(&spec.name, &a);
    }
    if !ok {
        std::process::exit(1);
    }
}
