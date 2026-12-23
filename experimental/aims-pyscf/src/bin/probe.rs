//! Ethylene, SA-2-CASSCF(2,2)/6-31G*: each call's wall time and CASSCF
//! iteration count, cold and warm (README, "The probe").
//!
//! `cargo run --release --locked --bin probe [threads]`, threads 2 by default.

use std::process::ExitCode;

use fb_aims_pyscf::{Carry, Converged, Point, Pyscf, Settings, Want, ethylene};

/// The displacements' seed and their largest moves per coordinate, bohr: a
/// dynamics step's order.
const SEED: u64 = 5181;
const LARGEST: [f64; 2] = [0.005, 0.02];

fn main() -> ExitCode {
    let threads = match std::env::args().nth(1).map(|a| a.parse::<usize>()) {
        None => 2,
        Some(Ok(n)) if n > 0 => n,
        Some(_) => {
            eprintln!("usage: probe [threads]");
            return ExitCode::FAILURE;
        }
    };
    match run(threads) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("probe: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(threads: usize) -> Result<(), fb_aims_pyscf::Error> {
    let pyscf = Pyscf::new()?;
    let problem = ethylene::problem();
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    let x0 = ethylene::geometry();
    let overlap = Settings {
        carry: Carry::Overlap,
        ..settings.clone()
    };
    let call = |settings: &Settings, x: &[f64], state, start: Option<&Converged>| {
        let want = Want {
            gradients: Vec::from_iter(state),
            ..Want::default()
        };
        pyscf.evaluate(&problem, settings, x, &want, start)
    };
    println!("ethylene SA-2-CASSCF(2,2)/6-31G*, gradient of state 1, {threads} PySCF threads");
    let first = call(&settings, &x0, Some(1), None)?;
    report("cold at x0 (first call: imports and setup)", &first);
    let cold = call(&settings, &x0, Some(1), None)?;
    report("cold at x0", &cold);
    let same = call(&settings, &x0, Some(1), Some(&cold.converged))?;
    report("warm at x0 from x0", &same);
    for largest in LARGEST {
        println!("x1 = x0 + uniform[-{largest}, {largest}] bohr per coordinate, seed {SEED}");
        let x1 = ethylene::displaced(SEED, largest);
        report("  cold at x1", &call(&settings, &x1, Some(1), None)?);
        let start = Some(&cold.converged);
        report(
            "  warm at x1 from x0, Follow",
            &call(&settings, &x1, Some(1), start)?,
        );
        report(
            "  warm at x1 from x0, Overlap",
            &call(&overlap, &x1, Some(1), start)?,
        );
        report(
            "  warm at x1 from x0, Follow, no gradient",
            &call(&settings, &x1, None, start)?,
        );
    }
    Ok(())
}

fn report(what: &str, point: &Point) {
    println!(
        "{what:<44} {:>8.3} s  {:>3} macro iterations  E = {:.10}, {:.10}",
        point.wall.as_secs_f64(),
        point.iterations,
        point.energies[0],
        point.energies[1]
    );
}
