//! Ethylene's S0 Hessian in SA-2-CASSCF(2,2)/6-31G* at its PySCF minimum,
//! by central differences of the gradient, written as a Hessian file
//! (README, "The Hessian").
//!
//! With `--mean-beside-seam`, instead the Hessian of the two states' mean
//! energy at `spawning::beside_seam`, the common curvature of `spawn --mode
//! crude --curvature <out>` (README, "Mode `Crude`"); it is no minimum's, and
//! nothing is sampled from it.
//!
//! `cargo run --release --locked --bin hessian -- <out> [threads]
//! [--mean-beside-seam]`, threads 2 by default.

use std::process::ExitCode;
use std::time::Instant;

use fb_aims_pyscf::hessian::{self, STEP, ethylene_s0, mass_weighted_eigenvalues, of_mean};
use fb_aims_pyscf::trajectory::per_coordinate;
use fb_aims_pyscf::{Pyscf, Settings, ethylene, spawning};

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let given = args.len();
    args.retain(|a| a != "--mean-beside-seam");
    let mean = args.len() < given;
    let threads = match args.get(1).map(|a| a.parse::<usize>()) {
        None => Some(2),
        Some(Ok(n)) if n > 0 => Some(n),
        Some(_) => None,
    };
    let (Some(out), Some(threads), true) = (args.first(), threads, args.len() <= 2) else {
        eprintln!("usage: hessian <out> [threads] [--mean-beside-seam]");
        return ExitCode::FAILURE;
    };
    match run(out, threads, mean) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("hessian: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(out: &str, threads: usize, mean: bool) -> Result<(), Box<dyn std::error::Error>> {
    let pyscf = Pyscf::new()?;
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    let problem = ethylene::problem();
    let (x, states, what) = if mean {
        let masses = per_coordinate(&hessian::masses(&pyscf, &problem.symbols)?);
        let (x, _) = spawning::beside_seam(&masses);
        (x, vec![0, 1], "the mean of S0 and S1 beside the seam")
    } else {
        (ethylene_s0(), vec![0], "S0")
    };
    println!(
        "ethylene {what}, SA-2-CASSCF(2,2)/6-31G*, h = {STEP:e} bohr, {} gradient calls, {threads} PySCF threads",
        1 + 2 * x.len()
    );
    let began = Instant::now();
    let differenced = of_mean(&pyscf, &problem, &settings, &x, &states, STEP)?;
    let wall = began.elapsed().as_secs_f64();
    differenced.hessian.save(out)?;
    println!("wall {wall:.1} s; written to {out}");
    println!(
        "asymmetry before symmetrising: {:.2e} hartree/bohr²",
        differenced.asymmetry
    );
    println!("mass-weighted eigenvalues (ω², hartree²), ascending:");
    for w2 in mass_weighted_eigenvalues(&differenced.hessian) {
        let wavenumber = w2.signum() * w2.abs().sqrt() * 219_474.631_363;
        println!("  {w2:>12.4e}   {wavenumber:>9.1} cm⁻¹");
    }
    Ok(())
}
