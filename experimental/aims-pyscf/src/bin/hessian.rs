//! Ethylene's S0 Hessian in SA-2-CASSCF(2,2)/6-31G* at its PySCF minimum,
//! by central differences of the gradient, written as a Hessian file
//! (README, "The Hessian").
//!
//! `cargo run --release --locked --bin hessian -- <out> [threads]`, threads 2
//! by default.

use std::process::ExitCode;
use std::time::Instant;

use fb_aims_pyscf::hessian::{STEP, ethylene_s0, mass_weighted_eigenvalues, of_state};
use fb_aims_pyscf::{Pyscf, Settings, ethylene};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads = match args.get(1).map(|a| a.parse::<usize>()) {
        None => Some(2),
        Some(Ok(n)) if n > 0 => Some(n),
        Some(_) => None,
    };
    let (Some(out), Some(threads), true) = (args.first(), threads, args.len() <= 2) else {
        eprintln!("usage: hessian <out> [threads]");
        return ExitCode::FAILURE;
    };
    match run(out, threads) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("hessian: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(out: &str, threads: usize) -> Result<(), Box<dyn std::error::Error>> {
    let pyscf = Pyscf::new()?;
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    let x = ethylene_s0();
    println!(
        "ethylene S0, SA-2-CASSCF(2,2)/6-31G*, h = {STEP:e} bohr, {} gradient calls, {threads} PySCF threads",
        1 + 2 * x.len()
    );
    let began = Instant::now();
    let differenced = of_state(&pyscf, &ethylene::problem(), &settings, &x, 0, STEP)?;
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
