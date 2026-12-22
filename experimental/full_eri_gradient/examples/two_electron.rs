//! The two-electron gradient of one molecule by either layout, on GPU 0:
//!
//! ```text
//! cargo run --release --example two_electron -- \
//!     <molecule.xyz> <basis> <density.npy> <a|b> <tile bytes> [threshold]
//! ```
//!
//! The density is `n_ao × n_ao` in the tree's AO order and normalization,
//! the layout `a` (the triangle) or `b` (the whole square), the threshold
//! the screen's (0, the default, keeps every task). Prints
//! the gradient, an atom a line in hartree/bohr, then the tiles, the
//! launches, the dropped tasks and the seconds.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::GpuResources;
use fb_full_eri_gradient::cuts::Layout;
use fb_full_eri_gradient::two_electron;

fn run(args: &[String]) -> Result<()> {
    const USAGE: &str =
        "usage: two_electron <molecule.xyz> <basis> <density.npy> <a|b> <tile bytes> [threshold]";
    let [xyz, basis, density, layout, bytes, rest @ ..] = args else {
        return Err(Error::config(USAGE));
    };
    let layout = match layout.as_str() {
        "a" => Layout::Triangle,
        "b" => Layout::Square,
        _ => return Err(Error::config(format!("layout '{layout}': {USAGE}"))),
    };
    let number = |what: &str, s: &str| {
        s.parse::<f64>()
            .map_err(|e| Error::config(format!("{what} '{s}': {e}")))
    };
    let bytes = number("tile bytes", bytes)? as usize;
    let threshold = rest.first().map_or(Ok(0.0), |t| number("threshold", t))?;
    let molecule = fb_io::xyz::read_xyz(Path::new(xyz), 0, 1)?;
    let basis = fb_io::basis::resolve_basis(basis)?
        .primitive_normalized()
        .place(&molecule)?;
    let n_ao = basis.nao_sphe() as usize;
    let mut d = vec![0.0; n_ao * n_ao];
    fb_io::npy::read_npy_c_into(Path::new(density), &[n_ao, n_ao], &mut d)?;
    let caps = Caps::read(&[0], &[None], None, Backing::Real)?;
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("two_electron");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().expect("the GPU's lock");
    let start = Instant::now();
    let out = two_electron(&gpu, &budget, &basis, &d, layout, bytes, threshold)?;
    let seconds = start.elapsed().as_secs_f64();
    for g in &out.gradient {
        println!("{:20.12e} {:20.12e} {:20.12e}", g[0], g[1], g[2]);
    }
    println!(
        "tiles {} launches {} dropped {} seconds {seconds:.3}",
        out.tiles, out.launches, out.dropped
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("two_electron: {e}");
            ExitCode::FAILURE
        }
    }
}
