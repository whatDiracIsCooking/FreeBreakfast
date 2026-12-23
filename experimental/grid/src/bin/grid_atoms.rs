//! `grid_atoms`: each element's SAD density in cc-pVDZ integrated on its
//! own atomic grid, `N = Σ_g w_g ρ_Z(|s_g|)`, for H to Kr at levels 1, 3
//! and 5, printed as a Markdown table of `N − Z` per element and level with
//! each grid's point count. An element the basis does not carry is a row
//! saying so. `tests/atom_count.rs` holds the same integrals to PySCF's.

use std::process::ExitCode;

use fb_basis::molecule::atom::Element;
use fb_grid::atomic::AtomicGrid;
use fb_grid::density::AtomicDensity;
use rayon::prelude::*;

const LEVELS: [usize; 3] = [1, 3, 5];

/// One element's row: its cells after the symbol, or why it has none.
fn row(basis: &fb_basis::BasisStamp, z: i32) -> Result<String, String> {
    let rho = AtomicDensity::new(basis, z, Some(fb_io::sad::builtin_sad_density))
        .map_err(|e| e.to_string())?;
    let mut cells = Vec::with_capacity(LEVELS.len());
    for level in LEVELS {
        let grid = AtomicGrid::new(z as u32, level).map_err(|e| e.to_string())?;
        let r: Vec<f64> = grid
            .points
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .collect();
        let n: f64 = rho
            .evaluate(&r)
            .iter()
            .zip(&grid.weights)
            .map(|(d, w)| d * w)
            .sum();
        cells.push(format!("{} | {:+.2e}", grid.points.len(), n - f64::from(z)));
    }
    Ok(cells.join(" | "))
}

fn main() -> ExitCode {
    let basis = match fb_io::basis::resolve_basis("cc-pVDZ") {
        Ok(b) => b.primitive_normalized(),
        Err(e) => {
            eprintln!("grid_atoms: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rows: Vec<(i32, Result<String, String>)> = (1..=36)
        .into_par_iter()
        .map(|z| (z, row(&basis, z)))
        .collect();
    let header: Vec<String> = LEVELS
        .iter()
        .map(|l| format!("points {l} | N − Z {l}"))
        .collect();
    println!("| Z | element | {} |", header.join(" | "));
    println!("|---|---|{}", "---|".repeat(2 * LEVELS.len()));
    for (z, cells) in rows {
        let symbol = Element::from_z(z as u8).map_or("?", Element::symbol);
        match cells {
            Ok(cells) => println!("| {z} | {symbol} | {cells} |"),
            Err(why) => println!("| {z} | {symbol} | {why} |"),
        }
    }
    ExitCode::SUCCESS
}
