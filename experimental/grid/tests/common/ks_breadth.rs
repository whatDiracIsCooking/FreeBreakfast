//! The self-consistent goldens of TPSS, r2SCAN, CAM-B3LYP and wB97X
//! (`tests/data/ks_breadth*`, written by `tools/grid/reference_ks_breadth.py`;
//! `tests/data/README.md`, "`ks_breadth`"), as `common/ks_scf.rs`' values. A
//! test takes this file by path:
//!
//! ```ignore
//! #[path = "common/ks_breadth.rs"]
//! mod golden;
//! let scf = golden::scf("water", "tpss", 1);
//! ```

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use serde_json::Value;

#[path = "ks_scf.rs"]
mod ks_scf;

pub use ks_scf::{GRAD_LEVEL, Gradient, LEVELS, MOLECULES, Scf};

/// The functionals' keys, in the order of a case's rows.
pub const FUNCTIONALS: [&str; 4] = ["tpss", "r2scan", "camb3lyp", "wb97x"];

/// `ks_breadth.json`.
pub fn header() -> Value {
    ks_scf::header_of("ks_breadth")
}

/// The SCF of the molecule `name` under `functional` on the grid of `level`,
/// its `exact_exchange_energy` the long range's too.
pub fn scf(name: &str, functional: &str, level: usize) -> Scf {
    ks_scf::scf_of(&header(), name, functional, level)
}

/// The gradient of the molecule `name` under `functional`.
pub fn gradient(name: &str, functional: &str) -> Gradient {
    ks_scf::gradient_of(&header(), name, functional)
}

/// The long-range exchange of a range-separated functional's
/// `F = h + J − (x/2) K − (β/2) K_lr + V_xc`, x the SCF's `exact_exchange`.
pub struct LongRange {
    /// ω of `K_lr`'s `erf(ωr)/r`, bohr⁻¹.
    pub omega: f64,
    /// β.
    pub fraction: f64,
    /// The eigenvalue up to which the eigenvectors of its fitting metric are
    /// dropped, the fitting functions normalised.
    pub metric_cutoff: f64,
}

/// [`LongRange`] of `functional`, if it has one.
pub fn long_range(functional: &str) -> Option<LongRange> {
    let h = header();
    let entry = h["long_range"].get(functional)?;
    let number = |key: &str| entry[key].as_f64().expect("a number");
    Some(LongRange {
        omega: number("omega"),
        fraction: number("fraction"),
        metric_cutoff: number("metric_cutoff"),
    })
}
