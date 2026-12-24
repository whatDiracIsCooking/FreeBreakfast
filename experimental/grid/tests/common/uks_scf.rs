//! `fb_grid::uks_scf`'s converged radicals, at `common/uks.rs`'s goldens. A
//! test takes this file by path, and the goldens through it:
//!
//! ```ignore
//! #[path = "common/uks_scf.rs"]
//! mod converged;
//! use converged::golden;
//! let (key, functional) = converged::FUNCTIONALS[2];
//! let uks = converged::radical("nh2", key, golden::RESPONSE_LEVEL, &Options::default());
//! let want = golden::gradient("nh2", key);
//! ```

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use fb_grid::uks_scf::{Uks, uks};
use fb_grid::xc::Functional;
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;

#[path = "uks.rs"]
pub mod golden;

/// The goldens' functional keys (`golden::FUNCTIONALS`, in its order), each
/// with its functional.
pub const FUNCTIONALS: [(&str, Functional); 3] = [
    ("lda_vwn", Functional::SlaterVwn5),
    ("pbe", Functional::Pbe),
    ("b3lyp", Functional::B3lyp),
];

/// On a converged total energy against the golden's, hartree
/// (`tests/uks_scf.rs`).
pub const ENERGY_BAR: f64 = 1e-8;

/// The functional of the golden key `key`.
pub fn functional(key: &str) -> Functional {
    let found = FUNCTIONALS.iter().find(|(k, _)| *k == key);
    found.expect("a golden key").1
}

/// The converged SCF of the radical `name` under the functional of `key` on
/// the grid of `level`, whose energy is the golden's to [`ENERGY_BAR`]: the
/// solution every other golden of the case is at.
pub fn radical(name: &str, key: &str, level: usize, options: &Options) -> Uks {
    let test = molecules::load(name).expect("the molecule reads");
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let got = uks(
        &test.molecule,
        &basis,
        &aux,
        level,
        functional(key),
        options,
    )
    .expect("the SCF converges");
    let error = (got.scf.energy - golden::scf(name, key, level).energy).abs();
    assert!(
        error <= ENERGY_BAR,
        "{name} {key} level {level}: E is {error:e} off"
    );
    got
}
