//! `rhf_gradient`: the DF-RHF analytic nuclear gradient, ported from the C++
//! tree's `cpp-final:src/gradient` (`df_rhf`) onto the Rust rebuild. The one-electron
//! derivatives (S, T, V) and the metric's (P|Q) are built on the host on
//! rayon ([`host`]); everything that reads the fit, the metric's factor,
//! `B`, the J and K weights, Γ and `d(mn|P)/dR` through FelizJueves's
//! `ssgeri3` kernels, on one GPU ([`device`]). [`gradient`] puts them
//! together at a converged `fb-steps` DF-RHF run, and [`config`] writes
//! that run's config.

mod boys;
pub mod device;
pub mod gradient;
pub mod host;

use std::path::Path;

use fb_core::error_handling::Result;
use fb_steps::Config;

/// A DF-RHF config tight enough to differentiate: the SCF to 1e-12 Eh and
/// a commutator of 1e-10, and no shell pair screened out of B (the
/// gradient's Γ reads every pair).
///
/// # Errors
/// The config's refusals.
pub fn config(xyz: &Path, basis: &str, aux: &str, charge: i32) -> Result<Config> {
    let dir = xyz.parent().unwrap_or(Path::new("."));
    let name = xyz
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let text = format!(
        "calculation = \"rhf\"\n\
         [molecule]\nxyz = \"{name}\"\ncharge = {charge}\n\
         [basis]\nname = \"{basis}\"\n\
         [eri]\naux_basis = \"{aux}\"\nschwarz_threshold = 0.0\n\
         [scf]\nmax_iterations = 200\nenergy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n"
    );
    Config::parse(&text, dir)
}
