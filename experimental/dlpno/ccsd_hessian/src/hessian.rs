//! The whole Hessian at frozen choices, and the harmonic frequencies (#6598;
//! `../README.md`, "The CCSD Hessian").
//!
//! - [`hessian`]: a reference's, `3N` directions of [`hessian_vector`];
//!   [`hessian_of`] the same from a molecule and its thresholds.
//! - [`frequencies`]: `mp2_hessian`'s, the wavenumbers of the DF-RHF Hessian
//!   plus any correlation energy's, the translations and the rotations
//!   projected out. It takes [`Hessian::matrix`].
//!
//! `notes/hessian.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::gradient::Choices;
use fb_dlpno_mp2::molecules::TestMolecule;
pub use fb_dlpno_mp2_hessian::hessian::{Hessian, frequencies};

use crate::hessian_vector::{GradientPass, HessianReference, hessian_vector};

/// The Hessian of the frozen correlation energy at `reference`:
/// [`hessian_vector`] along each coordinate, one after another, each on the
/// whole pool.
///
/// # Errors
///
/// As [`hessian_vector`].
pub fn hessian(reference: &HessianReference<'_>) -> Result<Hessian> {
    let n = reference.pass.coordinates();
    let mut columns = Vec::with_capacity(n * n);
    let mut v = vec![0.0; n];
    for y in 0..n {
        v[y] = 1.0;
        columns.extend(hessian_vector(reference, &v)?.total);
        v[y] = 0.0;
    }
    Ok(from_columns(columns, n))
}

/// The Hessian of `molecule`'s DLPNO-CCSD correlation energy at `thresholds`,
/// `ΔE_DIP` left out: [`hessian`] at the choices [`Choices::capture`] makes
/// here and its own SCF.
///
/// # Errors
///
/// As [`Choices::capture`], [`GradientPass::new`], [`HessianReference::new`]
/// and [`hessian`].
pub fn hessian_of(molecule: &TestMolecule, thresholds: &CcsdThresholds) -> Result<Hessian> {
    let choices = Choices::capture(molecule, thresholds)?;
    let pass = GradientPass::new(molecule, &choices, &choices.kept.mp2.reference)?;
    let point = pass.amplitude_point();
    hessian(&HessianReference::new(&pass, &point)?)
}

/// The [`Hessian`] whose `n` columns are these.
#[debug_requires(eq!(columns.len(), n * n), "columns is n × n")]
pub(crate) fn from_columns(columns: Vec<f64>, n: usize) -> Hessian {
    let mut matrix = columns.clone();
    let mut asymmetry = 0.0_f64;
    for y in 0..n {
        for x in 0..y {
            let [a, b] = [columns[x + n * y], columns[y + n * x]];
            asymmetry = asymmetry.max((a - b).abs());
            matrix[x + n * y] = 0.5 * (a + b);
            matrix[y + n * x] = 0.5 * (a + b);
        }
    }
    Hessian {
        columns,
        matrix,
        asymmetry,
    }
}
