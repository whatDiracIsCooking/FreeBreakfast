//! `hessian_response.json`, the `hessian_response` step's record
//! ([`Record`]), beside the step, in a module of its own since
//! `hessian_response.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Result};
use fb_integrals_host::r_moment::components;
use serde::Deserialize;

use super::DIPOLE;

/// `hessian_response.json`'s name.
pub(super) const RECORD: &str = "hessian_response.json";

/// The fields of `hessian_response.json` a load reads: the CPHF's record,
/// the dipole's response term, its columns' residuals and the
/// polarizability; and under `[scf.response] moment_derivatives` 2 or 3 the
/// quadrupole's and the octupole's response terms and residuals, which a
/// record written at a lower order leaves empty.
#[derive(Deserialize)]
pub(super) struct Record {
    pub(super) sweeps: usize,
    pub(super) passes: usize,
    dipole_response: Vec<f64>,
    dipole_residuals: [f64; DIPOLE],
    pub(super) polarizability: [f64; DIPOLE * DIPOLE],
    #[serde(default)]
    quadrupole_response: Vec<f64>,
    #[serde(default)]
    quadrupole_residuals: Vec<f64>,
    #[serde(default)]
    octupole_response: Vec<f64>,
    #[serde(default)]
    octupole_residuals: Vec<f64>,
}

/// The record's names of the moments of each order, 1 to 3, the prefix of
/// its `_response` and `_residuals` fields.
pub(super) const MOMENTS: [&str; 3] = ["dipole", "quadrupole", "octupole"];

impl Record {
    /// The response term and the residuals of the moments of `order`, 1 to
    /// 3, as the record holds them.
    pub(super) fn order(&self, order: usize) -> (&[f64], &[f64]) {
        match order {
            1 => (&self.dipole_response, &self.dipole_residuals),
            2 => (&self.quadrupole_response, &self.quadrupole_residuals),
            _ => (&self.octupole_response, &self.octupole_residuals),
        }
    }

    /// The record's moments against the config's `highest` order and
    /// `n_atom`.
    ///
    /// # Errors
    /// `InvalidConfig`, naming `[scf.response]` and the file, for a
    /// response term of an order through `highest` that is not `3 n_atom`
    /// rows of its Cartesian powers, or its residuals not one a power: a
    /// record written at a lower order.
    pub(super) fn check(&self, highest: usize, n_atom: usize) -> Result<()> {
        for (order, name) in (1..=highest).zip(MOMENTS) {
            let nc = components(order).len();
            let (response, residuals) = self.order(order);
            let expected = nc * 3 * n_atom;
            if response.len() != expected || residuals.len() != nc {
                return Err(Error::config(format!(
                    "[scf.response] load = true: '{RECORD}': {name}_response holds {} \
                     values, not {expected}, or {name}_residuals {}, not {nc}",
                    response.len(),
                    residuals.len()
                )));
            }
        }
        Ok(())
    }
}
