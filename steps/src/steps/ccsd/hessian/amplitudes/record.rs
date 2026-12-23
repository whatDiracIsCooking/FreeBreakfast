//! `ccsd_hessian_amplitudes`' record, `ccsd_hessian_amplitudes.json`,
//! written and read back by a load (the step's module doc, "Its files").

use fb_core::error_handling::Status;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{CcsdHessianAmplitudesOutput, CcsdHessianAmplitudesStep, RECORD};
use crate::files::read_back;

impl CcsdHessianAmplitudesOutput {
    /// `ccsd_hessian_amplitudes.json` (the module doc's "Its files").
    pub(super) fn record(&self) -> Value {
        json!({
            "iterations": self.iterations,
            "update": self.update,
            "atoms": self.sizing.atoms,
        })
    }

    /// The fields of the record a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them.
    pub(super) fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<CcsdHessianAmplitudesStep, _>(RECORD, record)?;
        (self.iterations, self.update) = (r.iterations, r.update);
        Ok(())
    }
}

/// The fields of the record a load reads.
#[derive(Deserialize)]
struct Record {
    iterations: usize,
    update: f64,
}
