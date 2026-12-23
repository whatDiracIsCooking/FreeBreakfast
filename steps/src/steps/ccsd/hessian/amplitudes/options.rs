//! `[ccsd_hessian_amplitudes]`, the `ccsd_hessian_amplitudes` step's
//! options ([`CcsdHessianAmplitudesTable`]), beside the step.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use super::CcsdHessianAmplitudesStep;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::ccsd::options::CcsdTable;

/// `[ccsd_hessian_amplitudes]`: the DF-CCSD Hessian's first-order
/// amplitudes, the `ccsd_hessian_amplitudes` step's options
/// ([`CcsdHessianAmplitudesStep`](crate::CcsdHessianAmplitudesStep)),
/// every key at its default when absent (`docs/ccsd_hessian.md`,
/// "Config"). Its grant is `[ccsd] mem_per_gpu` and its ring `[ccsd]
/// diis_space`. Setup refuses, `InvalidConfig` naming the key: a
/// tolerance that is not a positive finite number, a `max_iterations` of
/// 0, and `load = true`, t^x being in no file and the step's rows not yet
/// formed. An unknown key is refused as parsing refuses one, naming it and
/// its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CcsdHessianAmplitudesStep, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let amplitudes = config.options::<CcsdHessianAmplitudesStep>();
/// assert_eq!((amplitudes.tolerance, amplitudes.max_iterations), (1e-9, 100));
/// assert_eq!((amplitudes.load, amplitudes.write), (false, None));
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CcsdHessianAmplitudesTable {
    /// The first-order amplitudes' stopping rule: the bound on the largest
    /// element of a coordinate's last Jacobi update, Λ's. Default 1e-9.
    pub tolerance: f64,
    /// A coordinate's iterations before the solve is an error naming the
    /// coordinate and the last update's largest element. Default 100,
    /// `[ccsd] max_iterations`' default.
    pub max_iterations: usize,
    /// Refused while t^x is in no file. Default false.
    pub load: bool,
    /// Whether the step writes its record at its end; absent, the step's
    /// default, false ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for CcsdHessianAmplitudesTable {
    fn default() -> Self {
        CcsdHessianAmplitudesTable {
            tolerance: 1e-9,
            max_iterations: CcsdTable::default().max_iterations,
            load: false,
            write: None,
        }
    }
}

impl Table for CcsdHessianAmplitudesTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// The refusals of the table's doc, at the table's line.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        let at = (config.tables)
            .at(CcsdHessianAmplitudesStep::TABLE)
            .unwrap_or_default();
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [ccsd_hessian_amplitudes] tolerance = {}, which is not a positive finite \
                 number",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [ccsd_hessian_amplitudes] max_iterations = 0: a solve takes a turn at \
                 least"
            )));
        }
        if self.load {
            return Err(Error::config(format!(
                "{at}: [ccsd_hessian_amplitudes] load = true: t^x is in no file, and the step \
                 has no rows to resume past it"
            )));
        }
        Ok(())
    }
}
