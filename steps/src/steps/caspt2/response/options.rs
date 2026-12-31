//! `[caspt2_response]`, the `caspt2_response` step's table
//! ([`Caspt2ResponseTable`]), and the refusals of `[gradient]` beside
//! `[caspt2]`, in a module of their own beside the step.

use fb_core::error_handling::{Error, Result};

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::casci::CasciStep;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;

/// The `[caspt2_response]` table holds the step's `load`, `write` and
/// `symmetry_gate`, its other options being `[caspt2]`'s and `[casscf]`'s.
///
/// Where the config asks for `[gradient]` beside `[caspt2]`, setup refuses,
/// each `InvalidConfig` at the `[gradient]` line naming its key
/// (`docs/caspt2_gradient.md`, "Config"): `ipea` other than 0; a `[casci]`
/// reference; `multistate = "xms"` at `[casscf] dynamic_weights_beta`; and
/// `"xdw"` and `"rms"`. A `[rasscf]` and a `[rasci]` refuse `[gradient]` themselves,
/// and `[hessian]`, `[cubic]` and `[nac]` are refused as properties CASPT2
/// has not. `frozen_core`, `shift` and `imaginary_shift` are taken.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Caspt2ResponseTable {
    /// Whether the step reads its files from the run's input instead of
    /// doing its work. Default false.
    pub load: bool,
    /// Whether the step writes its files at its end; absent, an
    /// intermediate's default, false ([`Config::writes`]).
    pub write: Option<bool>,
    /// Whether the Lagrangian's symmetry gate runs
    /// (`docs/nevpt2_gradient.md`, "The symmetry gate"). Default true;
    /// false skips it, plans none of its scratch, reports its six blocks
    /// as zeros and warns once a run.
    pub symmetry_gate: bool,
}

impl Default for Caspt2ResponseTable {
    fn default() -> Self {
        Self {
            load: false,
            write: None,
            symmetry_gate: true,
        }
    }
}

impl Table for Caspt2ResponseTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// The refusals of the table's doc, in its order.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if !(config.written::<Gradient<Scf>>() && config.written::<Caspt2Step>()) {
            return Ok(());
        }
        let at = config.tables.at(Gradient::<Scf>::TABLE).unwrap_or_default();
        let caspt2 = config.options::<Caspt2Step>();
        let beta = config.options::<CasscfStep>().dynamic_weights_beta;
        let form = serde_json::to_value(caspt2.multistate).unwrap_or_default();
        let why = [
            (caspt2.ipea != 0.0).then(|| {
                format!(
                    "ipea = {}: the IPEA shift's energy has no gradient; set [caspt2] ipea = 0",
                    caspt2.ipea
                )
            }),
            (config.written::<CasciStep>()).then(|| {
                "over a [casci]: the gradient's reference is a [casscf], whose orbitals are \
                 stationary"
                    .to_owned()
            }),
            (caspt2.multistate == Multistate::Xms && beta.is_some()).then(|| {
                format!(
                    "multistate = {form} with [casscf] dynamic_weights_beta: an XMS state's \
                     gradient is at fixed weights alone (#7272)"
                )
            }),
            (caspt2.zeta().is_some()).then(|| {
                format!(
                    "multistate = {form}: its states' gradient is not built (#7275); set [caspt2] \
                     multistate = \"xms\" or \"none\""
                )
            }),
        ];
        match why.into_iter().flatten().next() {
            Some(why) => Err(Error::config(format!(
                "{at}: [gradient] beside [caspt2] {why}"
            ))),
            None => Ok(()),
        }
    }
}
