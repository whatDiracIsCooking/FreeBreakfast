//! `[caspt2_response]`, the `caspt2_response` step's table
//! ([`Caspt2ResponseTable`]), and the refusals of `[gradient]` beside
//! `[caspt2]`, in a module of their own beside the step.

use fb_core::error_handling::{Error, Result};

use super::Caspt2ResponseStep;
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
/// reference; `multistate` other than `"none"`; and a `[casscf]` of two or
/// more roots. A `[rasscf]` and a `[rasci]` refuse `[gradient]` themselves,
/// and `[hessian]`, `[cubic]` and `[nac]` are refused as properties CASPT2
/// has not. `frozen_core`, `shift` and `imaginary_shift` are taken. `load`
/// is refused beside a `[casscf]` that does not load, as
/// `[casscf_response]`'s is.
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
        let (caspt2, roots) = (
            config.options::<Caspt2Step>(),
            config.options::<CasscfStep>().nroots,
        );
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
            (caspt2.multistate != Multistate::None).then(|| {
                format!(
                    "multistate = {form}: a multistate state has no gradient; set [caspt2] \
                     multistate = \"none\""
                )
            }),
            (roots > 1).then(|| {
                format!(
                    "over [casscf] nroots = {roots}: a state average's root has no CASPT2 \
                     gradient; set [casscf] nroots = 1"
                )
            }),
        ];
        match why.into_iter().flatten().next() {
            Some(why) => Err(Error::config(format!(
                "{at}: [gradient] beside [caspt2] {why}"
            ))),
            None if self.load && !config.options::<CasscfStep>().load => {
                Err(Error::config(format!(
                    "[{}] load = true beside a [casscf] that does not load: the multipliers \
                     are in the CI phases and orbitals of the run that wrote them, which \
                     another CASSCF need not share; set [casscf] load = true from the same run",
                    Caspt2ResponseStep::TABLE
                )))
            }
            None => Ok(()),
        }
    }
}
