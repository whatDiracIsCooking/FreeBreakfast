//! `[caspt2_response]`, the `caspt2_response` step's table
//! ([`Caspt2ResponseTable`]), and the refusals of `[gradient]` and
//! `[nac]` beside `[caspt2]`, in a module of their own beside the step.

use fb_core::error_handling::{Error, Result};

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::casci::CasciStep;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Caspt2, Scf};
use crate::steps::gradient::sum::Gradient;
use crate::steps::nac::Nac;

/// The `[caspt2_response]` table holds the step's `load`, `write` and
/// `symmetry_gate`, its other options being `[caspt2]`'s and `[casscf]`'s.
///
/// Where the config asks for `[gradient]` or `[nac]` beside `[caspt2]`,
/// setup refuses, each `InvalidConfig` at that table's line naming its key
/// (`docs/caspt2_gradient.md`, "Config"): `ipea` other than 0; a `[casci]`
/// reference; and `multistate = "xdw"` and `"rms"`. Of `[nac]` besides:
/// `multistate = "none"`, `frozen_core` and `[casscf]
/// dynamic_weights_beta`. A `[rasscf]` and a `[rasci]` refuse `[gradient]`
/// themselves, and `[nac]` here; `[hessian]` and `[cubic]` are refused as
/// properties CASPT2 has not. `shift` and `imaginary_shift` are taken, and
/// `frozen_core` in the gradient.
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

    /// The refusals of the table's doc, in its order, `[gradient]`'s first.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<Caspt2Step>() {
            return Ok(());
        }
        if config.written::<Gradient<Scf>>() {
            refused(config, Gradient::<Scf>::TABLE, either(config))?;
        }
        if config.written::<Nac<Caspt2>>() {
            refused(config, Nac::<Caspt2>::TABLE, either(config))?;
            refused(config, Nac::<Caspt2>::TABLE, coupling(config, dims))?;
        }
        Ok(())
    }
}

/// The property `table` beside `[caspt2]`, refused at its line for `why`,
/// if there is one.
///
/// # Errors
/// `InvalidConfig` naming both tables.
fn refused(config: &Config, table: &str, why: Option<String>) -> Result<()> {
    let at = config.tables.at(table).unwrap_or_default();
    why.map_or(Ok(()), |why| {
        Err(Error::config(format!(
            "{at}: [{table}] beside [caspt2] {why}"
        )))
    })
}

/// Why neither the gradient nor the coupling is taken; none where either
/// may be.
fn either(config: &Config) -> Option<String> {
    let caspt2 = config.options::<Caspt2Step>();
    let form = serde_json::to_value(caspt2.multistate).unwrap_or_default();
    let why = [
        (caspt2.ipea != 0.0).then(|| {
            format!(
                "ipea = {}: the IPEA shift's energy has no derivative; set [caspt2] ipea = 0",
                caspt2.ipea
            )
        }),
        (config.written::<CasciStep>()).then(|| {
            "over a [casci]: the reference is a [casscf], whose orbitals are stationary".to_owned()
        }),
        (caspt2.zeta().is_some()).then(|| {
            format!(
                "multistate = {form}: its states' derivatives are not built (#7275, #7277); set \
                 [caspt2] multistate = \"xms\""
            )
        }),
    ];
    why.into_iter().flatten().next()
}

/// Why the coupling alone is not taken; none where it is.
fn coupling(config: &Config, dims: &Dims) -> Option<String> {
    let caspt2 = config.options::<Caspt2Step>();
    let frozen = caspt2.frozen(dims);
    let beta = config.options::<CasscfStep>().dynamic_weights_beta;
    let why = [
        (!config.written::<CasscfStep>()).then(|| {
            "without a [casscf]: the coupling's reference is a [casscf] state average".to_owned()
        }),
        (caspt2.multistate == Multistate::None).then(|| {
            "multistate = \"none\": a coupling is between two multistate states; set [caspt2] \
             multistate = \"xms\""
                .to_owned()
        }),
        (frozen > 0).then(|| {
            format!(
                "frozen_core, which freezes {frozen} orbitals: the coupling is all-electron; set \
                 [caspt2] frozen_core = false"
            )
        }),
        beta.map(|beta| {
            format!(
                "at [casscf] dynamic_weights_beta = {beta}: the coupling at dynamic weights is \
                 not built (#7277); set fixed weights"
            )
        }),
    ];
    why.into_iter().flatten().next()
}
