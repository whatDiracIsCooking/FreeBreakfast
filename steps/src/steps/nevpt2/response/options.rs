//! `[nevpt2_response]`, the `nevpt2_response` step's table
//! ([`Nevpt2ResponseTable`]) and its refusals, in a module of its own
//! beside the step.

use fb_core::error_handling::{Error, Result};

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::nac::CasscfNacStep;
use crate::steps::gradient::sum::GradientStep;
use crate::steps::nevpt2::Nevpt2Step;

/// `[nevpt2_response]`: its `load` and `write` alone, the step's other
/// options being `[nevpt2]`'s and `[casscf]`'s. Where the config asks for
/// `[gradient]` beside `[nevpt2]`, setup refuses, each `InvalidConfig`
/// naming its key (`docs/nevpt2_gradient.md`, "Config"): a `[casci]`
/// reference; without `quasi_degenerate`, a `[casscf]` of two or more
/// roots (the state-specific gradient of a state average's root: its
/// reference is the QD gradient) and `[gradient] root` other than 0; with
/// it, `[casscf] dynamic_weights_beta`, naming #3333, which builds the
/// dynamically weighted gradient. With `quasi_degenerate`, `[gradient]
/// root` is the QD state K, H_eff's eigenvalues ascending; fewer than two
/// roots are `[nevpt2]`'s refusal and a K past them `[gradient]`'s.
/// `frozen_core` is taken. Where it asks for `[nac]` beside `[nevpt2]
/// quasi_degenerate`: a `frozen_core` other than none, naming the key, since
/// the coupling is all-electron, and `[casscf] dynamic_weights_beta`, naming
/// #3336, which builds the dynamically weighted coupling.
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Nevpt2ResponseTable {
    /// Whether the step reads its files from the run's input instead of
    /// doing its work. Default false.
    pub load: bool,
    /// Whether the step writes its files at its end; absent, the step's
    /// default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for Nevpt2ResponseTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// The refusals of the table's doc, in its order.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if super::nac::states(config).is_some() {
            return coupling(config, dims);
        }
        if !(config.written::<GradientStep>() && config.written::<Nevpt2Step>()) {
            return Ok(());
        }
        let at = config.tables.at(GradientStep::TABLE).unwrap_or_default();
        let refused = |why: String| {
            Err(Error::config(format!(
                "{at}: [gradient] beside [nevpt2] {why}"
            )))
        };
        let nevpt2 = config.options::<Nevpt2Step>();
        if config.written::<CasciStep>() {
            return refused(
                "over a [casci]: the gradient's reference is a [casscf], whose orbitals are \
                 stationary"
                    .to_owned(),
            );
        }
        if nevpt2.quasi_degenerate {
            if let Some(beta) = config.options::<CasscfStep>().dynamic_weights_beta {
                return refused(format!(
                    "with [nevpt2] quasi_degenerate = true over [casscf] dynamic_weights_beta = \
                     {beta}: the dynamically weighted QD gradient is not built yet (#3333)"
                ));
            }
            return Ok(());
        }
        let roots = config.options::<CasscfStep>().nroots;
        if roots > 1 {
            return refused(format!(
                "over [casscf] nroots = {roots}: a state average's root's NEVPT2 gradient is \
                 the QD gradient's, with quasi_degenerate"
            ));
        }
        if let Some(root) = config.options::<GradientStep>().root.filter(|&r| r != 0) {
            return refused(format!(
                "with [gradient] root = {root}: without quasi_degenerate, root 0 alone"
            ));
        }
        Ok(())
    }
}

/// The QD-NEVPT2 coupling's refusals (the table's doc).
fn coupling(config: &Config, dims: &Dims) -> Result<()> {
    let at = config.tables.at(CasscfNacStep::TABLE).unwrap_or_default();
    let frozen = config.options::<Nevpt2Step>().frozen(dims);
    if frozen > 0 {
        return Err(Error::config(format!(
            "{at}: [nac] beside [nevpt2] frozen_core, which freezes {frozen} orbitals: the \
             QD-NEVPT2 coupling is all-electron; set [nevpt2] frozen_core = false"
        )));
    }
    if let Some(beta) = config.options::<CasscfStep>().dynamic_weights_beta {
        return Err(Error::config(format!(
            "{at}: [nac] beside [nevpt2] quasi_degenerate = true over [casscf] \
             dynamic_weights_beta = {beta}: the dynamically weighted QD-NEVPT2 coupling is not \
             built yet (#3336)"
        )));
    }
    Ok(())
}
