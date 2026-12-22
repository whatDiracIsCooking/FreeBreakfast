//! `[nevpt2]`, the `nevpt2` step's options ([`Nevpt2Table`]), in a
//! module of their own beside the step; its record is `record`'s.

use fb_core::error_handling::{Error, Result};
use fb_mcscf::nevpt2::sc::Class;
use serde::{Deserialize, Serialize};

use super::Nevpt2Step;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::{Nevpt2, Scf};
use crate::steps::eri::EriStep;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nac::Nac;

/// `[nevpt2]`: the state-specific strongly (SC) or partially (PC)
/// contracted NEVPT2 of every root of a `[casscf]` or a `[casci]`, over
/// the SCF's fitted
/// ERI (`docs/nevpt2.md`, "Config"), every key at its default when absent;
/// every root has the molecule's spin, so the energy, `[gradient]` and
/// `[nac]` beside it take an open shell. Setup refuses, each before anything is allocated and before any SCF
/// runs: `[eri] mode = "conventional"`, `Unsupported` naming that key;
/// `[nac]` beside it over a `[casci]` or without `quasi_degenerate`, at `[nac]`'s
/// line naming both (the coupling is between QD states of a `[casscf]`);
/// both `[casscf]` and `[casci]`, or neither,
/// naming the two tables; `[casci] load = true`, whose files hold no CI
/// vectors; `quasi_degenerate = true` beside `[casci]`, naming both,
/// or over fewer than two `[casscf]` roots;
/// `perturbers = "uniform"` with `contraction = "sc"` or without
/// `quasi_degenerate`, `InvalidConfig` naming both keys, and beside
/// `[gradient]`, `[nac]` or `[hessian]`, `Unsupported` at that table's
/// line naming it and the key;
/// a `frozen_core` past the reference's core, `true` resolving past it
/// among them (a 1s active), `InvalidConfig` naming `[nevpt2]
/// frozen_core`; and,
/// as parsing refuses them, an unknown `contraction`, an unknown
/// `perturbers` and an unknown key, each naming it and its line. `[hessian]` beside it is
/// [`HessianTable`](crate::HessianTable)'s to refuse.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Contraction, Nevpt2Step, Perturbers};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
///             [casscf]\nncas = 4\nnelecas = 4\n";
/// let config = Config::parse(&format!("{base}[nevpt2]\n"), Path::new(".")).unwrap();
/// let table = config.options::<Nevpt2Step>();
/// assert_eq!(table.contraction, Contraction::Pc);
/// assert_eq!((table.quasi_degenerate, table.frozen_core), (false, Some(0)));
/// assert_eq!(table.perturbers, Perturbers::StateSpecific);
/// let text = format!("{base}[nevpt2]\ncontraction = \"sc\"\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<Nevpt2Step>().contraction, Contraction::Sc);
/// let text = format!("{base}[nevpt2]\ncontraction = \"both\"\n");
/// let error = Config::parse(&text, Path::new(".")).unwrap_err();
/// assert!(error.message.contains("unknown variant `both`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Nevpt2Table {
    /// The one contraction a run computes ([`Contraction`]). Default
    /// `"pc"`.
    pub contraction: Contraction,
    /// The QD-NEVPT2 effective Hamiltonian of the reference's roots
    /// together, over a `[casscf]` of two roots or more, in place of the
    /// state-specific result (`docs/nevpt2.md`, "QD-NEVPT2"). Default
    /// false.
    pub quasi_degenerate: bool,
    /// QD's perturber space ([`Perturbers`]). Default
    /// `"state_specific"`.
    pub perturbers: Perturbers,
    /// The lowest core orbitals left uncorrelated, spelled as `[mp2]
    /// frozen_core` is: `true` the chemical core, held as `None`; `false`,
    /// the default, none, `Some(0)`; an integer N, the lowest N. Anything
    /// past the reference's core is refused.
    #[serde(deserialize_with = "crate::steps::mp2::options::frozen_core")]
    pub frozen_core: Option<usize>,
    /// Whether the `nevpt2` step reads `nevpt2.json` from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `nevpt2` step writes `nevpt2.json` at its end; absent,
    /// the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for Nevpt2Table {
    fn default() -> Self {
        Nevpt2Table {
            contraction: Contraction::Pc,
            quasi_degenerate: false,
            perturbers: Perturbers::StateSpecific,
            frozen_core: Some(0),
            load: false,
            write: None,
        }
    }
}

/// `[nevpt2] contraction`: which NEVPT2 a run computes
/// (`docs/nevpt2.md`, "SC and PC").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Contraction {
    /// Partially contracted: each class's span kept, its metric solved
    /// once; a class it refuses is the step's error.
    #[default]
    Pc,
    /// Strongly contracted: one perturber an external tuple.
    Sc,
}

/// `[nevpt2] perturbers`: QD-NEVPT2's perturber space
/// (`docs/nevpt2.md`, "The uniform perturber space").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Perturbers {
    /// Each root's own functions, a ket's solve over its own span: Park's
    /// QD-NEVPT2.
    #[default]
    StateSpecific,
    /// One space for every root, the union of their functions, one solve
    /// a class: H_eff's eigenvalues do not move under a rotation of the
    /// roots. PC's QD energy alone.
    Uniform,
}

impl Nevpt2Table {
    /// The frozen core orbitals at `dims`: `frozen_core`'s count, the
    /// chemical core's ([`Dims::n_core`]) for `true`.
    #[must_use]
    pub fn frozen(&self, dims: &Dims) -> usize {
        self.frozen_core.unwrap_or(dims.n_core)
    }
}

impl Table for Nevpt2Table {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config writes `[nevpt2]`, the refusals of the table's
    /// doc, in its order.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<Nevpt2Step>() {
            return Ok(());
        }
        let at = config.tables.at(Nevpt2Step::TABLE).unwrap_or_default();
        if config.conventional() {
            return Err(Error::unsupported(format!(
                "{}: [eri] mode = \"conventional\": [nevpt2] reads the fitted ERI of the \
                 preceding SCF, which the mode has not",
                config.tables.at(EriStep::TABLE).unwrap_or_default()
            )));
        }
        let refused = |why: &str| Err(Error::config(format!("{at}: [nevpt2] {why}")));
        let why = match config.written::<CasciStep>() {
            true => "over a [casci]: its reference is a [casscf] state average",
            false => "without quasi_degenerate: set [nevpt2] quasi_degenerate = true",
        };
        if config.written::<Nac<Nevpt2>>()
            && (config.written::<CasciStep>() || !self.quasi_degenerate)
        {
            let nac = config.tables.at(Nac::<Nevpt2>::TABLE).unwrap_or_default();
            return Err(Error::config(format!("{nac}: [nac] beside [nevpt2] {why}")));
        }
        if self.quasi_degenerate && config.written::<CasciStep>() {
            return refused(
                "quasi_degenerate = true beside [casci]: QD needs a [casscf], whose \
                 state-averaged Fock its shared orbitals are canonical over",
            );
        }
        match (
            config.written::<CasscfStep>(),
            config.written::<CasciStep>(),
        ) {
            (true, true) => {
                return refused("beside both [casscf] and [casci]: it reads one reference");
            }
            (false, false) => {
                return refused(
                    "needs a reference, [casscf] or [casci], and the config has neither",
                );
            }
            _ => (),
        }
        if config.written::<CasciStep>() && config.options::<CasciStep>().load {
            return refused(
                "over [casci] load = true: casci's files hold no C or CI vectors, which it reads",
            );
        }
        let (space, roots) = super::tenants::reference(config, dims)?;
        if self.quasi_degenerate && roots < 2 {
            return refused(&format!(
                "quasi_degenerate = true over [casscf] nroots = {roots}: QD couples two roots or \
                 more"
            ));
        }
        if self.perturbers == Perturbers::Uniform {
            if self.contraction != Contraction::Pc || !self.quasi_degenerate {
                return refused(
                    "perturbers = \"uniform\" needs contraction = \"pc\" and quasi_degenerate = \
                     true: one perturber space for every root is PC-QD-NEVPT2's",
                );
            }
            let response = [
                (Gradient::<Scf>::TABLE, config.written::<Gradient<Scf>>()),
                (Nac::<Nevpt2>::TABLE, config.written::<Nac<Nevpt2>>()),
                (Hessian::<Scf>::TABLE, config.written::<Hessian<Scf>>()),
            ];
            if let Some((table, _)) = response.into_iter().find(|(_, written)| *written) {
                let line = config.tables.at(table).unwrap_or_default();
                return Err(Error::unsupported(format!(
                    "{line}: [{table}] beside [nevpt2] perturbers = \"uniform\": the uniform \
                     perturber space has the energy alone (implemented by: perturbers = \
                     \"state_specific\")"
                )));
            }
        }
        let frozen = self.frozen(dims);
        if frozen > space.n_core {
            let spelled = self
                .frozen_core
                .map_or_else(|| "true".to_owned(), |n| n.to_string());
            return refused(&format!(
                "frozen_core = {spelled} freezes {frozen} orbitals, past the reference's core of {}",
                space.n_core
            ));
        }
        Ok(())
    }
}

/// A class's name, PySCF's.
pub(super) fn name(class: Class) -> String {
    format!("{class:?}")
}
