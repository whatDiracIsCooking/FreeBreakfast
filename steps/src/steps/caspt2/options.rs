//! `[caspt2]`, the `caspt2` step's options ([`Caspt2Table`]), in a
//! module of their own beside the step; its record is `record`'s.

use fb_core::error_handling::{Error, Result};
use fb_mcscf::caspt2::Shift;
use serde::{Deserialize, Serialize};

use super::Caspt2Step;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::casci::{CasciStep, RasciStep};
use crate::steps::casscf::{CasscfStep, RasscfStep};
use crate::steps::eri::EriStep;

/// `[caspt2]`: the state-specific, fully internally contracted CASPT2 of
/// every root of a `[casscf]`, a `[casci]`, a `[rasscf]` or a `[rasci]`,
/// over the SCF's fitted ERI (`docs/caspt2.md`, "Config"), every key at
/// its default when absent. Setup refuses, each before anything is
/// allocated and before any SCF runs, naming its key at the table's line:
/// `[eri] mode = "conventional"`, `Unsupported`; more than one reference
/// or none, naming the four tables, and `[casci] load = true` or `[rasci]
/// load = true`, whose files hold no CI vectors, `InvalidConfig`; a
/// `multistate` form over a RAS reference, whose multistate forms are not
/// built, `Unsupported`; a `multistate` form over one root, and `zeta` given
/// beside `"none"`, `"xms"` or `"rms"`, which read none, or negative or
/// non-finite, `InvalidConfig`; a
/// `frozen_core` past the reference's core, `true` resolving past it
/// among them (a 1s active); a negative or non-finite `shift`,
/// `imaginary_shift` or `ipea`, and both shifts nonzero. As parsing
/// refuses them: an unknown `multistate` and an unknown key, each naming
/// it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Caspt2Step, Config, Multistate};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
///             [casscf]\nncas = 4\nnelecas = 4\n";
/// let config = Config::parse(&format!("{base}[caspt2]\n"), Path::new(".")).unwrap();
/// let table = config.options::<Caspt2Step>();
/// assert_eq!(table.multistate, Multistate::None);
/// assert_eq!((table.shift, table.imaginary_shift, table.ipea), (0.0, 0.0, 0.0));
/// assert_eq!((table.zeta(), table.frozen_core), (None, Some(0)));
/// let xdw = format!("{base}nroots = 2\n[caspt2]\nmultistate = \"xdw\"\n");
/// assert_eq!(Config::parse(&xdw, Path::new(".")).unwrap().options::<Caspt2Step>().zeta(), Some(50.0));
/// let text = format!("{base}[caspt2]\nmultistate = \"ms\"\n");
/// let error = Config::parse(&text, Path::new(".")).unwrap_err();
/// assert!(error.message.contains("unknown variant `ms`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Caspt2Table {
    /// The multistate form ([`Multistate`]). Default `"none"`.
    pub multistate: Multistate,
    /// XDW's exponent ζ, read with `"xdw"` alone; absent, 50.
    pub zeta: Option<f64>,
    /// The real shift ε, hartree: every denominator D + ε. Default 0.
    pub shift: f64,
    /// The imaginary shift ε, hartree: every denominator D + ε² / D.
    /// Default 0.
    pub imaginary_shift: f64,
    /// The IPEA shift, hartree (`docs/caspt2.md`, "IPEA"). Default 0, at
    /// which the energy is invariant to an active rotation.
    pub ipea: f64,
    /// The lowest canonical core orbitals left uncorrelated, spelled as
    /// `[mp2] frozen_core` is: `true` the chemical core, held as `None`;
    /// `false`, the default, none, `Some(0)`; an integer N, the lowest N.
    #[serde(deserialize_with = "crate::steps::mp2::options::frozen_core")]
    pub frozen_core: Option<usize>,
    /// Whether the `caspt2` step reads `caspt2.json` from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `caspt2` step writes `caspt2.json` at its end; absent,
    /// the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for Caspt2Table {
    fn default() -> Self {
        Caspt2Table {
            multistate: Multistate::None,
            zeta: None,
            shift: 0.0,
            imaginary_shift: 0.0,
            ipea: 0.0,
            frozen_core: Some(0),
            load: false,
            write: None,
        }
    }
}

/// `[caspt2] multistate`: the effective Hamiltonian of a state average's
/// roots together, or none (`docs/caspt2.md`, "The multistate forms").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Multistate {
    /// The state-specific result of every root.
    #[default]
    None,
    /// Extended multistate, over the average's Fock.
    Xms,
    /// Extended dynamically weighted, each rotated state its own Fock.
    Xdw,
    /// Rotated multistate, XDW at ζ → ∞.
    Rms,
}

impl Caspt2Table {
    /// The frozen core orbitals at `dims`: `frozen_core`'s count, the
    /// chemical core's ([`Dims::n_core`]) for `true`.
    #[must_use]
    pub fn frozen(&self, dims: &Dims) -> usize {
        self.frozen_core.unwrap_or(dims.n_core)
    }

    /// The multistate form's ζ: XDW's `zeta`, else 50; RMS's
    /// `f64::INFINITY`; none for XMS and the state-specific result.
    #[must_use]
    pub fn zeta(&self) -> Option<f64> {
        match self.multistate {
            Multistate::Xdw => Some(self.zeta.unwrap_or(50.0)),
            Multistate::Rms => Some(f64::INFINITY),
            Multistate::None | Multistate::Xms => None,
        }
    }

    /// The shift of `shift` and `imaginary_shift`.
    ///
    /// # Errors
    /// [`Shift::new`]'s, naming the key.
    pub(super) fn denominators(&self) -> Result<Shift> {
        Shift::new(self.shift, self.imaginary_shift)
    }
}

impl Table for Caspt2Table {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config writes `[caspt2]`, the refusals of the table's
    /// doc, in its order.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<Caspt2Step>() {
            return Ok(());
        }
        let at = config.tables.at(Caspt2Step::TABLE).unwrap_or_default();
        if config.conventional() {
            return Err(Error::unsupported(format!(
                "{}: [eri] mode = \"conventional\": [caspt2] reads the fitted ERI of the \
                 preceding SCF, which the mode has not",
                config.tables.at(EriStep::TABLE).unwrap_or_default()
            )));
        }
        let refused = |why: &str| Err(Error::config(format!("{at}: [caspt2] {why}")));
        let written = [
            (CasscfStep::TABLE, config.written::<CasscfStep>()),
            (CasciStep::TABLE, config.written::<CasciStep>()),
            (RasscfStep::TABLE, config.written::<RasscfStep>()),
            (RasciStep::TABLE, config.written::<RasciStep>()),
        ];
        let tables: Vec<String> = (written.iter())
            .filter(|(_, w)| *w)
            .map(|(t, _)| format!("[{t}]"))
            .collect();
        match tables.len() {
            0 => {
                return refused(
                    "needs a reference, one of [casscf], [casci], [rasscf] and [rasci], and the \
                     config has none",
                );
            }
            1 => (),
            _ => {
                return refused(&format!(
                    "beside {}: it reads one reference",
                    tables.join(" and ")
                ));
            }
        }
        let loaded = (config.written::<CasciStep>() && config.options::<CasciStep>().load)
            .then_some(CasciStep::TABLE)
            .or(
                (config.written::<RasciStep>() && config.options::<RasciStep>().load)
                    .then_some(RasciStep::TABLE),
            );
        if let Some(table) = loaded {
            return refused(&format!(
                "over [{table}] load = true: {table}'s files hold no C or CI vectors, which it \
                 reads"
            ));
        }
        let over = super::tenants::space(config, dims)?;
        let (space, roots) = (&over.space, over.roots);
        let spelled = serde_json::to_value(self.multistate).unwrap_or_default();
        if self.multistate != Multistate::None && over.ras.is_some() {
            return Err(Error::unsupported(format!(
                "{at}: [caspt2] multistate = {spelled} over a RAS reference: its multistate \
                 forms are not built; set multistate = \"none\""
            )));
        }
        if self.multistate != Multistate::None && roots < 2 {
            return refused(&format!(
                "multistate = {spelled} over one root: the multistate forms take a reference of \
                 two roots or more; set nroots, or multistate = \"none\""
            ));
        }
        if let (Some(zeta), false) = (self.zeta, self.multistate == Multistate::Xdw) {
            return refused(&format!(
                "zeta = {zeta} beside multistate = {spelled}: XDW's exponent is read with \"xdw\" \
                 alone"
            ));
        }
        if let Some(zeta) = self.zeta.filter(|z| !z.is_finite() || *z < 0.0) {
            return refused(&format!(
                "zeta = {zeta}: XDW's exponent is finite and at least 0"
            ));
        }
        let (frozen, core) = (self.frozen(dims), space.n_core);
        if frozen > core {
            let spelled = self
                .frozen_core
                .map_or_else(|| "true".to_owned(), |n| n.to_string());
            return refused(&format!(
                "frozen_core = {spelled} freezes {frozen} orbitals, past the reference's core of \
                 {core}"
            ));
        }
        self.denominators()
            .map_err(|e| Error::config(format!("{at}: {}", e.message)))?;
        if !self.ipea.is_finite() || self.ipea < 0.0 {
            return refused(&format!(
                "ipea = {}: the IPEA shift is finite and at least 0",
                self.ipea
            ));
        }
        Ok(())
    }
}
