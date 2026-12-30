//! `[scf.localization]`, the `localization` step's options
//! ([`LocalizationTable`]), beside the step, in a module of its own since
//! `localization.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::scf::localization::LocalizationStep;

/// The `[scf.localization]` table requests Pipek-Mezey localization of the
/// SCF's occupied orbitals.
///
/// It is over Mulliken populations or, as intrinsic bond orbitals, over the
/// intrinsic atomic orbitals', every key at its default when absent.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, LocalizationMode, LocalizationStep};
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [scf.localization]\nexponent = 4\n";
/// let config = Config::parse(text, Path::new(".")).unwrap();
/// let table = config.options::<LocalizationStep>();
/// assert_eq!((table.mode, table.exponent(), table.max_sweeps), (LocalizationMode::PipekMezey, 4, 64));
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LocalizationTable {
    /// The localization: `"pipek_mezey"`, the default, over Mulliken
    /// populations, or `"ibo"`, over the populations of the intrinsic
    /// atomic orbitals over MINAO, which `mem_budget` refuses
    /// `Unsupported` for an element MINAO does not carry (potassium, and
    /// past krypton).
    pub mode: LocalizationMode,
    /// The power `p` of `L_p = Σ_i Σ_A (Q^A_ii)^p`: 2, Pipek and Mezey's,
    /// or 4, Knizia's IBO exponent. Absent, the mode's: 2 under
    /// `"pipek_mezey"`, 4 under `"ibo"` ([`LocalizationTable::exponent`]).
    pub exponent: Option<i32>,
    /// Sweeps before the step fails with `MaxIterationsExceeded`, each
    /// visiting every orbital pair once; at least 1. Default 64.
    pub max_sweeps: usize,
    /// Converged when a sweep moves `L` by less than this, in units of
    /// `L` (a sum of squared or fourth-power populations); non-negative.
    /// Default 1e-10.
    pub functional_tolerance: f64,
    /// A pair whose gain in `L` does not exceed this is left alone, in
    /// units of `L`; non-negative. Default 1e-14.
    pub rotation_gain_threshold: f64,
    /// Whether the step also builds the localized intrinsic valence
    /// virtual orbitals, in either mode: the IAOs' span past the occupied
    /// columns, localized over the IAOs' populations at exponent 4, with
    /// `max_sweeps` and the tolerances above; MINAO's elements alone, as
    /// under `"ibo"`. Default false.
    pub livvo: bool,
    /// Whether the `localization` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `localization` step writes its files at its end, `localization.json` and `localized_orbitals.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for LocalizationTable {
    fn default() -> Self {
        LocalizationTable {
            mode: LocalizationMode::PipekMezey,
            exponent: None,
            max_sweeps: 64,
            functional_tolerance: 1e-10,
            rotation_gain_threshold: 1e-14,
            livvo: false,
            load: false,
            write: None,
        }
    }
}

impl LocalizationTable {
    /// The block driver's options: the exponent, the sweeps and the two
    /// thresholds.
    pub(crate) fn pm(&self) -> fb_localization::Options {
        fb_localization::Options {
            exponent: self.exponent(),
            max_sweeps: self.max_sweeps,
            functional_tolerance: self.functional_tolerance,
            rotation_gain_threshold: self.rotation_gain_threshold,
        }
    }

    /// The exponent the sweeps take: the one written, else the mode's,
    /// 2 under `"pipek_mezey"` and 4, Knizia's, under `"ibo"`.
    #[must_use]
    pub fn exponent(&self) -> i32 {
        self.exponent.unwrap_or(match self.mode {
            LocalizationMode::PipekMezey => 2,
            LocalizationMode::Ibo => 4,
        })
    }
}

impl Table for LocalizationTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for the localization, refuse a value out of
    /// range, `InvalidConfig` naming the key: an exponent other than 2 or
    /// 4, a `max_sweeps` of 0, or a tolerance that is negative or NaN.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if !config.written::<LocalizationStep>() {
            return Ok(());
        }
        let at = config
            .tables
            .at(LocalizationStep::TABLE)
            .unwrap_or_default();
        if self.exponent() != 2 && self.exponent() != 4 {
            return Err(Error::config(format!(
                "{at}: [scf.localization] exponent is {}, not 2 or 4",
                self.exponent()
            )));
        }
        if self.max_sweeps == 0 {
            return Err(Error::config(format!(
                "{at}: [scf.localization] max_sweeps is at least 1"
            )));
        }
        let refused = |t: f64| t.is_nan() || t < 0.0;
        if refused(self.functional_tolerance) || refused(self.rotation_gain_threshold) {
            return Err(Error::config(format!(
                "{at}: [scf.localization] functional_tolerance and rotation_gain_threshold are \
                 non-negative"
            )));
        }
        Ok(())
    }
}
/// `[scf.localization] mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalizationMode {
    /// `"pipek_mezey"`: Pipek-Mezey over Mulliken populations.
    #[default]
    PipekMezey,
    /// `"ibo"`: intrinsic bond orbitals, Pipek-Mezey over the populations
    /// of the intrinsic atomic orbitals over MINAO (Knizia, J. Chem.
    /// Theory Comput. 9, 4834 (2013)).
    Ibo,
}
