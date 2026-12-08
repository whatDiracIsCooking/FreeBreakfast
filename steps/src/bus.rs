//! The MainBus: the config, what setup derives from it, the ledger, the
//! locks (each GPU's `GpuResources` and each manager's lock), and one slot
//! per step. A deliberate god object; a step's `run` is handed a View of
//! it and the guards the wrapper took, never the bus.
//!
//! Setup is the unbudgeted host phase: it parses the config, the geometry
//! and the bases, and **counts** every length a step's arrays need into
//! [`Dims`] by a walk over the shells that builds no array
//! ([`fb_integrals::df_eri::for_each_pair`]). Each `mem_budget` is then a
//! function of the dimensions, the step's options and the caps.

use std::collections::BTreeMap;
use std::num::NonZeroU8;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use fb_basis::molecule::atom::{Element, core_orbital_count};
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, BasisStamp, ShellStamp};
use fb_core::error_handling::{Error, Result};
use fb_core::log::LogLevel;
use fb_core_gpu::budget::{Backing, Budget, Caps, Ledger};
use fb_core_gpu::flow::{Bus, Locks, Reading, Slot, Step};
use fb_integrals::df_eri::EriDims;
use fb_integrals_host::df_metric_hessian::metric_first_len;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_stamps::accd::{CONTRACTION_THRESHOLD, PRIMITIVE_CANDIDATE_THRESHOLD, contracted_shells};
use serde::Deserialize;

use crate::registry::{self, Entry, STEPS, Tables};
use crate::steps::core_hamiltonian::CoreHamiltonianOutput;
use crate::steps::cubic::{CubicOutput, CubicStep};
use crate::steps::cubic_response::CubicResponseOutput;
use crate::steps::df_cubic::DfCubicOutput;
use crate::steps::eri::EriStep;
use crate::steps::eri::options::EriMode;
use crate::steps::gradient::df::DfGradientOutput;
use crate::steps::gradient::sum::{GradientOutput, GradientStep};
use crate::steps::guess::GuessOutput;
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::hessian::sum::{HessianOutput, HessianStep};
use crate::steps::hessian_response::HessianResponseOutput;
use crate::steps::metric::MetricOutput;
use crate::steps::mp2::gradient::{
    Mp2DensityOutput, Mp2DfGradientOutput, Mp2GradientOutput, Mp2LagrangianOutput,
    Mp2ResponseOutput,
};
use crate::steps::mp2::{Mp2Output, Mp2PairsOutput};
use crate::steps::multipoles::MultipolesOutput;
use crate::steps::one_electron_cubic::OneElectronCubicOutput;
use crate::steps::one_electron_gradient::OneElectronGradientOutput;
use crate::steps::one_electron_hessian::OneElectronHessianOutput;
use crate::steps::orthogonalizer::OrthogonalizerOutput;
use crate::steps::overlap::OverlapOutput;
use crate::steps::scf::ScfOutput;
use crate::steps::scf::localization::{LocalizationOutput, LocalizationStep};
use crate::steps::scf::stability::StabilityOutput;

/// The config file: the calculation, one table per step family, plus the
/// run's resources. With no `calculation`, a step whose table is absent is
/// not in the DAG.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, EriStep};
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
/// let config = Config::parse(text, Path::new("/data")).unwrap();
/// assert_eq!(config.molecule.xyz, Path::new("/data/h2o.xyz"));
/// assert!(!config.written::<EriStep>());
/// assert_eq!(config.resources.devices, [0]);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// The calculation, the steps of its DAG and the products the run
    /// writes ([`Calculation`]); absent, the tables present pick the steps.
    pub calculation: Option<Calculation>,
    /// `log_level`, the least level a line is written at
    /// (`docs/diagnostics.md`, "Levels"): `"trace"`, `"debug"`, `"info"`,
    /// `"warn"`, `"error"`, `"critical"` or `"off"`; default `"info"`. The
    /// `free-breakfast` binary sets it as the config is read, before setup
    /// and any step: at `"trace"` a scope writes a line as it drops, and
    /// each step's tree of scopes is written down to the level. Another
    /// value is refused, `config:<line>: log_level = "..." is not a level`.
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_core::log::LogLevel;
    /// use fb_steps::Config;
    ///
    /// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// assert_eq!(Config::parse(base, Path::new(".")).unwrap().log_level, LogLevel::Info);
    /// let text = format!("log_level = \"trace\"\n{base}");
    /// assert_eq!(Config::parse(&text, Path::new(".")).unwrap().log_level, LogLevel::Trace);
    /// let error = Config::parse(&format!("log_level = \"verbose\"\n{base}"), Path::new("."))
    ///     .unwrap_err();
    /// assert!(
    ///     error.message.starts_with("config:1: log_level = \"verbose\" is not a level"),
    ///     "{}",
    ///     error.message
    /// );
    /// ```
    #[serde(default = "default_log_level", deserialize_with = "log_level")]
    pub log_level: LogLevel,
    /// `sync_stages`, a measurement off by default: each scope a step
    /// ends as a stage syncs the streams it ran on, so its row's time in
    /// `timing.json` is the device's, not its enqueueing's
    /// (`docs/diagnostics.md`, "Scopes"): the J/K pass's `broadcast`,
    /// `contract` and `reduce`, every GPU's, and the SCF turn's `fock`,
    /// `diis`, `eigensolve` and `density`, gpu0's. The syncs end the
    /// overlap a turn otherwise has, so the run measured is slower than
    /// one without it. With it the binary also prints the SCF's turn by
    /// stage.
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::Config;
    ///
    /// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// assert!(!Config::parse(base, Path::new(".")).unwrap().sync_stages);
    /// let text = format!("sync_stages = true\n{base}");
    /// assert!(Config::parse(&text, Path::new(".")).unwrap().sync_stages);
    /// ```
    #[serde(default)]
    pub sync_stages: bool,
    /// `input`: the one directory a loading step reads its files from,
    /// relative to the config's directory (`docs/step_files.md`,
    /// "Config"); absent, none. Setup refuses one that does not exist, or
    /// that is `output`.
    pub input: Option<PathBuf>,
    /// `output`: the one directory the run writes into, relative to the
    /// config's directory; default `fbf_output`. Setup refuses one that
    /// exists, and [`run`](crate::run) makes it once budget mode is done,
    /// an execute mode to follow, writing `budget.txt` and a copy of the
    /// config and of the xyz file into it. `None`, set in code by a test,
    /// writes nothing.
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::Config;
    ///
    /// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let config = Config::parse(base, Path::new("/data")).unwrap();
    /// assert_eq!(config.output.as_deref(), Some(Path::new("/data/fbf_output")));
    /// assert_eq!(config.input, None);
    /// let text = format!("input = \"run1\"\noutput = \"/runs/run2\"\n{base}");
    /// let config = Config::parse(&text, Path::new("/data")).unwrap();
    /// assert_eq!(config.input.as_deref(), Some(Path::new("/data/run1")));
    /// assert_eq!(config.output.as_deref(), Some(Path::new("/runs/run2")));
    /// ```
    #[serde(default = "default_output")]
    pub output: Option<PathBuf>,
    /// The config's text, which the run copies into `output`.
    #[serde(skip)]
    pub(crate) text: String,
    /// The geometry.
    pub molecule: MoleculeTable,
    /// The orbital basis.
    pub basis: BasisTable,
    /// The closed-shell DF-MP2 energy; absent, no MP2 steps.
    pub mp2: Option<Mp2Table>,
    /// The tables of the steps the registry parses
    /// (`crate::registry::Tables`), each its step's `Options`: `[overlap]`,
    /// `[core_hamiltonian]`, `[orthogonalizer]`, `[metric]`, the
    /// gradient's, the Hessian's, the cubic's, `[mo_store]` and the MP2
    /// steps' own, [`StepTable`] where the step has no key of its own, and
    /// `[guess]`, `[eri]`, `[scf]`, `[scf.localization]`, `[scf.stability]`,
    /// `[multipoles]`, `[gradient]`, `[hessian]` and `[cubic]`. Set in code
    /// by [`Config::set_table`]; read by [`Config::options`].
    #[serde(skip)]
    pub(crate) tables: Tables,
    /// GPUs, threads and caps.
    #[serde(default)]
    pub resources: ResourcesTable,
}

/// `output`'s default, before it is joined to the config's directory.
fn default_output() -> Option<PathBuf> {
    Some(PathBuf::from("fbf_output"))
}

/// `log_level`'s default: what someone running a calculation wants to see.
fn default_log_level() -> LogLevel {
    LogLevel::Info
}

/// `log_level`'s values, each [`LogLevel`] by its name in the config.
const LOG_LEVELS: [(&str, LogLevel); 7] = [
    ("trace", LogLevel::Trace),
    ("debug", LogLevel::Debug),
    ("info", LogLevel::Info),
    ("warn", LogLevel::Warn),
    ("error", LogLevel::Error),
    ("critical", LogLevel::Critical),
    ("off", LogLevel::Off),
];

/// `log_level`'s value, one of [`LOG_LEVELS`]' names; another is refused
/// naming the key and the levels.
fn log_level<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<LogLevel, D::Error> {
    let name = String::deserialize(d)?;
    LOG_LEVELS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, level)| level)
        .ok_or_else(|| {
            let names: Vec<String> = LOG_LEVELS.iter().map(|(n, _)| format!("\"{n}\"")).collect();
            serde::de::Error::custom(format!(
                "log_level = \"{name}\" is not a level: {}",
                names.join(", ")
            ))
        })
}

/// `[molecule]`: the geometry, its net charge and its spin multiplicity.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n\
///             [basis]\nname = \"cc-pvdz\"\n";
/// let molecule = Config::parse(text, Path::new(".")).unwrap().molecule;
/// assert_eq!(molecule.occupations(9).unwrap(), (5, 4));
/// let error = molecule.occupations(10).unwrap_err();
/// assert!(error.message.starts_with("config:4: [molecule] multiplicity = 2"));
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoleculeTable {
    /// The XYZ file, relative to the config's directory.
    pub xyz: PathBuf,
    /// The net charge, in units of the elementary charge, positive for a
    /// cation: the electron count is `Σ Z - charge`. Default 0.
    #[serde(default)]
    pub charge: i32,
    /// The spin multiplicity `2S + 1`: at least 1, at most the electron
    /// count plus one, and of the count's parity plus one, or the run is
    /// refused (`InvalidConfig`, [`MoleculeTable::occupations`]). Above 1,
    /// an open shell, the SCF runs ROHF. Default 1.
    #[serde(default = "default_multiplicity")]
    pub multiplicity: i32,
    /// Where the spin was set, `<file>:<line>`: `multiplicity`'s line,
    /// else `charge`'s, else the table's.
    #[serde(skip)]
    pub(crate) at: String,
}

/// `[molecule] multiplicity`'s default: a singlet.
fn default_multiplicity() -> i32 {
    1
}

impl MoleculeTable {
    /// The occupations `(n_alpha, n_beta)` of `electrons` electrons at
    /// this multiplicity: `n_alpha - n_beta = multiplicity - 1`, a closed
    /// shell's both half the count.
    ///
    /// # Errors
    /// `InvalidConfig`, `<file>:<line>: [molecule] multiplicity = ...`
    /// naming the count and the charge: a count that is not positive, a
    /// multiplicity below 1 or past the count plus one, or one of the
    /// count's parity.
    pub fn occupations(&self, electrons: i32) -> Result<(usize, usize)> {
        let open = self.multiplicity - 1;
        if electrons <= 0 || open < 0 || electrons < open || (electrons - open) % 2 != 0 {
            return Err(Error::config(format!(
                "{}: [molecule] multiplicity = {} is impossible for {electrons} electrons \
                 (charge {})",
                self.at, self.multiplicity, self.charge
            )));
        }
        // Both non-negative, so the casts are exact.
        Ok((
            ((electrons + open) / 2).unsigned_abs() as usize,
            ((electrons - open) / 2).unsigned_abs() as usize,
        ))
    }
}

/// `calculation`: the steps its DAG holds, the tables it reads beside
/// `[molecule]`, `[basis]` and `[resources]`, and the files its steps
/// write by default beside the run's record ([`Run::write`]). One row per
/// calculation:
///
/// | `calculation` | Steps | Reads | Writes |
/// |---|---|---|---|
/// | `"overlap"` | overlap | `[overlap]` | `overlap.npy` |
/// | `"guess"` | guess | `[guess]` | `guess.npy` |
/// | `"rhf"` | the chain to the SCF, and with `[scf.stability]` its stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[scf.stability]`, `[multipoles]` | `scf.json`, `orbitals.npy`, `orbital_energies.npy` (an open shell's also `fock.npy`); with `[scf.stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"localization"` | the chain to the SCF, and the localization; with `[scf.stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[scf.localization]`, `[scf.stability]`, `[multipoles]` | the SCF's, `localization.json`, `localized_orbitals.npy`; with `[scf.stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"gradient"` | the chain to the SCF, and the gradient; with `[scf.stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[gradient]`, `[scf.stability]`, `[multipoles]` | the SCF's, `gradient.npy`, `gradient.json`; with `[scf.stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"hessian"` | the chain to the SCF, the gradient, and the Hessian; with `[scf.stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[gradient]`, `[hessian]`, `[scf.stability]`, `[multipoles]` | the gradient's, `hessian.npy`, `hessian.json` (with `[hessian] moment_derivatives` of 2 or 3 its `quadrupole_derivative` and `octupole_derivative` too); with `[scf.stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"cubic"` | `"hessian"`'s chain with `[hessian] first_order_fock` set, then `one_electron_cubic`, `df_cubic`, `cubic_response` and `cubic`; with `[scf.stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `"hessian"`'s, and `[cubic]` | the Hessian's, `cubic.npy`, `cubic.json`; under `[cubic] terms` `cubic_e3.npy`, `cubic_e2.npy`, `cubic_e1.npy`, `cubic_e0.npy` |
/// | `"mp2"` | the chain to the SCF, then `mp2_pairs` and `mp2`; with `[scf.stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[mp2]`, `[scf.stability]`, `[multipoles]` | the SCF's, `mp2.json`, `pair_energies.npy`; with `[scf.stability]`, `stability.json`; with `[multipoles]`, `multipoles.json`, its `scf` record alone (no relaxed density) |
/// | `"mp2_gradient"` | the chain to the SCF, `mp2_pairs`, `mp2`, `mp2_density`, `mp2_lagrangian`, `mp2_response`, `mp2_df_gradient` and `mp2_gradient`; with `[scf.stability]` the SCF's stability check; with `[multipoles]` its multipole moments and the MP2 relaxed density's | `[guess]`, `[eri]` (required), `[scf]`, `[mp2]`, `[gradient]` (its `terms`), `[scf.stability]`, `[multipoles]` | the SCF's, `mp2.json`, `pair_energies.npy`, `gradient.npy`, `gradient.json`; with `[scf.stability]`, `stability.json`; with `[multipoles]`, `multipoles.json`, its `scf` and `mp2` records |
/// | `"mp2_hessian"` | `"mp2_gradient"`'s chain, `hessian_shell`, `mo_store`, `hessian_response` with its whole stacks, `mp2_df_hessian`, `mp2_hessian_amplitudes`, `mp2_hessian_response` and `mp2_hessian`; with `[scf.stability]` the SCF's stability check | `[guess]`, `[eri]` (required), `[scf]`, `[mp2]`, `[hessian]` (its `terms`, `tolerance`, `max_iterations`, `mo_store_product`, `explicit_orbital_hessian` and `one_electron_bytes`), `[scf.stability]` | the gradient's, `hessian.npy`, `hessian.json`; with `[scf.stability]`, `stability.json` |
///
/// Each also reads the table of every other step it plans, which holds
/// only that step's `load` and `write` ([`StepTable`]): the chain to the
/// SCF's `[overlap]`, `[core_hamiltonian]`, `[orthogonalizer]` and
/// `[metric]`, the gradient's `[one_electron_gradient]` and
/// `[df_gradient]`, the Hessian's `[one_electron_hessian]`,
/// `[df_hessian]`, `[hessian_response]`, `[hessian_shell]` and
/// `[mo_store]` (refused where nothing requests the store), the cubic's
/// `[one_electron_cubic]`, `[df_cubic]` and `[cubic_response]`, and the
/// MP2's `[mp2_pairs]`.
/// None plans a step by being present.
/// `[mp2_density]`, `[mp2_lagrangian]`, `[mp2_response]`, `[mp2_df_gradient]`
/// and `[mp2_gradient]` are the DF-MP2 gradient's (`docs/mp2_gradient.md`,
/// "Steps"), which `"mp2_gradient"` plans; each is also read beside `[mp2]`
/// with no `calculation`, by a caller that adds the steps to its own `Dag`.
/// Under `"mp2_gradient"` the `mp2_gradient` step's files are
/// `[mp2_gradient]`'s, and a `load` or `write` in `[gradient]`, whose
/// `terms` alone the calculation reads, is refused at that table's line.
/// `[mp2_df_hessian]`, `[mp2_hessian_amplitudes]`, `[mp2_hessian_response]`
/// and `[mp2_hessian]` are the DF-MP2 Hessian's (`docs/mp2_hessian.md`,
/// "Steps"), which `"mp2_hessian"` plans after the gradient's, whose
/// `mp2_gradient` step writes by default there too. Under it the Hessian's
/// files are `[mp2_hessian]`'s, and a `load` or `write` in `[hessian]` is
/// refused at that table's line; `[hessian] tolerance` defaults to 1e-10
/// there, and a `moment_derivatives` other than 1 is refused, `Unsupported`
/// (`docs/mp2_hessian.md`, "Config"). `"cubic"` sets `[hessian]
/// first_order_fock`, whose stacks its steps read, and defaults `[hessian]
/// tolerance` to 1e-10, a set value kept (`docs/cubic.md`, "Config").
///
/// An optional table it reads is at its defaults when absent. Parsing
/// refuses, `InvalidConfig`, naming the file and the line: a table it
/// does not read, at the table's line; a missing `[eri]`, at
/// `calculation`'s.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Calculation, Config, LocalizationStep, ScfStep};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("calculation = \"rhf\"\n{base}"), Path::new(".")).unwrap();
/// assert_eq!(config.calculation, Some(Calculation::Rhf));
/// assert!(config.requests::<ScfStep>() && !config.requests::<LocalizationStep>());
/// let error = Config::parse(&format!("calculation = \"overlap\"\n{base}"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:6: [eri] is set"), "{}", error.message);
/// ```
///
/// [`Run::write`]: crate::Run::write
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Calculation {
    /// `"overlap"`: S.
    Overlap,
    /// `"guess"`: the guess's density.
    Guess,
    /// `"rhf"`: the DF-RHF energy, ROHF at a multiplicity above 1.
    Rhf,
    /// `"localization"`: that SCF, then the Pipek-Mezey localization of its
    /// occupied orbitals.
    Localization,
    /// `"gradient"`: that SCF, closed-shell, then its analytic nuclear
    /// gradient ([`GradientTable`](crate::GradientTable)).
    Gradient,
    /// `"hessian"`: that gradient, then the analytic nuclear Hessian and
    /// its harmonic frequencies ([`HessianTable`](crate::HessianTable)).
    Hessian,
    /// `"mp2"`: that SCF, closed-shell, then its DF-MP2 correlation energy
    /// over the SCF's own fitted ERI ([`Mp2Table`]).
    Mp2,
    /// `"mp2_gradient"`: that DF-MP2 energy, then its analytic nuclear
    /// gradient, frozen core included (`docs/mp2_gradient.md`).
    Mp2Gradient,
    /// `"mp2_hessian"`: that DF-MP2 gradient, then its analytic nuclear
    /// Hessian and harmonic frequencies (`docs/mp2_hessian.md`).
    Mp2Hessian,
    /// `"cubic"`: that DF-RHF Hessian, then the analytic cubic force
    /// constants, Cartesian and in the normal modes
    /// ([`CubicTable`](crate::CubicTable),
    /// `docs/cubic.md`).
    Cubic,
}

impl Calculation {
    /// Its row: its name in the config and the optional tables it reads,
    /// each step's it plans.
    fn row(self) -> (&'static str, &'static [&'static str]) {
        match self {
            Calculation::Overlap => ("overlap", &["overlap"]),
            Calculation::Guess => ("guess", &["guess"]),
            Calculation::Rhf => (
                "rhf",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "scf.stability",
                    "multipoles",
                ],
            ),
            Calculation::Localization => (
                "localization",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "scf.localization",
                    "scf.stability",
                    "multipoles",
                ],
            ),
            Calculation::Gradient => (
                "gradient",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "one_electron_gradient",
                    "df_gradient",
                    "gradient",
                    "scf.stability",
                    "multipoles",
                ],
            ),
            Calculation::Hessian => (
                "hessian",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "one_electron_gradient",
                    "df_gradient",
                    "gradient",
                    "one_electron_hessian",
                    "hessian_shell",
                    "df_hessian",
                    "hessian_response",
                    "hessian",
                    "mo_store",
                    "scf.stability",
                    "multipoles",
                ],
            ),
            Calculation::Cubic => (
                "cubic",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "one_electron_gradient",
                    "df_gradient",
                    "gradient",
                    "one_electron_hessian",
                    "hessian_shell",
                    "df_hessian",
                    "hessian_response",
                    "hessian",
                    "mo_store",
                    "one_electron_cubic",
                    "df_cubic",
                    "cubic_response",
                    "cubic",
                    "scf.stability",
                    "multipoles",
                ],
            ),
            Calculation::Mp2 => (
                "mp2",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "mp2_pairs",
                    "mp2",
                    "scf.stability",
                    "multipoles",
                ],
            ),
            Calculation::Mp2Gradient => (
                "mp2_gradient",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "mp2_pairs",
                    "mp2",
                    "mp2_density",
                    "mp2_lagrangian",
                    "mp2_response",
                    "mp2_df_gradient",
                    "mp2_gradient",
                    "gradient",
                    "scf.stability",
                    "multipoles",
                ],
            ),
            Calculation::Mp2Hessian => (
                "mp2_hessian",
                &[
                    "overlap",
                    "core_hamiltonian",
                    "guess",
                    "orthogonalizer",
                    "metric",
                    "eri",
                    "scf",
                    "mp2_pairs",
                    "mp2",
                    "mp2_density",
                    "mp2_lagrangian",
                    "mp2_response",
                    "mp2_df_gradient",
                    "mp2_gradient",
                    "hessian",
                    "hessian_shell",
                    "mo_store",
                    "hessian_response",
                    "mp2_df_hessian",
                    "mp2_hessian_amplitudes",
                    "mp2_hessian_response",
                    "mp2_hessian",
                    "scf.stability",
                ],
            ),
        }
    }
}

/// The optional tables with options of their own still on [`Config`],
/// each one's row, beside its fields in [`Config`] and [`Spans`]; a
/// step's table the registry parses has none
/// (`crate::registry::Tables`). Parsing locates each one set at its line,
/// refuses a table that is set and that `calculation` does not read, then
/// meets each one it reads and is absent as `absent` says; setup calls
/// each one's `check` in this order, then each parsed table's, the later
/// step's first, the one place a table's values are refused, so a
/// calculation's open shell is refused by its own table first:
/// `[hessian]`'s before `[gradient]`'s.
const OPTIONAL_TABLES: [OptionalTable; 1] = [OptionalTable {
    name: "mp2",
    load: |c| c.mp2.as_ref().is_some_and(|t| t.load),
    write: |c| c.mp2.as_ref().and_then(|t| t.write),
    writes: true,
    planned_with: Some("mp2"),
    span: |s| s.mp2.as_ref().map(toml::Spanned::span),
    at: |c| c.mp2.as_mut().map(|t| &mut t.at),
    absent: Absent::Default(|c| c.mp2 = Some(Mp2Table::default())),
    check: |c, d| c.mp2.as_ref().map_or(Ok(()), |t| t.check(c, d)),
}];

/// The table whose presence plans the step of the parsed step table
/// `table` with no `calculation`, as an optional table's `planned_with`
/// does: none for the one-electron steps and the orthogonalizer, which
/// are always planned then, and for `[gradient]` and `[hessian]`, which
/// plan their own.
fn planned_with(table: &str) -> Option<&'static str> {
    match table {
        "metric" => Some("eri"),
        "one_electron_gradient" | "df_gradient" | "mo_store" => Some("gradient"),
        "one_electron_hessian" | "hessian_shell" | "df_hessian" | "hessian_response" => {
            Some("hessian")
        }
        "one_electron_cubic" | "df_cubic" | "cubic_response" => Some("cubic"),
        "cubic" => Some("hessian"),
        "mp2_pairs"
        | "mp2_density"
        | "mp2_lagrangian"
        | "mp2_response"
        | "mp2_df_gradient"
        | "mp2_gradient"
        | "mp2_df_hessian"
        | "mp2_hessian_amplitudes"
        | "mp2_hessian_response"
        | "mp2_hessian" => Some("mp2"),
        _ => None,
    }
}

/// An optional table: its name in the config, the step's, its `load`
/// (false when absent) and `write` as spelled, whether its step writes by default, the table
/// whose presence plans its step with no `calculation` (none: the step is
/// always planned then), its span in the text (none when it is absent),
/// where its parsed table keeps its `<file>:<line>`, what an absent one
/// means to a calculation that reads it, and its check, which refuses a
/// value out of range at that line.
struct OptionalTable {
    name: &'static str,
    load: fn(&Config) -> bool,
    write: fn(&Config) -> Option<bool>,
    writes: bool,
    planned_with: Option<&'static str>,
    span: fn(&Spans) -> Option<std::ops::Range<usize>>,
    at: fn(&mut Config) -> Option<&mut String>,
    absent: Absent,
    check: fn(&Config, &Dims) -> Result<()>,
}

/// What an absent optional table means to a calculation that reads it.
enum Absent {
    /// The table at its defaults, filled in.
    Default(fn(&mut Config)),
}

/// The lines of `calculation`, of `[molecule]`'s spin keys and of the
/// optional tables, read again with their spans, and `[hessian]`, whose
/// spelled keys the cubic's and the MP2 Hessian's defaults keep.
#[derive(Deserialize)]
struct Spans {
    calculation: Option<toml::Spanned<toml::Value>>,
    molecule: toml::Spanned<MoleculeSpans>,
    hessian: Option<toml::Spanned<toml::Value>>,
    mp2: Option<toml::Spanned<toml::Value>>,
}

/// `[molecule]`'s spin keys, spanned; every other key ignored.
#[derive(Deserialize)]
struct MoleculeSpans {
    charge: Option<toml::Spanned<i32>>,
    multiplicity: Option<toml::Spanned<i32>>,
}

/// `[basis]`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasisTable {
    /// A compiled-in name ([`fb_io::basis::is_builtin_basis`]), passed on
    /// unchanged, or else a BSE JSON path, relative to the config's
    /// directory.
    pub name: String,
}

/// `[eri] aux_basis`'s one value that is neither a name nor a path: the
/// aux basis generated from the orbital one
/// ([`EriTable::aux_basis`](crate::EriTable::aux_basis)).
const ACCD: &str = "acCD";

/// The acCD aux basis of `molecule`'s elements from their `orbital` shells
/// ([`EriTable::aux_basis`](crate::EriTable::aux_basis)): each element
/// through [`fb_stamps::accd::contracted_shells`] at its defaults, its size logged
/// at `info`. Unnamed, as a path-read set is, since no compiled-in document
/// stands behind it. An element `orbital` lacks is left out, for `place` to
/// refuse.
fn accd(orbital: &BasisStamp, molecule: &Molecule) -> BasisStamp {
    let elements: BTreeMap<i32, Element> = molecule
        .atoms()
        .iter()
        .map(|atom| (nuclear_charge(atom), atom.element))
        .collect();
    let element_shells = elements
        .into_iter()
        .filter_map(|(z, element)| {
            let aux = contracted_shells(
                z,
                orbital.shells_for(z)?,
                PRIMITIVE_CANDIDATE_THRESHOLD,
                CONTRACTION_THRESHOLD,
                None,
                None,
            );
            let functions: u32 = aux.iter().map(ShellStamp::function_count_sphe).sum();
            log::info!(
                "[eri] aux_basis = \"{ACCD}\": {}, {} shells, {functions} functions",
                element.symbol(),
                aux.len()
            );
            Some((z, aux))
        })
        .collect();
    BasisStamp::new(element_shells, "")
}

/// `[mp2]`: the closed-shell DF-MP2 correlation energy at the converged
/// DF-RHF, over the SCF's own fitted ERI, every key at its default when
/// absent (`docs/mp2.md`, "Config"). There is no aux basis of its own: the
/// steps read the `eri` step's manager. Setup refuses, each at its line: an
/// open shell, `Unsupported` at `[molecule]`'s spin; `[eri] mode =
/// "conventional"`, `Unsupported` naming that key; a frozen count at or
/// past the occupied orbitals, a basis with no virtual orbital and a
/// `mem_per_gpu` under the pair phase's least, `InvalidConfig` naming the
/// key, as is a `response_tolerance` that is not a positive finite number
/// (`docs/mp2_gradient.md`, "Config"). An unknown key is refused as parsing refuses one, naming it and
/// its line. `[scf]` keeps its defaults: the MP2 energy is first order in
/// the orbitals' error, so a run that wants it tight sets the SCF's
/// tolerances.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "calculation = \"mp2\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let mp2 = config.mp2.unwrap();
/// assert_eq!((mp2.frozen_core, mp2.response_tolerance), (None, 1e-10));
/// let frozen = |value: &str| {
///     let text = format!("{base}[mp2]\nfrozen_core = {value}\n");
///     Config::parse(&text, Path::new(".")).map(|c| c.mp2.unwrap().frozen_core)
/// };
/// assert_eq!(frozen("true").unwrap(), None);
/// assert_eq!(frozen("false").unwrap(), Some(0));
/// assert_eq!(frozen("2").unwrap(), Some(2));
/// let error = frozen("-1").unwrap_err();
/// assert!(error.message.starts_with("config:9: invalid value: integer `-1`"), "{}", error.message);
/// let error = Config::parse(&format!("{base}[mp2]\naux_basis = \"x\"\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:9: unknown field `aux_basis`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Mp2Table {
    /// The occupied orbitals left out of the correlation, the lowest in
    /// energy: `true`, the default, the chemical core counted from the
    /// elements ([`Dims::n_core`]), held as `None`; `false`, none, the
    /// all-electron calculation, held as `Some(0)`; an integer N, the
    /// lowest N, `Some(N)`. A count at or past the occupied orbitals is
    /// refused.
    #[serde(deserialize_with = "frozen_core")]
    pub frozen_core: Option<usize>,
    /// The pair phase's device scratch on a GPU, bytes: the step limit the
    /// occupied block's width and the regime are chosen within
    /// ([`fb_mp2::PairPhase::new`]): B_ia resident when it fits beside one
    /// orbital's V, streamed two blocks at a time otherwise. The step
    /// declares what the phase takes of it, and the `eri` step's resident
    /// rows of B take what the device cap then leaves. Under the phase's
    /// least ([`fb_mp2::PairPhase::least_bytes`]) the plan is refused.
    /// Absent, the larger of [`DEFAULT_MEM_PER_GPU`] and that least, which
    /// refuses no plan for its own sake; under `calculation =
    /// "mp2_hessian"`, a plan a device cap refuses is refused, never
    /// planned again, its message naming this key and the most to set it
    /// to, the MP2 phases' grant lowered by the bytes the plan is over
    /// ([`run`], `docs/mp2_hessian.md`, "Config"). Set, it is kept as
    /// given.
    ///
    /// [`DEFAULT_MEM_PER_GPU`]: crate::DEFAULT_MEM_PER_GPU
    /// [`run`]: crate::run
    pub mem_per_gpu: Option<u64>,
    /// The DF-MP2 gradient's Z-vector's stopping rule, the `mp2_response`
    /// step's: an absolute bound on the recurrence's residual norm, as
    /// `[hessian] tolerance` is the CPHF's. Positive and finite. Default
    /// 1e-10.
    pub response_tolerance: f64,
    /// Whether the `mp2` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `mp2` step writes its files at its end, `mp2.json` and
    /// `pair_energies.npy`; absent, the step's default, true
    /// ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

/// `[mp2] frozen_core`'s value: `true` is `None`, the chemical core;
/// `false` is `Some(0)`; a count N is `Some(N)`. Anything else is refused
/// naming what the key takes.
fn frozen_core<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<usize>, D::Error> {
    struct Visitor;
    impl serde::de::Visitor<'_> for Visitor {
        type Value = Option<usize>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("true, false or a count of frozen orbitals")
        }

        fn visit_bool<E: serde::de::Error>(
            self,
            core: bool,
        ) -> std::result::Result<Self::Value, E> {
            Ok(if core { None } else { Some(0) })
        }

        fn visit_i64<E: serde::de::Error>(self, n: i64) -> std::result::Result<Self::Value, E> {
            usize::try_from(n)
                .map(Some)
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Signed(n), &self))
        }

        fn visit_u64<E: serde::de::Error>(self, n: u64) -> std::result::Result<Self::Value, E> {
            usize::try_from(n)
                .map(Some)
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Unsigned(n), &self))
        }
    }
    d.deserialize_any(Visitor)
}

impl Default for Mp2Table {
    fn default() -> Self {
        Mp2Table {
            frozen_core: None,
            mem_per_gpu: None,
            response_tolerance: 1e-10,
            load: false,
            write: None,
            at: String::new(),
        }
    }
}

impl Mp2Table {
    /// The occupied orbitals left out of the correlation at `dims`:
    /// `frozen_core`'s count, the chemical core's for `true`.
    #[must_use]
    pub fn frozen(&self, dims: &Dims) -> usize {
        self.frozen_core.unwrap_or(dims.n_core)
    }

    /// The pair phase's limit at `dims`, bytes ([`Mp2Table::grant`] at its
    /// least).
    pub(crate) fn limit(&self, dims: &Dims) -> u64 {
        let (o, v) = (
            dims.n_beta.saturating_sub(self.frozen(dims)),
            dims.n_ao.saturating_sub(dims.n_beta),
        );
        self.grant(fb_mp2::PairPhase::least_bytes(dims.eri.n_aux, o, v))
    }

    /// The limit of an MP2 phase whose least is `least` bytes:
    /// `mem_per_gpu`, or unset the larger of the default and `least`.
    pub(crate) fn grant(&self, least: usize) -> u64 {
        self.mem_per_gpu
            .unwrap_or(crate::DEFAULT_MEM_PER_GPU.max(least as u64))
    }

    /// Refuse an open shell, `Unsupported` at `[molecule]`'s spin line;
    /// the conventional ERI, `Unsupported` naming `[eri] mode`; a frozen
    /// count at or past the occupied orbitals, a basis with no virtual
    /// orbital, a `mem_per_gpu` under the pair phase's least and a
    /// `response_tolerance` that is not a positive finite number,
    /// `InvalidConfig` naming the key; dimensions past the 32-bit extents
    /// the phase's products take, `Unsupported`.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [mp2] is the closed-shell DF-MP2",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        let at = &self.at;
        if !(self.response_tolerance > 0.0 && self.response_tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [mp2] response_tolerance = {}, which is not a positive finite number",
                self.response_tolerance
            )));
        }
        if config.conventional() {
            return Err(Error::unsupported(format!(
                "{}: [eri] mode = \"conventional\": [mp2] reads the fitted ERI of the \
                 preceding SCF, which the mode has not",
                config.tables.at(EriStep::TABLE).unwrap_or_default()
            )));
        }
        let (frozen, n_occ) = (self.frozen(dims), dims.n_beta);
        if frozen >= n_occ {
            let spelled = match self.frozen_core {
                None => "true".to_owned(),
                Some(n) => n.to_string(),
            };
            return Err(Error::config(format!(
                "{at}: [mp2] frozen_core = {spelled} freezes {frozen} of the {n_occ} occupied \
                 orbitals, which leaves none to correlate"
            )));
        }
        let (q, o, v) = (dims.eri.n_aux, n_occ - frozen, dims.n_ao - n_occ);
        if v == 0 {
            return Err(Error::config(format!(
                "{at}: [mp2]: the basis has no virtual orbital to correlate into"
            )));
        }
        if [q, o, v, dims.n_ao]
            .iter()
            .any(|&e| i32::try_from(e).is_err())
        {
            return Err(Error::unsupported(format!(
                "{at}: [mp2]: {q} aux functions, {o} occupied and {v} virtual orbitals are past \
                 the 32-bit extents the pair phase's products take"
            )));
        }
        let least = fb_mp2::PairPhase::least_bytes(q, o, v) as u64;
        if let Some(limit) = self.mem_per_gpu.filter(|&limit| limit < least) {
            return Err(Error::config(format!(
                "{at}: [mp2] mem_per_gpu = {limit} holds no pair block: two orbitals' blocks of \
                 B_ia and one pair's integrals need {least} bytes"
            )));
        }
        Ok(())
    }
}

/// The `Options` of a step that has no options of its own, its table
/// named as the step is (`[overlap]`, `[core_hamiltonian]`,
/// `[orthogonalizer]`, `[metric]`, `[one_electron_gradient]`,
/// `[df_gradient]`, `[one_electron_hessian]`, `[df_hessian]`,
/// `[hessian_response]`, `[hessian_shell]`, `[one_electron_cubic]`,
/// `[df_cubic]`, `[cubic_response]`, `[mp2_pairs]`, `[mp2_density]`,
/// `[mp2_lagrangian]`, `[mp2_response]`, `[mp2_df_gradient]`,
/// `[mp2_gradient]`, `[mo_store]`, `[mp2_df_hessian]`,
/// `[mp2_hessian_amplitudes]`, `[mp2_hessian_response]`, `[mp2_hessian]`):
/// its `load` and `write` alone (`docs/step_files.md`, "Config"). None is
/// required, and none plans its step by being present: a table whose step
/// the config does not plan is refused at its line, `InvalidConfig`.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("{base}[metric]\nwrite = true\n"), Path::new("."))
///     .unwrap();
/// assert!(!config.loads("metric") && config.writes("metric"));
/// assert!(!config.writes("orthogonalizer"));
/// let text = format!("{base}[df_gradient]\n");
/// let error = Config::parse(&text, Path::new(".")).unwrap_err();
/// assert!(error.message.starts_with("config:8: [df_gradient] is set"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct StepTable {
    /// Whether the step reads its files from the run's input instead of
    /// doing its work. Default false.
    pub load: bool,
    /// Whether the step writes its files at its end; absent, the step's
    /// default ([`Config::writes`]).
    pub write: Option<bool>,
}

/// `[resources]`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ResourcesTable {
    /// The GPUs of the run, each by the device it is on; the first is
    /// gpu0, and the run's GPU count is the list's length. A device named
    /// twice is two logical GPUs on one physical device, a test facility.
    pub devices: Vec<i32>,
    /// The executor's host tasks' threads: the executor is this many
    /// workers wide plus one per GPU of the run, the threads that run the
    /// step DAG's tasks, mostly blocked driving a GPU or waiting on the
    /// pool. 0 is refused.
    pub host_task_threads: usize,
    /// The host integrals' pool, the threads that do a task's CPU work,
    /// beside the executor's; absent, the host's `available_parallelism`
    /// less `host_task_threads`, floored at one. 0 is refused.
    pub host_compute_threads: Option<usize>,
    /// The device cap per GPU, MiB; absent, the GPU's free memory after
    /// its handles exist, less its margin.
    pub device_cap_mib: Option<u64>,
    /// The host cap, heap and pinned together, MiB; absent, the host's
    /// available memory at setup less its margin.
    pub host_cap_mib: Option<u64>,
    /// Test mode: the wrapper fills each scratch lease with NaN before
    /// `run`.
    pub nan_fill: bool,
    /// K's products in a J/K pass, every `f64` syrk of the run, emulated
    /// on the integer tensor cores with at most this many mantissa bits
    /// (53 is fp64's own; [`GpuResources::emulate_fp64`]); every other
    /// call stays native. Absent, native fp64, the default. 0 is refused at its line, ``invalid value:
    /// integer `0`, expected a nonzero u8``. On a backend with no emulation (HIP) the
    /// run warns once and stays native.
    ///
    /// [`GpuResources::emulate_fp64`]: fb_core_gpu::device::GpuResources::emulate_fp64
    pub fp64_emulation_bits: Option<NonZeroU8>,
}

impl Default for ResourcesTable {
    #[allow(
        clippy::disallowed_macros,
        reason = "the config's default device list, one entry, made before any step"
    )]
    fn default() -> Self {
        ResourcesTable {
            devices: vec![0],
            host_task_threads: 4,
            host_compute_threads: None,
            device_cap_mib: None,
            host_cap_mib: None,
            nan_fill: false,
            fp64_emulation_bits: None,
        }
    }
}

impl Config {
    /// Parse `text`, resolving a relative `input`, `output` and
    /// `[molecule] xyz` against `dir`, and fill the optional tables
    /// `calculation` reads at their defaults. A refusal, and a later one of
    /// `[molecule]`'s spin or of an optional table, names the line as
    /// `config:<line>`.
    ///
    /// # Errors
    /// `InvalidConfig`, `config:<line>: ...` with the parser's message: a
    /// key or table the config does not have, a required one missing, a
    /// value of the wrong type; and [`Calculation`]'s refusals.
    pub fn parse(text: &str, dir: &Path) -> Result<Config> {
        Config::parse_in(text, dir, "config")
    }

    /// Whether `[eri]` asks for the conventional ERI
    /// ([`EriMode::Conventional`]).
    pub(crate) fn conventional(&self) -> bool {
        self.options::<EriStep>().mode == EriMode::Conventional
    }

    /// Whether the step named `step` (its `NAME`) loads its files: its
    /// table's `load`, false when the table is absent or the step has
    /// none (`docs/step_files.md`, "Config").
    #[must_use]
    pub fn loads(&self, step: &str) -> bool {
        if let Some(row) = registry::named(step) {
            return (row.load)(self);
        }
        OPTIONAL_TABLES
            .iter()
            .find(|t| t.name == step)
            .is_some_and(|t| (t.load)(self))
    }

    /// Whether the document wrote step `S`'s table, which the registry
    /// parses; its options are their defaults where it did not.
    pub fn written<S: Entry>(&self) -> bool {
        self.tables.at(S::TABLE).is_some()
    }

    /// Whether the config asks for step `S`'s table: `calculation`'s row
    /// reads it, or, with no `calculation`, the document wrote it
    /// ([`Config::written`]).
    pub fn requests<S: Entry>(&self) -> bool {
        (self.calculation).map_or_else(|| self.written::<S>(), |c| c.row().1.contains(&S::TABLE))
    }

    /// Step `S`'s options, as [`Shared`]'s are read: the table as parsed,
    /// as [`Config::set_table`] set it, or its defaults.
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::{Config, HessianStep};
    ///
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let mut config = Config::parse(text, Path::new(".")).unwrap();
    /// assert_eq!(config.options::<HessianStep>().tolerance, 1e-6);
    /// config.options_mut::<HessianStep>().tolerance = 1e-9;
    /// assert_eq!(config.options::<HessianStep>().tolerance, 1e-9);
    /// ```
    ///
    /// # Panics
    /// For a step whose table is still a field of `Config`, which the
    /// registry does not parse.
    #[must_use]
    pub fn options<S: Entry>(&self) -> &S::Options {
        self.tables.get::<S>()
    }

    /// Step `S`'s options to change in place, as a test changes a key of
    /// a parsed table; whether the document wrote the table is unchanged.
    ///
    /// # Panics
    /// As [`Config::options`].
    pub fn options_mut<S: Entry>(&mut self) -> &mut S::Options {
        self.tables.get_mut::<S>()
    }

    /// Step table `table` set in code, as a test builds a config: `keys`,
    /// TOML, parsed as the document's table of that name is, through the
    /// registry, in place of the table parsed or its defaults. No plan is
    /// checked against it until setup and [`plan`](crate::plan).
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::Config;
    ///
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let mut config = Config::parse(text, Path::new(".")).unwrap();
    /// assert!(!config.writes("overlap"));
    /// config.set_table("overlap", "write = true").unwrap();
    /// assert!(config.writes("overlap") && !config.loads("overlap"));
    /// assert!(config.set_table("overlap", "fp32_copy = true").is_err());
    /// assert!(config.set_table("mp2", "load = true").is_err());
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig`: a table the registry does not parse (one whose
    /// options are still a field of `Config`), and the table's own
    /// refusals, an unknown key among them.
    pub fn set_table(&mut self, table: &str, keys: &str) -> Result<()> {
        let refused = |why: String| Error::config(format!("[{table}] set in code: {why}"));
        let row = registry::parsed(table)
            .ok_or_else(|| refused("no step's table the registry parses".to_owned()))?;
        let value = toml::de::DeTable::parse(keys).map_err(|e| refused(e.to_string()))?;
        let (span, value) = (value.span(), toml::de::DeValue::Table(value.into_inner()));
        (self
            .tables
            .parse(row, toml::Spanned::new(span, value), &|_| {
                "set in code".to_owned()
            }))
        .map_err(|e| refused(e.message().to_owned()))
    }

    /// Whether the step named `step` (its `NAME`) writes its files: its
    /// table's `write` where spelled, else the step's default, true for
    /// `scf`, `localization`, `stability`, `gradient`, `hessian`, `cubic`, `mp2` and the step
    /// `calculation` names (`overlap`, `guess`), and `mp2_gradient` under
    /// `"mp2_hessian"`, false for every other
    /// step and for a name with no table (`docs/step_files.md`, "What is
    /// written").
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::Config;
    ///
    /// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let config = Config::parse(&format!("calculation = \"overlap\"\n{base}"), Path::new("."))
    ///     .unwrap();
    /// assert!(config.writes("overlap") && !config.loads("overlap"));
    /// let config = Config::parse(&format!("{base}[scf]\nwrite = false\n"), Path::new("."))
    ///     .unwrap();
    /// assert!(!config.writes("scf") && !config.writes("overlap"));
    /// ```
    #[must_use]
    pub fn writes(&self, step: &str) -> bool {
        let (writes, write) = match registry::named(step) {
            Some(row) => (
                matches!(
                    row.name,
                    "scf"
                        | "localization"
                        | "stability"
                        | "gradient"
                        | "hessian"
                        | "cubic"
                        | "multipoles"
                ),
                (row.write)(self),
            ),
            None => match OPTIONAL_TABLES.iter().find(|t| t.name == step) {
                Some(table) => (table.writes, (table.write)(self)),
                None => return false,
            },
        };
        // `"mp2_hessian"` writes the gradient of its chain too, as
        // `"hessian"` does.
        let default = writes
            || self.calculation.is_some_and(|c| {
                c.row().0 == step || (c == Calculation::Mp2Hessian && step == "mp2_gradient")
            });
        write.unwrap_or(default)
    }

    /// Read and parse the config file at `path`; a refusal names the file
    /// and the line, `<file>:<line>: ...`.
    ///
    /// # Errors
    /// `Io` if it cannot be read; [`Config::parse`]'s, naming the file.
    pub fn read(path: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
        Config::parse_in(
            &text,
            path.parent().unwrap_or(Path::new(".")),
            &path.display().to_string(),
        )
    }

    /// [`Config::parse`], its refusals, `[molecule]`'s spin and the
    /// optional tables located in `file`.
    fn parse_in(text: &str, dir: &Path, file: &str) -> Result<Config> {
        let line = |offset: usize| text[..offset].matches('\n').count() + 1;
        let located = |e: toml::de::Error| {
            let at = e
                .span()
                .map_or(file.to_owned(), |s| format!("{file}:{}", line(s.start)));
            Error::config(format!("{at}: {}", e.message().trim_end()))
        };
        // The steps' tables the registry parses are lifted out of the
        // document, each into its step's options; the rest is `Config`'s,
        // which refuses a key it does not have.
        let document = toml::de::DeTable::parse(text).map_err(located)?;
        let (span, mut rest) = (document.span(), toml::de::DeTable::new());
        let mut tables = Tables::default();
        for (key, value) in document.into_inner() {
            // A bound step's table is dotted under its method's, and its
            // name at the top is refused by name (`docs/step.tmp.md`, "The
            // spelling").
            if let Some(row) = registry::named(key.get_ref()).filter(|r| r.table != r.name) {
                return Err(Error::config(format!(
                    "{file}:{}: [{}] is spelled [{}]",
                    line(key.span().start),
                    row.name,
                    row.table
                )));
            }
            match registry::parsed(key.get_ref()) {
                Some(row) => {
                    let at = |span: std::ops::Range<usize>| format!("{file}:{}", line(span.start));
                    tables.parse(row, value, &at).map_err(located)?;
                }
                None => {
                    rest.insert(key, value);
                }
            }
        }
        let mut config =
            Config::deserialize(toml::de::Deserializer::from(toml::Spanned::new(span, rest)))
                .map_err(|e| {
                    // Serde's refusal of an unknown key at the top lists `Config`'s
                    // fields; the steps' tables the registry parses are accepted too.
                    let mut error = located(e);
                    if error.message.contains("unknown field")
                        && error.message.contains("`calculation`")
                    {
                        for row in STEPS.iter().filter(|r| r.parsed) {
                            error.message.push_str(&format!(", `{}`", row.table));
                        }
                    }
                    error
                })?;
        config.tables = tables;
        // The text parsed as a `Config`, so it parses again.
        let spans: Spans = toml::from_str(text).map_err(|e| Error::config(e.to_string()))?;
        let table = &spans.molecule;
        let set = table.get_ref();
        let offset = set
            .multiplicity
            .as_ref()
            .or(set.charge.as_ref())
            .map_or(table.span().start, |k| k.span().start);
        config.molecule.at = format!("{file}:{}", line(offset));
        text.clone_into(&mut config.text);
        for path in [
            Some(&mut config.molecule.xyz),
            config.input.as_mut(),
            config.output.as_mut(),
        ]
        .into_iter()
        .flatten()
        .filter(|p| p.is_relative())
        {
            *path = dir.join(&*path);
        }
        // A compiled-in name, and `[eri] aux_basis = "acCD"`, are passed
        // on; anything else is a path, joined to the config's directory as
        // `xyz` is.
        let join = |spec: &mut String| {
            if Path::new(spec.as_str()).is_relative() {
                *spec = dir.join(spec.as_str()).to_string_lossy().into_owned();
            }
        };
        if !fb_io::basis::is_builtin_basis(&config.basis.name) {
            join(&mut config.basis.name);
        }
        if let Some(aux) = (config.options_mut::<EriStep>().aux_basis.as_mut())
            .filter(|aux| *aux != ACCD && !fb_io::basis::is_builtin_aux_basis(aux))
        {
            join(aux);
        }
        for table in &OPTIONAL_TABLES {
            if let (Some(span), Some(at)) = ((table.span)(&spans), (table.at)(&mut config)) {
                *at = format!("{file}:{}", line(span.start));
            }
        }
        if config.calculation.is_none() {
            // With no calculation the tables present plan the steps; a
            // step table whose step they do not plan is refused.
            let written = |name: &str| {
                config.tables.at(name).is_some()
                    || (OPTIONAL_TABLES.iter())
                        .find(|t| t.name == name)
                        .is_some_and(|t| (t.span)(&spans).is_some())
            };
            for table in &OPTIONAL_TABLES {
                if let (Some(span), Some(with)) = ((table.span)(&spans), table.planned_with)
                    && !written(with)
                {
                    return Err(Error::config(format!(
                        "{file}:{}: [{}] is set, but no [{with}] plans its step",
                        line(span.start),
                        table.name
                    )));
                }
            }
            for (table, at) in config.tables.written() {
                if let Some(with) = planned_with(table)
                    && !written(with)
                {
                    return Err(Error::config(format!(
                        "{at}: [{table}] is set, but no [{with}] plans its step"
                    )));
                }
            }
        }
        if let Some(calculation) = config.calculation {
            let (name, reads) = calculation.row();
            for table in &OPTIONAL_TABLES {
                if let Some(span) = (table.span)(&spans).filter(|_| !reads.contains(&table.name)) {
                    return Err(Error::config(format!(
                        "{file}:{}: [{}] is set, but calculation = \"{name}\" does not \
                         read it",
                        line(span.start),
                        table.name
                    )));
                }
            }
            if let Some((table, at)) = config.tables.written().find(|(t, _)| !reads.contains(t)) {
                return Err(Error::config(format!(
                    "{at}: [{table}] is set, but calculation = \"{name}\" does not read it"
                )));
            }
            if reads.contains(&EriStep::TABLE) && !config.written::<EriStep>() {
                let offset = spans.calculation.as_ref().map_or(0, |c| c.span().start);
                return Err(Error::config(format!(
                    "{file}:{}: calculation = \"{name}\" needs [eri], whose aux_basis has no \
                     default",
                    line(offset)
                )));
            }
            for table in OPTIONAL_TABLES.iter().filter(|t| reads.contains(&t.name)) {
                if (table.span)(&spans).is_some() {
                    continue;
                }
                match table.absent {
                    Absent::Default(fill) => fill(&mut config),
                }
            }
        }
        // `"mp2_hessian"` is first order in the CPHF's residual: its
        // tolerance's default is tighter (`docs/mp2_hessian.md`, "The
        // bars").
        let spelled =
            |key: &str| (spans.hessian.as_ref()).is_some_and(|t| t.get_ref().get(key).is_some());
        if config.calculation == Some(Calculation::Mp2Hessian) && !spelled("tolerance") {
            config.options_mut::<HessianStep>().tolerance =
                crate::steps::mp2::hessian::CPHF_TOLERANCE;
        }
        // `[cubic]` reads `hessian_response`'s first-order stacks, and is
        // first order in the CPHF's residual: the flag set, the tolerance's
        // default tighter, each where not spelled (`docs/cubic.md`,
        // "Config").
        if config.requests::<CubicStep>() {
            let hessian = config.options_mut::<HessianStep>();
            if !spelled("first_order_fock") {
                hessian.first_order_fock = true;
            }
            if !spelled("tolerance") {
                hessian.tolerance = crate::steps::cubic::CPHF_TOLERANCE;
            }
        }
        // `[hessian] terms` reads the gradient pass's split W.
        if config.requests::<HessianStep>()
            && config.requests::<GradientStep>()
            && config.options::<HessianStep>().terms
        {
            config.options_mut::<GradientStep>().terms = true;
        }
        Ok(config)
    }
}

/// The dimensions: every length a step's arrays need, counted by setup and
/// built by none of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dims {
    /// Atoms.
    pub n_atom: usize,
    /// Occupied alpha orbitals, `n_beta` plus the singly occupied ones.
    pub n_alpha: usize,
    /// Occupied beta orbitals, the doubly occupied ones.
    pub n_beta: usize,
    /// The chemical core's orbitals, counted from the elements
    /// ([`core_orbital_count`]): what `[mp2] frozen_core = true` freezes.
    pub n_core: usize,
    /// Spherical AOs: `eri.n_ao`, read from the one count.
    pub n_ao: usize,
    /// The counts only the density-fitted ERI reads, the `EriManager`'s
    /// sizing input: the orbital shells and primitives, the shell pairs,
    /// their classes and columns, and the aux basis's counts.
    pub eri: EriDims,
    /// The one-electron Hessian store's lengths, S's (and T's) and V's
    /// at its kept pairs ([`HessianLayout`]).
    pub hessian_shell: [usize; 2],
    /// The same store's first derivatives' lengths, S's (and T's), V's at
    /// its kept pairs, and `M¹`'s by aux shell pair, zero with no aux
    /// basis ([`metric_first_len`]).
    pub hessian_shell_first: [usize; 3],
}

impl Dims {
    /// Count the dimensions of `molecule`, `basis`, `aux` and the
    /// occupations `(n_alpha, n_beta)` ([`MoleculeTable::occupations`]),
    /// building no array ([`EriDims::count`]) but the one-electron Hessian
    /// store's offset tables, `n_shell²` each, which its lengths are read
    /// from and which are dropped here.
    #[must_use]
    pub fn count(
        molecule: &Molecule,
        basis: &BasisSet,
        aux: Option<&BasisSet>,
        (n_alpha, n_beta): (usize, usize),
    ) -> Dims {
        let eri = EriDims::count(basis, aux);
        let layout = HessianLayout::new(basis, &point_charges(molecule), POTENTIAL_PAIR_BOUND);
        Dims {
            n_atom: basis.natoms() as usize,
            n_alpha,
            n_beta,
            n_core: core_orbital_count(molecule.atoms()) as usize,
            n_ao: eri.n_ao,
            eri,
            hessian_shell: [layout.invariant_len(), layout.potential_len()],
            hessian_shell_first: [
                layout.first_len(),
                layout.potential_first_len(),
                aux.map_or(0, metric_first_len),
            ],
        }
    }
}

/// What setup fills, before budget mode. Every step may read it without
/// declaring anything: it is not another step's product.
pub struct Shared {
    /// The parsed config.
    pub config: Config,
    /// The geometry.
    pub molecule: Molecule,
    /// The orbital basis, primitive-normalized and placed.
    pub basis: BasisSet,
    /// The aux basis, likewise; `None` with no `[eri]`.
    pub aux: Option<BasisSet>,
    /// The dimensions.
    pub dims: Dims,
    /// The nuclear repulsion energy, hartree.
    pub e_nuc: f64,
    /// The host cap the ledger holds its heap and pinned bytes to, bytes:
    /// what a step that refuses a slab past it by name compares with
    /// (`mp2_pairs`).
    pub(crate) host_cap: u64,
    locks: Locks,
    host_pool: HostPool,
    /// Whether an execute mode has finished: a step loads on the first
    /// alone ([`Shared::loads`]).
    pub(crate) executed: AtomicBool,
}

impl Shared {
    /// Whether the step named `step` loads in this execute mode: its
    /// table's `load` ([`Config::loads`]), on the plan's first execute
    /// alone; a later one, a replay's, runs it (`docs/step_files.md`,
    /// "Loading"). Its `run` then reads its files from `input` into the
    /// buffers its work fills.
    #[must_use]
    pub(crate) fn loads(&self, step: &str) -> bool {
        !self.executed.load(Ordering::Relaxed) && self.config.loads(step)
    }

    /// Step `S`'s options (`docs/step.tmp.md`, "Options"): its table as
    /// the config wrote it, or its defaults where it did not
    /// ([`Config::written`]).
    pub(crate) fn options<S: Entry>(&self) -> &S::Options {
        self.config.options::<S>()
    }

    /// The host integrals' pool, `[resources] host_compute_threads` threads: a host
    /// step calls a host integral inside its
    /// [`install`](HostPool::install), never outside it, so rayon's global
    /// pool is never built (`docs/programming_model.md`, "CPU workers").
    #[must_use]
    pub fn host_pool(&self) -> &HostPool {
        &self.host_pool
    }

    /// The GPUs of the run, whether or not a device is behind them.
    #[must_use]
    pub fn num_gpus(&self) -> usize {
        self.config.resources.devices.len()
    }

    /// syevd's work buffer at order `n` on gpu0, in doubles: a size query
    /// under gpu0's lock, which needs the live handle, so a plan with no
    /// device behind it reports 0 (`--budget-only` with no card).
    ///
    /// # Errors
    /// The query's failure.
    pub fn syevd_lwork(&self, budget: &Budget<'_>, n: usize) -> Result<usize> {
        if self.locks.physical().is_empty() {
            return Ok(0);
        }
        self.locks.query(budget, 0, |gpu0| gpu0.syevd_lwork(n))
    }
}

/// The run's one shared object.
pub struct MainBus {
    shared: Shared,
    ledger: Ledger,
    pub(crate) overlap: Slot<OverlapOutput>,
    pub(crate) core_hamiltonian: Slot<CoreHamiltonianOutput>,
    pub(crate) metric: Slot<MetricOutput>,
    pub(crate) eri: Slot<crate::steps::eri::Eri>,
    /// The ERI's tests' reader of the manager.
    #[cfg(test)]
    pub(crate) probe: Slot<crate::steps::eri::tests::ProbeOutput>,
    pub(crate) guess: Slot<GuessOutput>,
    pub(crate) orthogonalizer: Slot<OrthogonalizerOutput>,
    pub(crate) scf: Slot<ScfOutput>,
    pub(crate) localization: Slot<LocalizationOutput>,
    pub(crate) one_electron_gradient: Slot<OneElectronGradientOutput>,
    pub(crate) df_gradient: Slot<DfGradientOutput>,
    pub(crate) gradient: Slot<GradientOutput>,
    pub(crate) one_electron_hessian: Slot<OneElectronHessianOutput>,
    pub(crate) one_electron_cubic: Slot<OneElectronCubicOutput>,
    pub(crate) cubic_response: Slot<CubicResponseOutput>,
    pub(crate) df_cubic: Slot<DfCubicOutput>,
    pub(crate) df_hessian: Slot<DfHessianOutput>,
    pub(crate) hessian_response: Slot<HessianResponseOutput>,
    pub(crate) stability: Slot<StabilityOutput>,
    pub(crate) hessian: Slot<HessianOutput>,
    pub(crate) cubic: Slot<CubicOutput>,
    pub(crate) mp2_pairs: Slot<Mp2PairsOutput>,
    pub(crate) mp2: Slot<Mp2Output>,
    pub(crate) mp2_density: Slot<Mp2DensityOutput>,
    pub(crate) mp2_lagrangian: Slot<Mp2LagrangianOutput>,
    pub(crate) mp2_response: Slot<Mp2ResponseOutput>,
    pub(crate) mp2_df_gradient: Slot<Mp2DfGradientOutput>,
    pub(crate) mp2_gradient: Slot<Mp2GradientOutput>,
    pub(crate) mo_store: Slot<crate::steps::mo_store::MoStoreOutput>,
    pub(crate) hessian_shell: Slot<crate::steps::hessian_shell::HessianShellOutput>,
    pub(crate) multipoles: Slot<MultipolesOutput>,
    pub(crate) mp2_df_hessian: Slot<crate::steps::mp2::hessian::df::Mp2DfHessianOutput>,
    pub(crate) mp2_hessian_amplitudes:
        Slot<crate::steps::mp2::hessian::amplitudes::Mp2HessianAmplitudesOutput>,
    pub(crate) mp2_hessian_response:
        Slot<crate::steps::mp2::hessian::response::Mp2HessianResponseOutput>,
    pub(crate) mp2_hessian: Slot<crate::steps::mp2::hessian::sum::Mp2HessianOutput>,
    /// The localization's tests' probe of its sweep body.
    #[cfg(test)]
    pub(crate) localization_probe: Slot<crate::steps::scf::localization::tests::ProbeOutput>,
}

impl MainBus {
    /// Setup: set a linked host BLAS to one thread
    /// ([`fb_core_gpu::device::single_thread_host_blas`]), parse the geometry
    /// and the bases on the host, count the dimensions, start the host
    /// integrals' pool, make each GPU's
    /// `GpuResources`, and read and clamp the caps (a GPU's after its
    /// handles exist). Not budgeted.
    ///
    /// [`Backing::Real`] runs on the devices `[resources] devices` names.
    /// [`Backing::Cards`] makes their handles and reads their caps as a
    /// run does, and its plan, a dry one, can be budgeted to the run's
    /// table, not run. [`Backing::Host`] and [`Backing::Dry`] touch no
    /// device: a host-backed plan runs its host steps into heap "device"
    /// buffers, and a dry one can be budgeted, not run, each solver work
    /// buffer counted as zero and a defaulted device cap none.
    ///
    /// # Errors
    /// First, `InvalidConfig` naming the key: an `input` that is `output`,
    /// an `output` that exists, an `input` that is not a directory
    /// ([`Config::output`]). Then the readers' refusals;
    /// [`MoleculeTable::occupations`]'s; an
    /// optional table's, [`Mp2Table`]'s, and a step's table's the registry
    /// parses, [`GuessTable`](crate::GuessTable)'s and
    /// [`GradientTable`](crate::GradientTable)'s among them, and a
    /// value of `[eri]`, `[scf]` or `[scf.localization]` out of range, each at
    /// its table's line, before
    /// anything is allocated; a config
    /// with no GPU, no thread or no
    /// host thread, or a device the runtime does not see
    /// (`InvalidConfig`); the host integrals' threads not starting (`Io`);
    /// the runtime's own kernel library's mismatch, the recipes library's,
    /// and the integrals', the
    /// localization's and the MP2's with their tables; the BLAS library's refusal of
    /// `[resources] fp64_emulation_bits`; a cap's reading.
    pub fn setup(config: Config, backing: Backing) -> Result<Arc<MainBus>> {
        check_directories(&config)?;
        fb_core_gpu::device::single_thread_host_blas();
        let spin = &config.molecule;
        let molecule = fb_io::xyz::read_xyz(&spin.xyz, spin.charge, spin.multiplicity)?;
        let occupations = spin.occupations(molecule.electron_count())?;
        let orbital = fb_io::basis::resolve_basis(&config.basis.name)?;
        let basis = orbital.primitive_normalized().place(&molecule)?;
        // The density-fitted mode's alone; `[eri]`'s check refuses an
        // aux basis beside the conventional mode, and none beside this one.
        let eri = config.options::<EriStep>();
        let aux = match (eri.mode, &eri.aux_basis) {
            (EriMode::Df, Some(aux)) => {
                let stamp = if aux == ACCD {
                    accd(&orbital, &molecule)
                } else {
                    fb_io::basis::resolve_aux_basis(aux)?
                };
                Some(stamp.primitive_normalized().place(&molecule)?)
            }
            _ => None,
        };
        let dims = Dims::count(&molecule, &basis, aux.as_ref(), occupations);
        for table in &OPTIONAL_TABLES {
            (table.check)(&config, &dims)?;
        }
        for row in STEPS.iter().rev().filter(|r| r.parsed) {
            (row.check)(&config, &dims)?;
        }
        let e_nuc = fb_basis::molecule::nuclear_repulsion_energy(&molecule);

        let res = &config.resources;
        if res.devices.is_empty()
            || res.host_task_threads == 0
            || res.host_compute_threads == Some(0)
        {
            return Err(Error::config(
                "[resources] devices names a GPU, and host_task_threads and host_compute_threads are at least 1",
            ));
        }
        let host_compute_threads = res.host_compute_threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .saturating_sub(res.host_task_threads)
                .max(1)
        });
        let host_pool = HostPool::new(host_compute_threads).map_err(|e| {
            Error::io(format!(
                "cannot start the host integrals' {host_compute_threads} threads: {e}"
            ))
        })?;
        let real = backing.reads_cards();
        if real {
            fb_core_gpu::check_library().map_err(Error::gpu)?;
            fb_recipes::check_library().map_err(Error::gpu)?;
            if config.written::<EriStep>() {
                fb_integrals_sys::check_library().map_err(Error::gpu)?;
            }
            if config.requests::<LocalizationStep>() {
                fb_localization_sys::check_library().map_err(Error::gpu)?;
            }
            if config.mp2.is_some() {
                fb_mp2::check_library().map_err(Error::gpu)?;
            }
            let seen = fb_core_gpu::device::device_count()?;
            if let Some(d) = res.devices.iter().find(|&&d| d < 0 || d >= seen) {
                return Err(Error::config(format!(
                    "[resources] devices names device {d}, but {seen} are visible"
                )));
            }
        }
        // The handles first: a defaulted cap then already sees them.
        let locks = Locks::new(if real { &res.devices } else { &[] });
        if let Some(bits) = res.fp64_emulation_bits
            && !locks.emulate_fp64(bits.get())?
        {
            log::warn!(
                "[resources] fp64_emulation_bits = {bits}: this backend has no fp64 \
                 emulation, so K's products are native fp64"
            );
        }
        let written = res.device_cap_mib.map(|mib| mib << 20);
        #[allow(
            clippy::disallowed_macros,
            reason = "setup, the unbudgeted host phase: one written cap per GPU"
        )]
        let caps = Caps::read(
            &res.devices,
            &vec![written; res.devices.len()],
            res.host_cap_mib.map(|mib| mib << 20),
            backing,
        )?;
        let host_cap = caps.host.used;
        let ledger = Ledger::new(caps, backing, res.devices.clone(), res.nan_fill);
        let mut config = config;
        crate::steps::hessian_response::resolve_explicit(&mut config, &dims, host_cap);
        Ok(Arc::new(MainBus {
            shared: Shared {
                config,
                molecule,
                basis,
                aux,
                dims,
                e_nuc,
                host_cap,
                locks,
                host_pool,
                executed: AtomicBool::new(false),
            },
            ledger,
            overlap: Slot::new(),
            core_hamiltonian: Slot::new(),
            metric: Slot::new(),
            eri: Slot::new(),
            #[cfg(test)]
            probe: Slot::new(),
            guess: Slot::new(),
            orthogonalizer: Slot::new(),
            scf: Slot::new(),
            localization: Slot::new(),
            one_electron_gradient: Slot::new(),
            df_gradient: Slot::new(),
            gradient: Slot::new(),
            one_electron_hessian: Slot::new(),
            one_electron_cubic: Slot::new(),
            cubic_response: Slot::new(),
            df_cubic: Slot::new(),
            df_hessian: Slot::new(),
            hessian_response: Slot::new(),
            stability: Slot::new(),
            hessian: Slot::new(),
            cubic: Slot::new(),
            mp2_pairs: Slot::new(),
            mp2: Slot::new(),
            mp2_density: Slot::new(),
            mp2_lagrangian: Slot::new(),
            mp2_response: Slot::new(),
            mp2_df_gradient: Slot::new(),
            mp2_gradient: Slot::new(),
            mo_store: Slot::new(),
            hessian_shell: Slot::new(),
            multipoles: Slot::new(),
            mp2_df_hessian: Slot::new(),
            mp2_hessian_amplitudes: Slot::new(),
            mp2_hessian_response: Slot::new(),
            mp2_hessian: Slot::new(),
            #[cfg(test)]
            localization_probe: Slot::new(),
        }))
    }
}

/// Setup's refusals of the run's directories (`docs/step_files.md`,
/// "Config"): an `input` that is `output`, an `output` that exists, and an
/// `input` that is no directory, each `InvalidConfig` naming the key and
/// the path. Nothing is made here: [`run`](crate::run) makes `output`.
fn check_directories(config: &Config) -> Result<()> {
    let (input, output) = (config.input.as_deref(), config.output.as_deref());
    if let (Some(input), Some(output)) = (input, output) {
        let same = input == output
            || matches!((input.canonicalize(), output.canonicalize()), (Ok(a), Ok(b)) if a == b);
        if same {
            return Err(Error::config(format!(
                "input = \"{}\" is output: a run never writes into the directory it reads",
                input.display()
            )));
        }
    }
    if let Some(output) = output.filter(|o| o.symlink_metadata().is_ok()) {
        return Err(Error::config(format!(
            "output = \"{}\" exists: a run writes into a fresh directory",
            output.display()
        )));
    }
    if let Some(input) = input.filter(|i| !i.is_dir()) {
        return Err(Error::config(format!(
            "input = \"{}\" is not a directory",
            input.display()
        )));
    }
    Ok(())
}

impl Bus for MainBus {
    type Shared = Shared;

    fn shared(&self) -> &Shared {
        &self.shared
    }

    fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    fn locks(&self) -> &Locks {
        &self.shared.locks
    }

    fn sync_stages(&self) -> bool {
        self.shared.config.sync_stages
    }

    /// `Shared::loads`: the step's table sets `load`, on the plan's
    /// first execute alone.
    fn loads(&self, step: &'static str) -> bool {
        self.shared.loads(step)
    }

    /// [`Config::writes`]: the step's table's `write`, else its default.
    fn writes(&self, step: &'static str) -> bool {
        self.shared.config.writes(step)
    }
}

/// `Option<S>` in a step's `Reads` is an optional read of `S`: an edge
/// where the plan holds `S`, nothing where it does not
/// (`docs/step.tmp.md`, "Reads and the optional read").
impl<S: Step<MainBus>> Reading<MainBus> for Option<S> {
    type Step = S;
    const OPTIONAL: bool = true;
}

#[cfg(test)]
mod tests {
    use super::{Calculation, OPTIONAL_TABLES};
    use crate::registry::STEPS;

    /// A step whose table the registry parses has no row left in
    /// [`OPTIONAL_TABLES`], and every other step's table has one
    /// (`docs/rules.md`, "The step contract", the tables' row).
    #[test]
    fn a_converted_step_has_no_optional_table() {
        for row in STEPS {
            let optional = OPTIONAL_TABLES.iter().any(|t| t.name == row.table);
            assert_eq!(optional, !row.parsed, "[{}]", row.table);
        }
        for table in &OPTIONAL_TABLES {
            assert!(
                STEPS.iter().any(|r| r.table == table.name && !r.parsed),
                "[{}] is no unconverted step's table",
                table.name
            );
        }
    }

    /// Every table a calculation reads is a row of [`OPTIONAL_TABLES`] or
    /// a table the registry parses, so parsing locates it, fills or
    /// refuses it when absent, and setup checks it.
    #[test]
    fn every_table_a_calculation_reads_is_an_optional_table() {
        use Calculation::{
            Cubic, Gradient, Guess, Hessian, Localization, Mp2, Mp2Gradient, Mp2Hessian, Overlap,
            Rhf,
        };
        for calculation in [
            Overlap,
            Guess,
            Rhf,
            Localization,
            Gradient,
            Hessian,
            Mp2,
            Mp2Gradient,
            Mp2Hessian,
            Cubic,
        ] {
            let (name, reads) = calculation.row();
            for read in reads {
                assert!(
                    OPTIONAL_TABLES.iter().any(|t| t.name == *read)
                        || crate::registry::parsed(read).is_some(),
                    "calculation = \"{name}\" reads [{read}], no table's row"
                );
            }
        }
    }
}
