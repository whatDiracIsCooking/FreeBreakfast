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
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_len;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_orbital_opt::gdm::Algorithm;
use fb_scf::{Accelerator, DIIS_HISTORY_MAX, EDIIS_HISTORY_MAX};
use fb_stamps::accd::{CONTRACTION_THRESHOLD, PRIMITIVE_CANDIDATE_THRESHOLD, contracted_shells};
use serde::Deserialize;

use crate::steps::core_hamiltonian::CoreHamiltonianOutput;
use crate::steps::cubic::CubicOutput;
use crate::steps::cubic_response::CubicResponseOutput;
use crate::steps::df_cubic::DfCubicOutput;
use crate::steps::gradient::df::DfGradientOutput;
use crate::steps::gradient::sum::GradientOutput;
use crate::steps::guess::GuessOutput;
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::hessian::sum::HessianOutput;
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
use crate::steps::scf::localization::LocalizationOutput;
use crate::steps::scf::stability::StabilityOutput;

/// The config file: the calculation, one table per step family, plus the
/// run's resources. With no `calculation`, a step whose table is absent is
/// not in the DAG.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
/// let config = Config::parse(text, Path::new("/data")).unwrap();
/// assert_eq!(config.molecule.xyz, Path::new("/data/h2o.xyz"));
/// assert!(config.eri.is_none());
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
    /// The initial guess; absent, the SAD density.
    pub guess: Option<GuessTable>,
    /// The density-fitted integrals; absent, no `metric` step.
    pub eri: Option<EriTable>,
    /// The RHF loop, ROHF for an open shell; absent, no `scf` step.
    pub scf: Option<ScfTable>,
    /// The occupied orbitals' localization; absent, no `localization`
    /// step.
    pub localization: Option<LocalizationTable>,
    /// The RHF solution's internal stability check; absent, no
    /// `stability` step.
    pub stability: Option<StabilityTable>,
    /// The closed-shell DF-RHF gradient; absent, no gradient steps.
    pub gradient: Option<GradientTable>,
    /// The closed-shell DF-RHF Hessian; absent, no Hessian steps, which
    /// read the gradient's.
    pub hessian: Option<HessianTable>,
    /// The closed-shell DF-RHF cubic force constants; absent, no cubic
    /// steps, which read the Hessian's.
    pub cubic: Option<CubicTable>,
    /// The closed-shell DF-MP2 energy; absent, no MP2 steps.
    pub mp2: Option<Mp2Table>,
    /// The `overlap` step's files ([`StepTable`]).
    pub overlap: Option<StepTable>,
    /// The `core_hamiltonian` step's files ([`StepTable`]).
    pub core_hamiltonian: Option<StepTable>,
    /// The `orthogonalizer` step's files ([`StepTable`]).
    pub orthogonalizer: Option<StepTable>,
    /// The `metric` step's files ([`StepTable`]).
    pub metric: Option<StepTable>,
    /// The `one_electron_gradient` step's files ([`StepTable`]).
    pub one_electron_gradient: Option<StepTable>,
    /// The `df_gradient` step's files ([`StepTable`]).
    pub df_gradient: Option<StepTable>,
    /// The `one_electron_hessian` step's files ([`StepTable`]).
    pub one_electron_hessian: Option<StepTable>,
    /// The `hessian_shell` step's files ([`StepTable`]).
    pub hessian_shell: Option<StepTable>,
    /// The `df_hessian` step's files ([`StepTable`]).
    pub df_hessian: Option<StepTable>,
    /// The `hessian_response` step's files ([`StepTable`]).
    pub hessian_response: Option<StepTable>,
    /// The `mp2_pairs` step's files ([`StepTable`]).
    pub mp2_pairs: Option<StepTable>,
    /// The `mp2_density` step's files ([`StepTable`]).
    pub mp2_density: Option<StepTable>,
    /// The `mp2_lagrangian` step's files ([`StepTable`]).
    pub mp2_lagrangian: Option<StepTable>,
    /// The `mp2_response` step's files ([`StepTable`]).
    pub mp2_response: Option<StepTable>,
    /// The `mp2_df_gradient` step's files ([`StepTable`]).
    pub mp2_df_gradient: Option<StepTable>,
    /// The `mp2_gradient` step's files ([`StepTable`]): `gradient.npy` and
    /// `gradient.json`, written by default under `calculation =
    /// "mp2_gradient"`.
    pub mp2_gradient: Option<StepTable>,
    /// The `mp2_df_hessian` step's files ([`StepTable`]), under
    /// `calculation = "mp2_hessian"` (`docs/mp2_hessian.md`, "Steps").
    pub mp2_df_hessian: Option<StepTable>,
    /// The `mp2_hessian_amplitudes` step's files ([`StepTable`]), under
    /// `calculation = "mp2_hessian"`.
    pub mp2_hessian_amplitudes: Option<StepTable>,
    /// The `mp2_hessian_response` step's files ([`StepTable`]), under
    /// `calculation = "mp2_hessian"`.
    pub mp2_hessian_response: Option<StepTable>,
    /// The `mp2_hessian` step's files ([`StepTable`]): `hessian.npy` and
    /// `hessian.json`, written by default under `calculation =
    /// "mp2_hessian"`.
    pub mp2_hessian: Option<StepTable>,
    /// The `mo_store` step's files ([`StepTable`]): its three blocks,
    /// under the Hessians' calculations, where the store is planned when
    /// `[hessian] mo_store_product` or `explicit_orbital_hessian` is on,
    /// and refused where neither is; `df_gradient` then takes its A from
    /// the occupied block.
    pub mo_store: Option<StepTable>,
    /// The SCF density's multipole moments; absent, no `multipoles` step.
    pub multipoles: Option<MultipolesTable>,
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
    at: String,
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
/// | `"rhf"` | the chain to the SCF, and with `[stability]` its stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[stability]`, `[multipoles]` | `scf.json`, `orbitals.npy`, `orbital_energies.npy` (an open shell's also `fock.npy`); with `[stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"localization"` | the chain to the SCF, and the localization; with `[stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[localization]`, `[stability]`, `[multipoles]` | the SCF's, `localization.json`, `localized_orbitals.npy`; with `[stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"gradient"` | the chain to the SCF, and the gradient; with `[stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[gradient]`, `[stability]`, `[multipoles]` | the SCF's, `gradient.npy`, `gradient.json`; with `[stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"hessian"` | the chain to the SCF, the gradient, and the Hessian; with `[stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[gradient]`, `[hessian]`, `[stability]`, `[multipoles]` | the gradient's, `hessian.npy`, `hessian.json` (with `[hessian] moment_derivatives` of 2 or 3 its `quadrupole_derivative` and `octupole_derivative` too); with `[stability]`, `stability.json`; with `[multipoles]`, `multipoles.json` |
/// | `"cubic"` | `"hessian"`'s chain with `[hessian] first_order_fock` set, then `one_electron_cubic`, `df_cubic`, `cubic_response` and `cubic`; with `[stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `"hessian"`'s, and `[cubic]` | the Hessian's, `cubic.npy`, `cubic.json`; under `[cubic] terms` `cubic_e3.npy`, `cubic_e2.npy`, `cubic_e1.npy`, `cubic_e0.npy` |
/// | `"mp2"` | the chain to the SCF, then `mp2_pairs` and `mp2`; with `[stability]` the SCF's stability check; with `[multipoles]` its multipole moments | `[guess]`, `[eri]` (required), `[scf]`, `[mp2]`, `[stability]`, `[multipoles]` | the SCF's, `mp2.json`, `pair_energies.npy`; with `[stability]`, `stability.json`; with `[multipoles]`, `multipoles.json`, its `scf` record alone (no relaxed density) |
/// | `"mp2_gradient"` | the chain to the SCF, `mp2_pairs`, `mp2`, `mp2_density`, `mp2_lagrangian`, `mp2_response`, `mp2_df_gradient` and `mp2_gradient`; with `[stability]` the SCF's stability check; with `[multipoles]` its multipole moments and the MP2 relaxed density's | `[guess]`, `[eri]` (required), `[scf]`, `[mp2]`, `[gradient]` (its `terms`), `[stability]`, `[multipoles]` | the SCF's, `mp2.json`, `pair_energies.npy`, `gradient.npy`, `gradient.json`; with `[stability]`, `stability.json`; with `[multipoles]`, `multipoles.json`, its `scf` and `mp2` records |
/// | `"mp2_hessian"` | `"mp2_gradient"`'s chain, `hessian_shell`, `mo_store`, `hessian_response` with its whole stacks, `mp2_df_hessian`, `mp2_hessian_amplitudes`, `mp2_hessian_response` and `mp2_hessian`; with `[stability]` the SCF's stability check | `[guess]`, `[eri]` (required), `[scf]`, `[mp2]`, `[hessian]` (its `terms`, `tolerance`, `max_iterations`, `mo_store_product`, `explicit_orbital_hessian` and `one_electron_bytes`), `[stability]` | the gradient's, `hessian.npy`, `hessian.json`; with `[stability]`, `stability.json` |
///
/// Each also reads the table of every other step it plans, which holds
/// only that step's `load` and `write` ([`StepTable`]): the chain to the
/// SCF's `[overlap]`, `[core_hamiltonian]`, `[orthogonalizer]` and
/// `[metric]`, the gradient's `[one_electron_gradient]` and
/// `[df_gradient]`, the Hessian's `[one_electron_hessian]`,
/// `[df_hessian]`, `[hessian_response]`, `[hessian_shell]` and
/// `[mo_store]` (refused where nothing requests the store), and the MP2's `[mp2_pairs]`.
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
/// use fb_steps::{Calculation, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("calculation = \"rhf\"\n{base}"), Path::new(".")).unwrap();
/// assert_eq!(config.calculation, Some(Calculation::Rhf));
/// assert!(config.scf.is_some() && config.localization.is_none());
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
    /// gradient ([`GradientTable`]).
    Gradient,
    /// `"hessian"`: that gradient, then the analytic nuclear Hessian and
    /// its harmonic frequencies ([`HessianTable`]).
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
    /// constants, Cartesian and in the normal modes ([`CubicTable`],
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
                    "stability",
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
                    "localization",
                    "stability",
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
                    "stability",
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
                    "stability",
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
                    "cubic",
                    "stability",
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
                    "stability",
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
                    "stability",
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
                    "stability",
                ],
            ),
        }
    }
}

/// The optional tables, each one's row: adding one is a row here, beside
/// its fields in [`Config`] and [`Spans`]. Parsing locates each one set at
/// its line, refuses a table that is set and that `calculation` does not
/// read, then meets each one it reads and is absent as `absent` says;
/// setup calls each one's `check` in this order, the one place a table's
/// values are refused, so a calculation's open shell is refused by its
/// own table first: `[hessian]`'s before `[gradient]`'s. Every step has a
/// row, named as the step is.
const OPTIONAL_TABLES: [OptionalTable; 31] = [
    OptionalTable {
        name: "guess",
        load: |c| c.guess.as_ref().is_some_and(|t| t.load),
        write: |c| c.guess.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: None,
        span: |s| s.guess.as_ref().map(toml::Spanned::span),
        at: |c| c.guess.as_mut().map(|t| &mut t.at),
        absent: Absent::Allowed,
        check: |c, _| c.guess.as_ref().map_or(Ok(()), GuessTable::check),
    },
    OptionalTable {
        name: "eri",
        load: |c| c.eri.as_ref().is_some_and(|t| t.load),
        write: |c| c.eri.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("eri"),
        span: |s| s.eri.as_ref().map(toml::Spanned::span),
        at: |c| c.eri.as_mut().map(|t| &mut t.at),
        absent: Absent::Refused("whose aux_basis has no default"),
        check: |c, d| c.eri.as_ref().map_or(Ok(()), |t| t.check(d)),
    },
    OptionalTable {
        name: "scf",
        load: |c| c.scf.as_ref().is_some_and(|t| t.load),
        write: |c| c.scf.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("scf"),
        span: |s| s.scf.as_ref().map(toml::Spanned::span),
        at: |c| c.scf.as_mut().map(|t| &mut t.at),
        absent: Absent::Default(|c| c.scf = Some(ScfTable::default())),
        check: |c, d| c.scf.as_ref().map_or(Ok(()), |t| t.check(c, d)),
    },
    OptionalTable {
        name: "localization",
        load: |c| c.localization.as_ref().is_some_and(|t| t.load),
        write: |c| c.localization.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("localization"),
        span: |s| s.localization.as_ref().map(toml::Spanned::span),
        at: |c| c.localization.as_mut().map(|t| &mut t.at),
        absent: Absent::Default(|c| c.localization = Some(LocalizationTable::default())),
        check: |c, _| {
            c.localization
                .as_ref()
                .map_or(Ok(()), LocalizationTable::check)
        },
    },
    OptionalTable {
        name: "stability",
        load: |c| c.stability.as_ref().is_some_and(|t| t.load),
        write: |c| c.stability.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("stability"),
        span: |s| s.stability.as_ref().map(toml::Spanned::span),
        at: |c| c.stability.as_mut().map(|t| &mut t.at),
        absent: Absent::Allowed,
        check: |c, d| {
            c.stability
                .as_ref()
                .map_or(Ok(()), |t| t.check(&c.molecule, d))
        },
    },
    OptionalTable {
        name: "cubic",
        load: |c| c.cubic.as_ref().is_some_and(|t| t.load),
        write: |c| c.cubic.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("hessian"),
        span: |s| s.cubic.as_ref().map(toml::Spanned::span),
        at: |c| c.cubic.as_mut().map(|t| &mut t.at),
        absent: Absent::Default(|c| c.cubic = Some(CubicTable::default())),
        check: |c, d| c.cubic.as_ref().map_or(Ok(()), |t| t.check(c, d)),
    },
    OptionalTable {
        name: "hessian",
        load: |c| c.hessian.as_ref().is_some_and(|t| t.load),
        write: |c| c.hessian.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("hessian"),
        span: |s| s.hessian.as_ref().map(toml::Spanned::span),
        at: |c| c.hessian.as_mut().map(|t| &mut t.at),
        absent: Absent::Default(|c| c.hessian = Some(HessianTable::default())),
        check: |c, d| {
            c.hessian
                .as_ref()
                .map_or(Ok(()), |t| t.check(&c.molecule, d))
        },
    },
    OptionalTable {
        name: "gradient",
        load: |c| c.gradient.as_ref().is_some_and(|t| t.load),
        write: |c| c.gradient.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("gradient"),
        span: |s| s.gradient.as_ref().map(toml::Spanned::span),
        at: |c| c.gradient.as_mut().map(|t| &mut t.at),
        absent: Absent::Default(|c| c.gradient = Some(GradientTable::default())),
        check: |c, d| {
            c.gradient
                .as_ref()
                .map_or(Ok(()), |_| GradientTable::check(&c.molecule, d))
        },
    },
    OptionalTable {
        name: "mp2",
        load: |c| c.mp2.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("mp2"),
        span: |s| s.mp2.as_ref().map(toml::Spanned::span),
        at: |c| c.mp2.as_mut().map(|t| &mut t.at),
        absent: Absent::Default(|c| c.mp2 = Some(Mp2Table::default())),
        check: |c, d| c.mp2.as_ref().map_or(Ok(()), |t| t.check(c, d)),
    },
    OptionalTable {
        name: "overlap",
        load: |c| c.overlap.as_ref().is_some_and(|t| t.load),
        write: |c| c.overlap.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: None,
        span: |s| s.overlap.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "core_hamiltonian",
        load: |c| c.core_hamiltonian.as_ref().is_some_and(|t| t.load),
        write: |c| c.core_hamiltonian.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: None,
        span: |s| s.core_hamiltonian.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "orthogonalizer",
        load: |c| c.orthogonalizer.as_ref().is_some_and(|t| t.load),
        write: |c| c.orthogonalizer.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: None,
        span: |s| s.orthogonalizer.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "metric",
        load: |c| c.metric.as_ref().is_some_and(|t| t.load),
        write: |c| c.metric.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("eri"),
        span: |s| s.metric.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        // The conventional mode's `metric` holds nothing: no file to load
        // or write.
        check: |c, _| match (&c.eri, &c.metric) {
            (Some(eri), Some(metric))
                if eri.mode == EriMode::Conventional
                    && (metric.load || metric.write == Some(true)) =>
            {
                Err(Error::config(format!(
                    "{}: [metric] load or write beside [eri] mode = \"conventional\", whose \
                     metric holds nothing",
                    eri.at
                )))
            }
            _ => Ok(()),
        },
    },
    OptionalTable {
        name: "one_electron_gradient",
        load: |c| c.one_electron_gradient.as_ref().is_some_and(|t| t.load),
        write: |c| c.one_electron_gradient.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("gradient"),
        span: |s| s.one_electron_gradient.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "df_gradient",
        load: |c| c.df_gradient.as_ref().is_some_and(|t| t.load),
        write: |c| c.df_gradient.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("gradient"),
        span: |s| s.df_gradient.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "one_electron_hessian",
        load: |c| c.one_electron_hessian.as_ref().is_some_and(|t| t.load),
        write: |c| c.one_electron_hessian.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("hessian"),
        span: |s| s.one_electron_hessian.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "hessian_shell",
        load: |c| c.hessian_shell.as_ref().is_some_and(|t| t.load),
        write: |c| c.hessian_shell.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("hessian"),
        span: |s| s.hessian_shell.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "df_hessian",
        load: |c| c.df_hessian.as_ref().is_some_and(|t| t.load),
        write: |c| c.df_hessian.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("hessian"),
        span: |s| s.df_hessian.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "hessian_response",
        load: |c| c.hessian_response.as_ref().is_some_and(|t| t.load),
        write: |c| c.hessian_response.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("hessian"),
        span: |s| s.hessian_response.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_pairs",
        load: |c| c.mp2_pairs.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_pairs.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_pairs.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_density",
        load: |c| c.mp2_density.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_density.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_density.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_lagrangian",
        load: |c| c.mp2_lagrangian.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_lagrangian.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_lagrangian.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_response",
        load: |c| c.mp2_response.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_response.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_response.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_df_gradient",
        load: |c| c.mp2_df_gradient.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_df_gradient.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_df_gradient.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_gradient",
        load: |c| c.mp2_gradient.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_gradient.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_gradient.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        // The step's files are `[mp2_gradient]`'s: `[gradient]` gives the
        // calculation its `terms` alone.
        check: |c, _| match &c.gradient {
            Some(gradient)
                if c.calculation == Some(Calculation::Mp2Gradient)
                    && (gradient.load || gradient.write.is_some()) =>
            {
                Err(Error::config(format!(
                    "{}: [gradient] load or write beside calculation = \"mp2_gradient\", \
                     whose gradient's files are [mp2_gradient]'s",
                    gradient.at
                )))
            }
            _ => Ok(()),
        },
    },
    OptionalTable {
        name: "mo_store",
        load: |c| c.mo_store.as_ref().is_some_and(|t| t.load),
        write: |c| c.mo_store.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("hessian"),
        span: |s| s.mo_store.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        // The blocks are in the writing run's orbitals, whose signs another
        // SCF need not share: a reader that multiplies them into its own
        // orbitals' vectors (the explicit orbital Hessian) needs that SCF.
        check: |c, _| {
            if c.loads("mo_store") && !c.loads("scf") {
                return Err(Error::config(
                    "[mo_store] load = true beside an [scf] that does not load: the MO store \
                     is in the orbitals of the run that wrote it, whose signs another SCF need \
                     not share; load [scf] from the same run",
                ));
            }
            Ok(())
        },
    },
    OptionalTable {
        name: "multipoles",
        load: |c| c.multipoles.as_ref().is_some_and(|t| t.load),
        write: |c| c.multipoles.as_ref().and_then(|t| t.write),
        writes: true,
        planned_with: Some("multipoles"),
        span: |s| s.multipoles.as_ref().map(toml::Spanned::span),
        at: |c| c.multipoles.as_mut().map(|t| &mut t.at),
        absent: Absent::Allowed,
        check: |c, _| c.multipoles.as_ref().map_or(Ok(()), MultipolesTable::check),
    },
    OptionalTable {
        name: "mp2_df_hessian",
        load: |c| c.mp2_df_hessian.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_df_hessian.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_df_hessian.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_hessian_amplitudes",
        load: |c| c.mp2_hessian_amplitudes.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_hessian_amplitudes.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_hessian_amplitudes.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_hessian_response",
        load: |c| c.mp2_hessian_response.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_hessian_response.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_hessian_response.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        check: |_, _| Ok(()),
    },
    OptionalTable {
        name: "mp2_hessian",
        load: |c| c.mp2_hessian.as_ref().is_some_and(|t| t.load),
        write: |c| c.mp2_hessian.as_ref().and_then(|t| t.write),
        writes: false,
        planned_with: Some("mp2"),
        span: |s| s.mp2_hessian.as_ref().map(toml::Spanned::span),
        at: |_| None,
        absent: Absent::Allowed,
        // The step's files are `[mp2_hessian]`'s; `[hessian]` gives the
        // calculation the CPHF's keys and `terms`.
        check: |c, _| match &c.hessian {
            Some(hessian) if c.calculation == Some(Calculation::Mp2Hessian) => {
                if hessian.load || hessian.write.is_some() {
                    return Err(Error::config(format!(
                        "{}: [hessian] load or write beside calculation = \"mp2_hessian\", \
                         whose Hessian's files are [mp2_hessian]'s",
                        hessian.at
                    )));
                }
                if hessian.moment_derivatives != 1 {
                    return Err(Error::unsupported(format!(
                        "{}: [hessian] moment_derivatives = {} beside calculation = \
                         \"mp2_hessian\", which forms no moment's derivative past the dipole's",
                        hessian.at, hessian.moment_derivatives
                    )));
                }
                if hessian.cross_pair_threshold.is_some() {
                    return Err(Error::unsupported(format!(
                        "{}: [hessian] cross_pair_threshold beside calculation = \
                         \"mp2_hessian\", whose cross terms are over its separable density's \
                         partnered factors, every pair",
                        hessian.at
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        },
    },
];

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
    /// Nothing: the step reading it has its own meaning for none.
    Allowed,
    /// The table at its defaults, filled in.
    Default(fn(&mut Config)),
    /// A refusal, at `calculation`'s line, saying why.
    Refused(&'static str),
}

/// The lines of `calculation`, of `[molecule]`'s spin keys and of the
/// optional tables, read again with their spans.
#[derive(Deserialize)]
struct Spans {
    calculation: Option<toml::Spanned<toml::Value>>,
    molecule: toml::Spanned<MoleculeSpans>,
    guess: Option<toml::Spanned<toml::Value>>,
    eri: Option<toml::Spanned<toml::Value>>,
    scf: Option<toml::Spanned<toml::Value>>,
    localization: Option<toml::Spanned<toml::Value>>,
    stability: Option<toml::Spanned<toml::Value>>,
    gradient: Option<toml::Spanned<toml::Value>>,
    hessian: Option<toml::Spanned<toml::Value>>,
    cubic: Option<toml::Spanned<toml::Value>>,
    mp2: Option<toml::Spanned<toml::Value>>,
    overlap: Option<toml::Spanned<toml::Value>>,
    core_hamiltonian: Option<toml::Spanned<toml::Value>>,
    orthogonalizer: Option<toml::Spanned<toml::Value>>,
    metric: Option<toml::Spanned<toml::Value>>,
    one_electron_gradient: Option<toml::Spanned<toml::Value>>,
    df_gradient: Option<toml::Spanned<toml::Value>>,
    one_electron_hessian: Option<toml::Spanned<toml::Value>>,
    hessian_shell: Option<toml::Spanned<toml::Value>>,
    df_hessian: Option<toml::Spanned<toml::Value>>,
    hessian_response: Option<toml::Spanned<toml::Value>>,
    mp2_pairs: Option<toml::Spanned<toml::Value>>,
    mp2_density: Option<toml::Spanned<toml::Value>>,
    mp2_lagrangian: Option<toml::Spanned<toml::Value>>,
    mp2_response: Option<toml::Spanned<toml::Value>>,
    mp2_df_gradient: Option<toml::Spanned<toml::Value>>,
    mp2_gradient: Option<toml::Spanned<toml::Value>>,
    mo_store: Option<toml::Spanned<toml::Value>>,
    multipoles: Option<toml::Spanned<toml::Value>>,
    mp2_df_hessian: Option<toml::Spanned<toml::Value>>,
    mp2_hessian_amplitudes: Option<toml::Spanned<toml::Value>>,
    mp2_hessian_response: Option<toml::Spanned<toml::Value>>,
    mp2_hessian: Option<toml::Spanned<toml::Value>>,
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

/// `[guess]`: the SCF's starting density, the SAD density when the
/// table or its `type` is absent, the density of an earlier run's SCF
/// orbitals under `type = "orbitals"`, or the density a previous run wrote, its
/// `guess.npy` read from `input` under `load` (`docs/step_files.md`, "The
/// guess's paths"). An external density is loaded the same way, a float64
/// `.npy` named `guess.npy`, `n_ao × n_ao` in the basis's spherical AO
/// order; only its shape is checked (setup's refusals of a load).
///
/// Setup refuses `load = true` beside a spelled `type`, `InvalidConfig`
/// at the table's line (`<file>:<line>: [guess] load = true beside type
/// ...`): a loaded guess is read, not built. The `from` key of old is
/// gone, refused as any unknown key is.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [guess]\nload = true\n";
/// let guess = Config::parse(text, Path::new("/data")).unwrap().guess.unwrap();
/// assert!(guess.load && guess.r#type.is_none());
/// let from = text.replace("load = true", "from = \"run/d.npy\"");
/// assert!(Config::parse(&from, Path::new("/data")).is_err());
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuessTable {
    /// The guess built: `"sad"`, the superposition of atomic densities
    /// from the compiled-in stamps (or computed, for a basis that carries
    /// none), or `"orbitals"`, the density of `input`'s `orbitals.npy`, an
    /// earlier run's SCF orbitals, at this config's occupations. Absent,
    /// `"sad"`; refused beside `load = true`.
    pub r#type: Option<GuessType>,
    /// Whether the `guess` step reads `guess.npy` from the run's input
    /// instead of building its density. Default false.
    #[serde(default)]
    pub load: bool,
    /// Whether the `guess` step writes `guess.npy` at its end; absent, the
    /// step's default, true under `calculation = "guess"`, else false
    /// ([`Config::writes`]). When it writes, the guess keeps a host copy
    /// of its density.
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`.
    #[serde(skip)]
    at: String,
}

/// `[guess] type`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuessType {
    /// `"sad"`: the superposition of atomic densities.
    #[default]
    Sad,
    /// `"orbitals"`: D formed on gpu0 by the SCF's own routine from
    /// `input`'s `orbitals.npy`, C's first `n_alpha` and `n_beta` columns
    /// at this config's occupations (`docs/step_files.md`, "The guess's
    /// paths"). Setup refuses it with no `input`, and with `orbitals.npy`
    /// missing or not `n_ao × n_ao`.
    Orbitals,
}

impl GuessTable {
    /// Refuse `load = true` beside a spelled `type`.
    fn check(&self) -> Result<()> {
        if self.load && self.r#type.is_some() {
            return Err(Error::config(format!(
                "{}: [guess] load = true beside type: a loaded guess is read from guess.npy, \
                 not built",
                self.at
            )));
        }
        Ok(())
    }
}

/// `[eri] aux_basis`'s one value that is neither a name nor a path: the
/// aux basis generated from the orbital one ([`EriTable::aux_basis`]).
const ACCD: &str = "acCD";

/// The acCD aux basis of `molecule`'s elements from their `orbital` shells
/// ([`EriTable::aux_basis`]): each element through
/// [`fb_stamps::accd::contracted_shells`] at its defaults, its size logged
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

/// `[eri]`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EriTable {
    /// Which two-electron integrals the `eri` step builds
    /// (`docs/conventional_eri.md`, "Config"): absent, [`EriMode::Df`].
    #[serde(default)]
    pub mode: EriMode,
    /// The aux basis: `"acCD"`, that spelling alone, generated from the
    /// orbital basis in hand, compiled in or read from a path, for each
    /// element of the molecule; else a compiled-in name
    /// ([`fb_io::basis::is_builtin_aux_basis`]), passed on unchanged; else a
    /// BSE JSON path, relative to the config's directory. `"acCD"` is
    /// [`fb_stamps::accd::contracted_shells`] at its defaults, the generator
    /// of the compiled-in `*-acCD-6-6` sets, so a carried orbital set's is
    /// that set, shell for shell; each element's shells and functions are
    /// logged at `info`, and its l capped at
    /// [`fb_stamps::accd::MAX_L`], each element the cap binds on logged too.
    /// A file named `acCD` is reached as `./acCD`. Required by
    /// [`EriMode::Df`], which has no default for it, and refused beside
    /// [`EriMode::Conventional`], which fits nothing.
    pub aux_basis: Option<String>,
    /// Each GPU's ERI buffer and resident rows of B, bytes: the step limit
    /// the pair and aux batch widths are chosen within, and what it leaves
    /// beside them keeps that many rows of the GPU's share of B on it, up
    /// to all of them, which a J/K pass then reads with no host copy and
    /// no upload. Held for the calculation: later steps on the GPU do not
    /// get it. Under [`EriStep::least_mem_per_gpu`], the plan is refused.
    /// Absent, the batch widths are chosen within [`DEFAULT_MEM_PER_GPU`]
    /// and the GPU keeps every row of its share its device cap leaves once
    /// every step is budgeted (the budget table's `remainder` row), which
    /// refuses no plan.
    ///
    /// [`DEFAULT_MEM_PER_GPU`]: crate::DEFAULT_MEM_PER_GPU
    /// [`EriStep::least_mem_per_gpu`]: crate::EriStep::least_mem_per_gpu
    pub mem_per_gpu: Option<u64>,
    /// The depth of the build's ring and of a J/K pass's: 2, or 1.
    #[serde(default = "default_ring")]
    pub ring: usize,
    /// The Schwarz screen's threshold: a shell pair whose bound, the sum of
    /// its records' dressed Schwarz bounds, is under it is skipped in B's
    /// build, its columns left zero. At least 0, and 0 screens nothing.
    /// Default 1e-12.
    #[serde(default = "default_schwarz_threshold")]
    pub schwarz_threshold: f64,
    /// Whether the step keeps an fp32 copy of B for the calculation, beside
    /// B, for an fp32 J/K pass to read: each element B's cast to `f32` on the
    /// GPU in the build, once. Its rows are resident where B's are, so a
    /// resident row costs 12 bytes an element of the device instead of 8,
    /// and B's host copy is 1.5 times as large; `mem_per_gpu` and the
    /// device cap hold fewer rows. With it the SCF's first turns build J
    /// and K by the fp32 pass, until `[scf] fp32_until` or `[scf]
    /// max_fp32_iterations`, and the early sweeps of the DF-MP2 Z-vector
    /// and of the DF-RHF Hessian's CPHF on its fitted passes, which finish
    /// in fp64 from a restart. In the conventional mode it is an fp32 copy
    /// of each slab, `G` and, with an open shell, `X`, kept the same way:
    /// each streamed row cast as it lands, each resident one on the GPU.
    /// Default false: no copy, the plan as without the key, and an fp64
    /// SCF.
    #[serde(default)]
    pub fp32_copy: bool,
    /// Whether the `eri` step reads `b.npy` from the run's input instead
    /// of building B. Default false. With it, or with `write`, B's slab
    /// on the host is whole, charged all of B ([`EriManager`]'s "The
    /// whole slab").
    ///
    /// [`EriManager`]: crate::EriManager
    #[serde(default)]
    pub load: bool,
    /// Whether the `eri` step writes `b.npy` at its end; absent, the
    /// step's default, false ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl EriTable {
    /// Refuse an `aux_basis` beside [`EriMode::Conventional`] and none
    /// beside [`EriMode::Df`]; a ring of neither 1 nor 2, a threshold that
    /// is not a finite number at least 0; and in the density-fitted mode a
    /// `mem_per_gpu`, or unset its default, under
    /// [`EriStep::least_mem_per_gpu`] at `dims` (the conventional manager
    /// refuses its own least when the budget makes it).
    ///
    /// [`EriStep::least_mem_per_gpu`]: crate::EriStep::least_mem_per_gpu
    fn check(&self, dims: &Dims) -> Result<()> {
        let at = &self.at;
        match (self.mode, &self.aux_basis) {
            (EriMode::Conventional, Some(aux)) => {
                return Err(Error::config(format!(
                    "{at}: [eri] aux_basis = \"{aux}\" beside mode = \"conventional\", which \
                     fits nothing"
                )));
            }
            (EriMode::Df, None) => {
                return Err(Error::config(format!(
                    "{at}: [eri] has no aux_basis, which the density-fitted mode needs and has \
                     no default for"
                )));
            }
            _ => {}
        }
        let depth = self.ring;
        if !(1..=2).contains(&depth) {
            return Err(Error::config(format!(
                "{at}: [eri] ring = {depth}, which is neither 1 nor 2"
            )));
        }
        let threshold = self.schwarz_threshold;
        if !(threshold >= 0.0 && threshold.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [eri] schwarz_threshold = {threshold}, which is not a finite number at \
                 least 0"
            )));
        }
        let limit = self.mem_per_gpu.unwrap_or(crate::DEFAULT_MEM_PER_GPU);
        let needs = crate::EriStep::least_mem_per_gpu(dims, depth);
        if self.mode == EriMode::Df && needs > limit {
            return Err(Error::config(format!(
                "{at}: [eri] mem_per_gpu = {limit} holds no batch: the ring at a width of one \
                 pair and a J/K pass at one aux row need {needs} bytes"
            )));
        }
        Ok(())
    }
}

/// `[eri] mode`: which two-electron integrals the `eri` step builds, and
/// so which manager the SCF's J/K passes go through
/// ([`Eri`](crate::Eri)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EriMode {
    /// `"df"`: the density-fitted B over `[eri] aux_basis`
    /// ([`EriManager`](crate::EriManager)).
    #[default]
    Df,
    /// `"conventional"`: the full four-index ERI, stored once as its slabs
    /// over AO pairs ([`ConventionalManager`](crate::ConventionalManager)),
    /// with no aux basis and no fitted derivatives: the gradient and the
    /// Hessian refuse it at planning.
    Conventional,
}

/// `[eri] ring`'s default.
fn default_ring() -> usize {
    2
}

/// `[eri] schwarz_threshold`'s default.
fn default_schwarz_threshold() -> f64 {
    1e-12
}

/// `[scf]`: every key at its default when absent.
///
/// ```
/// use std::path::Path;
/// use fb_orbital_opt::gdm::Algorithm;
/// use fb_scf::Accelerator;
/// use fb_steps::Config;
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[scf]\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().scf.unwrap();
/// assert_eq!((scf.max_iterations, scf.diis_history), (100, 8));
/// assert_eq!((scf.fp32_until, scf.max_fp32_iterations), (1e-3, 20));
/// assert_eq!(scf.accelerator, Accelerator::Cdiis);
/// assert_eq!((scf.cdiis_below, scf.ediis_above), (1e-5, 1.0));
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [scf]\naccelerator = \"ediis+cdiis\"\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().scf.unwrap();
/// assert_eq!(scf.accelerator, Accelerator::EdiisCdiis);
/// assert_eq!(scf.algorithm, Algorithm::Diis);
/// assert_eq!((scf.switch_below, scf.max_diis_iterations), (1e-2, 50));
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [scf]\nalgorithm = \"diis+gdm\"\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().scf.unwrap();
/// assert_eq!(scf.algorithm, Algorithm::DiisGdm);
/// assert!(!scf.follow_instability);
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [scf]\nalgorithm = \"diis+trah\"\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().scf.unwrap();
/// assert!(scf.algorithm.trah() && scf.algorithm.minimises());
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ScfTable {
    /// The most Fock builds, at least 1; past them the step fails with
    /// `MaxIterationsExceeded`. Default 100.
    pub max_iterations: usize,
    /// `|ΔE|` between two builds under which the energy has converged,
    /// hartree, positive. Default 1e-10.
    pub energy_tolerance: f64,
    /// `‖Xᵀ (F D S - S D F) X‖_F` under which the density has converged,
    /// positive. Default 1e-7.
    pub commutator_tolerance: f64,
    /// The DIIS subspace's size, 1 to 64 pairs, to 16 with
    /// `accelerator = "ediis+cdiis"`. Default 8.
    pub diis_history: usize,
    /// Which solves extrapolate the Fock matrix over the one history
    /// ([`Accelerator`]): `"cdiis"`, Pulay's, the default, or
    /// `"ediis+cdiis"`, EDIIS blended with it by the residual's norm.
    pub accelerator: Accelerator,
    /// With `accelerator = "ediis+cdiis"`, the residual `‖e‖` (Frobenius,
    /// as `commutator_tolerance`) under which the coefficients are CDIIS's
    /// alone. Positive and at most `ediis_above`. Default 1e-5, chosen
    /// with `ediis_above` by `tools/scf_hard_cases.py`'s sweep over the
    /// hard cases (`docs/programming_model.md`, "The MainBus and its
    /// steps").
    pub cdiis_below: f64,
    /// With `accelerator = "ediis+cdiis"`, the residual `‖e‖` above which
    /// the coefficients are EDIIS's alone; between the two they are
    /// `w c^E + (1 − w) c^C` at `w = ‖e‖ / ediis_above`. Default 1, ten
    /// times Garza and Scuseria's max-element 1e-1, which the Frobenius
    /// norm the blend reads exceeds by up to `n_ao`; by the same sweep.
    pub ediis_above: f64,
    /// What moves the orbitals between Fock builds ([`Algorithm`]):
    /// `"diis"`, the Roothaan step on the DIIS extrapolation, the default;
    /// `"gdm"`, geometric direct minimisation after the guess's Roothaan
    /// step; or `"diis+gdm"`, DIIS until `switch_below` or
    /// `max_diis_iterations`, then GDM, never back; `"trah"` and
    /// `"diis+trah"` likewise with the trust-region augmented Hessian
    /// (`fb_scf`'s crate doc, "`[scf] algorithm`") in GDM's place, which
    /// records its macro-iterations in `scf.json`. `accelerator` picks
    /// the DIIS phase's flavour. GDM's and TRAH's turns are fp64, so setup
    /// refuses `"gdm"` and `"trah"` beside `[eri] fp32_copy`, and the
    /// `"diis+"` forms end the fp32 passes at their switch; they are the
    /// closed shell's, refused at a multiplicity above 1, and TRAH applies
    /// the orbital Hessian through the fitted ERI, refused beside `[eri]
    /// mode = "conventional"`, each `Unsupported`.
    pub algorithm: Algorithm,
    /// With `algorithm = "diis+gdm"` or `"diis+trah"`, the residual `‖e‖`
    /// (Frobenius, as `commutator_tolerance`) under which the DIIS phase
    /// ends: the first
    /// turn under it is the last DIIS turn. Positive. Default 1e-2.
    pub switch_below: f64,
    /// With `algorithm = "diis+gdm"` or `"diis+trah"`, the most DIIS turns
    /// before GDM or TRAH, whatever the residual. At least 1. Default 50.
    pub max_diis_iterations: usize,
    /// Follow an RHF → RHF internal instability to the lower solution
    /// (`fb_scf`'s crate doc, "`[scf] follow_instability`"). Default
    /// false, the loop unchanged. With it, the converged loop finds the
    /// orbital Hessian's lowest eigenvalue by the stability check's
    /// Davidson at one root, `[stability]`'s `tolerance` and
    /// `max_iterations` (their defaults with no table); one below
    /// `−tolerance` is followed: the orbitals rotated along its
    /// eigenvector by GDM's rotation and line search, and the loop resumed
    /// from them by GDM, its history reset, whatever `algorithm` (an
    /// energy descent, which cannot climb back to the saddle point as DIIS
    /// can), at most `fb_orbital_opt::follow::MAX_FOLLOWS` times, until a follow does not
    /// lower the energy. Each follow is logged and kept in `scf.json`'s `follows`.
    /// The closed shell's, through the fitted ERI: refused `Unsupported` at
    /// a multiplicity above 1 and beside `[eri] mode = "conventional"`.
    pub follow_instability: bool,
    /// With `[eri] fp32_copy`, the DIIS error `‖e‖` under which the loop
    /// leaves its fp32 J/K passes: the turns before it build J and K by
    /// the fp32 pass, and the first turn whose residual is under the bar,
    /// or the `max_fp32_iterations`-th fp32 turn if it comes first, resets
    /// the DIIS subspace and runs fp64 passes to convergence, so the
    /// converged orbitals, density and energy are the fp64 loop's. Without
    /// `[eri] fp32_copy` the key is read and moves nothing. Positive.
    /// Default 1e-3, three to five times the fp32 pass's floor in the
    /// residual (`docs/programming_model.md`, "The MainBus and its steps").
    pub fp32_until: f64,
    /// With `[eri] fp32_copy`, the most fp32 turns: the loop leaves its
    /// fp32 J/K passes after this many though its residual is not under
    /// `fp32_until`, as it never is with the bar under the fp32 pass's
    /// floor. Without `[eri] fp32_copy` the key is read and moves nothing.
    /// At least 1, and may exceed `max_iterations`. Default 20, twice the
    /// turns gly10 takes to reach the default bar: an fp32 turn costs
    /// about an eighth of an fp64 one, so a late switch costs little and
    /// an early one forgoes cheap turns (`docs/programming_model.md`, "The
    /// MainBus and its steps").
    pub max_fp32_iterations: usize,
    /// Whether the `scf` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `scf` step writes its files at its end, `scf.json`, `orbitals.npy`, `orbital_energies.npy` and, for an open
    /// shell, `fock.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl Default for ScfTable {
    fn default() -> Self {
        ScfTable {
            max_iterations: 100,
            energy_tolerance: 1e-10,
            commutator_tolerance: 1e-7,
            diis_history: 8,
            accelerator: Accelerator::Cdiis,
            cdiis_below: 1e-5,
            ediis_above: 1.0,
            algorithm: Algorithm::Diis,
            switch_below: 1e-2,
            max_diis_iterations: 50,
            follow_instability: false,
            fp32_until: 1e-3,
            max_fp32_iterations: 20,
            load: false,
            write: None,
            at: String::new(),
        }
    }
}

impl ScfTable {
    /// Refuse a value out of range, `InvalidConfig` naming the key, and GDM
    /// or TRAH beside `[eri] fp32_copy` or at an open shell (`dims`), and
    /// TRAH and `follow_instability` at an open shell or beside `[eri]
    /// mode = "conventional"`, `Unsupported` naming the key and, for the
    /// spin, `[molecule]`'s line.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        let at = &self.at;
        if self.follow_instability && dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [scf] follow_instability follows the closed \
                 shell's RHF → RHF instability",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        if self.follow_instability && config.conventional() {
            return Err(Error::unsupported(format!(
                "{at}: [scf] follow_instability applies the orbital Hessian through the fitted \
                 ERI, which [eri] mode = \"conventional\" has not"
            )));
        }
        let name = match self.algorithm {
            Algorithm::Diis => "diis",
            Algorithm::Gdm => "gdm",
            Algorithm::DiisGdm => "diis+gdm",
            Algorithm::Trah => "trah",
            Algorithm::DiisTrah => "diis+trah",
        };
        if self.algorithm.trah() && config.conventional() {
            return Err(Error::unsupported(format!(
                "{at}: [scf] algorithm = \"{name}\" applies the orbital Hessian through the \
                 fitted ERI, which [eri] mode = \"conventional\" has not"
            )));
        }
        if self.algorithm.minimises() && dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [scf] algorithm = \"{name}\" is the closed \
                 shell's",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        let fp32 = config.eri.as_ref().is_some_and(|e| e.fp32_copy);
        if matches!(self.algorithm, Algorithm::Gdm | Algorithm::Trah) && fp32 {
            return Err(Error::unsupported(format!(
                "{at}: [scf] algorithm = \"{name}\" beside [eri] fp32_copy: its turns are \
                 fp64, and \"diis+{name}\" ends the fp32 passes at its switch"
            )));
        }
        if !(self.switch_below > 0.0 && self.switch_below.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [scf] switch_below = {}, which is not a positive number",
                self.switch_below
            )));
        }
        if self.max_diis_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [scf] max_diis_iterations is at least 1"
            )));
        }
        if self.accelerator == Accelerator::EdiisCdiis && self.diis_history > EDIIS_HISTORY_MAX {
            return Err(Error::config(format!(
                "{at}: [scf] diis_history is {}, past {EDIIS_HISTORY_MAX}, the most \
                 accelerator = \"ediis+cdiis\" solves over",
                self.diis_history
            )));
        }
        if !(self.cdiis_below > 0.0
            && self.cdiis_below.is_finite()
            && self.ediis_above.is_finite()
            && self.cdiis_below <= self.ediis_above)
        {
            return Err(Error::config(format!(
                "{at}: [scf] cdiis_below = {} and ediis_above = {}: positive, finite and \
                 ordered",
                self.cdiis_below, self.ediis_above
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [scf] max_iterations is at least 1"
            )));
        }
        if !(self.energy_tolerance > 0.0 && self.commutator_tolerance > 0.0) {
            return Err(Error::config(format!(
                "{at}: [scf] energy_tolerance and commutator_tolerance are positive"
            )));
        }
        if !(self.fp32_until > 0.0 && self.fp32_until.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [scf] fp32_until = {}, which is not a positive number",
                self.fp32_until
            )));
        }
        if self.max_fp32_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [scf] max_fp32_iterations is at least 1"
            )));
        }
        if !(1..=DIIS_HISTORY_MAX).contains(&self.diis_history) {
            return Err(Error::config(format!(
                "{at}: [scf] diis_history is {}, outside 1..={DIIS_HISTORY_MAX}",
                self.diis_history
            )));
        }
        Ok(())
    }
}

/// `[localization]`: Pipek-Mezey localization of the SCF's occupied
/// orbitals, every key at its default when absent.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, LocalizationMode};
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [localization]\nexponent = 4\n";
/// let table = Config::parse(text, Path::new(".")).unwrap().localization.unwrap();
/// assert_eq!((table.mode, table.exponent, table.max_sweeps), (LocalizationMode::PipekMezey, 4, 64));
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LocalizationTable {
    /// The localization: `"pipek_mezey"`, the default, over Mulliken
    /// populations; `"ibo"` is read and refused `Unsupported` at setup.
    pub mode: LocalizationMode,
    /// The power `p` of `L_p = Σ_i Σ_A (Q^A_ii)^p`: 2, Pipek and Mezey's,
    /// or 4, Knizia's IBO exponent. Default 2.
    pub exponent: i32,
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
    /// Whether the `localization` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `localization` step writes its files at its end, `localization.json` and `localized_orbitals.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl Default for LocalizationTable {
    fn default() -> Self {
        LocalizationTable {
            mode: LocalizationMode::PipekMezey,
            exponent: 2,
            max_sweeps: 64,
            functional_tolerance: 1e-10,
            rotation_gain_threshold: 1e-14,
            load: false,
            write: None,
            at: String::new(),
        }
    }
}

impl LocalizationTable {
    /// Refuse a value out of range: `Unsupported` for `mode = "ibo"`;
    /// `InvalidConfig`, naming the key, for an exponent other than 2 or 4,
    /// a `max_sweeps` of 0, or a tolerance that is negative or NaN.
    fn check(&self) -> Result<()> {
        let at = &self.at;
        if self.mode == LocalizationMode::Ibo {
            return Err(Error::unsupported(format!(
                "{at}: [localization] mode = \"ibo\": IBO needs the intrinsic atomic orbitals, \
                 not ported; \"pipek_mezey\" is the mode there is"
            )));
        }
        if self.exponent != 2 && self.exponent != 4 {
            return Err(Error::config(format!(
                "{at}: [localization] exponent is {}, not 2 or 4",
                self.exponent
            )));
        }
        if self.max_sweeps == 0 {
            return Err(Error::config(format!(
                "{at}: [localization] max_sweeps is at least 1"
            )));
        }
        let refused = |t: f64| t.is_nan() || t < 0.0;
        if refused(self.functional_tolerance) || refused(self.rotation_gain_threshold) {
            return Err(Error::config(format!(
                "{at}: [localization] functional_tolerance and rotation_gain_threshold are \
                 non-negative"
            )));
        }
        Ok(())
    }
}

/// `[stability]`: the RHF solution's stability check after the SCF, the
/// lowest eigenvalues of the real singlet orbital Hessian (RHF → RHF), the
/// triplet one (RHF → UHF), or both, at the converged orbitals
/// ([`StabilityStep`](crate::StabilityStep)), every key at its default
/// when absent. Its presence plans the `stability` step, beside no
/// `calculation` or `calculation = "rhf"`, `"localization"`, `"gradient"`
/// or `"hessian"`. Setup refuses an open shell, `Unsupported` at the line
/// of `[molecule]`'s spin: the ROHF and UHF checks need the open-shell
/// orbital Hessian, which is not built. A key out of range is
/// `InvalidConfig`, naming it.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, StabilityKind};
///
/// let base = "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(config.stability.is_none());
/// let config = Config::parse(&format!("{base}[stability]\nroots = 5\n"), Path::new(".")).unwrap();
/// let table = config.stability.unwrap();
/// assert_eq!((table.roots, table.tolerance, table.max_iterations), (5, 1e-5, 100));
/// assert_eq!(table.kind, StabilityKind::Singlet);
/// let gradient = base.replace("\"rhf\"", "\"gradient\"") + "[stability]\nkind = \"both\"\n";
/// let config = Config::parse(&gradient, Path::new(".")).unwrap();
/// assert_eq!(config.stability.unwrap().kind, StabilityKind::Both);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct StabilityTable {
    /// Which Hessian the check diagonalizes ([`StabilityKind`]). Default
    /// `"singlet"`, RHF → RHF.
    pub kind: StabilityKind,
    /// The lowest eigenvalues found, each kind's, at least 1 and at most the rotations
    /// `n_vir n_occ`. Default 1: the verdict rests on the lowest alone.
    pub roots: usize,
    /// The Davidson's absolute tolerance on each eigenpair's residual
    /// norm `‖M x − λ x‖`, and the stability bar: the solution is stable
    /// when the lowest eigenvalue is above `−tolerance`, and unstable at
    /// once when a Ritz value is under it (an upper bound on the lowest
    /// eigenvalue). Positive. Default
    /// 1e-5, so each eigenvalue is within `1e-10 / gap` hartree.
    pub tolerance: f64,
    /// The most Davidson iterations, at least 1; a pair still above the
    /// tolerance after them fails the run with `MaxIterationsExceeded`,
    /// naming the step. Default 100.
    pub max_iterations: usize,
    /// Whether the `stability` step reads its file from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `stability` step writes `stability.json` at its end;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl Default for StabilityTable {
    fn default() -> Self {
        StabilityTable {
            kind: StabilityKind::Singlet,
            roots: 1,
            tolerance: 1e-5,
            max_iterations: 100,
            load: false,
            write: None,
            at: String::new(),
        }
    }
}

impl StabilityTable {
    /// Refuse an open shell, `Unsupported` at `[molecule]`'s spin line;
    /// `roots` of 0 or past the rotations `n_vir n_occ`, a tolerance that
    /// is not a positive finite number and a `max_iterations` of 0,
    /// `InvalidConfig` naming the key.
    fn check(&self, molecule: &MoleculeTable, dims: &Dims) -> Result<()> {
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [stability] checks the closed shell's RHF; the \
                 ROHF and UHF checks need the open-shell orbital Hessian, not built",
                molecule.at, molecule.multiplicity
            )));
        }
        let at = &self.at;
        let rotations = dims.n_ao.saturating_sub(dims.n_beta) * dims.n_beta;
        if self.roots == 0 || self.roots > rotations {
            return Err(Error::config(format!(
                "{at}: [stability] roots = {}, not between 1 and the {rotations} rotations \
                 n_vir n_occ",
                self.roots
            )));
        }
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [stability] tolerance = {}, which is not a positive finite number",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [stability] max_iterations is at least 1"
            )));
        }
        Ok(())
    }
}

/// `[stability] kind`: which real orbital Hessian of the RHF solution the
/// check diagonalizes, at the same `roots`, `tolerance` and
/// `max_iterations` (`fb_scf::OrbitalHessian`, its singlet product and
/// its triplet mode). Another value is refused `InvalidConfig` at the key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StabilityKind {
    /// `"singlet"`: RHF → RHF, `A + B`.
    #[default]
    Singlet,
    /// `"triplet"`: RHF → UHF, the triplet `A + B`, with no Coulomb term.
    Triplet,
    /// `"both"`: the singlet's, then the triplet's.
    Both,
}

/// `[multipoles]`: the multipole moments of the SCF's total density
/// through `max_order` about a fixed `origin`
/// ([`MultipolesStep`](crate::MultipolesStep)), every key at its default
/// when absent. Its presence plans the `multipoles` step, beside no
/// `calculation` or any that runs the SCF: `"rhf"`, `"localization"`,
/// `"gradient"`, `"hessian"`, `"mp2"` and `"mp2_gradient"`; beside
/// `"overlap"` or `"guess"` it is refused at its line, as any table a
/// calculation does not read. Setup refuses a `max_order` outside 1 to
/// [`MAX_ORDER`](fb_integrals_host::r_moment::MAX_ORDER) and an origin
/// that is not finite, `InvalidConfig` naming the key.
///
/// ```
/// use std::path::Path;
/// use fb_core_gpu::budget::Backing;
/// use fb_steps::{Config, MainBus};
///
/// let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let base = "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("{base}[multipoles]\n"), dir).unwrap();
/// let table = config.multipoles.unwrap();
/// assert_eq!((table.origin, table.max_order), ([0.0; 3], 3));
/// let overlap = "calculation = \"overlap\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///                [basis]\nname = \"cc-pvdz\"\n[multipoles]\n";
/// let error = Config::parse(overlap, dir).unwrap_err();
/// assert!(error.message.starts_with("config:6: [multipoles] is set"), "{}", error.message);
/// let fourth = Config::parse(&format!("{base}[multipoles]\nmax_order = 4\n"), dir).unwrap();
/// let error = MainBus::setup(fourth, Backing::Dry).err().unwrap();
/// assert!(error.message.contains("[multipoles] max_order = 4"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct MultipolesTable {
    /// The origin O the moments are taken about, `[x, y, z]` in bohr, in
    /// the frame of `[molecule] xyz`. Default `[0, 0, 0]`. The moments
    /// past the first nonzero order depend on it.
    pub origin: [f64; 3],
    /// The highest order written: 1 the dipole, 2 the quadrupole too, 3
    /// the octupole too. Default 3.
    pub max_order: usize,
    /// Whether the `multipoles` step reads its file from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `multipoles` step writes `multipoles.json` at its end;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl Default for MultipolesTable {
    fn default() -> Self {
        MultipolesTable {
            origin: [0.0; 3],
            max_order: fb_integrals_host::r_moment::MAX_ORDER,
            load: false,
            write: None,
            at: String::new(),
        }
    }
}

impl MultipolesTable {
    /// Refuse a `max_order` outside 1 to the integrals' highest and an
    /// origin with a component that is not finite, `InvalidConfig` naming
    /// the key.
    fn check(&self) -> Result<()> {
        let most = fb_integrals_host::r_moment::MAX_ORDER;
        if !(1..=most).contains(&self.max_order) {
            return Err(Error::config(format!(
                "{}: [multipoles] max_order = {}, not between 1 (the dipole) and {most} (the \
                 octupole)",
                self.at, self.max_order
            )));
        }
        if !self.origin.iter().all(|x| x.is_finite()) {
            return Err(Error::config(format!(
                "{}: [multipoles] origin = {:?}, which is not finite",
                self.at, self.origin
            )));
        }
        Ok(())
    }
}

/// `[localization] mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalizationMode {
    /// `"pipek_mezey"`: Pipek-Mezey over Mulliken populations.
    #[default]
    PipekMezey,
    /// `"ibo"`: intrinsic bond orbitals. Not ported, refused.
    Ibo,
}

/// `[gradient]`: the analytic nuclear gradient of the closed-shell
/// DF-RHF, every key at its default when absent (`docs/gradient.md`,
/// "Config"). Setup refuses an open shell, `Unsupported` at the line of
/// `[molecule]`'s spin: the gradient is the closed shell's. An unknown key
/// is refused as parsing refuses one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "calculation = \"gradient\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(!config.gradient.unwrap().terms && config.scf.is_some());
/// let text = format!("{base}[gradient]\nterms = true\n");
/// assert!(Config::parse(&text, Path::new(".")).unwrap().gradient.unwrap().terms);
/// let error = Config::parse(&format!("{base}[gradient]\nfused = true\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:9: unknown field `fused`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GradientTable {
    /// The terms apart: the gradient pass split into its Coulomb and
    /// exchange parts, and `gradient.json` holding each of the six terms
    /// beside their sum. Default false: one fused pass, the sum alone.
    pub terms: bool,
    /// Whether the `gradient` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `gradient` step writes its files at its end, `gradient.json` and `gradient.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl GradientTable {
    /// Refuse an open shell, `Unsupported` at `[molecule]`'s spin line.
    fn check(molecule: &MoleculeTable, dims: &Dims) -> Result<()> {
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: calculation = \"gradient\" is the \
                 closed-shell DF-RHF gradient",
                molecule.at, molecule.multiplicity
            )));
        }
        Ok(())
    }
}

/// `[hessian]`: the analytic nuclear Hessian of the closed-shell DF-RHF,
/// every key at its default when absent (`docs/hessian.md`, "Config").
/// `calculation = "hessian"` reads it beside `[gradient]`, whose keys keep
/// their defaults but for `terms`, which `[hessian] terms` turns on. The
/// `hessian_response` step reads the CPHF's two keys. Setup refuses an
/// open shell, `Unsupported` at the line of `[molecule]`'s spin, and a key
/// out of range, `InvalidConfig` naming it; an unknown key is refused as
/// parsing refuses one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "calculation = \"hessian\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let table = config.hessian.unwrap();
/// assert_eq!((table.terms, table.tolerance, table.max_iterations), (false, 1e-6, 100));
/// assert_eq!(table.explicit_orbital_hessian, None);
/// assert!(table.mo_store_product);
/// assert_eq!(table.moment_derivatives, 1);
/// assert_eq!(table.cross_pair_threshold, None);
/// assert!(!config.gradient.unwrap().terms && config.scf.is_some());
/// let config = Config::parse(&format!("{base}[hessian]\nterms = true\n"), Path::new("."))
///     .unwrap();
/// assert!(config.hessian.unwrap().terms && config.gradient.unwrap().terms);
/// let error = Config::parse(&format!("{base}[hessian]\ncphf = 1\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:9: unknown field `cphf`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HessianTable {
    /// The terms apart: `hessian.json` holding each of the five terms
    /// beside their sum, the explicit pass split into its Coulomb and
    /// exchange parts; it turns on `[gradient] terms`, whose split W the
    /// explicit part reads. Default false: the sum alone.
    pub terms: bool,
    /// The CPHF's absolute tolerance on each column's residual norm,
    /// positive. Default 1e-6: the Hessian's response term and the dipole
    /// derivative read U in forms stationary in the solves, off by at most
    /// `4 ‖r^x‖ ‖r^y‖ / λ_min(M)`, 4e-11 at 1e-6 and a gap of 0.1
    /// hartree, against the 1e-7 and 1e-8 bars (`docs/hessian.md`, "The
    /// bars").
    pub tolerance: f64,
    /// The most sweeps a batch of the CPHF takes, at least 1; a column
    /// still above the tolerance after them fails the run with
    /// `MaxIterationsExceeded`, naming the step. Default 100.
    pub max_iterations: usize,
    /// The CPHF's product from the explicit orbital Hessian, its
    /// two-electron part `4 (ai|bj) − (ab|ij) − (aj|bi)` built once from
    /// the MO store into a triangle on the host heap, `(n_vir n_occ)² / 2`
    /// doubles, and each sweep a pass over it, in place of a pass over the
    /// fitted tensor (`docs/hessian.md`, "The explicit orbital Hessian").
    /// Set true, the plan refuses the store past the host cap, naming its
    /// bytes; false, the products are `mo_store_product`'s. Absent, the
    /// default: off under `calculation = "hessian"`, and under
    /// `"mp2_hessian"`, whose CPHF stops at 1e-10, on where the triangle
    /// and the MO store fit the host cap, else off
    /// (`docs/mp2_hessian.md`, "Config").
    pub explicit_orbital_hessian: Option<bool>,
    /// The CPHF's products from the MO store: each sweep's `M U` and
    /// G(D_S^x) contracted from its blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)`,
    /// the vir-occ and occ-occ blocks alone, in place of a J/K pass over
    /// the fitted tensor that forms each density's whole `n_ao²` J and K
    /// (`docs/hessian.md`, "The CPHF's product from the MO store"). The
    /// `mo_store` step, which `hessian_response` asks the plan for, builds
    /// the store for it, about one more packed B on the host heap.
    /// `explicit_orbital_hessian` takes the sweeps' products before it.
    /// Default true: a plan the host cap refuses with the store is refused,
    /// `Allocation` naming the key, the store's bytes and the cap; false,
    /// the fitted passes.
    pub mo_store_product: bool,
    /// The highest order of the moments whose derivatives by the nuclei
    /// the `hessian` step forms, 1 to 3: 1 the dipole's alone, for the IR
    /// intensities; 2 the quadrupole's too and 3 the octupole's, written
    /// to `hessian.json` as `quadrupole_derivative` and
    /// `octupole_derivative` (`docs/hessian.md`, "Intensities"). Each
    /// order's moments are response columns of their own in the last
    /// batch's CPHF, 6 more at 2 and 16 at 3, read in the stationary form
    /// as the dipole's are. Default 1.
    pub moment_derivatives: usize,
    /// The most bytes of the one-electron second derivatives held at once
    /// (`docs/hessian.md`, "The one-electron store"). Past it,
    /// `hessian_shell` holds their first derivatives alone and
    /// `one_electron_hessian` builds and contracts the second a run of
    /// atoms at a time, each run's S, T and V within it (an atom past it a
    /// run alone), in its pinned scratch, to the same Hessian; and the most
    /// bytes of S's, T's and V's first derivatives held: past it
    /// `hessian_shell` holds `M¹` alone of them and `hessian_response`
    /// builds each batch's S^x, T^x and V^x. Absent, the whole store is
    /// held when it fits the host cap, and otherwise the runs are of
    /// 256 MiB. `one_electron_cubic` holds the first-order weights D^z
    /// and W^z of as many coordinates at a time as fit the same bytes,
    /// 256 MiB absent, one coordinate at the least.
    pub one_electron_bytes: Option<u64>,
    /// τ, the fitted pair norm `‖L⁻¹ (ij|P)‖` under which `df_hessian`'s
    /// cross terms drop an occupied pair: set, positive, the cross terms
    /// run over Pipek-Mezey orbitals sorted along the molecule's long
    /// axis, each batch of columns over the rows that have a pair at or
    /// past τ with one of its columns, gathered (`docs/hessian.md`, "The
    /// passes", item 2). Absent, the default, every pair in the canonical
    /// orbitals: no τ keeps a bar on every molecule, since the dropped
    /// pairs' sum grows with its length and the pair norms do not bound
    /// it (`docs/hessian.md`, "The bars").
    pub cross_pair_threshold: Option<f64>,
    /// Whether `hessian_response` keeps the first-order Fock matrix
    /// `F^[x] = F^(x) + G(D^x)` and S^x whole in the MO basis, every block,
    /// `D^x` the total first-order density, among its `Output` and files
    /// (`docs/hessian.md`, "What it holds"): one more fitted J/K pass a
    /// batch, and two `n_mo² × 3 n_atom` stacks on the host heap. A
    /// calculation whose later step reads them sets it; set by hand, a
    /// Hessian's run exports them. Refused beside `calculation =
    /// "mp2_hessian"`, whose chain keeps F^(x) and G(D^x) apart. Default
    /// false.
    pub first_order_fock: bool,
    /// Whether the `hessian` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `hessian` step writes its files at its end, `hessian.json` and `hessian.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl Default for HessianTable {
    fn default() -> Self {
        HessianTable {
            terms: false,
            tolerance: 1e-6,
            max_iterations: 100,
            explicit_orbital_hessian: None,
            mo_store_product: true,
            moment_derivatives: 1,
            one_electron_bytes: None,
            cross_pair_threshold: None,
            first_order_fock: false,
            load: false,
            write: None,
            at: String::new(),
        }
    }
}

impl HessianTable {
    /// Refuse an open shell, `Unsupported` at `[molecule]`'s spin line, and
    /// a tolerance that is not a positive finite number, a
    /// `max_iterations` of 0 or a `moment_derivatives` outside 1 to the
    /// moment integrals' highest order, `InvalidConfig` naming the key.
    fn check(&self, molecule: &MoleculeTable, dims: &Dims) -> Result<()> {
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [hessian] is the closed-shell DF-RHF \
                 Hessian",
                molecule.at, molecule.multiplicity
            )));
        }
        let at = &self.at;
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [hessian] tolerance = {}, which is not a positive finite number",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [hessian] max_iterations is at least 1"
            )));
        }
        if let Some(tau) = self.cross_pair_threshold
            && !(tau > 0.0 && tau.is_finite())
        {
            return Err(Error::config(format!(
                "{at}: [hessian] cross_pair_threshold = {tau}, which is not a positive finite \
                 number"
            )));
        }
        let most = fb_integrals_host::r_moment::MAX_ORDER;
        if !(1..=most).contains(&self.moment_derivatives) {
            return Err(Error::config(format!(
                "{at}: [hessian] moment_derivatives = {}, not between 1 (the dipole) and {most} \
                 (the octupole)",
                self.moment_derivatives
            )));
        }
        Ok(())
    }
}

/// `[cubic]`: the analytic cubic force constants of the closed-shell
/// DF-RHF, after the Hessian (`docs/cubic.md`, "Config"), every key at its
/// default when absent. `calculation = "cubic"` reads it beside
/// `[hessian]`, whose `first_order_fock` it sets and whose `tolerance`
/// defaults to 1e-10 beside it, a set value kept: the 2n + 1 cubic is first
/// order in the CPHF's residual (`docs/cubic.md`, "The CPHF's residual").
/// Setup refuses, `Unsupported`: an open shell, at `[molecule]`'s spin
/// line; a basis past the cubic kernels' reach
/// ([`EriManager::cubic_reach`]); and `[hessian] cross_pair_threshold`,
/// whose localized pairs the first-order stores do not take. `[hessian]
/// first_order_fock = false` beside it is refused, `InvalidConfig`.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "calculation = \"cubic\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(!config.cubic.unwrap().terms);
/// let hessian = config.hessian.unwrap();
/// assert_eq!((hessian.tolerance, hessian.first_order_fock), (1e-10, true));
/// let set = format!("{base}[hessian]\ntolerance = 1e-8\n[cubic]\nterms = true\n");
/// let config = Config::parse(&set, Path::new(".")).unwrap();
/// assert_eq!(config.hessian.unwrap().tolerance, 1e-8);
/// assert!(config.cubic.unwrap().terms);
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CubicTable {
    /// The four groups E3, E2, E1 and E0 apart: `cubic.json`'s `terms`,
    /// each group's norm and, where it has them, its Coulomb and exchange
    /// parts', and `cubic_<group>.npy` beside the sum. Default false: the
    /// sum alone.
    pub terms: bool,
    /// Whether the `cubic` step reads `cubic.npy` and `cubic.json` from
    /// the run's input instead of summing the groups. Default false.
    pub load: bool,
    /// Whether the `cubic` step writes its files at its end; absent, the
    /// step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
    /// Where the table was set, `<file>:<line>`: its own line.
    #[serde(skip)]
    at: String,
}

impl CubicTable {
    /// Refuse an open shell and `[hessian] cross_pair_threshold`,
    /// `Unsupported`, a basis past [`EriManager::cubic_reach`], and
    /// `[hessian] first_order_fock = false`, `InvalidConfig`.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [cubic] is the closed-shell DF-RHF cubic \
                 force constants",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        let at = &self.at;
        if let Some(hessian) = config.hessian.as_ref() {
            if hessian.cross_pair_threshold.is_some() {
                return Err(Error::unsupported(format!(
                    "{}: [hessian] cross_pair_threshold beside [cubic], whose first-order \
                     stores take every occupied pair",
                    hessian.at
                )));
            }
            if !hessian.first_order_fock {
                return Err(Error::config(format!(
                    "{}: [hessian] first_order_fock = false beside [cubic], whose steps read \
                     its stacks",
                    hessian.at
                )));
            }
        }
        if config.eri.as_ref().is_some_and(|e| e.mode == EriMode::Df) {
            EriManager::cubic_reach(&dims.eri)
                .map_err(|e| e.with_context(format!("{at}: [cubic]")))?;
        }
        Ok(())
    }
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
    /// refuses no plan; under `calculation = "mp2_hessian"`, a plan a
    /// device cap refuses is planned again with that default lowered to
    /// fit what the cap leaves beside the ERI buffer and the other steps'
    /// scratch ([`run`], `docs/mp2_hessian.md`, "Config"). Set, it is kept
    /// as given.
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
    /// What an absent `mem_per_gpu` grants before each phase's least
    /// raises it: [`DEFAULT_MEM_PER_GPU`], or what [`run`] lowered it to.
    ///
    /// [`DEFAULT_MEM_PER_GPU`]: crate::DEFAULT_MEM_PER_GPU
    /// [`run`]: crate::run
    #[serde(skip)]
    pub(crate) unset: u64,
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
            unset: crate::DEFAULT_MEM_PER_GPU,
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
        self.mem_per_gpu.unwrap_or(self.unset.max(least as u64))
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
        if let Some(eri) = config.eri.as_ref().filter(|_| config.conventional()) {
            return Err(Error::unsupported(format!(
                "{}: [eri] mode = \"conventional\": [mp2] reads the fitted ERI of the \
                 preceding SCF, which the mode has not",
                eri.at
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

/// The table of a step that has no options of its own, named as the step
/// is (`[overlap]`, `[core_hamiltonian]`, `[orthogonalizer]`, `[metric]`,
/// `[one_electron_gradient]`, `[df_gradient]`, `[one_electron_hessian]`,
/// `[df_hessian]`, `[hessian_response]`, `[hessian_shell]`, `[mp2_pairs]`, `[mp2_density]`,
/// `[mp2_lagrangian]`, `[mp2_response]`, `[mp2_df_gradient]`,
/// `[mp2_gradient]`, `[mo_store]`, `[mp2_df_hessian]`,
/// `[mp2_hessian_amplitudes]`, `[mp2_hessian_response]`, `[mp2_hessian]`): its `load` and `write` alone
/// (`docs/step_files.md`, "Config"). None is required, and none plans its
/// step by being present: a table whose step the config does not plan is
/// refused at its line, `InvalidConfig`.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("{base}[metric]\nwrite = true\n"), Path::new("."))
///     .unwrap();
/// let metric = config.metric.as_ref().unwrap();
/// assert!(!metric.load && metric.write == Some(true));
/// assert!(config.writes("metric") && !config.writes("orthogonalizer"));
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
        (self.eri.as_ref()).is_some_and(|e| e.mode == EriMode::Conventional)
    }

    /// Whether the step named `step` (its `NAME`) loads its files: its
    /// table's `load`, false when the table is absent or the step has
    /// none (`docs/step_files.md`, "Config").
    #[must_use]
    pub fn loads(&self, step: &str) -> bool {
        OPTIONAL_TABLES
            .iter()
            .find(|t| t.name == step)
            .is_some_and(|t| (t.load)(self))
    }

    /// Whether the step named `step` (its `NAME`) writes its files: its
    /// table's `write` where spelled, else the step's default, true for
    /// `scf`, `localization`, `stability`, `gradient`, `hessian`, `mp2` and the step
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
        let Some(table) = OPTIONAL_TABLES.iter().find(|t| t.name == step) else {
            return false;
        };
        // `"mp2_hessian"` writes the gradient of its chain too, as
        // `"hessian"` does.
        let default = table.writes
            || self.calculation.is_some_and(|c| {
                c.row().0 == step || (c == Calculation::Mp2Hessian && step == "mp2_gradient")
            });
        (table.write)(self).unwrap_or(default)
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
        let mut config: Config = toml::from_str(text).map_err(|e| {
            let at = e
                .span()
                .map_or(file.to_owned(), |s| format!("{file}:{}", line(s.start)));
            Error::config(format!("{at}: {}", e.message().trim_end()))
        })?;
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
        if let Some(aux) = (config.eri.as_mut())
            .and_then(|e| e.aux_basis.as_mut())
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
            for table in &OPTIONAL_TABLES {
                let span_of = |name: &str| {
                    OPTIONAL_TABLES
                        .iter()
                        .find(|t| t.name == name)
                        .and_then(|t| (t.span)(&spans))
                };
                if let (Some(span), Some(with)) = ((table.span)(&spans), table.planned_with)
                    && span_of(with).is_none()
                {
                    return Err(Error::config(format!(
                        "{file}:{}: [{}] is set, but no [{with}] plans its step",
                        line(span.start),
                        table.name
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
            for table in OPTIONAL_TABLES.iter().filter(|t| reads.contains(&t.name)) {
                if (table.span)(&spans).is_some() {
                    continue;
                }
                match table.absent {
                    Absent::Allowed => {}
                    Absent::Default(fill) => fill(&mut config),
                    Absent::Refused(why) => {
                        let offset = spans.calculation.as_ref().map_or(0, |c| c.span().start);
                        return Err(Error::config(format!(
                            "{file}:{}: calculation = \"{name}\" needs [{}], {why}",
                            line(offset),
                            table.name
                        )));
                    }
                }
            }
        }
        // `"mp2_hessian"` is first order in the CPHF's residual: its
        // tolerance's default is tighter (`docs/mp2_hessian.md`, "The
        // bars").
        if config.calculation == Some(Calculation::Mp2Hessian)
            && let Some(hessian) = config.hessian.as_mut()
            && !(spans.hessian.as_ref()).is_some_and(|t| t.get_ref().get("tolerance").is_some())
        {
            hessian.tolerance = crate::steps::mp2::hessian::CPHF_TOLERANCE;
        }
        // `[cubic]` reads `hessian_response`'s first-order stacks, and is
        // first order in the CPHF's residual: the flag set, the tolerance's
        // default tighter, each where not spelled (`docs/cubic.md`,
        // "Config").
        if config.cubic.is_some()
            && let Some(hessian) = config.hessian.as_mut()
        {
            let spelled = |key: &str| {
                (spans.hessian.as_ref()).is_some_and(|t| t.get_ref().get(key).is_some())
            };
            if !spelled("first_order_fock") {
                hessian.first_order_fock = true;
            }
            if !spelled("tolerance") {
                hessian.tolerance = crate::steps::cubic::CPHF_TOLERANCE;
            }
        }
        // `[hessian] terms` reads the gradient pass's split W.
        if config.hessian.as_ref().is_some_and(|h| h.terms)
            && let Some(gradient) = config.gradient.as_mut()
        {
            gradient.terms = true;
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
    /// optional table's, [`GuessTable`]'s, [`GradientTable`]'s and
    /// [`Mp2Table`]'s, and a
    /// value of `[eri]`, `[scf]` or `[localization]` out of range, each at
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
        let aux = match config.eri.as_ref().filter(|e| e.mode == EriMode::Df) {
            Some(EriTable {
                aux_basis: Some(aux),
                ..
            }) => {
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
            if config.eri.is_some() {
                fb_integrals_sys::check_library().map_err(Error::gpu)?;
            }
            if config.localization.is_some() {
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

    /// Every table a calculation reads is a row of [`OPTIONAL_TABLES`],
    /// so parsing locates it, fills or refuses it when absent, and setup
    /// checks it.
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
                    OPTIONAL_TABLES.iter().any(|t| t.name == *read),
                    "calculation = \"{name}\" reads [{read}], no row of OPTIONAL_TABLES"
                );
            }
        }
    }
}
