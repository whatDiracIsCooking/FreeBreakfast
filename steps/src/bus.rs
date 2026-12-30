//! The MainBus: the config, what setup derives from it, the ledger, the
//! locks (each GPU's `GpuResources` and each manager's lock), and one slot
//! per step. A deliberate god object; a step's body is handed a View of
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

use crate::registry::{self, Entry, STEPS, StepKind, Tables};
use crate::steps::casci::{CasciOutput, CasciStep};
use crate::steps::caspt2::Caspt2Output;
use crate::steps::casscf::cubic::response::CasscfCubicResponseOutput;
use crate::steps::casscf::cubic::roots::CasscfCubicRootsOutput;
use crate::steps::casscf::gradient::response::CasscfResponseOutput;
use crate::steps::casscf::hessian::response::CasscfHessianResponseOutput;
use crate::steps::casscf::{CasscfOutput, CasscfStep};
use crate::steps::ccsd::gradient::{CcsdDensityOutput, CcsdLambdaOutput, CcsdResponseOutput};
use crate::steps::ccsd::{CcsdOutput, CcsdStep};
use crate::steps::core_hamiltonian::CoreHamiltonianOutput;
use crate::steps::cubic::CubicOutput;
use crate::steps::cubic_response::CubicResponseOutput;
use crate::steps::densities::DensitiesOutput;
use crate::steps::df_cubic::DfCubicOutput;
use crate::steps::eom::left::EomLeftOutput;
use crate::steps::eom::transition::EomTransitionOutput;
use crate::steps::eom::{EomOutput, EomStep};
use crate::steps::eri::EriStep;
use crate::steps::eri::options::EriMode;
use crate::steps::gradient::df::DfGradientOutput;
use crate::steps::gradient::sum::GradientOutput;
use crate::steps::guess::GuessOutput;
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::hessian::response::ResponseHessianOutput;
use crate::steps::hessian::sum::HessianOutput;
use crate::steps::hessian_response::HessianResponseOutput;
use crate::steps::metric::MetricOutput;
use crate::steps::mp2::gradient::{Mp2DensityOutput, Mp2LagrangianOutput, Mp2ResponseOutput};
use crate::steps::mp2::{Mp2Output, Mp2PairsOutput, Mp2Step};
use crate::steps::multipoles::MultipolesOutput;
use crate::steps::nac::NacOutput;
use crate::steps::nevpt2::Nevpt2Output;
use crate::steps::nevpt2::cubic::response::Nevpt2CubicResponseOutput;
use crate::steps::nevpt2::cubic::skeleton::Nevpt2CubicSkeletonOutput;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseOutput;
use crate::steps::nevpt2::hessian::files::{
    Nevpt2HessianResponseOutput, Nevpt2HessianSkeletonOutput,
};
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;
use crate::steps::one_electron_cubic::OneElectronCubicOutput;
use crate::steps::one_electron_gradient::OneElectronGradientOutput;
use crate::steps::one_electron_hessian::OneElectronHessianOutput;
use crate::steps::orthogonalizer::OrthogonalizerOutput;
use crate::steps::overlap::OverlapOutput;
use crate::steps::scf::ScfOutput;
use crate::steps::scf::localization::{LocalizationOutput, LocalizationStep};
use crate::steps::scf::stability::StabilityOutput;

/// The config file: one table per step, plus the run's molecule, basis and
/// resources.
///
/// The tables present are the request, and the plan is their closure over
/// `Reads` ([`plan`](crate::plan); `docs/step.md`, "The four rules"); there
/// is no `calculation` key, and one is refused by name at its line, the
/// message naming the tables that replace its value:
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
/// let text = format!("calculation = \"mp2_gradient\"\n{base}");
/// let error = Config::parse(&text, Path::new(".")).unwrap_err();
/// assert!(
///     error.message.starts_with("config:1: calculation is no key: the run is its tables, \
///                                [mp2] and [gradient] here"),
///     "{}",
///     error.message
/// );
/// ```
///
/// A step whose table is absent is at its defaults:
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
    /// `log_level`, the least level a line is written at
    /// (`docs/diagnostics.md`, "Levels"): `"trace"`, `"debug"`, `"info"`,
    /// `"warn"`, `"error"`, `"critical"` or `"off"`; default `"info"`. The
    /// `fbf` binary sets it as the config is read, before setup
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
    /// (`docs/diagnostics.md`, "Scopes"): the J/K call's `broadcast`,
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
    /// The tables of the steps the registry parses
    /// (`crate::registry::Tables`), each its step's `Options`: `[overlap]`,
    /// `[core_hamiltonian]`, `[orthogonalizer]`, `[metric]`, the
    /// gradient's, the Hessian's, the cubic's, `[mo_store]` and the MP2
    /// steps' own, [`StepTable`] where the step has no key of its own, and
    /// `[guess]`, `[eri]`, `[scf]`, `[scf.localization]`, `[scf.stability]`,
    /// `[multipoles]`, `[gradient]`, `[hessian]`, `[cubic]` and `[mp2]`. Set in code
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

/// The line of `[molecule]`'s spin keys, read again with their spans.
#[derive(Deserialize)]
struct Spans {
    molecule: toml::Spanned<MoleculeSpans>,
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
pub(crate) const ACCD: &str = "acCD";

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

/// The `Options` of a step that has no options of its own: its table's `load`
/// and `write` alone (`docs/step_files.md`, "Config").
///
/// Its table is named as the step is (`[overlap]`, `[core_hamiltonian]`,
/// `[orthogonalizer]`, `[metric]`, `[one_electron_gradient]`,
/// `[df_gradient]`, `[one_electron_hessian]`, `[one_electron_cubic]`,
/// `[df_cubic]`, `[cubic_response]`, `[casscf_cubic_response]`,
/// `[casscf_cubic_roots]`, `[mp2_pairs]`, `[mp2_density]`,
/// `[mp2_lagrangian]`, `[mo_store]`, `[mp2_hessian_amplitudes]`,
/// `[mp2_hessian_response]`): its `load` and `write` alone
/// (`docs/step_files.md`, "Config"). None is required. In a run with a method
/// it only tunes, and a table whose step the plan does not hold is refused at
/// its line, `InvalidConfig` ([`plan`](crate::plan)); in a run with none it
/// is a request.
///
/// ```
/// use std::path::Path;
/// use fb_steps::Config;
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n";
/// let config = Config::parse(&format!("{base}[metric]\nwrite = true\n"), Path::new("."))
///     .unwrap();
/// assert!(!config.loads("metric") && config.writes("metric"));
/// assert!(!config.writes("orthogonalizer"));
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
    /// the body.
    pub nan_fill: bool,
    /// K's products in a J/K call, every `f64` syrk of the run, emulated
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
    #[expect(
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
    /// Parse `text`, resolving a relative `input`, `output`,
    /// `[molecule] xyz` and `[casscf] earlier_input` against `dir`, each table absent at its defaults. A
    /// refusal, and a later one of `[molecule]`'s spin or of a table,
    /// names the line as `config:<line>`.
    ///
    /// # Errors
    /// `InvalidConfig`, `config:<line>: ...` with the parser's message: a
    /// key or table the config does not have, a required one missing, a
    /// value of the wrong type; a `calculation` key, by name.
    pub fn parse(text: &str, dir: &Path) -> Result<Config> {
        Config::parse_in(text, dir, "config")
    }

    /// Whether `[eri]` asks for the conventional ERI
    /// ([`EriMode::Conventional`]).
    pub(crate) fn conventional(&self) -> bool {
        self.options::<EriStep>().mode == EriMode::Conventional
    }

    /// Refuse the step named `step`, which needs the fitted ERI's
    /// derivatives, beside [`EriMode::Conventional`], which has none: the
    /// one message, which each such step's `mem_budget` returns first
    /// (`docs/conventional_eri.md`, "What refuses the mode").
    ///
    /// # Errors
    /// `Unsupported`, naming the step, under the conventional mode.
    pub(crate) fn refuse_conventional(&self, step: &str) -> Result<()> {
        if self.conventional() {
            return Err(Error::unsupported(format!(
                "the {step} step needs the fitted ERI's derivatives, which [eri] mode = \
                 \"conventional\" has none of"
            )));
        }
        Ok(())
    }

    /// Whether the step named `step` (its `NAME`) loads its files: its
    /// table's `load`, false when the table is absent or the step has
    /// none (`docs/step_files.md`, "Config").
    #[must_use]
    pub fn loads(&self, step: &str) -> bool {
        registry::named(step).is_some_and(|row| (row.load)(self))
    }

    /// Whether the document wrote step `S`'s table, which the registry
    /// parses; its options are their defaults where it did not.
    pub fn written<S: Entry>(&self) -> bool {
        self.tables.at(S::TABLE).is_some()
    }

    /// The run's method, the energy step of the top of the chain the
    /// method tables present form by `Reads`, optional reads among them
    /// (`[scf]`, `[mp2]`; a dotted
    /// table makes its method's): MP2 wherever `[mp2]` is, which reads the
    /// SCF; `None` with no method table (`docs/step.md`, "The four
    /// rules").
    pub(crate) fn method(&self) -> Option<&'static registry::Row> {
        let energies: Vec<_> = (STEPS.iter())
            .filter(|r| r.kind == StepKind::Energy && self.tables.at(r.table).is_some())
            .collect();
        // An optional read is an edge too: `nevpt2` reads whichever of
        // `casscf` and `casci` the config has, and is above either.
        let read_by =
            |m: &registry::Row, r: &registry::Row| (r.reads)().iter().any(|&(n, _)| n == m.name);
        (energies.iter().copied()).find(|m| !energies.iter().any(|r| read_by(m, r)))
    }

    /// Step `S`'s options, as [`Shared`]'s are read: the table as parsed,
    /// as [`Config::set_table`] set it, or its defaults.
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::{Config, HessianResponseStep};
    ///
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let mut config = Config::parse(text, Path::new(".")).unwrap();
    /// assert_eq!(config.options::<HessianResponseStep>().tolerance, None);
    /// config.options_mut::<HessianResponseStep>().tolerance = Some(1e-9);
    /// assert_eq!(config.options::<HessianResponseStep>().tolerance, Some(1e-9));
    /// ```
    ///
    /// # Panics
    /// For a step type outside the registry's list, which has no table.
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
    /// assert!(config.set_table("no_such_step", "load = true").is_err());
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig`: a table no step of the registry has, and the
    /// table's own refusals, an unknown key among them.
    pub fn set_table(&mut self, table: &str, keys: &str) -> Result<()> {
        let refused = |why: String| Error::config(format!("[{table}] set in code: {why}"));
        let row = registry::parsed(table).ok_or_else(|| refused("no step's table".to_owned()))?;
        let value = toml::de::DeTable::parse(keys).map_err(|e| refused(e.to_string()))?;
        let (span, value) = (value.span(), toml::de::DeValue::Table(value.into_inner()));
        (self
            .tables
            .parse(row, toml::Spanned::new(span, value), &|_| {
                "set in code".to_owned()
            }))
        .map_err(|e| refused(keyed(keys, &e)))
    }

    /// Whether the step named `step` (its `NAME`) writes its files: its
    /// table's `write` where spelled, else the default of its kind
    /// (`docs/step.md`, "Targets and intermediates"): a method's
    /// energy wherever it is planned, the SCF's under `[mp2]` too, a
    /// property's target and a bound step, and an intermediate only where
    /// it is itself the request, its table written in a run with no
    /// method; false for a name with no table (`docs/step_files.md`, "What
    /// is written").
    ///
    /// ```
    /// use std::path::Path;
    /// use fb_steps::Config;
    ///
    /// let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let config = Config::parse(&format!("{base}[overlap]\n"), Path::new(".")).unwrap();
    /// assert!(config.writes("overlap") && !config.loads("overlap"));
    /// let config = Config::parse(&format!("{base}[overlap]\n[scf]\nwrite = false\n"), Path::new("."))
    ///     .unwrap();
    /// assert!(!config.writes("scf") && !config.writes("overlap"));
    /// ```
    #[must_use]
    pub fn writes(&self, step: &str) -> bool {
        let Some(row) = registry::named(step) else {
            return false;
        };
        let default = match row.kind {
            StepKind::Energy | StepKind::Property | StepKind::Bound => true,
            StepKind::Intermediate => {
                self.method().is_none() && self.tables.at(row.table).is_some()
            }
        };
        (row.write)(self).unwrap_or(default)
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
    /// tables located in `file`.
    #[expect(
        clippy::too_many_lines,
        reason = "the tables are taken out of one document in order, and what is left must parse"
    )]
    fn parse_in(text: &str, dir: &Path, file: &str) -> Result<Config> {
        let line = |offset: usize| text[..offset].matches('\n').count() + 1;
        let located = |e: toml::de::Error| {
            let at = e
                .span()
                .map_or(file.to_owned(), |s| format!("{file}:{}", line(s.start)));
            Error::config(format!("{at}: {}", keyed(text, &e)))
        };
        // The steps' tables the registry parses are lifted out of the
        // document, each into its step's options; the rest is `Config`'s,
        // which refuses a key it does not have.
        let document = toml::de::DeTable::parse(text).map_err(located)?;
        let (span, mut rest) = (document.span(), toml::de::DeTable::new());
        let mut tables = Tables::default();
        for (key, value) in document.into_inner() {
            // The run is its tables (`docs/step.md`, "Tables").
            if key.get_ref() == "calculation" {
                let named = match value.get_ref() {
                    toml::de::DeValue::String(v) => CALCULATION.iter().find(|(n, _)| *n == v),
                    _ => None,
                };
                let tables = named.map_or(String::new(), |(_, tables)| format!(", {tables} here"));
                return Err(Error::config(format!(
                    "{file}:{}: calculation is no key: the run is its tables{tables}",
                    line(key.span().start)
                )));
            }
            // A folded table is refused by name, giving the property's
            // (`docs/derivatives.md`, "One registry row an instantiation").
            if let Some((_, now)) = FOLDED.iter().find(|(t, _)| key.get_ref() == t) {
                return Err(Error::config(format!(
                    "{file}:{}: [{}] is now [{now}]",
                    line(key.span().start),
                    key.get_ref()
                )));
            }
            // A bound step's table is dotted under its method's, and its
            // name at the top is refused by name (`docs/step.md`, "The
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
                    tables
                        .parse(row, value, &at)
                        .map_err(|e| retired(row.table, located(e)))?;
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
                        && error.message.contains("`log_level`")
                    {
                        for row in STEPS {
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
        if let Some(earlier) =
            (config.options_mut::<CasscfStep>().earlier_input.as_mut()).filter(|p| p.is_relative())
        {
            *earlier = dir.join(&*earlier);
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
        Ok(config)
    }
}

/// Each value the retired `calculation` key took, with the tables that
/// request its run (`docs/step.md`, "The four rules"): its refusal
/// names them.
const CALCULATION: [(&str, &str); 10] = [
    ("overlap", "[overlap]"),
    ("guess", "[guess]"),
    ("rhf", "[scf]"),
    ("localization", "[scf] and [scf.localization]"),
    ("gradient", "[scf] and [gradient]"),
    ("hessian", "[scf] and [hessian]"),
    ("cubic", "[scf] and [cubic]"),
    ("mp2", "[mp2]"),
    ("mp2_gradient", "[mp2] and [gradient]"),
    ("mp2_hessian", "[mp2] and [hessian]"),
];

/// A method's table of a property step that folded into the property's
/// one table, with that table (`docs/derivatives.md`, "One registry row
/// an instantiation"): its refusal names where it went.
const FOLDED: [(&str, &str); 13] = [
    ("mp2_df_gradient", "df_gradient"),
    ("ccsd_df_gradient", "df_gradient"),
    ("mp2_gradient", "gradient"),
    ("ccsd_gradient", "gradient"),
    ("casscf_df_gradient", "df_gradient"),
    ("casscf_gradient", "gradient"),
    ("nevpt2_nac", "nac"),
    ("mp2_df_hessian", "df_hessian"),
    ("mp2_hessian", "hessian"),
    ("ccsd_hessian", "hessian"),
    ("casscf_df_hessian", "df_hessian"),
    ("casscf_hessian", "hessian"),
    ("nevpt2_hessian", "hessian"),
];

/// A retired key, with what replaced it, by table: its refusal as
/// unknown says why.
const RETIRED: [(&str, &str, &str); 1] = [(
    "hessian",
    "first_order_fock",
    "it is no key: the cubic's steps request S^x and F^[x] of hessian_response",
)];

/// A key that moved to the table of the step that reads it, by table, with
/// its new spelling (`docs/step.md`, "A key lives with its step"): its
/// refusal names where it went, not an unknown field.
const MOVED: [(&str, &str, &str); 8] = [
    ("hessian", "tolerance", "[scf.response] tolerance"),
    ("hessian", "max_iterations", "[scf.response] max_iterations"),
    (
        "hessian",
        "mo_store_product",
        "[scf.response] mo_store_product",
    ),
    (
        "hessian",
        "explicit_orbital_hessian",
        "[scf.response] explicit_orbital_hessian",
    ),
    (
        "hessian",
        "moment_derivatives",
        "[scf.response] moment_derivatives",
    ),
    (
        "hessian",
        "one_electron_bytes",
        "[hessian_shell] one_electron_bytes",
    ),
    (
        "hessian",
        "cross_pair_threshold",
        "[df_hessian] cross_pair_threshold",
    ),
    ("mp2", "response_tolerance", "[mp2_response] tolerance"),
];

/// `error`'s message led by the key whose value it refuses in `text`,
/// `[table] key: ` or a top-level `key: `: a type refusal names its key
/// (`docs/documentation.md`, "Configuration: the reference is emitted from the type").
/// A refusal of a key itself (an unknown one), of a whole table, or one
/// already spelling `key = value`, is left as serde gave it.
fn keyed(text: &str, error: &toml::de::Error) -> String {
    /// Whether a value under `table` spans `span`, its key's path pushed
    /// onto `path`. A table's own span is its header's, so each is walked.
    fn find<'t>(
        table: &'t toml::de::DeTable<'_>,
        span: &std::ops::Range<usize>,
        path: &mut Vec<&'t str>,
    ) -> bool {
        for (key, value) in table.iter() {
            path.push(key.get_ref());
            let found = match value.get_ref() {
                toml::de::DeValue::Table(inner) => find(inner, span, path),
                _ => value.span().start <= span.start && span.end <= value.span().end,
            };
            if found {
                return true;
            }
            path.pop();
        }
        false
    }
    let message = error.message().trim_end();
    let (Some(span), Ok(document)) = (error.span(), toml::de::DeTable::parse(text)) else {
        return message.to_owned();
    };
    let mut path = Vec::new();
    if !find(document.get_ref(), &span, &mut path) {
        return message.to_owned();
    }
    let key = path.pop().unwrap_or_default();
    if message.contains(&format!("{key} = ")) {
        message.to_owned()
    } else if path.is_empty() {
        format!("{key}: {message}")
    } else {
        format!("[{}] {key}: {message}", path.join("."))
    }
}

/// `error`, a refusal of `table`: at a moved key's line, where it went
/// ([`MOVED`]); with why where it refuses a retired key ([`RETIRED`]).
fn retired(table: &str, mut error: Error) -> Error {
    for (_, key, now) in MOVED.iter().filter(|(t, _, _)| *t == table) {
        if let Some(at) = error.message.find(&format!(": unknown field `{key}`")) {
            error.message = format!("{}: [{table}] {key} is now {now}", &error.message[..at]);
            return error;
        }
    }
    for (_, key, why) in RETIRED.iter().filter(|(t, _, _)| *t == table) {
        if error.message.contains(&format!("unknown field `{key}`")) {
            error.message = format!("{}; [{table}] {key}: {why}", error.message);
        }
    }
    error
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
    /// "Loading"). Its body, `load`, then reads its files from `input` into the
    /// buffers its work fills.
    #[must_use]
    pub(crate) fn loads(&self, step: &str) -> bool {
        !self.executed.load(Ordering::Relaxed) && self.config.loads(step)
    }

    /// Step `S`'s options (`docs/step.md`, "Options"): its table as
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
    pub(crate) population: Slot<crate::steps::scf::population::PopulationOutput>,
    pub(crate) densities: Slot<DensitiesOutput>,
    pub(crate) one_electron_gradient: Slot<OneElectronGradientOutput>,
    pub(crate) df_gradient: Slot<DfGradientOutput>,
    pub(crate) gradient: Slot<GradientOutput>,
    pub(crate) one_electron_hessian: Slot<OneElectronHessianOutput>,
    pub(crate) one_electron_cubic: Slot<OneElectronCubicOutput>,
    pub(crate) cubic_response: Slot<CubicResponseOutput>,
    pub(crate) df_cubic: Slot<DfCubicOutput>,
    pub(crate) df_hessian: Slot<DfHessianOutput>,
    pub(crate) hessian_response: Slot<HessianResponseOutput>,
    pub(crate) response_hessian: Slot<ResponseHessianOutput>,
    pub(crate) stability: Slot<StabilityOutput>,
    pub(crate) casci: Slot<CasciOutput>,
    pub(crate) casscf: Slot<CasscfOutput>,
    pub(crate) ccsd: Slot<CcsdOutput>,
    pub(crate) nevpt2: Slot<Nevpt2Output>,
    pub(crate) caspt2: Slot<Caspt2Output>,
    pub(crate) nevpt2_response: Slot<Nevpt2ResponseOutput>,
    pub(crate) ccsd_lambda: Slot<CcsdLambdaOutput>,
    pub(crate) ccsd_density: Slot<CcsdDensityOutput>,
    pub(crate) ccsd_response: Slot<CcsdResponseOutput>,
    pub(crate) ccsd_hessian_amplitudes:
        Slot<crate::steps::ccsd::hessian::amplitudes::CcsdHessianAmplitudesOutput>,
    pub(crate) ccsd_hessian_response:
        Slot<crate::steps::ccsd::hessian::response::CcsdHessianResponseOutput>,
    pub(crate) eom: Slot<EomOutput>,
    pub(crate) eom_left: Slot<EomLeftOutput>,
    pub(crate) eom_transition: Slot<EomTransitionOutput>,
    pub(crate) casscf_response: Slot<CasscfResponseOutput>,
    pub(crate) nac: Slot<NacOutput>,
    pub(crate) casscf_hessian_response: Slot<CasscfHessianResponseOutput>,
    pub(crate) casscf_cubic_response: Slot<CasscfCubicResponseOutput>,
    pub(crate) casscf_cubic_roots: Slot<CasscfCubicRootsOutput>,
    pub(crate) nevpt2_hessian_response: Slot<Nevpt2HessianResponseOutput>,
    pub(crate) nevpt2_hessian_skeleton: Slot<Nevpt2HessianSkeletonOutput>,
    pub(crate) nevpt2_eigenvector_response: Slot<Nevpt2EigenvectorResponseOutput>,
    pub(crate) nevpt2_cubic_skeleton: Slot<Nevpt2CubicSkeletonOutput>,
    pub(crate) nevpt2_cubic_response: Slot<Nevpt2CubicResponseOutput>,
    pub(crate) hessian: Slot<HessianOutput>,
    pub(crate) cubic: Slot<CubicOutput>,
    pub(crate) mp2_pairs: Slot<Mp2PairsOutput>,
    pub(crate) mp2: Slot<Mp2Output>,
    pub(crate) mp2_density: Slot<Mp2DensityOutput>,
    pub(crate) mp2_lagrangian: Slot<Mp2LagrangianOutput>,
    pub(crate) mp2_response: Slot<Mp2ResponseOutput>,
    pub(crate) mo_store: Slot<crate::steps::mo_store::MoStoreOutput>,
    pub(crate) hessian_shell: Slot<crate::steps::hessian_shell::HessianShellOutput>,
    pub(crate) multipoles: Slot<MultipolesOutput>,
    pub(crate) mp2_hessian_amplitudes:
        Slot<crate::steps::mp2::hessian::amplitudes::Mp2HessianAmplitudesOutput>,
    pub(crate) mp2_hessian_response:
        Slot<crate::steps::mp2::hessian::response::Mp2HessianResponseOutput>,
    pub(crate) rasci: Slot<CasciOutput>,
    pub(crate) rasscf: Slot<CasscfOutput>,
    /// The localization's tests' probe of its sweep body.
    #[cfg(test)]
    pub(crate) localization_probe: Slot<crate::steps::scf::localization::tests::ProbeOutput>,
    /// The NEVPT2 Hessian's kept tangents' probe.
    #[cfg(test)]
    pub(crate) kept_probe: Slot<crate::steps::nevpt2::hessian::kept_tests::ProbeOutput>,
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
    /// [`Backing::DryOnCards`] makes their handles and reads their caps as a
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
    /// [`MoleculeTable::occupations`]'s; a step's table's,
    /// [`Mp2Table`](crate::Mp2Table)'s, [`GuessTable`](crate::GuessTable)'s and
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
    #[expect(
        clippy::too_many_lines,
        reason = "the run's setup in the order its parts need one another: molecule, bases, counts, handles"
    )]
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
        for row in STEPS.iter().rev() {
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
            if config.written::<LocalizationStep>() {
                fb_localization_sys::check_library().map_err(Error::gpu)?;
            }
            if config.written::<Mp2Step>() {
                fb_mp2::check_library().map_err(Error::gpu)?;
            }
            if config.written::<CcsdStep>() || config.written::<EomStep>() {
                fb_cc::check_library().map_err(Error::gpu)?;
            }
            if config.written::<CasciStep>()
                || config.written::<CasscfStep>()
                || config.written::<crate::steps::casci::RasciStep>()
                || config.written::<crate::steps::casscf::RasscfStep>()
            {
                fb_ci::check_library().map_err(Error::gpu)?;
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
        #[expect(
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
        crate::steps::hessian_response::options::resolve_explicit(&mut config, &dims, host_cap);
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
            population: Slot::new(),
            densities: Slot::new(),
            one_electron_gradient: Slot::new(),
            df_gradient: Slot::new(),
            gradient: Slot::new(),
            one_electron_hessian: Slot::new(),
            one_electron_cubic: Slot::new(),
            cubic_response: Slot::new(),
            df_cubic: Slot::new(),
            df_hessian: Slot::new(),
            hessian_response: Slot::new(),
            response_hessian: Slot::new(),
            stability: Slot::new(),
            casci: Slot::new(),
            casscf: Slot::new(),
            ccsd: Slot::new(),
            nevpt2: Slot::new(),
            caspt2: Slot::new(),
            nevpt2_response: Slot::new(),
            ccsd_lambda: Slot::new(),
            ccsd_density: Slot::new(),
            ccsd_response: Slot::new(),
            ccsd_hessian_amplitudes: Slot::new(),
            ccsd_hessian_response: Slot::new(),
            eom: Slot::new(),
            eom_left: Slot::new(),
            eom_transition: Slot::new(),
            casscf_response: Slot::new(),
            nac: Slot::new(),
            casscf_hessian_response: Slot::new(),
            casscf_cubic_response: Slot::new(),
            casscf_cubic_roots: Slot::new(),
            nevpt2_hessian_response: Slot::new(),
            nevpt2_hessian_skeleton: Slot::new(),
            nevpt2_eigenvector_response: Slot::new(),
            nevpt2_cubic_skeleton: Slot::new(),
            nevpt2_cubic_response: Slot::new(),
            hessian: Slot::new(),
            cubic: Slot::new(),
            mp2_pairs: Slot::new(),
            mp2: Slot::new(),
            mp2_density: Slot::new(),
            mp2_lagrangian: Slot::new(),
            mp2_response: Slot::new(),
            mo_store: Slot::new(),
            hessian_shell: Slot::new(),
            multipoles: Slot::new(),
            mp2_hessian_amplitudes: Slot::new(),
            mp2_hessian_response: Slot::new(),
            rasci: Slot::new(),
            rasscf: Slot::new(),
            #[cfg(test)]
            localization_probe: Slot::new(),
            #[cfg(test)]
            kept_probe: Slot::new(),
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
/// (`docs/step.md`, "Reads and the optional read").
impl<S: Step<MainBus>> Reading<MainBus> for Option<S> {
    type Step = S;
    const OPTIONAL: bool = true;
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{CALCULATION, Config};

    /// Each of the retired `calculation` key's ten values is refused by
    /// name at its line, the message naming the tables that request its
    /// run, each a step's table (`docs/rules/steps.md`, "The step contract", the
    /// request's row).
    #[test]
    fn each_calculation_value_is_refused_naming_its_tables() {
        let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
        for (value, tables) in CALCULATION {
            let text = format!("log_level = \"info\"\ncalculation = \"{value}\"\n{base}");
            let error = Config::parse(&text, Path::new(".")).expect_err("refused");
            assert_eq!(
                error.kind,
                fb_core::error_handling::ErrorKind::InvalidConfig
            );
            assert_eq!(
                error.message,
                format!("config:2: calculation is no key: the run is its tables, {tables} here"),
            );
            for table in tables.split(" and ") {
                let table = table.trim_matches(['[', ']']);
                assert!(crate::registry::parsed(table).is_some(), "[{table}]");
            }
        }
    }

    /// A value of the wrong type is refused naming its key, the file and
    /// the line: in a step's table and a dotted one, and in `Config`'s own
    /// tables and its top-level keys (`docs/rules/core.md`, the config
    /// refusal's row).
    #[test]
    fn a_wrong_type_is_refused_naming_its_key_the_file_and_the_line() {
        let molecule = "[molecule]\nxyz = \"h2o.xyz\"\n";
        let basis = "[basis]\nname = \"cc-pvdz\"\n";
        for (text, line, key) in [
            (
                format!("{molecule}{basis}[scf]\nwrite = \"yes\"\n"),
                6,
                "[scf] write",
            ),
            (
                format!("{molecule}{basis}[scf]\n[scf.stability]\nroots = 1.5\n"),
                7,
                "[scf.stability] roots",
            ),
            (
                format!("sync_stages = 1\n{molecule}{basis}"),
                1,
                "sync_stages",
            ),
            (
                format!("{molecule}charge = \"one\"\n{basis}"),
                3,
                "[molecule] charge",
            ),
        ] {
            let error = Config::parse(&text, Path::new(".")).expect_err("refused");
            assert_eq!(
                error.kind,
                fb_core::error_handling::ErrorKind::InvalidConfig
            );
            let at = format!("config:{line}: {key}: invalid type");
            assert!(error.message.starts_with(&at), "{error}");
        }
    }
}
