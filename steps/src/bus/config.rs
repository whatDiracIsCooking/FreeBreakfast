//! The config file as a type: [`Config`], its own tables, and the parse that
//! lifts each step's table out of the document.

use std::num::NonZeroU8;
use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, Result};
use fb_core::log::LogLevel;
use serde::Deserialize;

use super::ACCD;
#[cfg(doc)]
use super::Shared;
use crate::registry::{self, Entry, STEPS, StepKind, Tables};
use crate::steps::casscf::CasscfStep;
use crate::steps::eri::EriStep;
use crate::steps::eri::options::EriMode;

/// Holds the config file: one table per step, plus the run's molecule, basis
/// and resources.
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

/// Holds the `Options` of a step that has no options of its own: its `load`
/// and `write` alone.
///
/// Its table is named as the step is (`[overlap]`, `[core_hamiltonian]`,
/// `[orthogonalizer]`, `[metric]`, `[one_electron_gradient]`,
/// `[df_gradient]`, `[one_electron_hessian]`, `[one_electron_cubic]`,
/// `[df_cubic]`, `[cubic_response]`, `[casscf_cubic_response]`,
/// `[casscf_cubic_roots]`, `[mp2_pairs]`, `[mp2_density]`,
/// `[mp2_lagrangian]`, `[mo_store]`, `[mp2_hessian_amplitudes]`,
/// `[mp2_hessian_response]`; `docs/step_files.md`, "Config"). None is
/// required. In a run with a method it only tunes, and a table whose step the
/// plan does not hold is refused at its line, `InvalidConfig`
/// ([`plan`](crate::plan)); in a run with none it is a request.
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
        Self {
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
    pub fn parse(text: &str, dir: &Path) -> Result<Self> {
        Self::parse_in(text, dir, "config")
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

    /// The steps that must load beside a load of the step named `step`
    /// (its `NAME`), whose files are in the signs of their solve
    /// (`docs/step_files.md`, "Loading"); empty where there is none.
    #[must_use]
    pub fn gauge(&self, step: &str) -> &'static [&'static str] {
        registry::named(step).map_or(&[], |row| (row.gauge)(self))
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
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
        Self::parse_in(
            &text,
            path.parent().unwrap_or(Path::new(".")),
            &path.display().to_string(),
        )
    }

    /// [`Config::parse`], its refusals, `[molecule]`'s spin and the
    /// tables located in `file`.
    fn parse_in(text: &str, dir: &Path, file: &str) -> Result<Self> {
        let Lifted { span, rest, tables } = Lifted::of(text, file)?;
        let mut config = Self::own(text, file, span, rest)?;
        config.tables = tables;
        config.molecule.at = spin_at(text, file)?;
        text.clone_into(&mut config.text);
        config.join(dir);
        Ok(config)
    }

    /// `Config`'s own keys and tables, `rest` of the document at `span`,
    /// which refuses a key it does not have.
    fn own(
        text: &str,
        file: &str,
        span: std::ops::Range<usize>,
        rest: toml::de::DeTable<'_>,
    ) -> Result<Self> {
        Self::deserialize(toml::de::Deserializer::from(toml::Spanned::new(span, rest))).map_err(
            |e| {
                // Serde's refusal of an unknown key at the top lists `Config`'s
                // fields; the steps' tables the registry parses are accepted too.
                let mut error = located(text, file, &e);
                if error.message.contains("unknown field") && error.message.contains("`log_level`")
                {
                    for row in STEPS {
                        error.message.push_str(&format!(", `{}`", row.table));
                    }
                }
                error
            },
        )
    }

    /// Joins each relative path of the config to `dir`, the config's
    /// directory: `[molecule] xyz`, `input`, `output`, `[casscf]
    /// earlier_input`, and a basis that is no compiled-in name.
    fn join(&mut self, dir: &Path) {
        for path in [
            Some(&mut self.molecule.xyz),
            self.input.as_mut(),
            self.output.as_mut(),
        ]
        .into_iter()
        .flatten()
        .filter(|p| p.is_relative())
        {
            *path = dir.join(&*path);
        }
        for earlier in &mut self.options_mut::<CasscfStep>().earlier_input {
            // An absolute path stays itself.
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
        if !fb_io::basis::is_builtin_basis(&self.basis.name) {
            join(&mut self.basis.name);
        }
        if let Some(aux) = (self.options_mut::<EriStep>().aux_basis.as_mut())
            .filter(|aux| *aux != ACCD && !fb_io::basis::is_builtin_aux_basis(aux))
        {
            join(aux);
        }
    }
}

/// The 1-based line of `text` that byte `offset` is on.
fn line_at(text: &str, offset: usize) -> usize {
    text[..offset].matches('\n').count() + 1
}

/// The parser's `error` of `text` as an `InvalidConfig`, at its line of
/// `file` and led by its key ([`keyed`]).
fn located(text: &str, file: &str, error: &toml::de::Error) -> Error {
    let at = error.span().map_or(file.to_owned(), |s| {
        format!("{file}:{}", line_at(text, s.start))
    });
    Error::config(format!("{at}: {}", keyed(text, error)))
}

/// Where `text` set `[molecule]`'s spin, `<file>:<line>`: `multiplicity`'s
/// line, else `charge`'s, else the table's.
fn spin_at(text: &str, file: &str) -> Result<String> {
    // The text parsed as a `Config`, so it parses again.
    let spans: Spans = toml::from_str(text).map_err(|e| Error::config(e.to_string()))?;
    let table = &spans.molecule;
    let set = table.get_ref();
    let offset = set
        .multiplicity
        .as_ref()
        .or(set.charge.as_ref())
        .map_or(table.span().start, |k| k.span().start);
    Ok(format!("{file}:{}", line_at(text, offset)))
}

/// A config document with the steps' tables lifted out of it.
struct Lifted<'t> {
    /// The document's span.
    span: std::ops::Range<usize>,
    /// What is left, `Config`'s own keys and tables.
    rest: toml::de::DeTable<'t>,
    /// The steps' tables the registry parses, each its step's options.
    tables: Tables,
}

impl<'t> Lifted<'t> {
    /// Lifts the steps' tables the registry parses out of `text`, each
    /// into its step's options, refusing by name at its line of `file` a
    /// `calculation` key, a folded table and a bound step's name at the top.
    fn of(text: &'t str, file: &str) -> Result<Self> {
        let line = |offset: usize| line_at(text, offset);
        let located = |e: toml::de::Error| located(text, file, &e);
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
        Ok(Self { span, rest, tables })
    }
}

/// Each value the retired `calculation` key took, with the tables that
/// request its run (`docs/step.md`, "The four rules"): its refusal
/// names them.
pub(super) const CALCULATION: [(&str, &str); 10] = [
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
        for (key, value) in table {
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
