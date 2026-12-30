//! `[ccsd]`, the `ccsd` step's options ([`CcsdTable`]), beside the step,
//! in a module of its own as `[mp2]`'s is.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::flow::Step;
use fb_recipes::diis::FB_DIIS_SOLVE_MAX_DIM;
use serde::Deserialize;

use super::CcsdStep;
use super::cut::Cut;
use super::gradient::{CcsdLambdaStep, CcsdResponseStep};
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Row, Table};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::eri::EriStep;
use crate::steps::mp2::Mp2Step;

/// The `[ccsd]` table configures the closed-shell DF-CCSD correlation energy
/// at the converged DF-RHF, over the SCF's own fitted ERI through the MO
/// store.
///
/// Every key is at its default when absent (`docs/ccsd.md`, "Config"). There
/// is no aux basis of its own. Setup refuses, each before anything is
/// allocated: an open shell, `Unsupported` at `[molecule]`'s spin line;
/// `[eri] mode = "conventional"`, `Unsupported` naming that key; `[ccsd]`
/// beside `[mp2]`, `[casci]` or `[casscf]`, `InvalidConfig` naming both; a
/// frozen count at or past the occupied orbitals, a basis with no virtual
/// orbital, a tolerance that is not a positive finite number, a `diis_space`
/// of 0 or past the solve's bound and a `mem_per_gpu` under the least,
/// `InvalidConfig` naming the key; dimensions past the 32-bit extents the
/// phases and the DIIS ring take, `Unsupported`. An unknown key is refused as
/// parsing refuses one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CcsdStep, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let text = format!("{base}[ccsd]\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// let ccsd = config.options::<CcsdStep>();
/// assert_eq!((ccsd.frozen_core, ccsd.mem_per_gpu), (None, None));
/// assert_eq!((ccsd.max_iterations, ccsd.diis_space), (100, 8));
/// assert_eq!((ccsd.energy_tolerance, ccsd.amplitude_tolerance), (1e-10, 1e-8));
/// let text = format!("{base}[ccsd]\nfrozen_core = false\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<CcsdStep>().frozen_core, Some(0));
/// let error = Config::parse(&format!("{base}[ccsd]\naux_basis = \"x\"\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:8: unknown field `aux_basis`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CcsdTable {
    /// The occupied orbitals left out of the correlation, the lowest in
    /// energy, spelled as `[mp2] frozen_core` is: `true`, the default, the
    /// chemical core ([`Dims::n_core`]), held as `None`; `false`, none,
    /// `Some(0)`; an integer N, the lowest N. A count at or past the
    /// occupied orbitals is refused.
    #[serde(deserialize_with = "crate::steps::mp2::options::frozen_core")]
    pub frozen_core: Option<usize>,
    /// Bytes of each GPU the resident tensors (`t1`, `t2`, `u`, `(ia|jb)`,
    /// F̃'s blocks, the three resident slabs and the residual's result)
    /// and the three phases' one scratch are cut within, the same grant on
    /// every GPU. Absent, the larger of [`DEFAULT_MEM_PER_GPU`] and what
    /// each step takes at the default widths beside its resident tensors,
    /// never under its least, a function of the dimensions alone: `ccsd`
    /// the residual phase's blocks of 8 occupied orbitals with `B̃_vv`
    /// held beside them; `ccsd_lambda` and `ccsd_density` the density phase's
    /// batches of 128 aux rows; each bounded by the orbitals or the rows
    /// there are. Set under a step's least, refused, naming the bytes and
    /// the resident `t2`'s.
    ///
    /// [`DEFAULT_MEM_PER_GPU`]: crate::DEFAULT_MEM_PER_GPU
    pub mem_per_gpu: Option<u64>,
    /// Turns before a run that has not converged is an error naming the
    /// last `|ΔE|` and `‖Δt‖`. Default 100.
    pub max_iterations: usize,
    /// Hartree: the bound on the last turn's `|ΔE|`. Default 1e-10.
    pub energy_tolerance: f64,
    /// The bound on the last Jacobi update's 2-norm over `[t1, t2]`.
    /// Default 1e-8.
    pub amplitude_tolerance: f64,
    /// The DIIS ring's pairs, from 1 to one under the solve's bound
    /// (`fb_recipes::diis::FB_DIIS_SOLVE_MAX_DIM`). Default 8.
    pub diis_space: usize,
    /// Whether the `ccsd` step reads its files from the run's input
    /// instead of iterating: `ccsd.json` and the amplitudes. Default
    /// false.
    pub load: bool,
    /// Whether the `ccsd` step writes its files at its end: absent,
    /// `ccsd.json` alone, the step's default ([`Config::writes`]); `true`,
    /// the amplitudes `ccsd_t1.npy` and `ccsd_t2.npy` too; `false`,
    /// nothing.
    pub write: Option<bool>,
}

impl Default for CcsdTable {
    fn default() -> Self {
        CcsdTable {
            frozen_core: None,
            mem_per_gpu: None,
            max_iterations: 100,
            energy_tolerance: 1e-10,
            amplitude_tolerance: 1e-8,
            diis_space: 8,
            load: false,
            write: None,
        }
    }
}

impl CcsdTable {
    /// The occupied orbitals left out of the correlation at `dims`:
    /// `frozen_core`'s count, the chemical core's for `true`.
    #[must_use]
    pub fn frozen(&self, dims: &Dims) -> usize {
        self.frozen_core.unwrap_or(dims.n_core)
    }

    /// The device limit of a step that takes `wide` bytes at the default
    /// widths, never under its least: `mem_per_gpu`, or unset the larger
    /// of the default and `wide`.
    pub(crate) fn grant(&self, wide: u64) -> u64 {
        self.mem_per_gpu
            .unwrap_or(crate::DEFAULT_MEM_PER_GPU.max(wide))
    }

    /// Whether the amplitudes' files are held: written under `write =
    /// true`, read under `load`.
    pub(crate) fn amplitudes(&self) -> bool {
        self.write == Some(true) || self.load
    }
}

impl Table for CcsdTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the plan holds `ccsd`, the config writing `[ccsd]` or its
    /// method reading the step (`[eom]`'s), the refusals of the table's
    /// doc, in its order, each at `[ccsd]`'s line or, unwritten, the
    /// method's.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        let method = config.method();
        let reads = |m: &Row| (m.reads)().iter().any(|&(n, _)| n == CcsdStep::NAME);
        if !config.written::<CcsdStep>() && !method.is_some_and(reads) {
            return Ok(());
        }
        let at = (config.tables.at(CcsdStep::TABLE))
            .or_else(|| config.tables.at(method?.table))
            .unwrap_or_default();
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [ccsd] is the closed-shell DF-CCSD",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        if config.conventional() {
            return Err(Error::unsupported(format!(
                "{}: [eri] mode = \"conventional\": [ccsd] reads the fitted ERI of the \
                 preceding SCF, which the mode has not",
                config.tables.at(EriStep::TABLE).unwrap_or_default()
            )));
        }
        let beside = [
            (config.written::<Mp2Step>(), "mp2"),
            (config.written::<CasciStep>(), "casci"),
            (config.written::<CasscfStep>(), "casscf"),
        ];
        if let Some((_, other)) = beside.into_iter().find(|(written, _)| *written) {
            return Err(Error::config(format!(
                "{at}: [ccsd] beside [{other}]: a run has one correlated method"
            )));
        }
        let (frozen, n_occ) = (self.frozen(dims), dims.n_beta);
        if frozen >= n_occ {
            let spelled = self
                .frozen_core
                .map_or_else(|| "true".to_owned(), |n| n.to_string());
            return Err(Error::config(format!(
                "{at}: [ccsd] frozen_core = {spelled} freezes {frozen} of the {n_occ} occupied \
                 orbitals, which leaves none to correlate"
            )));
        }
        if dims.n_ao <= n_occ {
            return Err(Error::config(format!(
                "{at}: [ccsd]: the basis has no virtual orbital to correlate into"
            )));
        }
        for (key, value) in [
            ("energy_tolerance", self.energy_tolerance),
            ("amplitude_tolerance", self.amplitude_tolerance),
        ] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::config(format!(
                    "{at}: [ccsd] {key} = {value}, which is not a positive finite number"
                )));
            }
        }
        let most = FB_DIIS_SOLVE_MAX_DIM as usize - 1;
        if !(1..=most).contains(&self.diis_space) {
            return Err(Error::config(format!(
                "{at}: [ccsd] diis_space = {}, outside 1 to {most}, the DIIS solve's bound",
                self.diis_space
            )));
        }
        let (q, o, v) = (dims.eri.n_aux, n_occ - frozen, dims.n_ao - n_occ);
        let Some(cut) = Cut::extents(q, (frozen, o, v)) else {
            return Err(Error::unsupported(format!(
                "{at}: [ccsd]: {q} aux functions, {o} active occupied and {v} virtual orbitals \
                 are past the 32-bit extents the phases and the DIIS ring take"
            )));
        };
        let least = cut.least();
        if let Some(limit) = self.mem_per_gpu.filter(|&limit| limit < least) {
            return Err(Error::config(format!(
                "{at}: [ccsd] mem_per_gpu = {limit} is under the {least} bytes the resident \
                 tensors and the phases' least take, the resident t2 {} of them",
                cut.t2_bytes()
            )));
        }
        Ok(())
    }
}

/// The `[ccsd_lambda]` table configures the DF-CCSD gradient's Λ iteration,
/// the options of [`CcsdLambdaStep`](crate::CcsdLambdaStep).
///
/// Every key is at its default when absent (`docs/ccsd_gradient.md`,
/// "Config"). Its grant is `[ccsd] mem_per_gpu` and its ring `[ccsd]
/// diis_space`. A tolerance that is not a positive finite number and a
/// `max_iterations` of 0 are refused by setup, `InvalidConfig` naming the
/// key; an unknown key as parsing refuses one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CcsdLambdaStep, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let lambda = config.options::<CcsdLambdaStep>();
/// assert_eq!((lambda.tolerance, lambda.max_iterations), (1e-9, 100));
/// assert_eq!((lambda.load, lambda.write), (false, None));
/// let text = format!("{base}[ccsd_lambda]\ntolerance = 1e-10\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<CcsdLambdaStep>().tolerance, 1e-10);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CcsdLambdaTable {
    /// Λ's stopping rule: the bound on the largest element of the last
    /// Jacobi update over `[λ1, λ2]`. Default 1e-9.
    pub tolerance: f64,
    /// Turns before a run that has not converged is an error naming the
    /// last update's largest element. Default 100, `[ccsd]
    /// max_iterations`' default.
    pub max_iterations: usize,
    /// Whether the `ccsd_lambda` step reads its files from the run's
    /// input instead of iterating: `ccsd_lambda.json`, `ccsd_lambda_l1.npy`
    /// and `ccsd_lambda_l2.npy`. Default false.
    pub load: bool,
    /// Whether the `ccsd_lambda` step writes its files at its end;
    /// absent, the step's default, false ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for CcsdLambdaTable {
    fn default() -> Self {
        CcsdLambdaTable {
            tolerance: 1e-9,
            max_iterations: CcsdTable::default().max_iterations,
            load: false,
            write: None,
        }
    }
}

impl Table for CcsdLambdaTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Refuse a tolerance that is not a positive finite number and a
    /// `max_iterations` of 0, `InvalidConfig` naming the key at the
    /// table's line.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        let at = config.tables.at(CcsdLambdaStep::TABLE).unwrap_or_default();
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [ccsd_lambda] tolerance = {}, which is not a positive finite number",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [ccsd_lambda] max_iterations = 0: Λ takes a turn at least"
            )));
        }
        Ok(())
    }
}

/// The `[ccsd_response]` table configures the DF-CCSD gradient's Z-vector,
/// the options of [`CcsdResponseStep`](crate::CcsdResponseStep).
///
/// Every key is at its default when absent (`docs/ccsd_gradient.md`,
/// "Config"). A tolerance that is not a positive finite number is refused by
/// setup, `InvalidConfig` naming the key; an unknown key as parsing refuses
/// one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CcsdResponseStep, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let response = config.options::<CcsdResponseStep>();
/// assert_eq!((response.tolerance, response.load, response.write), (1e-10, false, None));
/// let text = format!("{base}[ccsd_response]\ntolerance = 1e-11\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<CcsdResponseStep>().tolerance, 1e-11);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CcsdResponseTable {
    /// The Z-vector's stopping rule: an absolute bound on the recurrence's
    /// residual norm, as `[mp2_response]`'s. Default 1e-10.
    pub tolerance: f64,
    /// Whether the `ccsd_response` step reads its files from the run's
    /// input instead of solving: `ccsd_response.json` and its arrays.
    /// Default false.
    pub load: bool,
    /// Whether the `ccsd_response` step writes its files at its end;
    /// absent, the step's default, false ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for CcsdResponseTable {
    fn default() -> Self {
        CcsdResponseTable {
            tolerance: 1e-10,
            load: false,
            write: None,
        }
    }
}

impl Table for CcsdResponseTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Refuse a tolerance that is not a positive finite number,
    /// `InvalidConfig` naming the key at the table's line.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        let at = config
            .tables
            .at(CcsdResponseStep::TABLE)
            .unwrap_or_default();
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [ccsd_response] tolerance = {}, which is not a positive finite number",
                self.tolerance
            )));
        }
        Ok(())
    }
}
