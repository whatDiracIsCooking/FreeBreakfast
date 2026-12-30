//! `[scf]`, the `scf` step's options ([`ScfTable`]), beside the step, in
//! a module of its own since `mod.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Result};
use fb_orbital_opt::follow::Follow;
use fb_orbital_opt::gdm::Algorithm;
use fb_scf::{Accelerator, DIIS_HISTORY_MAX, EDIIS_HISTORY_MAX};
use serde::Deserialize;

use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, Table};
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;

/// `[scf]`: every key at its default when absent.
///
/// ```
/// use std::path::Path;
/// use fb_orbital_opt::gdm::Algorithm;
/// use fb_scf::Accelerator;
/// use fb_steps::{Config, ScfStep};
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[scf]\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().options::<ScfStep>().clone();
/// assert_eq!((scf.max_iterations, scf.diis_history), (100, 8));
/// assert_eq!((scf.fp32_until, scf.max_fp32_iterations), (1e-3, 20));
/// assert_eq!(scf.accelerator, Accelerator::Cdiis);
/// assert_eq!((scf.cdiis_below, scf.ediis_above), (1e-5, 1.0));
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [scf]\naccelerator = \"ediis+cdiis\"\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().options::<ScfStep>().clone();
/// assert_eq!(scf.accelerator, Accelerator::EdiisCdiis);
/// assert_eq!(scf.algorithm, Algorithm::Diis);
/// assert_eq!((scf.switch_below, scf.max_diis_iterations), (1e-2, 50));
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [scf]\nalgorithm = \"diis+gdm\"\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().options::<ScfStep>().clone();
/// assert_eq!(scf.algorithm, Algorithm::DiisGdm);
/// assert!(!scf.follow_instability);
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [scf]\nalgorithm = \"diis+trah\"\n";
/// let scf = Config::parse(text, Path::new(".")).unwrap().options::<ScfStep>().clone();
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
    /// hard cases (`docs/measured/scf.md`, "Which path for
    /// which case").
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
    /// Davidson at one root, `[scf.stability]`'s `tolerance` and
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
    /// leaves its fp32 J/K calls: the turns before it build J and K by
    /// the fp32 pass, and the first turn whose residual is under the bar,
    /// or the `max_fp32_iterations`-th fp32 turn if it comes first, resets
    /// the DIIS subspace and runs fp64 passes to convergence, so the
    /// converged orbitals, density and energy are the fp64 loop's. Without
    /// `[eri] fp32_copy` the key is read and moves nothing. Positive.
    /// Default 1e-3, three to five times the fp32 pass's floor in the
    /// residual (`docs/measured/scf.md`, "The fp32
    /// pass's floor and what it bought").
    pub fp32_until: f64,
    /// With `[eri] fp32_copy`, the most fp32 turns: the loop leaves its
    /// fp32 J/K calls after this many though its residual is not under
    /// `fp32_until`, as it never is with the bar under the fp32 pass's
    /// floor. Without `[eri] fp32_copy` the key is read and moves nothing.
    /// At least 1, and may exceed `max_iterations`. Default 20, twice the
    /// turns gly10 takes to reach the default bar: an fp32 turn costs
    /// about an eighth of an fp64 one, so a late switch costs little and
    /// an early one forgoes cheap turns (`docs/measured/scf.md`,
    /// "The fp32 pass's floor and what it bought").
    pub max_fp32_iterations: usize,
    /// Whether the `scf` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `scf` step writes its files at its end, `scf.json`, `orbitals.npy`, `orbital_energies.npy` and, for an open
    /// shell, `fock.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for ScfTable {
    fn default() -> Self {
        Self {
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
        }
    }
}

impl Table for ScfTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Refuse an `[mo_store]` load beside an `[scf]` that does not load;
    /// where the config asks for the SCF, a value out of range,
    /// `InvalidConfig` naming the key, and GDM or TRAH beside `[eri]
    /// fp32_copy` or at an open shell (`dims`), and TRAH and
    /// `follow_instability` at an open shell or beside `[eri] mode =
    /// "conventional"`, `Unsupported` naming the key and, for the spin,
    /// `[molecule]`'s line.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        // The MO store's blocks are in the writing run's orbitals, whose
        // signs another SCF need not share: a reader that multiplies them
        // into its own orbitals' vectors (the explicit orbital Hessian)
        // needs that SCF.
        if config.loads("mo_store") && !config.loads("scf") {
            return Err(Error::config(
                "[mo_store] load = true beside an [scf] that does not load: the MO store \
                 is in the orbitals of the run that wrote it, whose signs another SCF need \
                 not share; load [scf] from the same run",
            ));
        }
        if config.method().is_none() {
            return Ok(());
        }
        let at = config.tables.at(ScfStep::TABLE).unwrap_or_default();
        self.excluded(config, dims, at)?;
        self.out_of_range(at)
    }
}

impl ScfTable {
    /// Refuse, `Unsupported`, what `follow_instability` and the algorithm
    /// exclude: an open shell, the conventional ERI, the fp32 copy.
    fn excluded(&self, config: &Config, dims: &Dims, at: &str) -> Result<()> {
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
        let fp32 = config.options::<EriStep>().fp32_copy;
        if matches!(self.algorithm, Algorithm::Gdm | Algorithm::Trah) && fp32 {
            return Err(Error::unsupported(format!(
                "{at}: [scf] algorithm = \"{name}\" beside [eri] fp32_copy: its turns are \
                 fp64, and \"diis+{name}\" ends the fp32 passes at its switch"
            )));
        }
        Ok(())
    }

    /// Refuse, `InvalidConfig` naming the key, a value out of its range.
    fn out_of_range(&self, at: &str) -> Result<()> {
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

/// The loop's options: the `[scf]` table's keys, checked by its parser,
/// `[eri] fp32_copy`, and `[scf] follow_instability`'s `follow`.
pub(super) fn options_of(
    table: &ScfTable,
    shared: &Shared,
    follow: Option<Follow>,
) -> fb_scf::Options {
    fb_scf::Options {
        max_iterations: table.max_iterations,
        energy_tolerance: table.energy_tolerance,
        commutator_tolerance: table.commutator_tolerance,
        diis_history: table.diis_history,
        accelerator: table.accelerator,
        cdiis_below: table.cdiis_below,
        ediis_above: table.ediis_above,
        fp32_until: table.fp32_until,
        max_fp32_iterations: table.max_fp32_iterations,
        fp32: shared.options::<EriStep>().fp32_copy,
        algorithm: table.algorithm,
        switch_below: table.switch_below,
        max_diis_iterations: table.max_diis_iterations,
        follow,
    }
}
