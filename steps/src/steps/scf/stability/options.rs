//! `[scf.stability]`, the `stability` step's options ([`StabilityTable`]),
//! beside the step, in a module of its own since `stability.rs` is at its
//! length's ceiling.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::scf::stability::StabilityStep;

/// `[scf.stability]`: the RHF solution's stability check after the SCF, the
/// lowest eigenvalues of the real singlet orbital Hessian (RHF → RHF), the
/// triplet one (RHF → UHF), or both, at the converged orbitals
/// ([`StabilityStep`](crate::StabilityStep)), every key at its default
/// when absent. Its presence plans the `stability` step, beside no
/// `calculation` or `calculation = "rhf"`, `"localization"`, `"gradient"`
/// or `"hessian"`. At an open shell the check is ROHF → ROHF, `kind =
/// "singlet"`'s; setup refuses `"triplet"` and `"both"` there,
/// `Unsupported` at the line of `[molecule]`'s spin: ROHF → UHF is not
/// built. A key out of range is
/// `InvalidConfig`, naming it.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, StabilityKind, StabilityStep};
///
/// let base = "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(!config.written::<StabilityStep>());
/// let config = Config::parse(&format!("{base}[scf.stability]\nroots = 5\n"), Path::new(".")).unwrap();
/// let table = config.options::<StabilityStep>();
/// assert_eq!((table.roots, table.tolerance, table.max_iterations), (5, 1e-5, 100));
/// assert_eq!(table.kind, StabilityKind::Singlet);
/// let gradient = base.replace("\"rhf\"", "\"gradient\"") + "[scf.stability]\nkind = \"both\"\n";
/// let config = Config::parse(&gradient, Path::new(".")).unwrap();
/// assert_eq!(config.options::<StabilityStep>().kind, StabilityKind::Both);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct StabilityTable {
    /// Which Hessian the check diagonalizes ([`StabilityKind`]). Default
    /// `"singlet"`, RHF → RHF.
    pub kind: StabilityKind,
    /// The lowest eigenvalues found, each kind's, at least 1 and at most the rotations
    /// (`fb_scf::OrbitalHessian::rotations`, `n_vir n_occ` at a closed shell). Default 1: the verdict rests on the lowest alone.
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
        }
    }
}

impl Table for StabilityTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the document wrote `[scf.stability]`: refuse an open shell's
    /// `"triplet"` and `"both"`, `Unsupported` at `[molecule]`'s spin
    /// line; `roots` of 0 or past the rotations, a tolerance that is not a positive finite
    /// number and a `max_iterations` of 0, `InvalidConfig` naming the key.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<StabilityStep>() {
            return Ok(());
        }
        let molecule = &config.molecule;
        if dims.n_alpha != dims.n_beta && self.kind != StabilityKind::Singlet {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [scf.stability] checks an open shell's ROHF \
                 alone, kind = \"singlet\"; ROHF → UHF is not built",
                molecule.at, molecule.multiplicity
            )));
        }
        let at = config.tables.at(StabilityStep::TABLE).unwrap_or_default();
        let (n, a, b) = (dims.n_ao, dims.n_alpha.min(dims.n_ao), dims.n_beta);
        let rotations = fb_scf::OrbitalHessian::rotations((n, a, b.min(a)));
        if self.roots == 0 || self.roots > rotations {
            return Err(Error::config(format!(
                "{at}: [scf.stability] roots = {}, not between 1 and the {rotations} rotations",
                self.roots
            )));
        }
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [scf.stability] tolerance = {}, which is not a positive finite number",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [scf.stability] max_iterations is at least 1"
            )));
        }
        Ok(())
    }
}

/// `[scf.stability] kind`: which real orbital Hessian of the RHF solution the
/// check diagonalizes, at the same `roots`, `tolerance` and
/// `max_iterations` (`fb_scf::OrbitalHessian`, its singlet product and
/// its triplet mode). Another value is refused `InvalidConfig` at the key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StabilityKind {
    /// `"singlet"`: RHF → RHF, `A + B`; at an open shell ROHF → ROHF.
    #[default]
    Singlet,
    /// `"triplet"`: RHF → UHF, the triplet `A + B`, with no Coulomb term.
    Triplet,
    /// `"both"`: the singlet's, then the triplet's.
    Both,
}
