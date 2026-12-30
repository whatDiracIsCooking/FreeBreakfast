//! `[casscf]`, the `casscf` step's options ([`CasscfTable`]), and its
//! record, `casscf.json`, in a module of their own beside the step.

use std::path::PathBuf;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::solve::{Options, resolved};
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{casci, ras};
use serde::Deserialize;

use super::CasscfStep;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::check_file;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::response::{Nevpt2ResponseStart, Nevpt2ResponseStep};
use crate::steps::selection::Space;
use crate::{Hessian, Scf};
use fb_core::primitives::triangle_len;

/// The `[casscf]` table configures the state-averaged DF-CASSCF from the
/// SCF's orbitals, RHF or ROHF, an active space named by index
/// ([`CasscfStep`](crate::CasscfStep)), the run's method.
///
/// `ncas` and `nelecas` are required; every other key has its default, the
/// loop's the C++ tree's ([`Options`]). A key out of range is `InvalidConfig`
/// at setup, naming it.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CasscfStart, CasscfStep, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let text = format!("{base}[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\nweights = [0.7, 0.3]\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// let table = config.options::<CasscfStep>();
/// assert_eq!((table.ncas, table.nelecas, table.nroots), (Some(4), Some(4), 2));
/// assert_eq!((table.conv_tol, table.conv_tol_grad, table.max_cycle), (1e-10, 1e-6, 50));
/// assert_eq!(table.start, CasscfStart::Scf);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CasscfTable {
    /// The active orbitals' count, at least 1. Required.
    pub ncas: Option<usize>,
    /// The active electrons, of which `N_α − N_β` is the molecule's 2S
    /// (`[molecule] multiplicity` less 1): a count that does not fit
    /// `ncas` at that spin is refused. Required.
    pub nelecas: Option<usize>,
    /// The active orbitals' 0-based indices in the start's order, `ncas`
    /// of them; empty, the default, the frontier orbitals, the `ncas`
    /// above the `(N − nelecas) / 2` lowest, as `[casci] active`.
    pub active: Vec<usize>,
    /// The lowest roots of the molecule's spin averaged, at least 1 and at
    /// most the determinants of the space. Default 1.
    pub nroots: usize,
    /// The roots' weights, `nroots` non-negative numbers summing to 1
    /// within 1e-12; empty, the default, equal ones.
    pub weights: Vec<f64>,
    /// β of the dynamic weights, Eh⁻¹, above 0: each root's weight
    /// sech²(β (E_r − E_0)) normalized, set from the roots' energies
    /// ([`DynamicWeights`]; `docs/casscf.md`, "Dynamic weights"). Absent,
    /// the default, the weights are fixed; refused beside `weights`.
    pub dynamic_weights_beta: Option<f64>,
    /// |ΔE| of the weighted energy at convergence, hartree, above 0.
    /// Default 1e-10.
    pub conv_tol: f64,
    /// ‖g‖ at convergence, above 0. Default 1e-6; each root's energy is
    /// first order in it.
    pub conv_tol_grad: f64,
    /// Macro iterations, rejected ones included, at least 1. Default 50.
    pub max_cycle: usize,
    /// Where the orbitals and the CI start ([`CasscfStart`]). Default
    /// `"scf"`.
    pub start: CasscfStart,
    /// Beside `start = "input"`, the directory of the run before
    /// `input`'s, a dynamics step's two back, a relative path the config's
    /// directory's: the loop starts from orbitals extrapolated over the
    /// two, C = orth(2 C₁′ − C₀′) in this run's overlap, C₁ `input`'s
    /// `casscf_orbitals.npy` and C₀ this directory's, each rotated into
    /// C₁'s frame carried to this geometry (`docs/step_files.md`, "The
    /// CASSCF's start"); the CI is still `input`'s. Beside
    /// `[nevpt2_response] start = "input"`, where this directory holds a
    /// `nevpt2_response.json`, each QD column's start is extrapolated over
    /// the two too, 2 T(λ₁) − T(λ₀), λ₁ `input`'s and λ₀ this directory's,
    /// each carried straight to this geometry (`docs/nevpt2_gradient.md`,
    /// "Config"). Absent, the default, the start is `input`'s alone.
    pub earlier_input: Option<PathBuf>,
    /// The Z-vector's absolute bound on its true residual, above 0, where a
    /// state average's gradient takes one (`casscf_response`,
    /// `docs/casscf_gradient.md`, "Config"). Default 1e-10.
    pub response_tolerance: f64,
    /// How that Z-vector, and a QD-NEVPT2 state's and coupling's, is
    /// solved ([`ResponseSolve`]). Default `"block"`.
    pub response_solve: ResponseSolve,
    /// Whether the `casscf` step reads its files from the run's input
    /// instead of doing its work. Default false; refused beside `start =
    /// "input"`.
    pub load: bool,
    /// Whether the `casscf` step writes its files at its end; absent, the
    /// step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

/// `[casscf] start`: where the loop's orbitals and CI start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CasscfStart {
    /// The SCF's orbitals, and the CI solver's own guesses.
    #[default]
    Scf,
    /// An earlier run's `casscf_orbitals.npy`, `n_ao × n_ao`, and
    /// `casscf_ci.npy`, `dim × nroots`, read from `input`: its columns
    /// taken by `active` and the core as the SCF's would be (left out,
    /// `active` is the frontier, which over the file is its own core and
    /// active columns), and its CI the first solve's guess. The orbitals
    /// are carried into this run's overlap block by block, the core, the
    /// active orbitals and the virtuals each orthonormalized by Löwdin
    /// with the blocks before it projected out, so a file from a nearby
    /// geometry in the same basis starts the loop there; with
    /// [`CasscfTable::earlier_input`], from orbitals extrapolated over the
    /// file and an earlier run's. A start, not a
    /// load: the loop runs from it. Setup refuses it with no `input`, and
    /// with either file missing or of another shape; the step, where it
    /// starts, beside a `casscf.json` in `input` whose `ncas`, `nelecas`
    /// or `n_core` is not this config's space's.
    Input,
}

/// `[casscf] response_solve`: which solve a state average's Z-vector
/// takes (`docs/casscf_gradient.md`, "The state-averaged Lagrangian").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseSolve {
    /// The CI-relaxed Hessian's, the CI response solved inside each
    /// product ([`fb_mcscf::zvector`]).
    #[default]
    Block,
    /// The coupled orbital–CI `pcg` ([`fb_mcscf::coupled`]), more products
    /// and no inner CI solve. Setup refuses it at one root, beside
    /// `dynamic_weights_beta`, at weights that rotate a pair of roots,
    /// beside `[nevpt2_response] start = "input"`, and beside a NEVPT2
    /// `[hessian]`.
    Coupled,
}

impl Default for CasscfTable {
    fn default() -> Self {
        let loop_options = Options::default();
        CasscfTable {
            ncas: None,
            nelecas: None,
            active: Vec::new(),
            nroots: 1,
            weights: Vec::new(),
            dynamic_weights_beta: None,
            conv_tol: loop_options.conv_tol,
            conv_tol_grad: loop_options.conv_tol_grad,
            max_cycle: loop_options.max_cycle,
            start: CasscfStart::Scf,
            earlier_input: None,
            response_tolerance: RESPONSE_TOLERANCE,
            response_solve: ResponseSolve::Block,
            load: false,
            write: None,
        }
    }
}

/// `response_tolerance`'s default, the Z-vector's bound on its true
/// residual.
const RESPONSE_TOLERANCE: f64 = 1e-10;

/// The start's orbitals' file, `n_ao × n_ao`, which the step writes and
/// `[casci] start = "input"` reads too.
pub(crate) const ORBITALS: &str = "casscf_orbitals.npy";
/// The start's CI's file, `dim × nroots`, which the step writes.
pub(super) const CI: &str = "casscf_ci.npy";

impl CasscfTable {
    /// The active space the table names over `dims`' SCF
    /// ([`Space::new`]), a refusal at the table's line.
    pub(crate) fn space(&self, config: &Config, dims: &Dims) -> Result<Space> {
        let at = config.tables.at(CasscfStep::TABLE).unwrap_or_default();
        let keys = (self.ncas, self.nelecas, &self.active[..]);
        Space::new(
            CasscfStep::TABLE,
            keys,
            (dims.n_alpha, dims.n_beta, dims.n_ao),
        )
        .map_err(|e| Error::config(format!("{at}: {}", e.message)))
    }

    /// The loop's options.
    ///
    /// # Errors
    /// [`DynamicWeights::new`]'s, for a `dynamic_weights_beta` setup
    /// refuses first.
    pub(crate) fn options(&self) -> Result<Options> {
        Ok(Options {
            conv_tol: self.conv_tol,
            conv_tol_grad: self.conv_tol_grad,
            max_cycle: self.max_cycle,
            dynamic_weights: self.dynamic_weights()?,
        })
    }

    /// `dynamic_weights_beta`'s weights, if given.
    ///
    /// # Errors
    /// [`DynamicWeights::new`]'s, which setup refuses first.
    pub(crate) fn dynamic_weights(&self) -> Result<Option<DynamicWeights>> {
        self.dynamic_weights_beta
            .map(DynamicWeights::new)
            .transpose()
    }
}

/// A CI vector's length over `space`, restricted by `spec` where given,
/// in the full layout.
///
/// # Errors
/// [`casci::determinants`]' refusals.
pub(super) fn dim(space: &Space, spec: Option<&ras::Spec>) -> Result<usize> {
    let ((alpha, beta), spaces) = casci::determinants(space.n_act, space.electrons, spec)?;
    Ok(spaces.map_or(alpha.count() * beta.count(), |(s, _)| s.dimension()))
}

impl Table for CasscfTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the document wrote `[casscf]`: refuse a space that does not
    /// fit the SCF ([`Space::new`]), `nroots` of 0 or past the
    /// determinants of the space, `weights` not an average or beside
    /// `dynamic_weights_beta` ([`resolved`]), `dynamic_weights_beta` not
    /// above 0 ([`DynamicWeights::new`]), `conv_tol` or `conv_tol_grad` not above 0,
    /// `max_cycle` of 0, `response_tolerance` not above 0,
    /// `response_solve = "coupled"` where [`ResponseSolve::Coupled`] says, `start =
    /// "input"` beside `load`, with no
    /// `input` or with a file of it missing or of another shape, and
    /// `earlier_input` without `start = "input"`, or with its orbitals
    /// missing, or its orbitals, CI or record (where it holds them) not
    /// `input`'s frame: another basis, space or roots;
    /// `InvalidConfig` naming the key. A carried record of another space
    /// is the step's own refusal, `carried`, where it starts.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<CasscfStep>() {
            return Ok(());
        }
        let space = self.space(config, dims)?;
        let at = config.tables.at(CasscfStep::TABLE).unwrap_or_default();
        let refused = |key: &str, why: String| Error::config(format!("{at}: [casscf] {key}{why}"));
        let (na, nb) = space.electrons;
        let m = StringSet::new(space.n_act, na)?.count();
        let distinct = match na == nb {
            true => triangle_len(m),
            false => m * StringSet::new(space.n_act, nb)?.count(),
        };
        if self.nroots == 0 || self.nroots > distinct {
            return Err(refused(
                "nroots",
                format!(
                    " = {}, not between 1 and the space's {distinct} determinants",
                    self.nroots
                ),
            ));
        }
        let dynamic = self
            .dynamic_weights()
            .map_err(|e| refused("dynamic_weights_beta", format!(": {e}")))?;
        let weights = resolved(&self.weights, self.nroots, dynamic)
            .map_err(|e| refused("weights", format!(": {e}")))?;
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.response_tolerance) {
            return Err(refused(
                "response_tolerance",
                format!(" = {:e}: it must be above 0", self.response_tolerance),
            ));
        }
        if !positive(self.conv_tol) || !positive(self.conv_tol_grad) || self.max_cycle == 0 {
            return Err(refused(
                "conv_tol, conv_tol_grad and max_cycle",
                format!(
                    " are {:e}, {:e} and {}: each must be above 0",
                    self.conv_tol, self.conv_tol_grad, self.max_cycle
                ),
            ));
        }
        if let Some(why) = coupled(config, self, &weights) {
            return Err(refused(
                "response_solve = \"coupled\"",
                format!(" is refused {why}"),
            ));
        }
        if self.start == CasscfStart::Input {
            let refused = |why: String| refused("start = \"input\"", format!(": {why}"));
            if self.load {
                return Err(refused("refused beside load = true".to_owned()));
            }
            let Some(input) = &config.input else {
                return Err(refused(format!(
                    "no input is set, the directory {ORBITALS} and {CI} are read from"
                )));
            };
            check_file(input, ORBITALS, &[dims.n_ao, dims.n_ao], refused)?;
            check_file(input, CI, &[dim(&space, None)?, self.nroots], refused)?;
            if let Some(earlier) = &self.earlier_input {
                let refused =
                    |why: String| Error::config(format!("{at}: [casscf] earlier_input: {why}"));
                let beside = |file: &'static str| {
                    move |why: String| {
                        refused(format!(
                            "{why}, beside '{}': the two runs' frames differ",
                            input.join(file).display()
                        ))
                    }
                };
                check_file(earlier, ORBITALS, &[dims.n_ao, dims.n_ao], beside(ORBITALS))?;
                if earlier.join(CI).is_file() {
                    check_file(earlier, CI, &[dim(&space, None)?, self.nroots], beside(CI))?;
                }
                let over = (None, self.nroots);
                super::record::held(CasscfStep::TABLE, &earlier.join(RECORD), &space, over)
                    .map_err(|e| beside(RECORD)(e.message))?;
            }
        } else if self.earlier_input.is_some() {
            return Err(refused(
                "earlier_input",
                " is refused without start = \"input\", whose orbitals it extrapolates with"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Why `table`'s coupled solve is refused under `config`, if it names
/// it: at one root, with dynamic weights, at `weights` that rotate a
/// pair, or beside a carried start, none of which it takes, or beside a
/// NEVPT2 Hessian, whose Lagrangians it does not reach.
fn coupled(config: &Config, table: &CasscfTable, weights: &[f64]) -> Option<&'static str> {
    let start = config.options::<Nevpt2ResponseStep>().start == Nevpt2ResponseStart::Input;
    let why = match () {
        () if table.response_solve == ResponseSolve::Block => return None,
        () if table.nroots < 2 => "at one root: it is a state average's",
        () if table.dynamic_weights_beta.is_some() => {
            "beside dynamic_weights_beta: it takes no dynamic weights"
        }
        () if rotating_pairs(weights).any(|r| r) => {
            "at weights that rotate a pair of roots: it takes no rotation rows"
        }
        () if start => "beside [nevpt2_response] start = \"input\": it takes no start",
        () if config.written::<Nevpt2Step>() && config.written::<Hessian<Scf>>() => {
            "beside a NEVPT2 [hessian]: its solves are the block solve's"
        }
        () => return None,
    };
    Some(why)
}

/// `casscf.json`'s name.
pub(super) const RECORD: &str = "casscf.json";
/// The canonical orbital energies' file, `n_ao`.
pub(super) const ORBITAL_ENERGIES: &str = "casscf_orbital_energies.npy";
/// The roots' 1-RDMs' file, `nroots × ncas × ncas`.
pub(super) const RDM1: &str = "casscf_rdm1.npy";
