//! `[casscf]`, the `casscf` step's options ([`CasscfTable`]), and its
//! record, `casscf.json`, in a module of their own beside the step.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::solve::{Options, resolved};
use serde::{Deserialize, Serialize};

use super::{CasscfOutput, CasscfStep};
use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, Table};
use crate::steps::selection::Space;
use crate::steps::{check_file, input, read_record};

/// `[casscf]`: the state-averaged DF-CASSCF from the SCF's orbitals, RHF
/// or ROHF, an active space named by index
/// ([`CasscfStep`](crate::CasscfStep)), the run's method. `ncas` and
/// `nelecas` are required; every other key has its default, the loop's
/// the C++ tree's ([`Options`]). A key out of range is `InvalidConfig` at
/// setup, naming it.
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
    /// The Z-vector's absolute bound on its true residual, above 0, where a
    /// state average's gradient takes one (`casscf_response`,
    /// `docs/casscf_gradient.md`, "Config"). Default 1e-10.
    pub response_tolerance: f64,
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
    /// geometry in the same basis starts the loop there. A start, not a
    /// load: the loop runs from it. Setup refuses it with no `input`, and
    /// with either file missing or of another shape; the step, where it
    /// starts, beside a `casscf.json` in `input` whose `ncas`, `nelecas`
    /// or `n_core` is not this config's space's.
    Input,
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
            response_tolerance: RESPONSE_TOLERANCE,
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

/// A CI vector's length over `space`, in the full layout.
///
/// # Errors
/// [`StringSet::new`]'s.
pub(super) fn dim(space: &Space) -> Result<usize> {
    let (na, nb) = space.electrons;
    Ok(StringSet::new(space.n_act, na)?.count() * StringSet::new(space.n_act, nb)?.count())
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
    /// `max_cycle` of 0, `response_tolerance` not above 0, and `start =
    /// "input"` beside `load`, with no
    /// `input` or with a file of it missing or of another shape;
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
            true => m * (m + 1) / 2,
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
        resolved(&self.weights, self.nroots, dynamic)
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
            check_file(input, CI, &[dim(&space)?, self.nroots], refused)?;
        }
        Ok(())
    }
}

/// `casscf.json`'s name.
pub(super) const RECORD: &str = "casscf.json";
/// The canonical orbital energies' file, `n_ao`.
pub(super) const ORBITAL_ENERGIES: &str = "casscf_orbital_energies.npy";
/// The roots' 1-RDMs' file, `nroots × ncas × ncas`.
pub(super) const RDM1: &str = "casscf_rdm1.npy";

/// `casscf.json`: the space, the weighted energy, each root's energy and
/// ⟨S²⟩, the weights, ‖g‖, and the loop's counts; a load reads all but
/// the space, which it checks against `[casscf]`.
#[derive(Serialize, Deserialize)]
struct Record {
    ncas: usize,
    nelecas: usize,
    n_core: usize,
    energy: f64,
    energies: Vec<f64>,
    spin_squares: Vec<f64>,
    weights: Vec<f64>,
    gradient_norm: f64,
    macro_iterations: usize,
    hessian_products: usize,
    jk_passes: usize,
}

/// `casscf.json` built from `out`.
pub(super) fn record(out: &CasscfOutput, _: &Shared) -> serde_json::Value {
    let (na, nb) = out.space.electrons;
    let record = Record {
        ncas: out.space.n_act,
        nelecas: na + nb,
        n_core: out.space.n_core,
        energy: out.energy,
        energies: out.energies.to_vec(),
        spin_squares: out.spin_squares.to_vec(),
        weights: out.weights.to_vec(),
        gradient_norm: out.gradient_norm,
        macro_iterations: out.counts.0,
        hessian_products: out.counts.1,
        jk_passes: out.counts.2,
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// The start from `input`'s files held to their space: where `input` holds
/// a `casscf.json` (a start made elsewhere need not), its `ncas`,
/// `nelecas` and `n_core` are `space`'s, which the CI's shape alone need
/// not show (CAS(6, 4) and CAS(2, 4) of a singlet: 16 determinants each).
///
/// # Errors
/// `InvalidConfig` naming `[casscf] start = "input"` and the file for
/// another space; [`read_record`]'s for a record that cannot be read or
/// parsed.
pub(super) fn carried(shared: &Shared, space: &Space) -> Status {
    let path = input::<CasscfStep>(shared)?.join(RECORD);
    if !path.is_file() {
        return Ok(());
    }
    let r: Record = read_record::<CasscfStep, _>(shared, RECORD)?;
    same_space(&r, space).map_err(|why| {
        Error::config(format!(
            "[casscf] start = \"input\": '{}' is the record of {why}: the carried columns and \
             CI are another space's",
            path.display()
        ))
    })
}

/// `r`'s space against `space`: where they differ, both, the record's first.
fn same_space(r: &Record, space: &Space) -> std::result::Result<(), String> {
    let (na, nb) = space.electrons;
    match (r.ncas, r.nelecas, r.n_core) == (space.n_act, na + nb, space.n_core) {
        true => Ok(()),
        false => Err(format!(
            "CAS({}, {}) over a core of {}, not the config's CAS({}, {}) over {}",
            r.nelecas,
            r.ncas,
            r.n_core,
            na + nb,
            space.n_act,
            space.n_core
        )),
    }
}

/// `casscf.json` read back into `out`: refused, `InvalidConfig` naming
/// `[casscf]` and the file, where its space or its roots are not the
/// config's.
pub(super) fn set_record(out: &mut CasscfOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = crate::files::read_back::<CasscfStep, _>(RECORD, value)?;
    let (got, roots) = (r.energies.len(), out.energies.len());
    same_space(&r, &out.space)
        .and_then(
            |()| match [got, r.spin_squares.len(), r.weights.len()] == [roots; 3] {
                true => Ok(()),
                false => Err(format!("{got} roots, not the config's {roots}")),
            },
        )
        .map_err(|why| {
            Error::config(format!(
                "[casscf] load = true: '{RECORD}' is the record of {why}"
            ))
        })?;
    out.energies.copy_from_slice(&r.energies);
    out.spin_squares.copy_from_slice(&r.spin_squares);
    out.weights.copy_from_slice(&r.weights);
    (out.energy, out.gradient_norm) = (r.energy, r.gradient_norm);
    out.counts = (r.macro_iterations, r.hessian_products, r.jk_passes);
    Ok(())
}

/// The step's lines: the space and the solution, then one a root.
pub(super) fn report(out: &CasscfOutput) -> Vec<String> {
    let (na, nb) = out.space.electrons;
    let (macro_iterations, products, passes) = out.counts;
    let head = format!(
        "casscf: CAS({}, {}) over a core of {}, {na} alpha and {nb} beta active electrons; \
         E = {:.10} Eh, |g| = {:.3e}; {macro_iterations} macro iterations, {products} Hessian \
         products, {passes} J/K passes",
        na + nb,
        out.space.n_act,
        out.space.n_core,
        out.energy,
        out.gradient_norm
    );
    std::iter::once(head)
        .chain((0..out.energies.len()).map(|k| {
            format!(
                "casscf: root {k}: weight {:.6}, E = {:.10} Eh, <S^2> = {:.6}",
                out.weights[k], out.energies[k], out.spin_squares[k]
            )
        }))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Record, same_space};
    use crate::steps::selection::Space;

    /// A record of `(ncas, nelecas, n_core)`, its other fields one root's.
    fn record((ncas, nelecas, n_core): (usize, usize, usize)) -> Record {
        Record {
            ncas,
            nelecas,
            n_core,
            energy: 0.0,
            energies: Vec::from([0.0]),
            spin_squares: Vec::from([0.0]),
            weights: Vec::from([1.0]),
            gradient_norm: 0.0,
            macro_iterations: 2,
            hessian_products: 0,
            jk_passes: 0,
        }
    }

    /// A carried record of another space is refused, naming both, though
    /// the CI's shape is the config's: water's CAS(6, 4) and CAS(2, 4) both
    /// have 16 determinants. Its own space's passes.
    #[test]
    fn a_start_refuses_another_spaces_record() {
        let space = Space::new("casscf", (Some(4), Some(2), &[]), (5, 5, 24)).unwrap();
        assert_eq!((space.n_act, space.n_core), (4, 4));
        let other = Space::new("casscf", (Some(4), Some(6), &[]), (5, 5, 24)).unwrap();
        assert_eq!(
            super::dim(&space).unwrap(),
            super::dim(&other).unwrap(),
            "the two spaces' CI has one shape"
        );
        let why = same_space(&record((4, 6, 2)), &space).unwrap_err();
        assert_eq!(
            why,
            "CAS(6, 4) over a core of 2, not the config's CAS(2, 4) over 4"
        );
        // The core apart: the same CAS over another core, another charge's.
        assert!(same_space(&record((4, 2, 3)), &space).is_err());
        same_space(&record((4, 2, 4)), &space).unwrap();
    }
}
