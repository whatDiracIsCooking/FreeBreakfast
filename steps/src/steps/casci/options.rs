//! `[casci]`, the `casci` step's options ([`CasciTable`]), and its record,
//! `casci.json`, in a module of their own beside the step.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use serde::{Deserialize, Serialize};

use super::{CasciOutput, CasciStep};
use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, Table};
use crate::steps::casscf::options::ORBITALS;
use crate::steps::check_file;
use crate::steps::selection::Space;
use fb_core::primitives::triangle_len;
use fb_core_gpu::flow::Step;

/// `[casci]`: the CASCI over the SCF's orbitals, RHF or ROHF, an active
/// space named by index ([`CasciStep`](crate::CasciStep)), the run's
/// method. `ncas` and `nelecas` are required; every other key has its
/// default. A key out of range is `InvalidConfig` at setup, naming it.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CasciStep, Config};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let text = format!("{base}[casci]\nncas = 4\nnelecas = 4\nnroots = 3\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// let table = config.options::<CasciStep>();
/// assert_eq!((table.ncas, table.nelecas, table.nroots), (Some(4), Some(4), 3));
/// assert!(table.active.is_empty());
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CasciTable {
    /// The active orbitals' count, at least 1. Required.
    pub ncas: Option<usize>,
    /// The active electrons, of which `N_α − N_β` is the molecule's 2S
    /// (`[molecule] multiplicity` less 1): a count that does not fit
    /// `ncas` at that spin is refused. Required.
    pub nelecas: Option<usize>,
    /// The active orbitals' 0-based indices in the SCF's order, `ncas` of
    /// them; empty, the default, the frontier orbitals, the `ncas` above
    /// the `(N − nelecas) / 2` lowest. The core is the lowest orbitals not
    /// named, as PySCF's `sort_mo` takes them.
    pub active: Vec<usize>,
    /// The lowest roots of the molecule's spin, at least 1 and at most the
    /// determinants of the space. Default 1.
    pub nroots: usize,
    /// Where the orbitals come from ([`CasciStart`]). Default `"scf"`.
    pub start: CasciStart,
    /// Whether the `casci` step reads its files from the run's input
    /// instead of doing its work. Default false; refused beside `start =
    /// "input"`.
    pub load: bool,
    /// Whether the `casci` step writes `casci.json` and `casci_rdm1.npy` at
    /// its end; absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for CasciTable {
    fn default() -> Self {
        CasciTable {
            ncas: None,
            nelecas: None,
            active: Vec::new(),
            nroots: 1,
            start: CasciStart::Scf,
            load: false,
            write: None,
        }
    }
}

/// What a reader asks `[casci]` or `[rasci]` to keep past its run: its C and its CI
/// vectors on gpu0, which `[nevpt2]` and `[caspt2]` read
/// (`docs/casscf.md`, "The energy at fixed orbitals"). Folded by union; absent, nothing is kept.
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::KeepReference;
///
/// let mut folded = KeepReference::default();
/// folded.fold(KeepReference(true));
/// folded.fold(KeepReference(false));
/// assert_eq!(folded, KeepReference(true));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeepReference(pub bool);

impl fb_core_gpu::flow::Request for KeepReference {
    fn fold(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// `[casci] start`: the orbitals the CASCI is over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CasciStart {
    /// The SCF's orbitals.
    #[default]
    Scf,
    /// A `[casscf]` run's `casscf_orbitals.npy`, `n_ao × n_ao`, read from
    /// `input`: its columns taken by `active` and the core as the SCF's
    /// would be (left out, `active` is the frontier, which over the file
    /// is the `[casscf]` run's own core and active columns). Setup refuses
    /// it beside `load`, with no `input`, and with the file missing or of
    /// another shape.
    Input,
}

impl CasciTable {
    /// The active space the table names over `dims`' SCF
    /// ([`Space::new`]), a refusal at the table's line.
    pub(crate) fn space(&self, config: &Config, dims: &Dims) -> Result<Space> {
        let at = config.tables.at(CasciStep::TABLE).unwrap_or_default();
        let keys = (self.ncas, self.nelecas, &self.active[..]);
        Space::new(
            CasciStep::TABLE,
            keys,
            (dims.n_alpha, dims.n_beta, dims.n_ao),
        )
        .map_err(|e| Error::config(format!("{at}: {}", e.message)))
    }
}

impl Table for CasciTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the document wrote `[casci]`: refuse a space that does not
    /// fit the SCF ([`Space::new`]), `nroots` of 0 or past the
    /// determinants of the space (of a singlet's, those symmetric under
    /// the swap of the two strings), and `start = "input"` beside `load`,
    /// with no `input` or with its file missing or of another shape;
    /// `InvalidConfig` naming the key.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<CasciStep>() {
            return Ok(());
        }
        let space = self.space(config, dims)?;
        let (na, nb) = space.electrons;
        let m = StringSet::new(space.n_act, na)?.count();
        let dim = match na == nb {
            true => triangle_len(m),
            false => m * StringSet::new(space.n_act, nb)?.count(),
        };
        let at = config.tables.at(CasciStep::TABLE).unwrap_or_default();
        if self.nroots == 0 || self.nroots > dim {
            return Err(Error::config(format!(
                "{at}: [casci] nroots = {}, not between 1 and the space's {dim} determinants",
                self.nroots
            )));
        }
        if self.start == CasciStart::Input {
            let table = format!("{at}: [casci]");
            check_start((&table, ORBITALS), self.load, config, dims)?;
        }
        Ok(())
    }
}

/// `start = "input"` of the table `table` (its line and name), reading the
/// orbitals' `file`, refused beside `load`, with no `input` or with the
/// file missing or of another shape, `InvalidConfig` naming the key.
pub(super) fn check_start(
    (table, file): (&str, &str),
    load: bool,
    config: &Config,
    dims: &Dims,
) -> Result<()> {
    let refused = |why: String| Error::config(format!("{table} start = \"input\": {why}"));
    if load {
        return Err(refused("refused beside load = true".to_owned()));
    }
    let Some(input) = &config.input else {
        return Err(refused(format!(
            "no input is set, the directory {file} is read from"
        )));
    };
    check_file(input, file, &[dims.n_ao, dims.n_ao], refused)
}

/// `casci.json`'s name.
pub(super) const RECORD: &str = "casci.json";
/// The roots' 1-RDMs' file, `nroots × ncas × ncas`.
pub(super) const RDM1: &str = "casci_rdm1.npy";

/// `casci.json`: the space, E_core and each root's energy, ⟨S²⟩ and
/// natural occupations, and the Davidson's iterations; a load reads all
/// but the space, which it checks against `[casci]`. `rasci.json` is the
/// same record with the spec beside the space, `ras`, `max_holes` and
/// `max_electrons`, which a load checks against `[rasci]`.
#[derive(Serialize, Deserialize)]
struct Record {
    ncas: usize,
    nelecas: usize,
    n_core: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ras: Option<[usize; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_holes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_electrons: Option<usize>,
    core_energy: f64,
    energies: Vec<f64>,
    spin_squares: Vec<f64>,
    natural_occupations: Vec<Vec<f64>>,
    iterations: usize,
}

/// `casci.json` built from `out`.
pub(super) fn record(out: &CasciOutput, _: &Shared) -> serde_json::Value {
    let (na, nb) = out.space.electrons;
    let spec = out.ras();
    let record = Record {
        ncas: out.space.n_act,
        nelecas: na + nb,
        n_core: out.space.n_core,
        ras: spec.map(fb_mcscf::ras::Spec::ras),
        max_holes: spec.map(fb_mcscf::ras::Spec::max_holes),
        max_electrons: spec.map(fb_mcscf::ras::Spec::max_electrons),
        core_energy: out.core_energy,
        energies: out.energies.to_vec(),
        spin_squares: out.spin_squares.to_vec(),
        natural_occupations: out
            .roots()
            .map(|k| out.natural_occupations(k).to_vec())
            .collect(),
        iterations: out.iterations,
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// Step `S`'s record, `casci.json` or `rasci.json`, read back into
/// `out`: refused, `InvalidConfig` naming `[casci]` or `[rasci]` and the
/// file, where its space, its spec or its roots are not the config's.
pub(super) fn set_record<S: Entry>(
    out: &mut CasciOutput,
    _: &Shared,
    value: serde_json::Value,
) -> Status {
    let file = format!("{}.json", <S as Step<_>>::NAME);
    let r: Record = crate::files::read_back::<S, _>(&file, value)?;
    let (na, nb) = out.space.electrons;
    let (a, roots) = (out.space.n_act, out.energies.len());
    let shaped =
        r.natural_occupations.len() == roots && r.natural_occupations.iter().all(|o| o.len() == a);
    let spec = out.ras();
    let limits =
        (spec.map(fb_mcscf::ras::Spec::ras)).zip(spec.map(|s| (s.max_holes(), s.max_electrons())));
    let recorded = r.ras.map(|ras| {
        (
            ras,
            (r.max_holes.unwrap_or(0), r.max_electrons.unwrap_or(0)),
        )
    });
    if (r.ncas, r.nelecas, r.n_core) != (a, na + nb, out.space.n_core)
        || recorded != limits
        || r.energies.len() != roots
        || r.spin_squares.len() != roots
        || !shaped
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{file}' is the record of CAS({}, {}){} over a core of {} with \
             {} roots, not the config's CAS({}, {a}){} over {} with {roots}",
            S::TABLE,
            r.nelecas,
            r.ncas,
            spelled(recorded),
            r.n_core,
            r.energies.len(),
            na + nb,
            spelled(limits),
            out.space.n_core
        )));
    }
    out.energies.copy_from_slice(&r.energies);
    out.spin_squares.copy_from_slice(&r.spin_squares);
    for (k, row) in r.natural_occupations.iter().enumerate() {
        out.occupations[k * a..(k + 1) * a].copy_from_slice(row);
    }
    (out.core_energy, out.iterations) = (r.core_energy, r.iterations);
    Ok(())
}

/// A record's restriction as a refusal or a report spells it, `[rasci]`'s
/// and `[rasscf]`'s: `ras = [n1, n2, n3]` at its two limits, or nothing
/// for a CAS.
pub(crate) fn spelled(limits: Option<([usize; 3], (usize, usize))>) -> String {
    limits.map_or_else(String::new, |(ras, (h, e))| {
        format!(" restricted to ras = {ras:?}, max_holes = {h}, max_electrons = {e},")
    })
}

/// The step's lines: the space, then one a root; `[rasci]`'s named
/// `rasci`, with its spec.
pub(super) fn report(out: &CasciOutput) -> Vec<String> {
    let (na, nb) = out.space.electrons;
    let (name, ras) = match out.ras() {
        None => ("casci", String::new()),
        Some(s) => (
            "rasci",
            format!(
                " restricted to ras = {:?}, max_holes = {}, max_electrons = {},",
                s.ras(),
                s.max_holes(),
                s.max_electrons()
            ),
        ),
    };
    let head = format!(
        "{name}: CAS({}, {}){ras} over a core of {}, {na} alpha and {nb} beta active \
         electrons; E_core {:.10} Eh; {} Davidson iterations",
        na + nb,
        out.space.n_act,
        out.space.n_core,
        out.core_energy,
        out.iterations
    );
    std::iter::once(head)
        .chain(out.roots().map(|k| {
            let occupations: Vec<String> = (out.natural_occupations(k).iter())
                .map(|x| format!("{x:.6}"))
                .collect();
            format!(
                "{name}: root {k}: E = {:.10} Eh, <S^2> = {:.6}, natural occupations [{}]",
                out.energies[k],
                out.spin_squares[k],
                occupations.join(", ")
            )
        }))
        .collect()
}
