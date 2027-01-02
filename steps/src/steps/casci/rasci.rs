//! `[rasci]`, the `rasci` step ([`RasciStep`]) and its table
//! ([`RasciTable`]): the CASCI's body over a restricted active space
//! (`docs/rasscf.md`, "Config"), in a module of its own beside `[casci]`'s.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::{casci, ras};
use serde::Deserialize;

use super::CasciOutput;
use super::body::{compute, demands, mem_budget};
use super::dipoles::{self, KEY};
use super::options::{CasciStart, KeepReference, check_start, record, report};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::registry::Table;
use crate::steps::casscf::rasscf::ORBITALS as RAS_ORBITALS;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, StepKind};

/// `rasci.json`'s name.
const RECORD: &str = "rasci.json";
/// The roots' 1-RDMs' file, `nroots × ncas × ncas`, `ncas` the sum of
/// `ras`.
const RDM1: &str = "rasci_rdm1.npy";

/// The tables a `[rasci]` cannot stand beside (`docs/rasscf.md`, "Config",
/// "Out of scope"): another CI over the same SCF, and every table that
/// reads a CASCI's or a CASSCF's result.
const BESIDE: [&str; 7] = [
    "casci", "casscf", "rasscf", "gradient", "nac", "hessian", "nevpt2",
];

/// Runs the RASCI (`[rasci]`), the run's method, over a restricted active
/// space.
///
/// The step is [`CasciStep`](super::CasciStep)'s body, its stages, its
/// scratch and its files, over the restricted space of `[rasci] ras`,
/// `min_holes`, `max_holes` and `max_electrons` ([`fb_mcscf::ras::Spec`]):
/// the strings of each spin by class and the CI vectors over the space's
/// blocks, the sigma's intermediate over the extended space's rows, in the
/// full layout (`docs/rasscf.md`, "The space"). Its energies are the DF RASCI
/// reference's, PySCF's `mcscf.CASCI` over a masked `fci.direct_spin1` at the
/// SCF's density fit (`docs/rasscf.md`, "The bars"). `[eri] mode =
/// "conventional"` is refused, as `[casci]` refuses it. With
/// `transition_dipoles` it ends with the dipoles from the input `[rasscf]`
/// run's roots to its own ([`fb_mcscf::transition_dipoles`]).
///
/// | Exploit | Answer |
/// |---|---|
/// | Every exploit | `[casci]`'s, over the space's dimension |
#[derive(Clone, Copy)]
pub struct RasciStep;

impl Step<MainBus> for RasciStep {
    const NAME: &'static str = "rasci";
    type Output = CasciOutput;
    type Reads = (EriStep, CoreHamiltonianStep, ScfStep);
    type Request = KeepReference;

    fn slot(bus: &MainBus) -> &Slot<CasciOutput> {
        &bus.rasci
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`fb_integrals::df_eri::EriManager::active_space_least`] at the
    /// space's `(n_mo, ncas)`.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let over = shared.options::<Self>().over(&shared.config, &shared.dims);
        demands(shared, over.map(|(space, _)| space.n_act), on);
    }

    /// [`CasciStep`](super::CasciStep)'s scratch, over the restricted
    /// space: the strings of the extended space and the α copy's tables,
    /// the space's vectors, and G and D over the extended rows; on gpu0 C
    /// and the CI vectors where a reader asked them kept
    /// ([`KeepReference`]), as `[caspt2]` does.
    ///
    /// # Errors
    /// `[casci]`'s, and [`casci::determinants`]' refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasciOutput> {
        let options = shared.options::<Self>();
        let (space, spec) = options.over(&shared.config, &shared.dims)?;
        let roots = (options.nroots, options.start);
        let keep = budget.request::<KeepReference>().0;
        let keeps = (keep, options.transition_dipoles);
        mem_budget::<Self>(shared, budget, (space, Some(spec)), roots, keeps)
    }

    /// [`CasciStep`](super::CasciStep)'s stages over the space.
    ///
    /// # Errors
    /// [`CasciStep`](super::CasciStep)'s.
    fn compute(
        out: &mut CasciOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        compute(out, view, held, scratch)
    }

    fn load(
        out: &mut CasciOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasciOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `rasci.json` and `rasci_rdm1.npy`, `[casci]`'s two files with the spec
/// in the record.
impl Entry for RasciStep {
    type Options = RasciTable;
    const KIND: StepKind = StepKind::Energy;

    fn files(config: &Config, _: &Dims) -> Vec<File<CasciOutput>> {
        let table = config.options::<Self>();
        let (a, r) = (table.ras.map_or(0, |r| r.iter().sum()), table.nroots);
        let rdm1: HostArray<CasciOutput> = (|out| &out.rdm1, |out| &mut out.rdm1);
        Vec::from([
            File::record(RECORD, record, super::options::set_record::<Self>),
            File::host(RDM1, Vec::from([r, a, a]), true, rdm1),
        ])
    }

    fn lines(out: &CasciOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}

/// The `[rasci]` table configures the RASCI over the SCF's orbitals, RHF or
/// ROHF, a restricted active space named by index ([`RasciStep`]), the run's
/// method.
///
/// `[casci]`'s keys with `ras` in `ncas`'s place (`docs/rasscf.md`,
/// "Config"): `ras` and `nelecas` are required, and each limit exactly when
/// its subspace is not empty. A key out of range is `InvalidConfig` at setup,
/// naming it.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, RasciStep};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"6-31g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let keys = "ras = [2, 2, 2]\nnelecas = 6\nmax_holes = 2\nmax_electrons = 2\n";
/// let config = Config::parse(&format!("{base}[rasci]\n{keys}"), Path::new(".")).unwrap();
/// let table = config.options::<RasciStep>();
/// assert_eq!((table.ras, table.max_holes, table.max_electrons), (Some([2, 2, 2]), Some(2), Some(2)));
/// // ncas is not a key: it would restate ras's sum.
/// assert!(Config::parse(&format!("{base}[rasci]\n{keys}ncas = 6\n"), Path::new(".")).is_err());
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RasciTable {
    /// `[n1, n2, n3]`, the active orbitals of RAS1, RAS2 and RAS3; their
    /// sum is the active space's. Required.
    pub ras: Option<[usize; 3]>,
    /// The most holes in RAS1, α and β together: required when n1 > 0,
    /// refused when n1 = 0.
    pub max_holes: Option<usize>,
    /// The fewest holes in RAS1, α and β together: 1 for the states with a
    /// hole in its 1s, 2 for those with two, `max_holes` then up to the most
    /// RAS1 holds. Default 0, no lower limit.
    pub min_holes: usize,
    /// The most electrons in RAS3, α and β together: required when
    /// n3 > 0, refused when n3 = 0.
    pub max_electrons: Option<usize>,
    /// The active electrons, as `[casci] nelecas`. Required.
    pub nelecas: Option<usize>,
    /// The active orbitals' 0-based indices in the SCF's order, the sum
    /// of `ras` of them: in the order given, the first n1 are RAS1, the
    /// next n2 RAS2 and the last n3 RAS3. Empty, the default, the frontier
    /// orbitals ascending, RAS1 the lowest.
    pub active: Vec<usize>,
    /// The lowest roots of the molecule's spin, at least 1 and at most the
    /// space's determinants. Default 1.
    pub nroots: usize,
    /// Where the orbitals come from, as `[casci] start`, `"input"` a
    /// `[rasscf]` run's `rasscf_orbitals.npy`. Default `"scf"`.
    pub start: CasciStart,
    /// Whether `rasci.json` holds the dipoles from each root of the
    /// `[rasscf]` run in `input` to each root here, over that run's one set
    /// of orbitals (`docs/rasscf.md`, "Transition dipoles"). Default false;
    /// refused without `start = "input"`, without that run's
    /// `rasscf_ci.npy` and `rasscf.json`, and where its `ras`, `active` or
    /// `nelecas` is not this table's.
    pub transition_dipoles: bool,
    /// Whether the `rasci` step reads its files from the run's input
    /// instead of doing its work. Default false; refused beside `start =
    /// "input"`.
    pub load: bool,
    /// Whether the `rasci` step writes `rasci.json` and `rasci_rdm1.npy`
    /// at its end; absent, the step's default, true.
    pub write: Option<bool>,
}

impl Default for RasciTable {
    fn default() -> Self {
        Self {
            ras: None,
            max_holes: None,
            min_holes: 0,
            max_electrons: None,
            nelecas: None,
            active: Vec::new(),
            nroots: 1,
            start: CasciStart::Scf,
            transition_dipoles: false,
            load: false,
            write: None,
        }
    }
}

impl RasciTable {
    /// The active space and its spec the table names over `dims`' SCF
    /// ([`over`]).
    pub(crate) fn over(&self, config: &Config, dims: &Dims) -> Result<(Space, ras::Spec)> {
        let holes = (self.min_holes, self.max_holes);
        let limits = (self.ras, holes, self.max_electrons);
        over::<RasciStep>(config, dims, limits, (self.nelecas, &self.active))
    }
}

/// A table's `ras`, `(min_holes, max_holes)` and `max_electrons`.
type Restriction = (Option<[usize; 3]>, (usize, Option<usize>), Option<usize>);

/// The active space and its spec the table of the RAS step `S`, `[rasci]`
/// or `[rasscf]`, names over `dims`' SCF from its `ras`, `min_holes` and
/// `max_holes`, and `max_electrons`, and its `nelecas` and `active`, a refusal at the
/// table's line naming the key: `ras` missing, or a CAS (n1 = n3 = 0);
/// [`Space::new`]'s, its `ncas` the sum of `ras`; and
/// [`ras::Spec::new`]'s.
///
/// # Errors
/// Those refusals, `InvalidConfig`.
pub(crate) fn over<S: Entry>(
    config: &Config,
    dims: &Dims,
    (ras, holes, max_electrons): Restriction,
    (nelecas, active): (Option<usize>, &[usize]),
) -> Result<(Space, ras::Spec)> {
    let at = config.tables.at(S::TABLE).unwrap_or_default();
    let table = S::TABLE;
    let refused = |why: &str| Error::config(format!("{at}: [{table}] {why}"));
    let ras = ras.ok_or_else(|| refused("ras: is required"))?;
    if ras[0] == 0 && ras[2] == 0 {
        // [rasci]'s CAS is [casci]'s, [rasscf]'s [casscf]'s.
        let cas = table.replacen("ras", "cas", 1);
        return Err(refused(&format!(
            "ras = {ras:?} has no RAS1 and no RAS3, so the space is a CAS: use [{cas}]"
        )));
    }
    let keys = (Some(ras.iter().sum()), nelecas, active);
    let space = Space::new(table, keys, (dims.n_alpha, dims.n_beta, dims.n_ao))
        // `ncas` is not a key of a RAS table: the sum of `ras` is.
        .map_err(|e| {
            refused(
                &e.message
                    .replace(&format!("[{table}] ncas"), "ras, whose sum is ncas,"),
            )
        })?;
    let spec = ras::Spec::new(ras, space.electrons, holes, max_electrons)
        .map_err(|e| refused(&e.message))?;
    Ok((space, spec))
}

/// The refusals of `[rasscf] hold_ras1` over the table's `spec`
/// (`docs/rasscf.md`, "The refusals"): held with no RAS1, and not held
/// under a `min_holes` above 0.
///
/// # Errors
/// Those refusals, `InvalidConfig` at the table's line naming the keys.
pub(crate) fn holds_ras1(config: &Config, spec: &ras::Spec, hold_ras1: bool) -> Result<()> {
    let at = config.tables.at("rasscf").unwrap_or_default();
    let why = match (hold_ras1, spec.ras(), spec.min_holes()) {
        (true, ras @ [0, ..], _) => {
            format!("hold_ras1 = true with ras = {ras:?}: there is no RAS1 to hold")
        }
        (false, _, holes @ 1..) => format!(
            "min_holes = {holes} without hold_ras1 = true: the minimum over RAS1's rotations is \
             no core-hole state"
        ),
        _ => return Ok(()),
    };
    Err(Error::config(format!("{at}: [rasscf] {why}")))
}

impl Table for RasciTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the document wrote `[rasci]`: refuse it beside another CI or
    /// a table that reads a CASCI's or a CASSCF's result (`BESIDE`),
    /// naming both tables; a space or a spec that does not fit the SCF
    /// ([`RasciTable::over`]); `nroots` of 0 or past the space's
    /// determinants; `start = "input"` as `[casci]` refuses it; and
    /// `transition_dipoles` without it or its run's files and orbitals;
    /// `InvalidConfig` naming the key.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<RasciStep>() {
            return Ok(());
        }
        let at = config.tables.at(RasciStep::TABLE).unwrap_or_default();
        if let Some(other) = BESIDE.iter().find(|t| config.tables.at(t).is_some()) {
            return Err(Error::config(format!(
                "{at}: [rasci] beside [{other}]: a RASCI is a run's one CI, and no property, \
                 coupling or NEVPT2 is built over it"
            )));
        }
        let (space, spec) = self.over(config, dims)?;
        let (_, spaces) = casci::determinants(space.n_act, space.electrons, Some(&spec))?;
        let dim = spaces.map_or(0, |(s, _)| s.dimension());
        if self.nroots == 0 || self.nroots > dim {
            return Err(Error::config(format!(
                "{at}: [rasci] nroots = {}, not between 1 and the space's {dim} determinants",
                self.nroots
            )));
        }
        if self.start == CasciStart::Input {
            let table = format!("{at}: [rasci]");
            check_start((&table, RAS_ORBITALS), self.load, config, dims)?;
        }
        if self.transition_dipoles {
            let key = format!("{at}: [rasci] {KEY}");
            dipoles::check(&key, self.start, config, (&space, &spec))?;
        }
        Ok(())
    }
}
