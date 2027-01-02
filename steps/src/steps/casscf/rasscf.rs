//! `[rasscf]`, the `rasscf` step ([`RasscfStep`]) and its table
//! ([`RasscfTable`]): the CASSCF's body over a restricted active space
//! (`docs/rasscf.md`, "Config"), in a module of its own beside `[casscf]`'s.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::solve::{Options, resolved};
use fb_mcscf::{casci, ras};
use serde::Deserialize;

use super::CasscfOutput;
use super::body::{compute, demands, mem_budget};
use super::options::{CasscfStart, dim};
use super::record::{held, record, report, set_record};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::registry::Table;
use crate::steps::casci::rasci::{holds_ras1, over};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, StepKind, check_file};

/// `rasscf.json`'s name.
pub(crate) const RECORD: &str = "rasscf.json";
/// The canonical orbitals' file, `n_ao × n_ao`, which `[rasscf] start =
/// "input"` and `[rasci] start = "input"` read.
pub(crate) const ORBITALS: &str = "rasscf_orbitals.npy";
/// The canonical orbital energies' file, `n_ao`.
const ORBITAL_ENERGIES: &str = "rasscf_orbital_energies.npy";
/// The roots' CI vectors' file, `dim × nroots`, `dim` the space's.
pub(crate) const CI: &str = "rasscf_ci.npy";
/// The roots' 1-RDMs' file, `nroots × ncas × ncas`, `ncas` the sum of
/// `ras`.
const RDM1: &str = "rasscf_rdm1.npy";

/// The tables a `[rasscf]` cannot stand beside (`docs/rasscf.md`,
/// "Config", "Out of scope"): another CI over the same SCF, and every
/// table that reads a CASCI's or a CASSCF's result.
const BESIDE: [&str; 7] = [
    "rasci", "casci", "casscf", "gradient", "nac", "hessian", "nevpt2",
];

/// Runs the RASSCF (`[rasscf]`), the run's method, over a restricted active
/// space.
///
/// The step is [`CasscfStep`](super::CasscfStep)'s body, its stages, its scratch
/// and its files, over the restricted space of `[rasscf] ras`, `min_holes`,
/// `max_holes` and `max_electrons` ([`fb_mcscf::ras::Spec`]): the strings of each
/// spin by class and the CI vectors over the space's blocks in the full layout,
/// the pairs with the active–active ones across the subspaces (`docs/rasscf.md`,
/// "The space", "The pairs", "The loop"), state-specific or state-averaged at
/// fixed weights or dynamic ones (`docs/rasscf.md`, "Dynamic weights"). Its
/// energies are the DF RASSCF reference's, PySCF's `mcscf.CASSCF` over a masked
/// `fci.direct_spin1` at the SCF's density fit (`docs/rasscf.md`, "The bars").
/// `[eri] mode = "conventional"` is refused, as `[casscf]` refuses it.
///
/// | Exploit | Answer |
/// |---|---|
/// | Every exploit | `[casscf]`'s, over the space's dimension and pairs |
#[derive(Clone, Copy)]
pub struct RasscfStep;

impl Step<MainBus> for RasscfStep {
    const NAME: &'static str = "rasscf";
    type Output = CasscfOutput;
    type Reads = (EriStep, CoreHamiltonianStep, ScfStep, OverlapStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfOutput> {
        &bus.rasscf
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`CasscfStep`](super::CasscfStep)'s, over the space.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let over = shared.options::<Self>().over(&shared.config, &shared.dims);
        demands(shared, over.map(|(space, _)| space), on);
    }

    /// [`CasscfStep`](super::CasscfStep)'s scratch and `Output`, over the
    /// restricted space: the strings of the extended space and the α
    /// copy's tables, the space's vectors, G and D over the extended rows,
    /// and the pairs across the subspaces.
    ///
    /// # Errors
    /// [`CasscfStep`](super::CasscfStep)'s, and [`casci::determinants`]'
    /// refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfOutput> {
        let options = shared.options::<Self>();
        let (space, spec) = options.over(&shared.config, &shared.dims)?;
        let roots = (options.nroots, options.start, Vec::new());
        let over = (space, Some(spec), options.hold_ras1);
        mem_budget::<Self>(shared, budget, over, roots)
    }

    /// [`CasscfStep`](super::CasscfStep)'s stages over the space, a start
    /// from `input` read from `rasscf_orbitals.npy` and `rasscf_ci.npy`
    /// and held to `rasscf.json`'s space where `input` holds it.
    ///
    /// # Errors
    /// [`CasscfStep`](super::CasscfStep)'s.
    fn compute(
        out: &mut CasscfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let options = view.shared().options::<Self>();
        let run = (&options.weights[..], &options.options()?);
        compute(out, view, held, scratch, (run, (ORBITALS, CI)))
    }

    fn load(
        out: &mut CasscfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `rasscf.json`, `rasscf_orbitals.npy`, `rasscf_orbital_energies.npy`,
/// `rasscf_ci.npy` and `rasscf_rdm1.npy`: `[casscf]`'s five files, the CI
/// vectors over the space's blocks and the spec in the record.
impl Entry for RasscfStep {
    type Options = RasscfTable;
    const KIND: StepKind = StepKind::Energy;

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfOutput>> {
        let table = config.options::<Self>();
        let (n, r) = (dims.n_ao, table.nroots);
        let over = table.over(config, dims).ok();
        let a = over.as_ref().map_or(0, |(s, _)| s.n_act);
        let length = (over.as_ref())
            .and_then(|(s, spec)| dim(s, Some(spec)).ok())
            .unwrap_or(0);
        let energies: HostArray<CasscfOutput> =
            (|out| &out.orbital_energies, |out| &mut out.orbital_energies);
        let rdm1: HostArray<CasscfOutput> = (|out| &out.rdm1, |out| &mut out.rdm1);
        Vec::from([
            File::record(RECORD, record, set_record::<Self>),
            File::device(
                ORBITALS,
                Vec::from([n, n]),
                |out| std::slice::from_ref(&out.c),
                |out| std::slice::from_mut(&mut out.c),
            ),
            File::host(ORBITAL_ENERGIES, Vec::from([n]), false, energies),
            File::device(
                CI,
                Vec::from([length, r]),
                |out| std::slice::from_ref(&out.vectors),
                |out| std::slice::from_mut(&mut out.vectors),
            ),
            File::host(RDM1, Vec::from([r, a, a]), true, rdm1),
        ])
    }

    fn lines(out: &CasscfOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}

/// The `[rasscf]` table configures the RASSCF from the SCF's orbitals, RHF or
/// ROHF, a restricted active space named by index ([`RasscfStep`]), the run's
/// method.
///
/// `[rasci]`'s keys and `[casscf]`'s `weights`, `dynamic_weights_beta`,
/// `conv_tol`, `conv_tol_grad`, `max_cycle` and `start` (`docs/rasscf.md`,
/// "Config"): `ras` and `nelecas` are required, and each limit exactly when
/// its subspace is not empty; every other key has `[casscf]`'s default. A key
/// out of range is `InvalidConfig` at setup, naming it.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{CasscfStart, Config, RasscfStep};
///
/// let base = "[molecule]\nxyz = \"nh3.xyz\"\n\
///             [basis]\nname = \"6-31g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let keys = "ras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n";
/// let config = Config::parse(&format!("{base}[rasscf]\n{keys}"), Path::new(".")).unwrap();
/// let table = config.options::<RasscfStep>();
/// assert_eq!((table.ras, table.max_holes, table.max_electrons), (Some([1, 2, 1]), Some(1), Some(1)));
/// assert_eq!((table.conv_tol, table.conv_tol_grad, table.max_cycle), (1e-10, 1e-6, 50));
/// assert_eq!((table.start, table.dynamic_weights_beta), (CasscfStart::Scf, None));
/// let dynamic = format!("{base}[rasscf]\n{keys}nroots = 2\ndynamic_weights_beta = 3.0\n");
/// let config = Config::parse(&dynamic, Path::new(".")).unwrap();
/// assert_eq!(config.options::<RasscfStep>().dynamic_weights_beta, Some(3.0));
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RasscfTable {
    /// `[n1, n2, n3]`, the active orbitals of RAS1, RAS2 and RAS3; their
    /// sum is the active space's. Required.
    pub ras: Option<[usize; 3]>,
    /// The most holes in RAS1, α and β together: required when n1 > 0,
    /// refused when n1 = 0.
    pub max_holes: Option<usize>,
    /// The fewest holes in RAS1, α and β together: 1 for the states with a
    /// hole in its 1s, 2 for those with two, `max_holes` then up to the most
    /// RAS1 holds. Default 0, no lower limit; above 0 it needs `hold_ras1`.
    pub min_holes: usize,
    /// The most electrons in RAS3, α and β together: required when
    /// n3 > 0, refused when n3 = 0.
    pub max_electrons: Option<usize>,
    /// Whether RAS1's orbitals are the start's, every pair of theirs left
    /// out of the optimization (`docs/rasscf.md`, "The pairs"). Default
    /// false; refused when n1 = 0, required when `min_holes` > 0, whose
    /// minimum over RAS1's rotations is no core-hole state.
    pub hold_ras1: bool,
    /// The active electrons, as `[casscf] nelecas`. Required.
    pub nelecas: Option<usize>,
    /// The active orbitals' 0-based indices in the start's order, the sum
    /// of `ras` of them: in the order given, the first n1 are RAS1, the
    /// next n2 RAS2 and the last n3 RAS3. Empty, the default, the frontier
    /// orbitals ascending, RAS1 the lowest.
    pub active: Vec<usize>,
    /// The lowest roots of the molecule's spin averaged, at least 1 and at
    /// most the space's determinants. Default 1.
    pub nroots: usize,
    /// The roots' weights, as `[casscf] weights`; empty, the default,
    /// equal ones.
    pub weights: Vec<f64>,
    /// β of the dynamic weights, Eh⁻¹, above 0, as `[casscf]
    /// dynamic_weights_beta` ([`DynamicWeights`]). Absent, the default,
    /// the weights are fixed; refused beside `weights`.
    pub dynamic_weights_beta: Option<f64>,
    /// |ΔE| of the weighted energy at convergence, hartree, above 0, as
    /// `[casscf] conv_tol`. Default 1e-10.
    pub conv_tol: f64,
    /// ‖g‖ at convergence, above 0, as `[casscf] conv_tol_grad`. Default
    /// 1e-6.
    pub conv_tol_grad: f64,
    /// Macro iterations, rejected ones included, at least 1. Default 50.
    pub max_cycle: usize,
    /// Where the orbitals and the CI start, as `[casscf] start`, `"input"`
    /// an earlier `[rasscf]` run's `rasscf_orbitals.npy` and
    /// `rasscf_ci.npy`, held, where `input` holds its `rasscf.json`, to
    /// this table's space and `ras`; at other limits or `nroots` than that
    /// record's, its orbitals alone. Default `"scf"`.
    pub start: CasscfStart,
    /// Whether the `rasscf` step reads its files from the run's input
    /// instead of doing its work. Default false; refused beside `start =
    /// "input"`.
    pub load: bool,
    /// Whether the `rasscf` step writes its files at its end; absent, the
    /// step's default, true.
    pub write: Option<bool>,
}

impl Default for RasscfTable {
    fn default() -> Self {
        let loop_options = Options::default();
        Self {
            ras: None,
            max_holes: None,
            min_holes: 0,
            max_electrons: None,
            hold_ras1: false,
            nelecas: None,
            active: Vec::new(),
            nroots: 1,
            weights: Vec::new(),
            dynamic_weights_beta: None,
            conv_tol: loop_options.conv_tol,
            conv_tol_grad: loop_options.conv_tol_grad,
            max_cycle: loop_options.max_cycle,
            start: CasscfStart::Scf,
            load: false,
            write: None,
        }
    }
}

impl RasscfTable {
    /// The active space and spec named over `dims`' SCF ([`over`], [`holds_ras1`]).
    pub(crate) fn over(&self, config: &Config, dims: &Dims) -> Result<(Space, ras::Spec)> {
        let holes = (self.min_holes, self.max_holes);
        let limits = (self.ras, holes, self.max_electrons);
        let (space, spec) = over::<RasscfStep>(config, dims, limits, (self.nelecas, &self.active))?;
        holds_ras1(config, &spec, self.hold_ras1)?;
        Ok((space, spec))
    }

    /// The loop's options.
    ///
    /// # Errors
    /// [`DynamicWeights::new`]'s, for a `dynamic_weights_beta` setup
    /// refuses first.
    fn options(&self) -> Result<Options> {
        Ok(Options {
            conv_tol: self.conv_tol,
            conv_tol_grad: self.conv_tol_grad,
            max_cycle: self.max_cycle,
            dynamic_weights: self
                .dynamic_weights_beta
                .map(DynamicWeights::new)
                .transpose()?,
        })
    }
}

impl Table for RasscfTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the document wrote `[rasscf]`: refuse it beside another CI or
    /// a table that reads a CASCI's or a CASSCF's result (`BESIDE`),
    /// naming both tables; a space or a spec that does not fit the SCF
    /// ([`RasscfTable::over`]); `nroots` of 0 or past the space's
    /// determinants; `weights` not an average or beside
    /// `dynamic_weights_beta` ([`resolved`]); `dynamic_weights_beta` not
    /// above 0 ([`DynamicWeights::new`]); `conv_tol` or `conv_tol_grad` not above 0 and `max_cycle` of 0; and
    /// `start = "input"` beside `load`, with no `input` or with a file of
    /// it missing or of another shape, or beside a `rasscf.json` of another
    /// space or `ras`; `InvalidConfig` naming the key.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<RasscfStep>() {
            return Ok(());
        }
        let at = config.tables.at(RasscfStep::TABLE).unwrap_or_default();
        if let Some(other) = BESIDE.iter().find(|t| config.tables.at(t).is_some()) {
            return Err(Error::config(format!(
                "{at}: [rasscf] beside [{other}]: a RASSCF is a run's one CI, and no property, \
                 coupling or NEVPT2 is built over it"
            )));
        }
        let refused = |key: &str, why: String| Error::config(format!("{at}: [rasscf] {key}{why}"));
        let (space, spec) = self.over(config, dims)?;
        let (_, spaces) = casci::determinants(space.n_act, space.electrons, Some(&spec))?;
        let dim = spaces.map_or(0, |(s, _)| s.dimension());
        if self.nroots == 0 || self.nroots > dim {
            return Err(refused(
                "nroots",
                format!(
                    " = {}, not between 1 and the space's {dim} determinants",
                    self.nroots
                ),
            ));
        }
        let dynamic = (self
            .dynamic_weights_beta
            .map(DynamicWeights::new)
            .transpose())
        .map_err(|e| refused("dynamic_weights_beta", format!(": {e}")))?;
        resolved(&self.weights, self.nroots, dynamic)
            .map_err(|e| refused("weights", format!(": {e}")))?;
        let positive = |x: f64| x.is_finite() && x > 0.0;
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
            let over = (Some(&spec), self.nroots);
            if held(RasscfStep::TABLE, &input.join(RECORD), &space, over)? {
                check_file(input, CI, &[dim, self.nroots], refused)?;
            }
        }
        Ok(())
    }
}
