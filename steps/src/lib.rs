//! `steps`: the step layer's MainBus and every step's `mem_budget` and
//! body, in one crate so the bus names every `Output` with no cycle
//! (`docs/programming_model.md`, "The MainBus and its steps"). Method code
//! stays in the per-module crates the steps call: the density-fitted ERI's
//! is `fb-integrals`, whose [`EriManager`] is `eri`'s `Output`.
//!
//! - [`Config`]: the config file, a table per step ([`StepTable`] for a
//!   step with no options of its own) and per step family.
//! - [`MainBus`]: setup ([`MainBus::setup`]), the unbudgeted host phase:
//!   the geometry and the bases read and placed, every length counted into
//!   [`Dims`] by a walk that builds no array ([`for_each_pair`]), each
//!   GPU's `GpuResources` made, the caps read and clamped. Then the slots.
//! - [`plan`]: the DAG a config asks for; [`run`]: setup, budget mode and
//!   execute mode over the run's one executor, and [`Run::replay`], execute
//!   mode again in the same buffers.
//! - A step's files: each step names them and writes them at its own
//!   end under its table's `write`, or loads them from [`Config::input`]
//!   under `load = true`, its `load` its body (`docs/step_files.md`; the
//!   files, `write.rs`'s table).
//! - [`Run::write`]: the run's record in [`Config::output`], `budget.txt`
//!   and the config's and the xyz file's copies before execute mode, and
//!   `timing.json` after it, each step marked `loaded` or not
//!   ([`Run::loaded`]); no step's files.
//! - The `fbf` binary (`src/main.rs`): `fbf
//!   <config.toml>`, a config through [`run`] and [`Run::write`].
//!
//! ```text
//! overlap ──> orthogonalizer ─┐
//! core_hamiltonian ───────────┤
//! metric ──> eri ─────────────┼──> scf    (eri with [eri], scf with [scf])
//! guess ──────────────────────┘
//! ```
//!
//! The rest of the DAG is each step's `Step::Reads`, closed over the
//! config's tables by [`plan`] (`docs/step.md`, "Tables"); where a step
//! runs, what it locks, holds and leases are its `placement`, `mem_budget`
//! and `Output`.
//!
//! The host steps build through `fb-integrals-host` inside
//! [`Shared::host_pool`], the one pool beside the executor, started in setup
//! with `[resources] host_compute_threads` threads (by default the host's
//! parallelism less `host_task_threads`, floored at one) and joined
//! when the bus drops; each writes its triangle into the step's pinned
//! staging, so no body allocates one of its own (`docs/programming_model.md`,
//! "CPU workers"; `docs/memory.md`, "The budget").
//!
//! A plan with no device behind it is budgeted exactly, every length a
//! count, syevd's work buffer as zero:
//!
//! ```
//! use fb_core_gpu::budget::Backing;
//! use fb_core_gpu::flow::{Bus, Executor};
//! use fb_steps::{Config, MainBus, plan};
//!
//! let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
//! let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
//!             [overlap]\n[core_hamiltonian]\n[guess]\n[orthogonalizer]\n";
//! let config = Config::parse(text, dir).unwrap();
//! let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
//! plan.budget(&Executor::new(2)).unwrap();
//! let n = plan.bus().shared().dims.n_ao as u64;
//! assert_eq!(n, 24);
//! // S, H, the guess and X on gpu0, each n × n doubles, and their scratch.
//! assert!(plan.bus().ledger().device_total(0) > 4 * n * n * 8);
//! ```

#![forbid(unsafe_code)]

mod bus;
mod files;
mod registry;
mod steps;
mod write;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

pub use bus::{
    BasisTable, Config, Dims, MainBus, MoleculeTable, ResourcesTable, Shared, StepTable,
};
use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Backing, bytes};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan, Step, StepTime};
/// The conventional ERI's manager, `eri`'s with `[eri] mode =
/// "conventional"` ([`Eri`]).
pub use fb_integrals::conventional::ConventionalManager;
/// The density-fitted ERI's method code, the manager of `eri`'s `Output`
/// by default ([`Eri`]) and what it is sized from, in its own crate
/// (`docs/design.md`, "A step's design").
pub use fb_integrals::df_eri::{
    ClassDim, Columns, DEFAULT_MEM_PER_GPU, Density, EriDims, EriManager, PassSize, for_each_pair,
};
pub use steps::casci::options::{CasciStart, CasciTable};
pub use steps::casci::rasci::RasciTable;
pub use steps::casci::{CasciOutput, CasciStep, KeepReference, RasciStep};
pub use steps::caspt2::nac::Caspt2NacRecord;
pub use steps::caspt2::options::{Caspt2Table, Multistate};
pub use steps::caspt2::response::{
    Caspt2ResponseOutput, Caspt2ResponseReport, Caspt2ResponseStep, Caspt2ResponseTable,
};
pub use steps::caspt2::{Caspt2Output, Caspt2Step};
pub use steps::casscf::cubic::response::{CasscfCubicResponseOutput, CasscfCubicResponseStep};
pub use steps::casscf::cubic::roots::{CasscfCubicRootsOutput, CasscfCubicRootsStep};
#[cfg(feature = "test-support")]
pub use steps::casscf::gradient::PASS_AN_ADJOINT;
#[cfg(feature = "test-support")]
pub use steps::casscf::gradient::STORE_ROWS;
pub use steps::casscf::gradient::nac::CasscfNacRecord;
pub use steps::casscf::gradient::response::{CasscfResponseOutput, CasscfResponseStep};
pub use steps::casscf::gradient::sum::CasscfGradientRecord;
pub use steps::casscf::hessian::CouplingPairs;
pub use steps::casscf::hessian::response::{
    CasscfHessianResponseOutput, CasscfHessianResponseStep,
};
pub use steps::casscf::hessian::sum::CasscfHessianRecord;
#[cfg(feature = "test-support")]
pub use steps::casscf::hessian::{DERIVATIVE_STACKS_CAP, DYNAMIC_CORRECTIONS_OFF};
pub use steps::casscf::options::{CasscfStart, CasscfTable, ResponseSolve};
pub use steps::casscf::rasscf::RasscfTable;
pub use steps::casscf::{CasscfOutput, CasscfStep, RasscfStep};
pub use steps::ccsd::gradient::{
    CcsdDensityOutput, CcsdDensityStep, CcsdLambdaOutput, CcsdLambdaStep, CcsdResponseOutput,
    CcsdResponseStep,
};
pub use steps::ccsd::hessian::amplitudes::options::CcsdHessianAmplitudesTable;
pub use steps::ccsd::hessian::amplitudes::{
    CcsdHessianAmplitudesOutput, CcsdHessianAmplitudesStep,
};
pub use steps::ccsd::hessian::response::{CcsdHessianResponseOutput, CcsdHessianResponseStep};
pub use steps::ccsd::options::{CcsdLambdaTable, CcsdResponseTable, CcsdTable};
pub use steps::ccsd::{CcsdOutput, CcsdStep};
pub use steps::core_hamiltonian::{CoreHamiltonianOutput, CoreHamiltonianStep};
pub use steps::cubes::CubicTable;
pub use steps::cubic::{Cubic, CubicOutput};
pub use steps::cubic_response::{CubicResponseOutput, CubicResponseStep};
pub use steps::densities::{
    Caspt2, Casscf, Ccsd, Densities, DensitiesOutput, Method, Mp2, Nevpt2, Scf,
};
pub use steps::df_cubic::{DfCubic, DfCubicOutput};
pub use steps::eom::left::{EomLeftOutput, EomLeftStep};
pub use steps::eom::options::EomTable;
pub use steps::eom::transition::{EomTransitionOutput, EomTransitionStep};
pub use steps::eom::{EomOutput, EomStep};
pub use steps::eri::options::{EriMode, EriTable};
pub use steps::eri::{Eri, EriStep};
pub use steps::gradient::df::{DfGradient, DfGradientOutput};
pub use steps::gradient::sum::{Gradient, GradientHook, GradientOutput};
pub use steps::gradient::{GradientTable, Terms};
pub use steps::guess::{GuessOutput, GuessStep, GuessTable, GuessType};
pub use steps::hessian::df::{DfHessian, DfHessianOutput, HessianContract, HessianSides};
pub use steps::hessian::response::{ResponseHessianOutput, ResponseHessianStep};
pub use steps::hessian::sum::{Hessian, HessianHook, HessianOutput};
pub use steps::hessian::{DfHessianTable, HessianTable, ResponseRequest};
pub use steps::hessian_response::options::HessianResponseTable;
pub use steps::hessian_response::{HessianResponseOutput, HessianResponseStep};
pub use steps::hessian_shell::options::HessianShellTable;
pub use steps::hessian_shell::{HessianShellOutput, HessianShellStep};
pub use steps::metric::{MetricOutput, MetricStep};
pub use steps::mo_store::{MoStoreOutput, MoStoreStep};
pub use steps::mp2::gradient::{
    Mp2DensityOutput, Mp2DensityStep, Mp2LagrangianOutput, Mp2LagrangianStep, Mp2ResponseOutput,
    Mp2ResponseStep,
};
pub use steps::mp2::hessian::amplitudes::{Mp2HessianAmplitudesOutput, Mp2HessianAmplitudesStep};
pub use steps::mp2::hessian::response::{Mp2HessianResponseOutput, Mp2HessianResponseStep};
pub use steps::mp2::options::{Mp2ResponseTable, Mp2Table};
pub use steps::mp2::{Mp2Output, Mp2PairsOutput, Mp2PairsStep, Mp2Step};
pub use steps::multipoles::options::MultipolesTable;
pub use steps::multipoles::{Moments, Multipoles, MultipolesOutput};
pub use steps::nac::{Nac, NacOutput, NacTable};
pub use steps::nevpt2::cubic::response::{Nevpt2CubicResponseOutput, Nevpt2CubicResponseStep};
pub use steps::nevpt2::cubic::skeleton::{Nevpt2CubicSkeletonOutput, Nevpt2CubicSkeletonStep};
#[cfg(feature = "test-support")]
pub use steps::nevpt2::hessian::WEIGHT_SLOT_OFF;
pub use steps::nevpt2::hessian::eigenvector::{
    CouplingPair, Nevpt2EigenvectorResponseOutput, Nevpt2EigenvectorResponseStep, PairRequest,
    PairWeights,
};
pub use steps::nevpt2::hessian::files::Report as Nevpt2HessianReport;
pub use steps::nevpt2::hessian::response::{
    Nevpt2HessianRequest, Nevpt2HessianResponseOutput, Nevpt2HessianResponseStep,
};
pub use steps::nevpt2::hessian::skeleton::{
    Nevpt2HessianSkeletonOutput, Nevpt2HessianSkeletonStep,
};
pub use steps::nevpt2::hessian::sum::Nevpt2HessianRecord;
pub use steps::nevpt2::nac::Nevpt2NacRecord;
pub use steps::nevpt2::options::{Contraction, Nevpt2Table, Perturbers};
#[cfg(feature = "test-support")]
pub use steps::nevpt2::response::b_mo::B_MO_PIECES;
#[cfg(feature = "test-support")]
pub use steps::nevpt2::response::lambda::LAMBDA_ROWS;
pub use steps::nevpt2::response::{
    Nevpt2ResponseOutput, Nevpt2ResponseStart, Nevpt2ResponseStep, Nevpt2ResponseTable,
};
pub use steps::nevpt2::{Nevpt2Output, Nevpt2Step};
pub use steps::one_electron_cubic::{OneElectronCubicOutput, OneElectronCubicStep};
pub use steps::one_electron_gradient::{OneElectronGradient, OneElectronGradientOutput};
pub use steps::one_electron_hessian::{OneElectronHessian, OneElectronHessianOutput};
pub use steps::orthogonalizer::{OrthogonalizerOutput, OrthogonalizerStep};
pub use steps::overlap::{OverlapOutput, OverlapStep};
pub use steps::scf::localization::livvo::Livvo;
pub use steps::scf::localization::options::{LocalizationMode, LocalizationTable};
pub use steps::scf::localization::{LocalizationOutput, LocalizationStep};
pub use steps::scf::options::ScfTable;
pub use steps::scf::population::{PopulationOutput, PopulationStep, PopulationTable};
pub use steps::scf::stability::options::{StabilityKind, StabilityTable};
pub use steps::scf::stability::{StabilityCheck, StabilityOutput, StabilityStep};
pub use steps::scf::{ScfOutput, ScfStep};

use crate::registry::Entry;

/// Plans the DAG `bus`'s config asks for.
///
/// It is the steps its tables request closed over `Reads` through the
/// registry of steps (`docs/step.md`, "Planning is one pass"): every required
/// read of a planned step, and each optional read a planned step's options
/// request (`hessian_response`'s MO store, `[scf.response] mo_store_product`,
/// the default, or `explicit_orbital_hessian`), in the step list's order.
/// Each step is added once its load passes setup's refusals. In a run with a
/// method, a tuning table plans nothing: the plan is the same with or without
/// one.
///
/// Refused, `InvalidConfig`, at the table's line: the requests'
/// refusals, a property the run's method does not implement, a flat
/// property table with no method table, naming the fix, add `[scf]`, and
/// a config with no step's table; then: in a run with a method, a table whose step the plan
/// does not hold, naming the step; and a planned `eri` with no `[eri]`,
/// whose `aux_basis` has no default. The conventional mode's refusal of
/// a step that needs the fitted tensor's derivatives is that step's, in
/// budget mode (`docs/conventional_eri.md`, "What refuses the mode"):
///
/// ```
/// use fb_core::error_handling::ErrorKind;
/// use fb_core_gpu::budget::Backing;
/// use fb_core_gpu::flow::Executor;
/// use fb_steps::{Config, MainBus, plan};
///
/// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\nmode = \"conventional\"\n[scf]\n[gradient]\n";
/// let bus = MainBus::setup(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
/// let error = plan(bus).unwrap().budget(&Executor::new(2)).err().unwrap();
/// assert_eq!(error.kind, ErrorKind::Unsupported);
/// assert!(error.message.contains("the df_gradient step"), "{}", error.message);
/// ```
///
/// A step that loads (`load = true` in its table) is refused here, before
/// budget mode and so under `--budget-only` too, `InvalidConfig` naming
/// its table: with no `input`, and for a file of its missing from `input`
/// or an array of the wrong shape, read from its header alone
/// (`docs/step_files.md`, "Config"). A load plans the same DAG, and is
/// budgeted as a step that runs.
///
/// # Errors
/// Those refusals; [`Dag::build`]'s.
pub fn plan(bus: Arc<MainBus>) -> Result<Plan<MainBus>> {
    let shared = bus.shared();
    let config = &shared.config;
    let (requested, held) = requests(config)?;
    let planned = registry::closure(&requested, shared);
    if config.method().is_some() {
        // Rule 4: a table whose step the plan does not hold. A dotted table
        // is named before the head it made, which it wrote at its own line.
        let left = || {
            (config.tables.written())
                .filter(|(t, _)| !held.contains(t) && planned.iter().all(|r| r.table != *t))
        };
        if let Some((table, at)) = left().find(|(t, _)| t.contains('.')).or(left().next()) {
            let step = registry::parsed(table).map_or(table, |r| r.name);
            return Err(Error::config(format!(
                "{at}: [{table}] is set, but the plan does not hold step '{step}': a table \
                 tunes a step its run plans"
            )));
        }
    }
    if let Some(reader) = (planned.iter())
        .find(|r| (r.reads)().contains(&(EriStep::NAME, false)))
        .filter(|_| !config.written::<EriStep>())
    {
        return Err(Error::config(format!(
            "step '{}' reads step 'eri', which needs [eri]: its aux_basis has no default",
            reader.name
        )));
    }
    let mut dag = Dag::new();
    for row in planned {
        (row.add)(&mut dag, shared)?;
    }
    dag.build(bus)
}

/// The steps `config`'s tables request (`docs/step.md`, "The four
/// rules"), and the flat property tables among them, which name their
/// target by the run's method ([`Config::method`]). With no method table
/// every table present is a request. With one, the method's energy, each
/// bound step's dotted table (`[scf.localization]`, `[scf.population]`,
/// `[scf.stability]`)
/// and each flat property table's target, the run's method's:
/// the property's row of the run's method, [`Gradient<Scf>`](Gradient),
/// `Gradient<Mp2>`, `Gradient<Ccsd>` or `Gradient<Casscf>` for
/// `[gradient]`, NEVPT2's the CASSCF's behind `nevpt2_response` and CASPT2's
/// behind `caspt2_response`,
/// [`Multipoles<Scf>`](Multipoles) or `Multipoles<Mp2>` for
/// `[multipoles]`, [`Nac<Casscf>`](Nac), `Nac<Nevpt2>` or `Nac<Caspt2>`
/// for `[nac]`,
/// [`Hessian<Scf>`](Hessian), `Hessian<Mp2>`, `Hessian<Ccsd>` or `Hessian<Casscf>` for
/// `[hessian]`, NEVPT2's the CASSCF's behind `nevpt2_response`,
/// [`Cubic<Scf>`](Cubic) for `[cubic]`; and under `[eom] properties =
/// true`, [`EomTransitionStep`], which plans `ccsd_lambda` and
/// [`EomLeftStep`] by closure.
/// Every other table only tunes.
///
/// # Errors
/// `InvalidConfig` at the table's line: a property the run's method does
/// not implement (`[cubic]` under MP2), in the one shape of
/// `docs/derivatives.md`, "The refusal", naming the table, the method and
/// the methods that implement it; a flat property table with no method table, naming the fix,
/// add `[scf]`; and a config with no step's table, which requests
/// nothing, the same way.
fn requests(config: &Config) -> Result<(Vec<&'static registry::Row>, Vec<&'static str>)> {
    use registry::StepKind;
    let Some(method) = config.method() else {
        let mut out = Vec::new();
        for (table, at) in config.tables.written() {
            let row = registry::parsed(table).expect("a written table is a row's");
            if row.kind == StepKind::Property {
                return Err(Error::config(format!(
                    "{at}: [{table}] asks for the {} of the run's method, and no method table \
                     is set: add [scf]",
                    row.name
                )));
            }
            out.push(row);
        }
        if out.is_empty() {
            return Err(Error::config(
                "config: no step's table is set, so the run requests nothing: add [scf] for the \
                 SCF's run",
            ));
        }
        return Ok((out, Vec::new()));
    };
    // NEVPT2's gradient, Hessian, cubic and QD coupling plan no `nevpt2` energy step: its
    // response's forward pass is the energy (`docs/nevpt2_gradient.md`, "Steps"), and
    // `[nevpt2]` is held, the response's options.
    let nevpt2_gradient = method.name == Nevpt2Step::NAME
        && (config.tables.at(<Gradient<Scf> as Entry>::TABLE).is_some()
            || config.tables.at(<Hessian<Scf> as Entry>::TABLE).is_some()
            || config.tables.at(<Cubic<Scf> as Entry>::TABLE).is_some()
            || steps::nevpt2::response::coupling_states(config).is_some());
    // CASPT2's gradient and coupling the same way (`docs/caspt2_gradient.md`, "Steps").
    let caspt2_gradient = method.name == Caspt2Step::NAME
        && (config.tables.at(<Gradient<Scf> as Entry>::TABLE).is_some()
            || steps::caspt2::response::pair_states(config).is_some());
    let mut out = Vec::new();
    let mut held = Vec::new();
    match nevpt2_gradient || caspt2_gradient {
        true => held.push(method.table),
        false => out.push(method),
    }
    // `[eom] properties` plans the transition step after `eom`, and
    // `ccsd_lambda` and `eom_left` by closure, as `[gradient]` asks for
    // `ccsd_lambda` (`docs/eom_ccsd.md`, "Steps").
    if method.name == EomStep::NAME && config.options::<EomStep>().properties {
        out.extend(registry::named(EomTransitionStep::NAME));
    }
    out.extend(
        (registry::STEPS.iter())
            .filter(|r| r.kind == StepKind::Bound && config.tables.at(r.table).is_some()),
    );
    // The flat property tables by the run's method: the property's row of
    // that method (`docs/derivatives.md`, "One registry row an
    // instantiation"), else of the method it is `over`; `None` for a
    // property the method does not implement, refused
    // naming the methods that do, read from the same (`docs/derivatives.md`,
    // "The refusal").
    let target = |table: &str, method: &str| {
        let of = |method: &str| {
            (registry::STEPS.iter()).find(|r| {
                r.kind == StepKind::Property && r.table == table && r.method == Some(method)
            })
        };
        // CASPT2 implements the CASSCF's gradient alone, its coupling its own.
        let gradient = table == <Gradient<Scf> as Entry>::TABLE;
        let over = registry::over(method).filter(|_| gradient || method != Caspt2Step::NAME);
        of(method).or_else(|| over.and_then(of))
    };
    let properties = [
        (<Multipoles<Scf> as Entry>::TABLE, "multipoles"),
        (<Gradient<Scf> as Entry>::TABLE, "gradient"),
        (<Hessian<Scf> as Entry>::TABLE, "Hessian"),
        (<Cubic<Scf> as Entry>::TABLE, "third derivative"),
        (<Nac<Casscf> as Entry>::TABLE, "nonadiabatic coupling"),
    ];
    for (table, noun) in properties {
        let Some(at) = config.tables.at(table) else {
            continue;
        };
        let Some(row) = target(table, method.name) else {
            let methods: Vec<_> = (registry::STEPS.iter())
                .filter(|r| r.kind == StepKind::Energy && target(table, r.name).is_some())
                .map(|r| r.name)
                .collect();
            return Err(Error::config(format!(
                "{at}: [{table}]: {} has no {noun} (implemented by: {})",
                method.name,
                methods.join(", ")
            )));
        };
        out.push(row);
        held.push(table);
    }
    Ok((out, held))
}

/// What a whole run leaves: the plan (and through it the bus and every
/// step's `Output`), the executor, the budget table, and the times;
/// [`Run::write`] puts the times on disk, beside the record [`run`] began.
pub struct Run {
    /// The plan; `plan.output(ScfStep)` reads the energy.
    pub plan: Plan<MainBus>,
    /// The memory budget's table: budget mode's, and after each execute
    /// mode the same with the execute's heap growth as its unbudgeted row
    /// and, on devices, a last line per card: the most bytes the budget's
    /// buffers held on it at once beside the device bytes charged to it
    /// ([`Ledger::device_peaks`](fb_core_gpu::budget::Ledger::device_peaks)).
    pub table: String,
    /// Setup's wall time.
    pub setup: Duration,
    /// Budget mode's wall time.
    pub budget: Duration,
    /// Execute mode's wall time; zero for a dry budget.
    pub execute: Duration,
    /// Each step's time in the last execute mode; empty for a dry budget.
    pub steps: Vec<StepTime>,
    /// The steps that loaded their files in the last execute mode.
    loaded: Vec<&'static str>,
    executor: Executor,
}

impl Run {
    /// Execute mode again, at the same dimensions, in the same buffers:
    /// v0.0.2's reset mode, each step's `Output` carrying over what it
    /// keeps (the SCF's orbitals) and nothing in scratch. Finite-difference
    /// gradients and Hessians, a geometry optimization, IRC and molecular
    /// dynamics over a fixed atom list, basis and active space are
    /// replays, each from the orbitals of the evaluation before, one after
    /// another: every heavy step already spans every GPU, so a serial
    /// replay leaves none idle, and concurrent replays would need copies of
    /// the chain's buffers.
    ///
    /// # Errors
    /// The first failing step's error; a dry budget's refusal.
    pub fn replay(&mut self) -> Result<()> {
        let shared = self.plan.bus().shared();
        self.loaded = self
            .plan
            .edges()
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| shared.loads(name))
            .collect();
        let start = Instant::now();
        let steps = self.plan.execute(&self.executor);
        // A step loads on the first execute alone, finished or failed.
        shared.executed.store(true, Ordering::Relaxed);
        self.steps = steps?;
        self.execute = start.elapsed();
        // The table again, its unbudgeted row the execute's heap growth
        // where the binary installs the allocation record, and each card's
        // budgeted peak beside its charge.
        let ledger = self.plan.bus().ledger();
        self.table = ledger.table();
        if ledger.backing() == Backing::Real {
            for (device, peak, charge) in ledger.device_peaks() {
                self.table.push_str(&format!(
                    "\nbudgeted peak, device {device}: {} against a charge of {}",
                    bytes(peak),
                    bytes(charge)
                ));
            }
        }
        Ok(())
    }

    /// Whether the step named `step` loaded its files in the last execute
    /// mode, rather than ran: its table's `load` on the plan's first
    /// execute; a replay runs it (`docs/step_files.md`, "Loading"). The
    /// binary prints it beside each step's times, and `timing.json` marks
    /// each step `loaded` by it.
    #[must_use]
    pub fn loaded(&self, step: &str) -> bool {
        self.loaded.contains(&step)
    }

    /// What the steps of the last execute mode say about themselves, a
    /// line each, in the DAG's order, for the binary to print after the
    /// run's times: the ERI's batches, the SCF's energy and its loop's
    /// times, the localization's functional. Each step's lines are kept
    /// beside its `Output`. A dry budget has none:
    ///
    /// ```
    /// use fb_core_gpu::budget::Backing;
    /// use fb_steps::{Config, run};
    ///
    /// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[overlap]\n";
    /// let run = run(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
    /// assert!(run.report().is_empty());
    /// ```
    #[must_use]
    pub fn report(&self) -> Vec<String> {
        if self.steps.is_empty() {
            return Vec::new();
        }
        registry::reporters(&self.plan)
            .flat_map(|step| (step.lines)(&self.plan, &self.steps))
            .collect()
    }
}

/// Runs `config` on `backing`.
///
/// The run is setup, budget mode, and, unless the budget is dry
/// ([`Backing::Dry`] or [`Backing::DryOnCards`]), execute mode, over the
/// run's one executor of `[resources] host_task_threads` workers and one per
/// GPU of the run, made here and nowhere else in the layer
/// (`docs/programming_model.md`, "CPU workers"). Before execute mode it makes
/// [`Config::output`], when set, and writes the record's first part into it:
/// `budget.txt` and the copies of the config and the xyz file
/// ([`Run::write`]). A dry budget writes nothing.
///
/// Setup, the plan and the budget are made once: a refusal of the budget
/// is returned, never planned again (`docs/step.md`, "Planning is one
/// pass"). Two of them say on their context what fits. The host cap's
/// refusal of a plan with the MO store for `[scf.response] mo_store_product`
/// or `explicit_orbital_hessian` names the key, the store's bytes, the
/// triangle's with the second, and the cap (`docs/hessian.md`, "The
/// CPHF's product from the MO store", "The explicit orbital Hessian"). A device cap's under `[mp2]` with
/// `[hessian]`, with `[mp2] mem_per_gpu` unset, names the key and
/// the most to set it to, the MP2 phases' grant lowered by the bytes the
/// plan is over, where that holds each phase's least; a plan at that
/// value may still be refused (`docs/mp2_hessian.md`, "Config"). A
/// device cap's under `[ccsd]` names `[ccsd] diis_space` and the bytes
/// its ring takes on gpu0 beside `[ccsd] mem_per_gpu` (`docs/ccsd.md`,
/// "What it holds"). One with `[scf.response] kept_pair_threshold` names
/// the key and each GPU's bytes of the kept exchange's blocks at
/// `max_kept_pairs` pairs or the all-pairs bound (`docs/hessian.md`, "The
/// kept exchange"). One under `[nevpt2]` names `[nevpt2] tile_mib` and its
/// value (`docs/nevpt2.md`, "Config").
///
/// A dry budget over [`Backing::Dry`] touches no device:
///
/// ```
/// use fb_core_gpu::budget::Backing;
/// use fb_steps::{Config, run};
///
/// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n";
/// let run = run(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
/// assert!(run.table.contains("scf"));
/// assert!(run.table.contains("cards: none read"));
/// assert!(run.steps.is_empty());
/// ```
///
/// # Errors
/// Setup's refusals, the plan's, the budget's refusal with its table,
/// `Io` naming the output directory or a file of the record that cannot
/// be written, or the first failing step's error.
pub fn run(config: Config, backing: Backing) -> Result<Run> {
    // A device sync blocks the worker it runs on, so each GPU's waiting
    // step has a worker beside the host tasks' (`docs/programming_model.md`,
    // "CPU workers").
    let gpus = config.resources.devices.len();
    let executor = Executor::new(config.resources.host_task_threads + gpus);
    let start = Instant::now();
    let plan = plan(MainBus::setup(config, backing)?)?;
    let setup = start.elapsed();
    let start = Instant::now();
    // Finish's refusal of a plan over a cap says what fits, for
    // the two keys whose default a cap can refuse (`docs/step.md`,
    // "Planning is one pass").
    plan.budget(&executor).map_err(|mut error| {
        let bus = plan.bus();
        let store = plan.edges().iter().any(|(n, _)| *n == MoStoreStep::NAME);
        let keyed = steps::mo_store::past_the_host_cap(bus.shared());
        if let Some(keyed) = keyed.filter(|_| bus.ledger().over_host() && store) {
            error = error.with_context(keyed);
        }
        let over_a_cap = error.kind == ErrorKind::Allocation;
        let fits = steps::mp2::hessian::fitting_mem_per_gpu(bus.shared(), bus.ledger());
        if let Some(fits) = fits.filter(|_| over_a_cap) {
            error = error.with_context(format!(
                "[mp2] mem_per_gpu is unset under [mp2] with [hessian] and the device \
                 cap refused its default: set `[mp2] mem_per_gpu = {fits}` or less, the MP2 \
                 phases' grant at most, lowered by the bytes the plan is over"
            ));
        }
        if over_a_cap && let Some(ring) = steps::ccsd::beside_the_grant(bus.shared()) {
            error = error.with_context(ring);
        }
        if over_a_cap && let Some(space) = steps::eom::davidson_beside_the_grant(bus.shared()) {
            error = error.with_context(space);
        }
        if over_a_cap && let Some(kept) = steps::hessian_response::kept_beside_the_cap(bus.shared())
        {
            error = error.with_context(kept);
        }
        if over_a_cap && let Some(tile) = steps::nevpt2::options::tile_beside_the_cap(bus.shared())
        {
            error = error.with_context(tile);
        }
        error
    })?;
    let budget = start.elapsed();
    let table = plan.bus().ledger().table();
    let mut run = Run {
        plan,
        table,
        setup,
        budget,
        execute: Duration::ZERO,
        steps: Vec::new(),
        loaded: Vec::new(),
        executor,
    };
    if backing.allocates() {
        // Setup and budget mode succeeded: the output directory, and the
        // record a killed run keeps.
        run.open_output()?;
        run.replay()?;
    }
    Ok(run)
}
