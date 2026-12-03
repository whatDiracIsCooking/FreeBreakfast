//! The SCF step: the RHF loop over the `eri` step's integrals, fitted or
//! conventional (`[eri] mode`), ROHF at a multiplicity above 1, with Pulay
//! DIIS on the Fock matrix (EDIIS blended in with `[scf] accelerator`): an
//! all-GPU step through [`Eri::build_jk`], the same call in either mode
//! ([`EriManager::build_jk`]), its eigensolve and everything else on
//! gpu0's stream, under the manager's lock and every GPU's
//! (`docs/programming_model.md`, "The MainBus and its steps", "The
//! EriManager").
//!
//! **A thin wrapper over `fb-scf`**, which holds the loop, its equations
//! and its layout ([`fb_scf`]'s crate doc), as `core_hamiltonian` is over
//! `fb-integrals-host`: the step reads its table into [`fb_scf::Options`],
//! declares [`fb_scf::layout`]'s bytes in `mem_budget`, and in `run`
//! carves a [`fb_scf::Loop`] from its scratch and runs it from the guess,
//! or replays it, or loads its files in its place, with the ERI step's
//! [`Eri::build_jk`] as its J/K pass. What needs the bus stays here: the
//! table, the `Output`, the files and the step's report.
//!
//! **What is an `Output` and what is scratch.** C, the orbital energies, D
//! and the energy outlive the `run`. F, J, K, the DIIS ring and syevd's
//! work buffer die with it: one region of gpu0's scratch, laid out by
//! [`fb_scf::layout`], and the host's reads one region of gpu0's pinned
//! scratch.
//!
//! **A replay** starts from the orbitals the last run left: C and D carry
//! over in the `Output`, and nothing in scratch does (v0.0.2's reset mode).
//!
//! **Its files** (`docs/step_files.md`, "Files"): `scf.json`, the
//! scalars ([`Record`]), each double in its shortest round-trip form;
//! `orbitals.npy`, C, `n_ao × n_ao`; `orbital_energies.npy`, ε, `n_ao`;
//! and an open shell's `fock.npy`, its effective Fock matrix, which a load
//! could not rebuild without a J/K pass. The density is not written. They
//! are written at the step's end when it writes (by default), C and ε from
//! their host copies and the Fock matrix downloaded with the published
//! orbitals. A load (`[scf] load = true`) reads them in place of the loop:
//! C, ε and the Fock matrix uploaded to gpu0, the scalars into the
//! `Output`, and D rebuilt from C on gpu0 by the loop's own routine
//! ([`fb_scf::Loop::load`]); its meter is
//! zero, and it writes the bytes it read. `mem_budget` refuses a load whose
//! `n_alpha` or `n_beta` is not the config's, so a dry budget does too.
//!
//! [`EriManager::build_jk`]: crate::EriManager::build_jk
//! [`Eri::build_jk`]: crate::Eri::build_jk

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_scf::{Follow, LoopMeter, MAX_FOLLOWS, Options, Outcome, Start};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, ScfTable, Shared};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::{EriStep, densities};
use crate::steps::guess::GuessStep;
use crate::steps::orthogonalizer::OrthogonalizerStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::{Files, GPU0, Report, lock_eri_and_every_gpu, read_file, table, write_file};
use crate::write::write_json;

/// The step.
#[derive(Clone, Copy)]
pub struct ScfStep;

/// The converged run's products.
pub struct ScfOutput {
    /// The loop's record.
    outcome: Outcome,
    /// C, ε and D on gpu0.
    c: DeviceBuf<f64>,
    epsilon: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    fock: Option<DeviceBuf<f64>>,
    c_host: HeapSlab<f64>,
    epsilon_host: HeapSlab<f64>,
    d_host: HeapSlab<f64>,
    /// With `[scf] follow_instability`, its Davidson, the pass's width
    /// found by `mem_budget`.
    follow: Option<Follow>,
}

impl ScfOutput {
    /// The total energy, hartree: that of the density the last Fock matrix
    /// was built from.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.outcome.energy
    }

    /// `‖Xᵀ (F D S - S D F) X‖_F` at that build.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.outcome.residual
    }

    /// The Fock builds of the last run.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.outcome.iterations
    }

    /// The rank of the guess's factor, the columns of the first J/K pass of
    /// the last run that started from the guess; for an open shell seeded
    /// from orbitals, which is given no factor, `n_alpha`, its C's alpha
    /// columns. A replay leaves it.
    #[must_use]
    pub fn guess_rank(&self) -> usize {
        self.outcome.guess_rank
    }

    /// The Fock builds of the last run whose J/K passes were fp32: its
    /// first ones, before the switch ("Mixed precision"); 0 without
    /// `[eri] fp32_copy`.
    #[must_use]
    pub fn fp32_iterations(&self) -> usize {
        self.outcome.fp32_iterations
    }

    /// The Fock builds of the last run's GDM turns (`[scf] algorithm`),
    /// each one J/K pass, its line search's rejected trials among them; 0
    /// under `"diis"` and after a load.
    #[must_use]
    pub fn gdm_iterations(&self) -> usize {
        self.outcome.gdm_iterations
    }

    /// The largest rise of a GDM or TRAH turn's energy over its
    /// reference's, among the accepted turns and the converged one,
    /// hartree; 0 without either.
    #[must_use]
    pub fn largest_rise(&self) -> f64 {
        self.outcome.largest_rise
    }

    /// The macro-iterations of the last run's TRAH (`[scf] algorithm =
    /// "trah"` or `"diis+trah"`), each a Davidson over the augmented
    /// Hessian; 0 without it.
    #[must_use]
    pub fn macro_iterations(&self) -> usize {
        self.outcome.macro_iterations
    }

    /// The J/K passes of the last run: its Fock builds' and every orbital
    /// Hessian product's.
    #[must_use]
    pub fn jk_passes(&self) -> usize {
        self.outcome.jk_passes
    }

    /// The last run's follows (`[scf] follow_instability`), each the
    /// orbital Hessian's lowest eigenvalue it followed and the energy the
    /// converged solution fell by, hartree; empty without the option.
    #[must_use]
    pub fn follows(&self) -> &[(f64, f64)] {
        &self.outcome.followed[..self.outcome.follows]
    }

    /// Whether a follow's Davidson did not converge in the last run
    /// (`[scf] follow_instability`): the follow was skipped, logged at
    /// `warn`, and the converged solution stands, its stability unchecked.
    #[must_use]
    pub fn follow_unconverged(&self) -> bool {
        self.outcome.follow_unconverged
    }

    /// Whether the last run converged.
    #[must_use]
    pub fn converged(&self) -> bool {
        self.outcome.converged
    }

    /// The last run's loop, timed.
    #[must_use]
    pub fn meter(&self) -> LoopMeter {
        self.outcome.meter
    }

    /// The orbital energies on the host, ascending.
    #[must_use]
    pub fn epsilon(&self) -> &[f64] {
        &self.epsilon_host
    }

    /// The orbitals on the host, `n_ao²` column-major.
    #[must_use]
    pub fn c(&self) -> &[f64] {
        &self.c_host
    }

    /// The density on the host, `n_ao²` column-major.
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.d_host
    }

    /// The orbitals on gpu0, `n_ao²` column-major: the host copy's bytes.
    pub(crate) fn c_device(&self) -> &DeviceBuf<f64> {
        &self.c
    }

    /// The density on gpu0, `n_ao²` column-major: the host copy's bytes.
    pub(crate) fn d_device(&self) -> &DeviceBuf<f64> {
        &self.d
    }

    /// An open shell's effective Fock matrix on gpu0, `n_ao²`: PySCF's
    /// Roothaan matrix at the densities of the last build, whose
    /// occupation classes are C's columns `[0, n_beta)`, doubly occupied,
    /// `[n_beta, n_alpha)`, singly, and the rest (`Dims`); `None` for a
    /// closed shell.
    #[must_use]
    pub fn fock(&self) -> Option<&DeviceBuf<f64>> {
        self.fock.as_ref()
    }
}

/// `scf.json`'s name.
const RECORD: &str = "scf.json";
/// C's file, `n_ao × n_ao`; the guess's orbitals path reads it too.
pub(crate) const ORBITALS: &str = "orbitals.npy";
/// ε's file, `n_ao`.
const ORBITAL_ENERGIES: &str = "orbital_energies.npy";
/// An open shell's effective Fock matrix's file, `n_ao × n_ao`.
const FOCK: &str = "fock.npy";

/// `scf.json`: the `Output`'s scalars and the occupations, which a load
/// reads back whole, so every field is one the `Output` holds or the
/// config is checked against.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    energy: f64,
    residual: f64,
    iterations: usize,
    converged: bool,
    fp32_iterations: usize,
    guess_rank: usize,
    n_alpha: usize,
    n_beta: usize,
    /// `[scf] follow_instability`'s follows; absent, none.
    #[serde(default)]
    follows: Vec<Followed>,
    /// TRAH's macro-iterations; absent, none.
    #[serde(default)]
    macro_iterations: usize,
    /// The run's J/K passes; absent, unrecorded (0).
    #[serde(default)]
    jk_passes: usize,
    /// Whether a follow's Davidson did not converge, the solution's
    /// stability unchecked; absent, false.
    #[serde(default)]
    follow_unconverged: bool,
}

/// One follow in `scf.json`: the orbital Hessian's lowest eigenvalue and
/// the energy the converged solution fell by, hartree.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Followed {
    eigenvalue: f64,
    energy_drop: f64,
}

/// `scf.json` from `input`, its `n_alpha` and `n_beta` the config's.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming `[scf]`
/// and the file, for one that does not parse as the record or whose
/// occupations are not the config's.
fn read_record(shared: &Shared) -> Result<Record> {
    let refused = |why: String| Error::config(format!("[scf] load = true: {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(RECORD);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let record: Record =
        serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))?;
    let Dims {
        n_alpha, n_beta, ..
    } = shared.dims;
    if record.follows.len() > MAX_FOLLOWS {
        return Err(refused(format!(
            "'{}' has {} follows, past the {MAX_FOLLOWS} a run makes",
            path.display(),
            record.follows.len()
        )));
    }
    if (record.n_alpha, record.n_beta) != (n_alpha, n_beta) {
        return Err(refused(format!(
            "'{}' has n_alpha {} and n_beta {}, the config {n_alpha} and {n_beta}",
            path.display(),
            record.n_alpha,
            record.n_beta
        )));
    }
    Ok(record)
}

/// The step's files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"): `scf.json` from `record`, C and ε
/// from their host copies, and an open shell's `fock`; each under a
/// temporary name, then renamed. Nothing with `output` unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_files(
    shared: &Shared,
    record: &Record,
    c: &[f64],
    epsilon: &[f64],
    fock: Option<&[f64]>,
) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(ScfStep::NAME))
    else {
        return Ok(());
    };
    let n = shared.dims.n_ao;
    write_file::<ScfStep>(shared, ORBITALS, &[n, n], c)?;
    write_file::<ScfStep>(shared, ORBITAL_ENERGIES, &[n], epsilon)?;
    if let Some(fock) = fock {
        write_file::<ScfStep>(shared, FOCK, &[n, n], fock)?;
    }
    let value = serde_json::to_value(record)
        .map_err(|e| Error::io(format!("cannot form {RECORD}: {e}")))?;
    write_json(&dir.join(RECORD), &value)
}

/// The energy, the mixed loop's fp32 and fp64 turns, the loop's meter
/// and, with `[scf] stage_sync`, its stages' means; with `[scf]
/// stage_sync`, `timing.json`'s `scf_stages`. Its files the step writes
/// at its own end ([`Files`]).
impl Report for ScfStep {
    const STEP: Self = ScfStep;

    fn lines(scf: &ScfOutput, shared: &Shared) -> Vec<String> {
        let mut lines = Vec::new();
        lines.push(format!(
            "scf: E = {:.12} Eh in {} iterations, |e| = {:.3e}; the guess's factor of rank {} \
             of {} AOs",
            scf.energy(),
            scf.iterations(),
            scf.residual(),
            scf.guess_rank(),
            shared.dims.n_ao
        ));
        if scf.gdm_iterations() > 0 {
            lines.push(format!(
                "scf: the last {} iterations by GDM, its largest rise {:.1e} Eh",
                scf.gdm_iterations(),
                scf.largest_rise()
            ));
        }
        for (i, (eigenvalue, drop)) in scf.follows().iter().enumerate() {
            lines.push(format!(
                "scf: follow {}: along the orbital Hessian's eigenvalue {eigenvalue:.6e} Eh, the \
                 energy {drop:.6e} Eh lower",
                i + 1
            ));
        }
        if scf.macro_iterations() > 0 {
            lines.push(format!(
                "scf: TRAH in {} macro-iterations, its largest rise {:.1e} Eh",
                scf.macro_iterations(),
                scf.largest_rise()
            ));
        }
        if scf.fp32_iterations() > 0 {
            lines.push(format!(
                "scf: the first {} iterations by fp32 J/K passes, the last {} by fp64",
                scf.fp32_iterations(),
                scf.iterations() - scf.fp32_iterations()
            ));
        }
        let meter = scf.meter();
        let builds = u32::try_from(scf.iterations().max(1)).unwrap_or(u32::MAX);
        lines.push(format!(
            "scf: the loop took {:.3?}, {:.3?} per iteration; {} stream syncs, {:.3?} blocked \
             in them",
            meter.wall,
            meter.wall / builds,
            meter.syncs,
            meter.blocked
        ));
        if let Some(stages) = meter.stages {
            // `[scf] stage_sync`: each stage's mean over the turns, and
            // the converged orbitals', once a loop.
            let turn: Vec<String> = stages
                .each()
                .iter()
                .filter(|(name, _)| *name != "publish")
                .map(|(name, time)| format!("{name} {:.3?}", *time / builds))
                .collect();
            lines.push(format!(
                "scf: the turn by stage, the mean of {builds}: {}; publish {:.3?}, once",
                turn.join(", "),
                stages.publish
            ));
        }
        lines
    }

    fn timing(scf: &ScfOutput, shared: &Shared, timing: &mut Value) {
        let stage_sync = shared.config.scf.as_ref().is_some_and(|t| t.stage_sync);
        if let (true, Some(stages)) = (stage_sync, scf.meter().stages) {
            let each: serde_json::Map<String, Value> = (stages.each().iter())
                .map(|(name, time)| ((*name).to_owned(), json!(time.as_nanos())))
                .collect();
            timing["scf_stages"] = json!({ "turns": scf.iterations(), "stages": each });
        }
    }
}

impl Step<MainBus> for ScfStep {
    const NAME: &'static str = "scf";
    type Output = ScfOutput;
    type Reads = (
        OverlapStep,
        CoreHamiltonianStep,
        OrthogonalizerStep,
        EriStep,
        GuessStep,
    );

    fn slot(bus: &MainBus) -> &Slot<ScfOutput> {
        &bus.scf
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<ScfOutput> {
        let dims = &shared.dims;
        let n = dims.n_ao;
        let options = table::<Self, _>(shared.config.scf.as_ref())?;
        let follow = follow_of(options, shared, budget.gpus())?;
        if options.algorithm.trah() {
            // TRAH's product: a pass of one left factor.
            pass_width(shared, budget.gpus(), 1, "[scf] algorithm's TRAH")?;
        }
        let l = fb_scf::layout(
            n,
            (dims.n_alpha, dims.n_beta),
            &options_of(options, shared, follow),
            has_files(shared),
            |n| shared.syevd_lwork(budget, n),
        )?;
        if shared.config.loads(Self::NAME) {
            // The occupations against the config's, at setup.
            read_record(shared)?;
        }
        budget.scratch(GPU0, Kind::Device, l.device_bytes);
        budget.scratch(GPU0, Kind::Pinned, l.pinned_bytes);
        lock_eri_and_every_gpu(budget);
        let on_gpu0 = |len: usize| budget.device(GPU0, len);
        Ok(ScfOutput {
            outcome: Outcome::default(),
            c: on_gpu0(n * n),
            epsilon: on_gpu0(n),
            d: on_gpu0(n * n),
            fock: (dims.n_alpha > dims.n_beta).then(|| budget.device(GPU0, n * n)),
            c_host: budget.heap(n * n),
            epsilon_host: budget.heap(n),
            d_host: budget.heap(n * n),
            follow,
        })
    }

    fn run(
        out: &mut ScfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if streams.gpus().is_empty() {
            return Err(Error::config("the scf step runs on a device"));
        }
        let options: &ScfTable = table::<Self, _>(shared.config.scf.as_ref())?;
        let dims = &shared.dims;
        let n = dims.n_ao;
        let (n_alpha, n_beta) = (dims.n_alpha, dims.n_beta);
        let overlap = view.read(OverlapStep);
        let core = view.read(CoreHamiltonianStep);
        let orthogonalizer = view.read(OrthogonalizerStep);
        let eri = view.read(EriStep);

        let l = fb_scf::layout(
            n,
            (n_alpha, n_beta),
            &options_of(options, shared, out.follow),
            has_files(shared),
            |n| held.gpu(GPU0).syevd_lwork(n),
        )?;
        // The loop, carved from gpu0's scratch.
        let fresh = !out.outcome.converged;
        let lp = fb_scf::Loop::carve(
            [&mut out.c, &mut out.epsilon, &mut out.d],
            out.fock.as_mut(),
            [overlap.s(), core.h(), orthogonalizer.x()],
            held.gpu(GPU0),
            scratch,
            l,
        )?;
        let hosts = [
            &mut out.c_host[..],
            &mut out.epsilon_host[..],
            &mut out.d_host[..],
        ];
        if shared.loads(Self::NAME) {
            // The step's files in place of the loop.
            let record = read_record(shared)?;
            let read = |c: &mut [f64], epsilon: &mut [f64], fock: Option<&mut [f64]>| {
                read_file::<ScfStep>(shared, ORBITALS, &[n, n], c)?;
                read_file::<ScfStep>(shared, ORBITAL_ENERGIES, &[n], epsilon)?;
                match fock {
                    Some(fock) => read_file::<ScfStep>(shared, FOCK, &[n, n], fock),
                    None => Ok(()),
                }
            };
            let fock = lp.load(held.gpu(GPU0), scratch, read, hosts)?;
            write_files(
                shared,
                &record,
                &out.c_host,
                &out.epsilon_host,
                fock.as_deref(),
            )?;
            let mut followed = [(0.0, 0.0); MAX_FOLLOWS];
            for (into, f) in followed.iter_mut().zip(&record.follows) {
                *into = (f.eigenvalue, f.energy_drop);
            }
            out.outcome = Outcome {
                follows: record.follows.len(),
                followed,
                energy: record.energy,
                residual: record.residual,
                iterations: record.iterations,
                converged: record.converged,
                guess_rank: record.guess_rank,
                fp32_iterations: record.fp32_iterations,
                gdm_iterations: 0,
                largest_rise: 0.0,
                macro_iterations: record.macro_iterations,
                jk_passes: record.jk_passes,
                follow_unconverged: record.follow_unconverged,
                meter: LoopMeter::default(),
            };
            return Ok(());
        }
        // A fresh run from the guess, its density or an open shell's
        // orbitals; a replay from the C and D the last run left.
        let guess = fresh.then(|| view.read(GuessStep));
        let start = match guess.as_ref() {
            Some(guess) => match guess.c() {
                Some(c) => Start::Orbitals(c),
                None => Start::Density(guess.d()),
            },
            None => Start::Replay,
        };
        let o = &mut out.outcome;
        // The J/K pass is the ERI step's, in either mode.
        let fock = lp.run(
            held,
            scratch,
            start,
            |held, d, sums, times| eri.build_jk(&dims.eri, &shared.basis, held, d, sums, times),
            shared.e_nuc,
            o,
            hosts,
        )?;
        let record = Record {
            energy: o.energy,
            residual: o.residual,
            iterations: o.iterations,
            converged: o.converged,
            fp32_iterations: o.fp32_iterations,
            guess_rank: o.guess_rank,
            n_alpha,
            n_beta,
            follows: (o.followed[..o.follows].iter())
                .map(|&(eigenvalue, energy_drop)| Followed {
                    eigenvalue,
                    energy_drop,
                })
                .collect(),
            macro_iterations: o.macro_iterations,
            jk_passes: o.jk_passes,
            follow_unconverged: o.follow_unconverged,
        };
        write_files(
            shared,
            &record,
            &out.c_host,
            &out.epsilon_host,
            fock.as_deref(),
        )?;
        log::info!(
            "scf: converged in {} iterations, the first {} by fp32 passes, E = {:.12}",
            record.iterations,
            record.fp32_iterations,
            record.energy
        );
        Ok(())
    }
}

/// `scf.json`, `orbitals.npy`, `orbital_energies.npy` and an open
/// shell's `fock.npy` (the module doc's "Its files").
impl Files for ScfStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let n = dims.n_ao;
        let mut files = Vec::from([
            (RECORD, Vec::new()),
            (ORBITALS, Vec::from([n, n])),
            (ORBITAL_ENERGIES, Vec::from([n])),
        ]);
        if dims.n_alpha > dims.n_beta {
            files.push((FOCK, Vec::from([n, n])));
        }
        files
    }
}

/// Whether the step writes its files or loads them, and so keeps its Fock
/// matrix's host end.
fn has_files(shared: &Shared) -> bool {
    let config = &shared.config;
    config.writes(ScfStep::NAME) || config.loads(ScfStep::NAME)
}

/// `[scf] follow_instability`'s Davidson ([`Follow`]): `[stability]`'s
/// `roots`, at most the rotations, `tolerance` and `max_iterations`, their
/// defaults with no table, and the product's pass width, the most left
/// factors of `n_occ` columns the ERI buffer `[eri] mem_per_gpu` gives
/// holds at one aux row on `n_gpus` GPUs, at most the roots
/// ([`EriManager::jk_densities`], at the manager's least, which the `eri`
/// step's only raises); `None` without the option.
///
/// # Errors
/// `InvalidConfig` with no `[eri]`; `Unsupported`, naming `[eri]
/// mem_per_gpu` and its value, when the buffer holds no pass of one left
/// factor.
fn follow_of(scf: &ScfTable, shared: &Shared, n_gpus: usize) -> Result<Option<Follow>> {
    if !scf.follow_instability {
        return Ok(None);
    }
    let stability = shared.config.stability.clone().unwrap_or_default();
    let dims = &shared.dims;
    let rotations = dims.n_ao.saturating_sub(dims.n_beta) * dims.n_beta;
    let roots = stability.roots.min(rotations).max(1);
    let width = pass_width(shared, n_gpus, roots, "[scf] follow_instability")?;
    Ok(Some(Follow {
        roots,
        tolerance: stability.tolerance,
        max_iterations: stability.max_iterations,
        width,
    }))
}

/// An orbital Hessian product's pass width for `what`: the most left
/// factors of `n_occ` columns the ERI buffer `[eri] mem_per_gpu` gives
/// holds at one aux row on `n_gpus` GPUs, at most `most`
/// ([`EriManager::jk_densities`], at the manager's least, which the `eri`
/// step's only raises).
///
/// # Errors
/// `InvalidConfig` with no `[eri]`; `Unsupported`, naming `[eri]
/// mem_per_gpu`, its value and `what`, when the buffer holds no pass of
/// one left factor.
fn pass_width(shared: &Shared, n_gpus: usize, most: usize, what: &str) -> Result<usize> {
    let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
    let dims = &shared.dims;
    let width = most.min(EriManager::jk_densities(
        &dims.eri,
        (Some(dims.n_beta), 1),
        (densities(dims), eri.ring),
        eri.mem_per_gpu,
        (0, 0),
        n_gpus,
    ));
    if width == 0 {
        return Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {:?}: the ERI buffer it gives holds no {what} pass of one left \
             factor at one aux row; raise it",
            eri.mem_per_gpu
        )));
    }
    Ok(width)
}

/// The loop's options: the `[scf]` table's keys, checked by its parser,
/// `[eri] fp32_copy`, and `[scf] follow_instability`'s `follow`.
fn options_of(table: &ScfTable, shared: &Shared, follow: Option<Follow>) -> Options {
    Options {
        max_iterations: table.max_iterations,
        energy_tolerance: table.energy_tolerance,
        commutator_tolerance: table.commutator_tolerance,
        diis_history: table.diis_history,
        accelerator: table.accelerator,
        cdiis_below: table.cdiis_below,
        ediis_above: table.ediis_above,
        stage_sync: table.stage_sync,
        fp32_until: table.fp32_until,
        max_fp32_iterations: table.max_fp32_iterations,
        fp32: shared.config.eri.as_ref().is_some_and(|e| e.fp32_copy),
        algorithm: table.algorithm,
        switch_below: table.switch_below,
        max_diis_iterations: table.max_diis_iterations,
        follow,
    }
}
