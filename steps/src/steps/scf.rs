//! The RHF loop over the `eri` step's integrals, fitted or conventional
//! (`[eri] mode`), ROHF at a multiplicity above 1, with Pulay DIIS on the
//! Fock matrix: an all-GPU step through [`Eri::build_jk`], the same call in
//! either mode ([`EriManager::build_jk`]), its
//! eigensolve and everything else on gpu0's stream, under the manager's
//! lock and every GPU's (`docs/programming_model.md`, "The MainBus and its
//! steps", "The EriManager").
//!
//! One iteration, a plain loop inside `run`: J and K of the carried D by
//! the manager, `F = H + J - K/2`, `E = tr(D (H + F))/2`, the residual
//! `e = Xᵀ (F D S - S D F) X` and its norm, the DIIS step over a slice of
//! the step's scratch, and the Roothaan step on the extrapolated F, which
//! leaves the next D. Then the step reads E, `‖e‖` and the two flags on the
//! host, through their downloads' joined `Pending`, and goes on or stops: the one
//! host read of a turn (`docs/gpu_layer.md`, "The runtime"). On
//! convergence it solves once more on F as built, so the orbitals are
//! those of the density the energy belongs to.
//!
//! **`[scf] stage_sync`: the turn, timed by stage.** A measurement, off by
//! default: each stage of the turn (the pass's broadcast, contractions and
//! reduce, F with its energy and residual, the DIIS step, the Roothaan
//! step, the next density, the turn's read) ends in a sync of the streams
//! it ran on, and the loop's wall time is reported by stage
//! ([`StageTimes`], in [`LoopMeter::stages`]). Without it the loop adds no
//! sync and keeps no stage clock.
//!
//! **What is an `Output` and what is scratch.** C, the orbital energies, D
//! and the energy outlive the `run`. F, J, K, the DIIS ring and syevd's
//! work buffer die with it: one region of gpu0's scratch, laid out by
//! [`layout`], and the host's reads one region of gpu0's pinned scratch.
//!
//! **K from a factor, every pass.** Every Roothaan step leaves the
//! orbitals C of its `D = 2 C Cᵀ`, so every J/K pass is given C's occupied
//! columns but a fresh run's first, whose D is the guess. That one is given
//! the guess's factor: `D = U diag(w) Uᵀ` by syevd on gpu0, and
//! `Y = U diag((w/2)^(1/2))` over the eigenvalues above [`GUESS_FLOOR`] of
//! the largest, so `D = 2 Y Yᵀ` less the dropped eigenvalues, and the pass
//! costs `rank / n_ao` of one from D. The rank, the width of that pass's
//! GEMMs, is read on the host once, before the loop's first turn, through
//! the eigenvalues' download: the loop's turn read, its turn the factor's
//! (`docs/gpu_layer.md`, "The runtime"). The SAD guess is a sum of
//! atomic densities, so its rank is about its molecule's minimal basis:
//! gly10's is 237 of 734 AOs, beside 155 occupied orbitals. The energy is
//! still `tr(D (H + F))/2` of the guess's D.
//!
//! **An open shell** (`n_alpha > n_beta`, ROHF) changes the iteration's
//! J/K pass, F and its energy, and the density, and its published
//! orbitals' open block; the module `scf_open` has its equations. Its
//! J/K pass is given C's first `n_alpha` and first `n_beta` columns at
//! once, F is the Roothaan effective Fock matrix of the two spin Fock
//! matrices, and the residual, the DIIS step and the Roothaan step are the
//! closed shell's on it. Seeded from orbitals (`[guess] type =
//! "orbitals"`) its fresh run starts as a replay does, from the guess's C
//! ([`GuessOutput`](crate::GuessOutput)) and its two spins, not from a
//! factor of the spinless D, whose even split loses the open shell
//! (`docs/step_files.md`, "The guess's paths"). Its scratch, the spin matrices, the second
//! density's J and K, the identity and the open block, follows the closed
//! shell's in the one layout, and its `Output` adds PySCF's effective Fock
//! matrix ([`ScfOutput::fock`]).
//!
//! **Mixed precision: fp32 passes, then fp64 to convergence.** With
//! `[eri] fp32_copy`, and only with it, the loop's first turns build J and
//! K by the manager's fp32 pass (`EriManager`, "The fp32 pass"), and the
//! first turn whose DIIS error `‖e‖` is under `[scf] fp32_until`, or the
//! `[scf] max_fp32_iterations`-th fp32 turn if it comes first (the cap),
//! switches: the DIIS subspace is reset at the residual's scale and every
//! later pass is fp64. The loop is never declared converged on an
//! fp32 turn, so its converged orbitals, density and energy are the fp64
//! loop's, to its `[scf]` tolerances; the log names the switch's iteration
//! and its rule, and [`ScfOutput::fp32_iterations`] counts the fp32
//! turns. Without the key the loop is the fp64 one, unchanged.
//!
//! The bar's default, 1e-3, is three to five times the fp32 pass's floor
//! in `‖e‖`: with fp32 passes alone the residual stops falling at a few
//! 1e-4 from benzene to gly10, a floor that does not grow with the
//! molecule (`docs/programming_model.md`, "The MainBus and its steps", has
//! the table). A bar under the floor is never reached, and the cap
//! switches instead. Its default, 20, is twice the turns gly10 takes to
//! reach the default bar, a count that grows with the molecule: an fp32
//! turn costs about an eighth of an fp64 one, so ten turns at the floor
//! cost about one fp64 turn, while an early switch forgoes cheap turns.
//! A switch early or late costs speed, never the converged result: only
//! fp64 turns converge.
//!
//! **`[scf] accelerator = "ediis+cdiis"`: EDIIS blended with CDIIS.** Off
//! by default (`"cdiis"`), RHF and ROHF. The DIIS ring gains an energy
//! half ([`EnergyRing`]): beside each pair the density its F was built
//! from, its electronic energy and the new row and column of `tr(F_i D_j)`,
//! and each turn the EDIIS solve minimises the model energy
//! `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fᵢ−Fⱼ)(Dᵢ−Dⱼ)]` over the simplex, exact
//! for RHF at `D = Σ cᵢDᵢ` (`D = 2CCᵀ`, `E = ½ tr D(H+F)`, quadratic in
//! D; the papers' ½ is per spin), then blends it into the CDIIS
//! coefficients by the turn's `‖e‖` before `F* = Σ cᵢFᵢ`: EDIIS's above
//! `[scf] ediis_above`, CDIIS's below `[scf] cdiis_below`, and between
//! `w c^E + (1 − w) c^C` at `w = ‖e‖ / ediis_above` (Garza and Scuseria
//! 2012's `10 ε` at their 1e-1). Both solves run on gpu0's stream inside
//! the DIIS step, so the turn and its one host read are unchanged. On a
//! fresh run from the guess's factor, the guess's pair is dropped after
//! the first turn: the SAD density's energy is no upper bound (gly10's is
//! −2164.2 Eh against a converged −2144.3 Eh), and EDIIS would weigh that
//! vertex and stall. The ring's history is at most 16 with it, the EDIIS
//! solve's `2^m − 1` faces; its energy half is `cap × n²` doubles more,
//! counted by `mem_budget` only with the option on. It is orthogonal to
//! `[eri] fp32_copy`: the switch's reset empties the one ring.
//!
//! **EDIIS at an open shell** takes its model energy over the spin
//! densities and the UHF-like spin Fock matrices of each build,
//! `Fσ = H + J − K(Dσ)`, not over the Roothaan matrix the ring
//! extrapolates: `E = ½ tr(D H + Dα Fα + Dβ Fβ)` is quadratic in
//! `(Dα, Dβ)` with gradient `(Fα, Fβ)`, so
//! `E(c) = Σ cᵢEᵢ − ¼ Σ cᵢcⱼ tr[(Fαᵢ−Fαⱼ)(Dαᵢ−Dαⱼ) + (Fβᵢ−Fβⱼ)(Dβᵢ−Dβⱼ)]`
//! is the energy of `(Σ cᵢDαᵢ, Σ cᵢDβᵢ)` exactly (Kudin, Scuseria and
//! Cancès 2002's model, its quadratic expansion, over the stacked pair; at
//! `Dα = Dβ = D/2` and `Fα = Fβ = F` it is the closed shell's). The
//! Roothaan matrix is no gradient of E (its projectors are the build's
//! own), so the one EDIIS solve reads `tr(Fαᵢ Dαⱼ) + tr(Fβᵢ Dβⱼ)` and the
//! half keeps the four matrices a build, `4 cap × n²` doubles. The blended
//! coefficients then extrapolate the ring's iterates, the Roothaan matrix,
//! as CDIIS's alone do: `F* = Σ cᵢ Fᵢ` of the effective Fock matrices, the
//! Roothaan step on it unchanged.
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
//! ([`closed_density`], or the open shell's spin densities); its meter is
//! zero, and it writes the bytes it read. `mem_budget` refuses a load whose
//! `n_alpha` or `n_beta` is not the config's, so a dry budget does too.
//!
//! [`EriManager::build_jk`]: crate::EriManager::build_jk
//! [`Eri::build_jk`]: crate::Eri::build_jk

use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, Pending, part, part_mut, sync_meter};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_diis::{
    Diis, DiisRing, DiisTurn, EnergyRing, FB_DIIS_SOLVE_MAX_DIM, FB_EDIIS_SOLVE_MAX_HISTORY, Spins,
};
use fb_integrals::df_eri::{Density, JkSum, PassTimes};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bus::{Accelerator, Config, Dims, MainBus, ScfTable, Shared};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::{Eri, EriStep};
use crate::steps::guess::GuessStep;
use crate::steps::orthogonalizer::OrthogonalizerStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::roothaan::{Roothaan, closed_density, roothaan};
use crate::steps::scf_open::{
    Open, OpenSpans, Pass, RoothaanScratch, canonical_open, pyscf_fock, roothaan_fock,
    spin_densities, spin_fock,
};
use crate::steps::{
    Files, GPU0, LEFT, OP_N, OP_T, RIGHT, Report, lock_eri_and_every_gpu, read_file, syevd_lwork,
    table, write_file,
};
use crate::write::write_json;

/// The guess's factor keeps the eigenvalues of D above this fraction of
/// the largest: the C++ floor. The SAD density's
/// eigenvalues are its atoms' natural occupations, of order 1e-2 and up,
/// and round-off, under 1e-14 of the largest; the floor parts the two by
/// orders on either side, so the dropped eigenvalues are round-off and the
/// first pass's D is the guess's to round-off. Bounded however: at most
/// `n_ao` of them, each at most 1e-12 of the largest (2 for a closed-shell
/// atom), so at most `2e-12 n_ao` of the trace in all, 1.5e-9 at gly10,
/// a change in the first build's F and never in the converged energy,
/// which is the guess's fixed point to the loop's tolerance.
const GUESS_FLOOR: f64 = 1e-12;

/// `[scf] stage_sync`'s stage end on a GPU: with a clock, its stream
/// synced, and the time since the clock, which moves to now; with none,
/// nothing.
fn stage_end(gpu: &GpuResources, clock: &mut Option<Instant>) -> Result<Duration> {
    let Some(last) = clock.as_mut() else {
        return Ok(Duration::ZERO);
    };
    #[allow(
        clippy::disallowed_methods,
        reason = "[scf] stage_sync, a measurement off by default, syncs a GPU's stream where a stage of the turn ends, so the stage's time is the device's (docs/gpu_layer.md, \"The runtime\")"
    )]
    gpu.stream().sync()?;
    let now = Instant::now();
    Ok(now.duration_since(std::mem::replace(last, now)))
}

/// The step.
#[derive(Clone, Copy)]
pub struct ScfStep;

/// What the last run's loop took: a measurement, not a product.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopMeter {
    /// The loop's wall time, from its first J/K build to the converged
    /// orbitals on the host.
    pub wall: Duration,
    /// The stream syncs inside it, on every GPU.
    pub syncs: u64,
    /// The time blocked in them, summed over the GPUs' threads.
    pub blocked: Duration,
    /// With `[scf] stage_sync`, the loop's wall time by stage; `None`
    /// without it.
    pub stages: Option<StageTimes>,
}

/// `[scf] stage_sync`'s report: the loop's wall time by stage, each stage
/// summed over the loop's turns. The stages are consecutive, each ended by
/// a sync of the streams it ran on, so they sum to [`LoopMeter::wall`]
/// exactly and each is the device's time, not its enqueueing's. The syncs
/// end the overlap a turn otherwise has (the next stage enqueued behind
/// the last), so the sum is a measured run's, at or above an unmeasured
/// one's.
///
/// The J/K pass's three stages are every GPU's, each to the slowest GPU's
/// end ([`PassTimes`]). The rest are gpu0's.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageTimes {
    /// The pass's densities crossing from gpu0 to the other GPUs.
    pub broadcast: Duration,
    /// The pass's contractions, B's rows through each GPU's ring, with the
    /// turn's host bookkeeping before them.
    pub jk: Duration,
    /// The fragments' reduce onto gpu0.
    pub reduce: Duration,
    /// F, its energy, the residual and its norm.
    pub fock: Duration,
    /// The DIIS step.
    pub diis: Duration,
    /// The Roothaan step: `X F X`, its eigensolve and `C = X C'`.
    pub eigensolve: Duration,
    /// The next density from C.
    pub density: Duration,
    /// The turn's read on the host.
    pub read: Duration,
    /// Once a loop, not a turn: the converged F's orbitals and density and
    /// their read on the host.
    pub publish: Duration,
}

impl StageTimes {
    /// Each stage by its name, in the turn's order, `publish` last.
    #[must_use]
    pub fn each(&self) -> [(&'static str, Duration); 9] {
        [
            ("broadcast", self.broadcast),
            ("jk", self.jk),
            ("reduce", self.reduce),
            ("fock", self.fock),
            ("diis", self.diis),
            ("eigensolve", self.eigensolve),
            ("density", self.density),
            ("read", self.read),
            ("publish", self.publish),
        ]
    }
}

/// gpu0's turn after the pass, by stage, and where its last stage
/// ended; zeros and `None` without `[scf] stage_sync`.
#[derive(Clone, Copy, Default)]
struct TurnTimes {
    fock: Duration,
    diis: Duration,
    eigensolve: Duration,
    density: Duration,
    end: Option<Instant>,
}

/// The converged run's products.
pub struct ScfOutput {
    energy: f64,
    residual: f64,
    iterations: usize,
    converged: bool,
    guess_rank: usize,
    fp32_iterations: usize,
    meter: LoopMeter,
    /// C, ε and D on gpu0.
    c: DeviceBuf<f64>,
    epsilon: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    fock: Option<DeviceBuf<f64>>,
    c_host: HeapSlab<f64>,
    epsilon_host: HeapSlab<f64>,
    d_host: HeapSlab<f64>,
}

impl ScfOutput {
    /// The total energy, hartree: that of the density the last Fock matrix
    /// was built from.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// `‖Xᵀ (F D S - S D F) X‖_F` at that build.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The Fock builds of the last run.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// The rank of the guess's factor, the columns of the first J/K pass of
    /// the last run that started from the guess; for an open shell seeded
    /// from orbitals, which is given no factor, `n_alpha`, its C's alpha
    /// columns. A replay leaves it.
    #[must_use]
    pub fn guess_rank(&self) -> usize {
        self.guess_rank
    }

    /// The Fock builds of the last run whose J/K passes were fp32: its
    /// first ones, before the switch ("Mixed precision"); 0 without
    /// `[eri] fp32_copy`.
    #[must_use]
    pub fn fp32_iterations(&self) -> usize {
        self.fp32_iterations
    }

    /// Whether the last run converged.
    #[must_use]
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// The last run's loop, timed.
    #[must_use]
    pub fn meter(&self) -> LoopMeter {
        self.meter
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

/// The step's one layout on gpu0, and its pinned ends: `mem_budget`
/// declares its bytes, `run` carves its spans. The pinned layout opens
/// with what gpu0 uploads from, an open shell's identity; the rest is the
/// host's reads.
struct ScfLayout {
    device_bytes: usize,
    pinned_bytes: usize,
    j: Span<f64>,
    k: Span<f64>,
    f: Span<f64>,
    f_star: Span<f64>,
    f_ortho: Span<f64>,
    error: Span<f64>,
    t1: Span<f64>,
    t2: Span<f64>,
    scalars: Span<f64>,
    info: Span<i32>,
    iterates: Span<f64>,
    residuals: Span<f64>,
    gram: Span<f64>,
    coefficients: Span<f64>,
    singular: Span<i32>,
    /// With EDIIS, the ring's energy half.
    energy: Option<EnergySpans>,
    work: Span<f64>,
    h_scalars: Span<f64>,
    h_info: Span<i32>,
    h_singular: Span<i32>,
    h_c: Span<f64>,
    h_epsilon: Span<f64>,
    h_d: Span<f64>,
    h_w: Span<f64>,
    h_open_info: Span<i32>,
    /// An open shell's effective Fock matrix on the host, for a step that
    /// writes `fock.npy` or loads it.
    h_fock: Option<Span<f64>>,
    open: Option<OpenSpans>,
}

/// The tenants of the DIIS ring's energy half ([`EnergyRing`]).
struct EnergySpans {
    densities: Span<f64>,
    /// An open shell's spin Fock matrices.
    spin_focks: Option<Span<f64>>,
    energies: Span<f64>,
    traces: Span<f64>,
    coefficients: Span<f64>,
    model: Span<f64>,
}

/// The layout at `n` AOs, a DIIS ring of `cap`, with `ediis` its energy
/// half (an open shell's both spins' densities and Fock matrices), a work
/// buffer of `lwork` and, for an open shell, `m` singly
/// occupied orbitals, whose tenants follow the closed shell's, and with
/// `files` (the step writes or loads its files) the host end of its Fock
/// matrix.
fn layout(
    n: usize,
    (cap, ediis): (usize, bool),
    lwork: usize,
    open: Option<usize>,
    files: bool,
) -> ScfLayout {
    let n2 = n * n;
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let h_identity = open.map(|_| pin.span(n2));
    // One spin's densities, or both spins' with their Fock matrices.
    let spins = if open.is_some() { 2 } else { 1 };
    ScfLayout {
        j: dev.span(n2),
        k: dev.span(n2),
        f: dev.span(n2),
        f_star: dev.span(n2),
        f_ortho: dev.span(n2),
        error: dev.span(n2),
        t1: dev.span(n2),
        t2: dev.span(n2),
        scalars: dev.span(2),
        info: dev.span(1),
        iterates: dev.span(n2 * cap),
        residuals: dev.span(n2 * cap),
        gram: dev.span(cap * cap),
        coefficients: dev.span(cap),
        singular: dev.span(1),
        energy: ediis.then(|| EnergySpans {
            densities: dev.span(spins * n2 * cap),
            spin_focks: open.map(|_| dev.span(spins * n2 * cap)),
            energies: dev.span(cap),
            traces: dev.span(cap * cap),
            coefficients: dev.span(cap),
            model: dev.span(1),
        }),
        work: dev.span(lwork),
        h_scalars: pin.span(2),
        h_info: pin.span(1),
        h_singular: pin.span(1),
        h_c: pin.span(n2),
        h_epsilon: pin.span(n),
        h_d: pin.span(n2),
        h_w: pin.span(n),
        h_open_info: pin.span(1),
        h_fock: (open.is_some() && files).then(|| pin.span(n2)),
        open: (open.zip(h_identity)).map(|(m, h)| OpenSpans::new(&mut dev, h, n, m)),
        device_bytes: dev.bytes(),
        pinned_bytes: pin.bytes(),
    }
}

/// The loop on gpu0: the matrices it reads, C, ε and D of the `Output`,
/// and its tenants of the step's scratch.
struct Loop<'a> {
    s: &'a DeviceBuf<f64>,
    h: &'a DeviceBuf<f64>,
    x: &'a DeviceBuf<f64>,
    c: &'a mut DeviceBuf<f64>,
    epsilon: &'a mut DeviceBuf<f64>,
    d: &'a mut DeviceBuf<f64>,
    /// An open shell's published Fock matrix.
    fock: Option<&'a mut DeviceBuf<f64>>,
    j: DeviceScratch<'a, f64>,
    k: DeviceScratch<'a, f64>,
    f: DeviceScratch<'a, f64>,
    f_star: DeviceScratch<'a, f64>,
    f_ortho: DeviceScratch<'a, f64>,
    error: DeviceScratch<'a, f64>,
    t1: DeviceScratch<'a, f64>,
    t2: DeviceScratch<'a, f64>,
    scalars: DeviceScratch<'a, f64>,
    diis: DiisRing<'a>,
    work: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
    open: Option<Open<'a>>,
}

/// What the host decided for one turn.
#[derive(Clone, Copy)]
struct Turn {
    n: usize,
    n_alpha: usize,
    n_beta: usize,
    /// What the turn's J/K pass was given.
    pass: Pass,
    /// The DIIS step's column, held pairs and scale.
    diis: DiisTurn,
    /// With `[scf] stage_sync`, where the turn's J/K pass ended: the clock
    /// its stages are timed from.
    since: Option<Instant>,
}

impl Loop<'_> {
    /// The guess's eigensolve, `D = U diag(w) Uᵀ`: D into the carried
    /// density, U over t1 and w into the orbital energies, which the first
    /// Roothaan step overwrites.
    fn guess_eigen(&mut self, gpu: &mut GpuResources, n: usize, guess: &DeviceBuf<f64>) -> Status {
        gpu.stream().copy_device(&mut *self.d, guess)?;
        gpu.stream().copy_device(&mut self.t1, guess)?;
        gpu.syevd(
            n,
            &mut self.t1,
            &mut *self.epsilon,
            &mut self.work,
            &mut self.info,
        )
    }

    /// The guess's factor from its eigensolve, over the last `rank`
    /// eigenvalues, each above `floor`: `Y = U_tail diag((w/2)^(1/2))`
    /// into C's first `rank` columns.
    fn guess_factor(
        &mut self,
        gpu: &mut GpuResources,
        n: usize,
        rank: usize,
        floor: f64,
    ) -> Status {
        let first = n - rank;
        // In range: rank ≤ n, and n² fits an i32.
        let (ni, ri) = (n as i32, rank as i32);
        // (w/2)^(1/2) as (w/2) (w/2)^(-1/2), over the kept tail, in F's
        // and t2's heads, then into ε's head; Y = U_tail diag of it,
        // into C's first `rank` columns.
        let tail = part(&*self.epsilon, first, rank);
        let (mut half, mut root) = (
            part_mut(&mut self.t2, 0, rank),
            part_mut(&mut self.f, 0, rank),
        );
        gpu.geam(
            OP_N, OP_N, ri, 1, 0.5, &tail, ri, 0.0, &tail, ri, &mut half, ri,
        )?;
        gpu.stream().copy_device(&mut root, &half)?;
        gpu.inverse_sqrt(&mut root, 0.5 * floor)?;
        let mut weights = part_mut(&mut *self.epsilon, 0, rank);
        gpu.dgmm(LEFT, ri, 1, &half, ri, &root, &mut weights, ri)?;
        gpu.dgmm(
            RIGHT,
            ni,
            ri,
            &part(&self.t1, first * n, n * rank),
            ni,
            &part(&*self.epsilon, 0, rank),
            &mut part_mut(&mut *self.c, 0, n * rank),
            ni,
        )
    }

    /// The turn after its J/K pass, on gpu0's stream: F and its energy,
    /// the residual and its norm, the DIIS step, and the Roothaan step on
    /// the extrapolation, which leaves the next C and D. With `[scf]
    /// stage_sync` each stage ends in a sync of gpu0's stream and is
    /// timed.
    fn turn(&mut self, gpu: &mut GpuResources, t: &Turn) -> Result<TurnTimes> {
        let Loop {
            s,
            h,
            x,
            c,
            epsilon,
            d,
            j,
            k,
            f,
            f_star,
            f_ortho,
            error,
            t1,
            t2,
            scalars,
            diis,
            work,
            info,
            open,
            ..
        } = self;
        let (s, h, x) = (*s, *h, *x);
        let (c, epsilon, d) = (&mut **c, &mut **epsilon, &mut **d);
        let n = t.n;
        // In range: mem_budget refused an n² past i32.
        let (ni, n2) = (n as i32, n * n);
        let n2i = n2 as i32;
        let mut clock = t.since;
        if let Some(o) = open.as_mut() {
            // Fa, Fb and their energy, then the Roothaan matrix, its
            // scratch the pass's J and K and what the residual
            // overwrites after it.
            spin_fock(
                gpu,
                n,
                t.pass,
                h,
                (&*j, &*k),
                &*d,
                o,
                &mut part_mut(scalars, 0, 1),
            )?;
            roothaan_fock(
                gpu,
                n,
                s,
                [&o.fa, &o.fb, &o.da, &o.db, &o.identity],
                RoothaanScratch {
                    fc: j,
                    fo_half: k,
                    pc: &mut o.j2,
                    po: &mut o.k2,
                    pv: t1,
                    a: f_ortho,
                    work: t2,
                },
                f,
            )?;
        } else {
            // F = H + (J - K/2), the pass's one sum in J's tenant.
            gpu.geam(OP_N, OP_N, ni, ni, 1.0, h, ni, 1.0, &*j, ni, f, ni)?;
            // E_electronic = tr(D (H + F)) / 2, a dot of two n² vectors.
            gpu.geam(OP_N, OP_N, ni, ni, 1.0, h, ni, 1.0, &*f, ni, t1, ni)?;
            gpu.gemv(
                OP_T,
                n2i,
                1,
                0.5,
                &*t1,
                n2i,
                &*d,
                0.0,
                &mut part_mut(scalars, 0, 1),
            )?;
        }
        // e = Xᵀ (F D S - S D F) X: with M = F D S, M - Mᵀ.
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, &*f, ni, &*d, ni, 0.0, t1, ni)?;
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, &*t1, ni, s, ni, 0.0, t2, ni)?;
        gpu.geam(OP_N, OP_T, ni, ni, 1.0, &*t2, ni, -1.0, &*t2, ni, t1, ni)?;
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, &*t1, ni, x, ni, 0.0, t2, ni)?;
        gpu.gemm(OP_N, OP_N, ni, ni, ni, 1.0, x, ni, &*t2, ni, 0.0, error, ni)?;
        gpu.gemv(
            OP_T,
            n2i,
            1,
            1.0,
            &*error,
            n2i,
            &*error,
            0.0,
            &mut part_mut(scalars, 1, 1),
        )?;
        let fock = stage_end(gpu, &mut clock)?;

        // The DIIS step: F* from F and the residual.
        let energy = part(scalars, 0, 1);
        match open.as_ref() {
            // The energy half's: the spin densities and Fock matrices.
            Some(o) => diis.extrapolate(
                gpu,
                n,
                t.diis,
                (&*f, &*error),
                (Spins::Open([&o.da, &o.db], [&o.fa, &o.fb]), &energy),
                f_star,
            ),
            None => diis.extrapolate(
                gpu,
                n,
                t.diis,
                (&*f, &*error),
                (Spins::Closed(&*d), &energy),
                f_star,
            ),
        }?;
        let diis_time = stage_end(gpu, &mut clock)?;

        // The Roothaan step on the extrapolation: the next D.
        roothaan(
            gpu,
            n,
            Roothaan {
                f: &*f_star,
                x,
                t: t1,
                f_ortho,
                epsilon,
                work,
                info,
                c,
            },
        )?;
        let eigensolve = stage_end(gpu, &mut clock)?;
        match open.as_mut() {
            Some(o) => spin_densities(gpu, n, (t.n_alpha, t.n_beta), &*c, o, d),
            None => closed_density(gpu, n, t.n_beta, &*c, d),
        }?;
        let density = stage_end(gpu, &mut clock)?;
        Ok(TurnTimes {
            fock,
            diis: diis_time,
            eigensolve,
            density,
            end: clock,
        })
    }

    /// The converged turn's last work, on gpu0's stream: the orbitals of F
    /// as built, not of the extrapolation, their density, and an open
    /// shell's published open block and PySCF's Fock matrix.
    fn publish(&mut self, gpu: &mut GpuResources, t: &Turn) -> Status {
        let n = t.n;
        if let (Some(o), Some(fock)) = (self.open.as_ref(), self.fock.as_mut()) {
            // PySCF's Roothaan matrix at this build's densities, from F
            // as built and its Po, before either is overwritten.
            pyscf_fock(
                gpu,
                n,
                (&self.f, &o.k2),
                o,
                (&mut self.t1, &mut self.t2),
                &mut **fock,
            )?;
        }
        roothaan(
            gpu,
            n,
            Roothaan {
                f: &self.f,
                x: self.x,
                t: &mut self.t1,
                f_ortho: &mut self.f_ortho,
                epsilon: &mut *self.epsilon,
                work: &mut self.work,
                info: &mut self.info,
                c: &mut *self.c,
            },
        )?;
        match self.open.as_mut() {
            Some(o) => {
                let occ = (t.n_alpha, t.n_beta);
                spin_densities(gpu, n, occ, &*self.c, o, &mut *self.d)?;
                // Fc of this build is still in J's tenant.
                canonical_open(
                    gpu,
                    n,
                    occ,
                    &self.j,
                    o,
                    &mut self.work,
                    &mut *self.c,
                    &mut *self.epsilon,
                )
            }
            None => closed_density(gpu, n, t.n_beta, &*self.c, &mut *self.d),
        }
    }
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
        let n = shared.dims.n_ao;
        let options = table::<Self, _>(shared.config.scf.as_ref())?;
        if n.checked_mul(n).is_none_or(|n2| i32::try_from(n2).is_err()) {
            return Err(Error::unsupported(format!(
                "scf: {n} AOs, whose n² is past the BLAS's i32"
            )));
        }
        let m = open_width(&shared.dims);
        if m.is_some() && ring(options).1 && n * n > i32::MAX as usize / 2 {
            return Err(Error::unsupported(format!(
                "scf: {n} AOs, whose 2n², an open shell's EDIIS column, is past the BLAS's i32"
            )));
        }
        let lwork = syevd_lwork(eigensolve_orders(&shared.dims), |n| {
            shared.syevd_lwork(budget, n)
        })?;
        let l = layout(n, ring(options), lwork, m, has_files(shared));
        if shared.config.loads(Self::NAME) {
            // The occupations against the config's, at setup.
            read_record(shared)?;
        }
        budget.scratch(GPU0, Kind::Device, l.device_bytes);
        budget.scratch(GPU0, Kind::Pinned, l.pinned_bytes);
        lock_eri_and_every_gpu(budget);
        let on_gpu0 = |len: usize| budget.device(GPU0, len);
        Ok(ScfOutput {
            energy: 0.0,
            residual: 0.0,
            iterations: 0,
            converged: false,
            guess_rank: 0,
            fp32_iterations: 0,
            meter: LoopMeter::default(),
            c: on_gpu0(n * n),
            epsilon: on_gpu0(n),
            d: on_gpu0(n * n),
            fock: m.map(|_| budget.device(GPU0, n * n)),
            c_host: budget.heap(n * n),
            epsilon_host: budget.heap(n),
            d_host: budget.heap(n * n),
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
        let n = shared.dims.n_ao;
        let (n_alpha, n_beta) = (shared.dims.n_alpha, shared.dims.n_beta);
        let overlap = view.read(OverlapStep);
        let core = view.read(CoreHamiltonianStep);
        let orthogonalizer = view.read(OrthogonalizerStep);
        let eri = view.read(EriStep);

        let cap = options.diis_history;
        let lwork = syevd_lwork(eigensolve_orders(&shared.dims), |n| {
            held.gpu(GPU0).syevd_lwork(n)
        })?;
        // The loop, carved from gpu0's scratch.
        let fresh = !out.converged;
        let ediis = options.accelerator == Accelerator::EdiisCdiis;
        let l = || {
            layout(
                n,
                ring(options),
                lwork,
                open_width(&shared.dims),
                has_files(shared),
            )
        };
        let mut lp = Loop::carve(
            [&mut out.c, &mut out.epsilon, &mut out.d],
            out.fock.as_mut(),
            [overlap.s(), core.h(), orthogonalizer.x()],
            held,
            scratch,
            (l(), (options.cdiis_below, options.ediis_above)),
            n,
        )?;
        let l = l();
        if shared.loads(Self::NAME) {
            // The step's files in place of the loop.
            let hosts = [
                &mut out.c_host[..],
                &mut out.epsilon_host[..],
                &mut out.d_host[..],
            ];
            let (record, fock) = load(held, &mut lp, shared, scratch, l, hosts)?;
            write_files(
                shared,
                &record,
                &out.c_host,
                &out.epsilon_host,
                fock.as_deref(),
            )?;
            out.energy = record.energy;
            out.residual = record.residual;
            out.iterations = record.iterations;
            out.converged = record.converged;
            out.fp32_iterations = record.fp32_iterations;
            out.guess_rank = record.guess_rank;
            out.meter = LoopMeter::default();
            return Ok(());
        }
        // The turn's host ends, gpu0's, carved once and handed from
        // `Pending` to `Pending`.
        let mut h_scalars = scratch.pinned(GPU0, l.h_scalars);
        let mut h_info = scratch.pinned(GPU0, l.h_info);
        let mut h_singular = scratch.pinned(GPU0, l.h_singular);

        // A fresh loop in the same buffers. The first run starts from the
        // guess and its factor; a replay from the C and D the last run left,
        // and an open shell seeded from orbitals from the guess's C, as a
        // replay (the module doc's "An open shell").
        // The columns of C the next pass is given: the occupied
        // orbitals of D after any Roothaan step, so on a replay from
        // the start, and the guess's factor's rank on a fresh run's first.
        // An open shell's are its alpha factor's, its beta factor their
        // first `n_beta`; a closed shell's `n_alpha` is `n_beta`.
        let mut cols = n_alpha;
        let after_roothaan = if n_beta > 0 { Pass::Both } else { Pass::Alpha };
        let mut from_factor = fresh;
        if fresh {
            let guess = view.read(GuessStep);
            if let Some(c) = guess.c() {
                held.gpu(GPU0).stream().copy_device(&mut *lp.c, c)?;
                (from_factor, out.guess_rank) = (false, n_alpha);
            } else {
                let h_w = scratch.pinned(GPU0, l.h_w);
                let rank;
                (rank, h_info) = factor_guess(&mut lp, held, guess.d(), h_w, h_info, n)?;
                (cols, out.guess_rank) = (rank, rank);
            }
        }
        let mut pass = if from_factor {
            Pass::Spinless
        } else {
            after_roothaan
        };
        first_spin_densities(&mut lp, held, from_factor, n, (n_alpha, n_beta))?;
        out.converged = false;
        // Mixed precision: fp32 passes until the residual is under the
        // bar, then fp64 to convergence.
        let mut fp32 = shared.config.eri.as_ref().is_some_and(|e| e.fp32_copy);
        out.fp32_iterations = 0;
        let mut diis = Diis::new(cap);
        let mut last_energy = 0.0;
        let mut iteration = 0;
        let (start, (syncs, blocked)) = (Instant::now(), sync_meter());
        // `[scf] stage_sync`: the stages' sums, and where the last ended.
        let mut stages = options.stage_sync.then(StageTimes::default);
        let mut stage_clock = start;
        loop {
            let diis_turn = diis.advance();
            // J and K of the carried D, from its factor: the manager's, into
            // this step's scratch on gpu0.
            let mut pass_times = PassTimes::default();
            let times = stages.is_some().then_some(&mut pass_times);
            jk_pass(&eri, shared, held, &mut lp, (pass, cols, fp32), times)?;
            let after_pass = stages.is_some().then(Instant::now);
            // The rest of the turn, on gpu0.
            let turn = Turn {
                n,
                n_alpha,
                n_beta,
                pass,
                diis: diis_turn,
                since: after_pass,
            };
            let turn_times = lp.turn(held.gpu(GPU0), &turn)?;
            (cols, pass) = (n_alpha, after_roothaan);

            let h = (h_scalars, h_singular, h_info);
            (h_scalars, h_singular, h_info) = read_turn(held, &lp, h, iteration)?;
            if let (Some(s), Some(after_pass), Some(end)) =
                (stages.as_mut(), after_pass, turn_times.end)
            {
                s.add_turn(&pass_times, after_pass, end, &turn_times, &mut stage_clock);
            }
            let energy = h_scalars[0] + shared.e_nuc;
            let norm = h_scalars[1].sqrt();
            let change = energy - last_energy;
            log::info!(
                "scf: iteration {iteration:3}  E = {energy:.12}  dE = {change:+.3e}  |e| = \
                 {norm:.3e}"
            );
            if ediis {
                // The blend's weight on EDIIS, from the norm the device read
                // off the Gram: the same ‖e‖.
                let w = match norm {
                    e if e > options.ediis_above => 1.0,
                    e if e < options.cdiis_below => 0.0,
                    e => e / options.ediis_above,
                };
                log::debug!("scf: iteration {iteration:3}  EDIIS weight {w:.3}");
            }
            // Never on an fp32 pass: the converged loop's are fp64.
            let converged = !fp32
                && iteration >= 1
                && change.abs() < options.energy_tolerance
                && norm < options.commutator_tolerance;
            (out.energy, out.residual, last_energy) = (energy, norm, energy);
            iteration += 1;
            out.iterations = iteration;
            out.fp32_iterations += usize::from(fp32);

            if converged {
                let hosts = [
                    &mut out.c_host[..],
                    &mut out.epsilon_host[..],
                    &mut out.d_host[..],
                ];
                let published = ([l.h_c, l.h_epsilon, l.h_d], l.h_open_info, l.h_fock);
                let fock = publish(held, &mut lp, &turn, scratch, published, h_info, hosts)?;
                out.converged = true;
                out.meter = LoopMeter::since(start, (syncs, blocked), stages, stage_clock);
                let record = Record {
                    energy: out.energy,
                    residual: out.residual,
                    iterations: out.iterations,
                    converged: out.converged,
                    fp32_iterations: out.fp32_iterations,
                    guess_rank: out.guess_rank,
                    n_alpha,
                    n_beta,
                };
                write_files(
                    shared,
                    &record,
                    &out.c_host,
                    &out.epsilon_host,
                    fock.as_deref(),
                )?;
                log::info!(
                    "scf: converged in {iteration} iterations, the first {} by fp32 passes, \
                     E = {energy:.12}",
                    out.fp32_iterations
                );
                return Ok(());
            }
            if iteration >= options.max_iterations {
                return Err(not_converged(options, iteration, change, norm));
            }
            let rule = match fp32 {
                true if norm < options.fp32_until => Some("the bar, [scf] fp32_until"),
                true if out.fp32_iterations >= options.max_fp32_iterations => {
                    Some("the cap, [scf] max_fp32_iterations")
                }
                _ => None,
            };
            // With EDIIS, the guess's pair dropped; a reset below supersedes it.
            drop_the_guess(&mut diis, ediis, from_factor, iteration);
            if let Some(rule) = rule {
                // The switch: the subspace's fp32 builds dropped, at the
                // residual's scale as a singular restart is.
                log::info!(
                    "scf: fp32 passes end after iteration {} by {rule}: |e| = {norm:.3e} against \
                     {:.1e}, {} fp32 turns of at most {}; DIIS reset, fp64 passes from \
                     iteration {iteration}",
                    iteration - 1,
                    options.fp32_until,
                    out.fp32_iterations,
                    options.max_fp32_iterations
                );
                fp32 = false;
                diis.reset(1.0 / norm);
            } else if h_singular[0] != 0 {
                // The solve's pivot test is absolute and the Gram is
                // squares of the residuals: restart at the residual's
                // scale.
                log::info!("scf: DIIS subspace singular at iteration {iteration}; restarting");
                diis.reset(1.0 / norm);
            }
        }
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
        if open_width(dims).is_some() {
            files.push((FOCK, Vec::from([n, n])));
        }
        files
    }
}

impl<'a> Loop<'a> {
    /// The loop: its reads `[S, H, X]`, its C, ε and D of the `Output`
    /// (`products`), the open shell's published Fock matrix, and its
    /// tenants of gpu0's scratch, carved at the layout `l`.
    fn carve(
        products: [&'a mut DeviceBuf<f64>; 3],
        fock: Option<&'a mut DeviceBuf<f64>>,
        reads: [&'a DeviceBuf<f64>; 3],
        held: &mut Held<'_>,
        scratch: &'a Lease<'_>,
        (l, (cdiis_below, ediis_above)): (ScfLayout, (f64, f64)),
        n: usize,
    ) -> Result<Self> {
        let [c, epsilon, d] = products;
        let [s, h, x] = reads;
        let dev = |span| scratch.device(GPU0, span);
        Ok(Loop {
            s,
            h,
            x,
            c,
            epsilon,
            d,
            fock,
            j: dev(l.j),
            k: dev(l.k),
            f: dev(l.f),
            f_star: dev(l.f_star),
            f_ortho: dev(l.f_ortho),
            error: dev(l.error),
            t1: dev(l.t1),
            t2: dev(l.t2),
            scalars: dev(l.scalars),
            diis: DiisRing {
                iterates: dev(l.iterates),
                residuals: dev(l.residuals),
                gram: dev(l.gram),
                coefficients: dev(l.coefficients),
                singular: scratch.device(GPU0, l.singular),
                energy: l.energy.map(|e| EnergyRing {
                    densities: dev(e.densities),
                    spin_focks: e.spin_focks.map(dev),
                    energies: dev(e.energies),
                    traces: dev(e.traces),
                    coefficients: dev(e.coefficients),
                    model: dev(e.model),
                    cdiis_below,
                    ediis_above,
                }),
            },
            work: dev(l.work),
            info: scratch.device(GPU0, l.info),
            open: match l.open {
                Some(spans) => Some(Open::carve(held.gpu(GPU0), scratch, spans, n)?),
                None => None,
            },
        })
    }
}

impl LoopMeter {
    /// The loop's meter at its end: its wall time from `start`, the syncs
    /// and blocked time since the meter read `before` there, and with
    /// `[scf] stage_sync` its `stages`, `publish` the time since the last
    /// turn's read, `stage_clock`.
    fn since(
        start: Instant,
        before: (u64, Duration),
        mut stages: Option<StageTimes>,
        stage_clock: Instant,
    ) -> Self {
        let (syncs, blocked) = before;
        let (now_syncs, now_blocked) = sync_meter();
        let end = Instant::now();
        if let Some(s) = stages.as_mut() {
            s.publish = end.duration_since(stage_clock);
        }
        LoopMeter {
            wall: end.duration_since(start),
            syncs: now_syncs - syncs,
            blocked: now_blocked.saturating_sub(blocked),
            stages,
        }
    }
}

impl StageTimes {
    /// One turn's stages added, from the last turn's read (`clock`, which
    /// moves to now) to this one's, cut at the pass's end, `after_pass`,
    /// and at gpu0's last stage's, `end`.
    fn add_turn(
        &mut self,
        pass: &PassTimes,
        after_pass: Instant,
        end: Instant,
        turn: &TurnTimes,
        clock: &mut Instant,
    ) {
        let now = Instant::now();
        let (broadcast, reduce) = (pass.broadcast, pass.reduce);
        self.broadcast += broadcast;
        self.jk += (after_pass.duration_since(*clock)).saturating_sub(broadcast + reduce);
        self.reduce += reduce;
        self.fock += turn.fock;
        self.diis += turn.diis;
        self.eigensolve += turn.eigensolve;
        self.density += turn.density;
        self.read += now.duration_since(end);
        *clock = now;
    }
}

/// The guess's factor (the module doc's "K from a factor"): gpu0's
/// eigensolve of the `guess`, its eigenvalues and flag read on the host
/// through `h_w` and `h_info`, which decide the rank, and the factor into
/// C. The rank, and `h_info` handed back.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve or a guess with no positive eigenvalue.
fn factor_guess<'p>(
    lp: &mut Loop<'_>,
    held: &mut Held<'_>,
    guess: &DeviceBuf<f64>,
    h_w: PinnedScratch<'_, f64>,
    h_info: PinnedScratch<'p, i32>,
    n: usize,
) -> Result<(usize, PinnedScratch<'p, i32>)> {
    let gpu = held.gpu(GPU0);
    lp.guess_eigen(gpu, n, guess)?;
    let on = gpu.stream();
    let (read_w, read_info) = (
        on.download(h_w, &*lp.epsilon)?,
        on.download(h_info, &lp.info)?,
    );
    let (h_w, h_info) = turn_read!(read_w.join(read_info)?)?;
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: the guess's syevd: info = {}",
            h_info[0]
        )));
    }
    // Ascending, so the kept eigenvalues are the last `rank`.
    let floor = GUESS_FLOOR * h_w.last().copied().unwrap_or(0.0).max(0.0);
    let rank = h_w.iter().filter(|&&w| w > floor).count();
    if rank == 0 {
        return Err(Error::numerical(
            "scf: the guess density has no positive eigenvalue",
        ));
    }
    let dropped: f64 = h_w[..n - rank].iter().map(|w| w.abs()).sum();
    log::info!(
        "scf: the guess's factor: rank {rank} of {n}, the dropped eigenvalues' |w| \
         summing to {dropped:.1e}"
    );
    lp.guess_factor(held.gpu(GPU0), n, rank, floor)?;
    Ok((rank, h_info))
}

/// An open shell's spin densities of the first build: the guess's split
/// evenly when the first pass is the guess's factor (`fresh`), or the
/// carried orbitals' at `occ`, `(n_alpha, n_beta)`; nothing for a closed
/// shell.
///
/// # Errors
/// An enqueue's failure.
fn first_spin_densities(
    lp: &mut Loop<'_>,
    held: &mut Held<'_>,
    fresh: bool,
    n: usize,
    occ: (usize, usize),
) -> Status {
    // In range: mem_budget refused an n² past i32.
    let ni = n as i32;
    let gpu = held.gpu(GPU0);
    let Some(o) = lp.open.as_mut() else {
        return Ok(());
    };
    if fresh {
        // The guess's D, copied into the carried density.
        gpu.geam(
            OP_N, OP_N, ni, ni, 0.5, &*lp.d, ni, 0.0, &*lp.d, ni, &mut o.da, ni,
        )?;
        gpu.stream().copy_device(&mut o.db, &o.da)
    } else {
        spin_densities(gpu, n, occ, &*lp.c, o, &mut *lp.d)
    }
}

/// A turn's J/K pass by the manager, into gpu0's J and K tenants the
/// two-electron part of each Fock matrix, each formed on every GPU before
/// the fragments cross, so one matrix is reduced a Fock matrix: a closed
/// shell's `J - K/2` of C's first `cols` columns into J's tenant; an open
/// shell's `Fa - H` into J's tenant and `Fb - H` into K's, but after
/// [`Pass::Spinless`], whose two are one, in J's alone ([`Pass`] has
/// each). An fp32 pass with `fp32` ("Mixed precision"). Timed into
/// `times` with `[scf] stage_sync`.
///
/// # Errors
/// The manager's failure.
fn jk_pass(
    eri: &Eri,
    shared: &Shared,
    held: &mut Held<'_>,
    lp: &mut Loop<'_>,
    (pass, cols, fp32): (Pass, usize, bool),
    times: Option<&mut PassTimes>,
) -> Status {
    let (n, n_alpha, n_beta) = (shared.dims.n_ao, shared.dims.n_alpha, shared.dims.n_beta);
    let n2 = n * n;
    let open = open_width(&shared.dims).is_some();
    // Each sum's weights on each density's J and K: an open shell's spin
    // Fock matrices, each density a factor of `D = 2 C Cᵀ` and so twice
    // its spin's.
    let weights: &[(&[f64], &[f64])] = match pass {
        _ if !open => &[(&[1.0], &[-0.5])],
        Pass::Spinless => &[(&[1.0], &[-0.5])],
        Pass::Alpha => &[(&[0.5], &[-0.5]), (&[0.5], &[0.0])],
        Pass::Both => &[(&[0.5, 0.5], &[-0.5, 0.0]), (&[0.5, 0.5], &[0.0, -0.5])],
    };
    let densities = if open && pass == Pass::Both { 2 } else { 1 };
    let c = &*lp.c;
    // An open shell's two factors, its alpha's and its beta's, or one.
    let first = if densities == 2 { n_alpha } else { cols };
    let d = [
        Density::Occupied(part(c, 0, n * first), first),
        Density::Occupied(part(c, 0, n * n_beta), n_beta),
    ];
    let into = [part_mut(&mut lp.j, 0, n2), part_mut(&mut lp.k, 0, n2)];
    let mut sums: Vec<JkSum<'_, '_>> = weights
        .iter()
        .zip(into)
        .map(|(&(j, k), into)| JkSum { j, k, into })
        .collect();
    let d = &d[..densities];
    eri.build_jk(
        &shared.dims.eri,
        &shared.basis,
        held,
        (d, fp32),
        &mut sums,
        times,
    )
}

/// The turn's read, after its last enqueue: gpu0's E and `‖e‖²`, the
/// DIIS solve's flag and the eigensolve's into the pinned tenants `h`, in
/// that order, the three copies joined: one wait. The tenants, handed
/// back.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve at `iteration`.
fn read_turn<'p>(
    held: &mut Held<'_>,
    lp: &Loop<'_>,
    h: (
        PinnedScratch<'p, f64>,
        PinnedScratch<'p, i32>,
        PinnedScratch<'p, i32>,
    ),
    iteration: usize,
) -> Result<(
    PinnedScratch<'p, f64>,
    PinnedScratch<'p, i32>,
    PinnedScratch<'p, i32>,
)> {
    let (h_scalars, h_singular, h_info) = h;
    let on = held.gpu(GPU0).stream();
    let (read_scalars, read_singular, read_info) = (
        on.download(h_scalars, &lp.scalars)?,
        on.download(h_singular, &lp.diis.singular)?,
        on.download(h_info, &lp.info)?,
    );
    let ((h_scalars, h_singular), h_info) =
        turn_read!(read_scalars.join(read_singular)?.join(read_info)?)?;
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: syevd at iteration {iteration}: info = {}",
            h_info[0]
        )));
    }
    Ok((h_scalars, h_singular, h_info))
}

/// The converged turn's last work ([`Loop::publish`]), then its read on
/// the host, after the step's last enqueue: the solver flags with the
/// orbitals they vouch for, every copy
/// joined, one wait, into the pinned tenants `published`, C's, ε's and
/// D's, the open block's flag's and, when it has one, the open shell's
/// Fock matrix's; C, ε and D into `hosts`, in that order. The Fock
/// matrix's host end, read.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve.
fn publish<'p>(
    held: &mut Held<'_>,
    lp: &mut Loop<'_>,
    turn: &Turn,
    scratch: &'p Lease<'_>,
    published: ([Span<f64>; 3], Span<i32>, Option<Span<f64>>),
    h_info: PinnedScratch<'_, i32>,
    hosts: [&mut [f64]; 3],
) -> Result<Option<PinnedScratch<'p, f64>>> {
    let gpu = held.gpu(GPU0);
    lp.publish(gpu, turn)?;
    let r0 = &*lp;
    let ([c, epsilon, d], open_info, h_fock) = published;
    let on = gpu.stream();
    let (h_c, h_epsilon, h_d) = (
        on.download(scratch.pinned(GPU0, c), &*r0.c)?,
        on.download(scratch.pinned(GPU0, epsilon), &*r0.epsilon)?,
        on.download(scratch.pinned(GPU0, d), &*r0.d)?,
    );
    let read_info = on.download(h_info, &r0.info)?;
    let read_open = match r0.open.as_ref() {
        Some(o) => Some(on.download(scratch.pinned(GPU0, open_info), &o.info)?),
        None => None,
    };
    let read_fock = match (h_fock, r0.fock.as_deref()) {
        (Some(h), Some(fock)) => Some(on.download(scratch.pinned(GPU0, h), fock)?),
        _ => None,
    };
    // The solver's flag, with the orbitals it vouches for, read
    // on the host after the step's last enqueue. Every copy
    // joined: one wait.
    let read = read_info.join(h_c)?.join(h_epsilon)?.join(h_d)?;
    let (((((h_info, h_c), h_epsilon), h_d), h_open), h_fock) = match (read_open, read_fock) {
        (Some(r), Some(f)) => {
            let ((read, open), fock) = solver_flag!(read.join(r)?.join(f)?)?;
            ((read, Some(open)), Some(fock))
        }
        (Some(r), None) => {
            let (read, open) = solver_flag!(read.join(r)?)?;
            ((read, Some(open)), None)
        }
        (None, _) => ((solver_flag!(read)?, None), None),
    };
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: the converged F's syevd: info = {}",
            h_info[0]
        )));
    }
    if let Some(h_open) = h_open.filter(|h| h[0] != 0) {
        return Err(Error::numerical(format!(
            "scf: the open block's syevd: info = {}",
            h_open[0]
        )));
    }
    let [c, epsilon, d] = hosts;
    c.copy_from_slice(&h_c);
    epsilon.copy_from_slice(&h_epsilon);
    d.copy_from_slice(&h_d);
    Ok(h_fock)
}

/// The step's load, in place of the loop (`docs/step_files.md`,
/// "Loading"): `scf.json` read and its occupations checked; C and ε read
/// from `input` into their pinned tenants of the layout `l` and their host
/// copies `hosts`, and uploaded to gpu0; D rebuilt there from C by the
/// loop's routine; an open shell's Fock matrix read and uploaded; then D
/// read on the host, after the step's last enqueue, every copy joined, one
/// wait, into the third of `hosts`. The record, and the Fock matrix's
/// host end, the bytes read.
///
/// # Errors
/// [`read_record`]'s and [`read_file`]'s; an enqueue's or the read's
/// failure.
fn load<'p>(
    held: &mut Held<'_>,
    lp: &mut Loop<'_>,
    shared: &Shared,
    scratch: &'p Lease<'_>,
    l: ScfLayout,
    hosts: [&mut [f64]; 3],
) -> Result<(Record, Option<PinnedScratch<'p, f64>>)> {
    let record = read_record(shared)?;
    let dims = &shared.dims;
    let n = dims.n_ao;
    let [c_host, epsilon_host, d_host] = hosts;
    let mut h_c = scratch.pinned(GPU0, l.h_c);
    read_file::<ScfStep>(shared, ORBITALS, &[n, n], &mut h_c)?;
    c_host.copy_from_slice(&h_c);
    let mut h_epsilon = scratch.pinned(GPU0, l.h_epsilon);
    read_file::<ScfStep>(shared, ORBITAL_ENERGIES, &[n], &mut h_epsilon)?;
    epsilon_host.copy_from_slice(&h_epsilon);
    let h_fock = match l.h_fock {
        Some(span) => {
            let mut h = scratch.pinned(GPU0, span);
            read_file::<ScfStep>(shared, FOCK, &[n, n], &mut h)?;
            Some(h)
        }
        None => None,
    };
    let gpu = held.gpu(GPU0);
    // C's copy is dropped: its host end is a tenant of the lease, and D's
    // product after it is on the same stream.
    drop(gpu.stream().upload(&mut *lp.c, h_c)?);
    match lp.open.as_mut() {
        Some(o) => spin_densities(gpu, n, (dims.n_alpha, dims.n_beta), &*lp.c, o, &mut *lp.d),
        None => closed_density(gpu, n, dims.n_beta, &*lp.c, &mut *lp.d),
    }?;
    let on = gpu.stream();
    let read = on
        .upload(&mut *lp.epsilon, h_epsilon)?
        .join(on.download(scratch.pinned(GPU0, l.h_d), &*lp.d)?)?;
    let (h_d, h_fock) = match (h_fock, lp.fock.as_deref_mut()) {
        (Some(h), Some(fock)) => {
            let ((_, h_d), h) = read_loaded(read.join(on.upload(fock, h)?)?)?;
            (h_d, Some(h))
        }
        (h, _) => (read_loaded(read)?.1, h),
    };
    d_host.copy_from_slice(&h_d);
    Ok((record, h_fock))
}

/// A load's one wait, after the step's last enqueue: its copies' joined
/// `Pending` synced; the host ends.
///
/// # Errors
/// The sync's failure.
fn read_loaded<H>(read: Pending<'_, H, false>) -> Result<H> {
    #[allow(
        clippy::disallowed_methods,
        reason = "a loaded SCF reads its rebuilt D on the host after the step's last enqueue (docs/gpu_layer.md, \"The runtime\")"
    )]
    let host = read.sync();
    host
}

/// The loop's failure at `[scf] max_iterations`: its last `change` in
/// the energy and residual `norm`, against the tolerances.
fn not_converged(options: &ScfTable, iteration: usize, change: f64, norm: f64) -> Error {
    Error::max_iterations_exceeded(format!(
        "scf: not converged in {iteration} iterations (|dE| = {:.3e} against \
         {:.1e}, |e| = {norm:.3e} against {:.1e})",
        change.abs(),
        options.energy_tolerance,
        options.commutator_tolerance
    ))
}

/// Whether the step writes its files or loads them, and so keeps its Fock
/// matrix's host end.
fn has_files(shared: &Shared) -> bool {
    let config = &shared.config;
    config.writes(ScfStep::NAME) || config.loads(ScfStep::NAME)
}

/// An open shell's singly occupied orbitals, `n_alpha - n_beta`; `None`
/// for a closed shell.
fn open_width(dims: &crate::bus::Dims) -> Option<usize> {
    (dims.n_alpha > dims.n_beta).then(|| dims.n_alpha - dims.n_beta)
}

/// The orders of the step's eigensolves, whose work buffer is one: every
/// eigensolve of the loop is at `n_ao`, and an open shell's published
/// orbitals add one at [`open_width`].
fn eigensolve_orders(dims: &crate::bus::Dims) -> impl Iterator<Item = usize> {
    std::iter::once(dims.n_ao).chain(open_width(dims))
}

/// `[scf] diis_history`'s ceiling: the bordered solve's largest order less
/// its border.
pub(crate) const DIIS_HISTORY_MAX: usize = FB_DIIS_SOLVE_MAX_DIM as usize - 1;

/// `[scf] diis_history`'s ceiling with `accelerator = "ediis+cdiis"`: the
/// EDIIS solve's, whose faces double with each pair.
pub(crate) const EDIIS_HISTORY_MAX: usize = FB_EDIIS_SOLVE_MAX_HISTORY as usize;

/// The DIIS ring's size and whether it holds the energy half.
fn ring(options: &ScfTable) -> (usize, bool) {
    (
        options.diis_history,
        options.accelerator == Accelerator::EdiisCdiis,
    )
}

/// The cursor after turn `iteration` (counted from one): with EDIIS
/// (`ediis`), on a fresh run from the guess's factor (`from_factor`), the
/// first turn's pair, the guess's, leaves the history, which starts again
/// at the first Roothaan density. The SAD density is not idempotent and
/// its energy no upper bound (the module doc's
/// `[scf] accelerator = "ediis+cdiis"`).
fn drop_the_guess(diis: &mut Diis, ediis: bool, from_factor: bool, iteration: usize) {
    if ediis && from_factor && iteration == 1 {
        diis.reset(1.0);
    }
}

#[cfg(test)]
mod tests {
    use fb_diis::Diis;

    use super::drop_the_guess;

    /// With EDIIS on a fresh run from the guess's factor, the second turn
    /// is a new ring's first (column 0, one pair held, unit scale): the
    /// guess's pair is gone, and the turns after it are the new ring's.
    /// Without EDIIS, or from orbitals or a replay, every turn is the
    /// unbroken ring's.
    #[test]
    fn the_guess_pair_leaves_the_ediis_history_after_the_first_turn() {
        let cap = 8;
        let unbroken = |turns: usize| {
            let mut diis = Diis::new(cap);
            (0..turns).map(|_| diis.advance()).collect::<Vec<_>>()
        };
        for (ediis, from_factor) in [(true, true), (true, false), (false, true), (false, false)] {
            let mut diis = Diis::new(cap);
            let turns: Vec<_> = (1..=cap + 2)
                .map(|iteration| {
                    let turn = diis.advance();
                    drop_the_guess(&mut diis, ediis, from_factor, iteration);
                    turn
                })
                .collect();
            let expected = if ediis && from_factor {
                [&unbroken(1)[..], &unbroken(cap + 1)[..]].concat()
            } else {
                unbroken(cap + 2)
            };
            assert_eq!(
                turns, expected,
                "ediis {ediis}, from the factor {from_factor}"
            );
        }
    }
}
