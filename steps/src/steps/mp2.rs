//! The closed-shell DF-MP2 energy after the SCF (`docs/mp2.md`, "Steps"):
//! `mp2_pairs`, the [`EriManager`]'s orbital-block transform of B at the
//! SCF's C into the (active occupied, virtual) block, on every GPU, its
//! `Output` B_ia on the host heap; and `mp2`, `fb-mp2`'s pair phase over
//! B_ia, its block pairs dealt across every GPU, its `Output` the pair
//! energies and their sums.
//!
//! **Their files** (`docs/step_files.md`, "Files"), each written at the
//! step's end when it writes, under a temporary name then renamed, and
//! read in place of the work by its load, which writes the bytes it read:
//!
//! - `mp2_pairs` (off by default): `b_occupied_virtual.npy`, B_ia,
//!   `n_aux × n_vir × n_occ` in Fortran order, the slab's bytes as they
//!   are, `n_occ` the active occupied orbitals; and `mp2_pairs.json`,
//!   `aux_batch_width`, the transform's aux batch.
//! - `mp2` (on by default): `pair_energies.npy`, `n_occ × n_occ × 2` in
//!   Fortran order, and `mp2.json`, whose `opposite_spin_energy`,
//!   `same_spin_energy` and `scf_energy` a load reads; the rest is a report's,
//!   never read back. Under `calculation = "mp2_gradient"` and
//!   `"mp2_hessian"`, which plan no `mp2`, `mp2_density` writes the two
//!   from its own pair energies under `[mp2] write` and reads them in its
//!   load ([`Energy`]).
//!
//! [`EriManager`]: crate::EriManager

pub mod hessian;
pub mod multipoles;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, fan_out};
use fb_integrals::df_eri::EriManager;
use fb_mp2::PairPhase;
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, Report, aux_basis, lock_eri_and_every_gpu, log_widths, read_file, read_record, table,
    write_file,
};
use crate::write::write_json;

/// The orbitals the MP2 steps take at `dims` under `[mp2]`: the frozen
/// ones, the active occupied ones and the virtuals, `(frozen, n_occ,
/// n_vir)`. Setup refused a frozen count that leaves no occupied orbital
/// and a basis with no virtual ([`Mp2Table`](crate::Mp2Table)); `None`
/// with no `[mp2]`.
pub(crate) fn orbitals(config: &Config, dims: &Dims) -> Option<(usize, usize, usize)> {
    let frozen = config.mp2.as_ref()?.frozen(dims);
    Some((
        frozen,
        dims.n_beta.saturating_sub(frozen),
        dims.n_ao.saturating_sub(dims.n_beta),
    ))
}

/// [`orbitals`] of step `S`'s plan.
///
/// # Errors
/// `InvalidConfig` with no `[mp2]`.
fn orbitals_of<S: Step<MainBus>>(shared: &Shared) -> Result<(usize, usize, usize)> {
    orbitals(&shared.config, &shared.dims)
        .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", S::NAME)))
}

/// The `mp2_pairs` step: all-GPU, reading the manager and the SCF.
#[derive(Clone, Copy)]
pub struct Mp2PairsStep;

/// B in the (active occupied, virtual) block on the host heap,
/// `B_Q,ia = (C_occᵀ B_Q C_vir)_ia` at `Q + n_aux (a + n_vir i)`: each
/// occupied orbital's `n_aux × n_vir` matrix one contiguous run, so a
/// block of occupied orbitals is one slice. With it,
/// `(ia|jb) = Σ_Q B_Q,ia B_Q,jb`.
pub struct Mp2PairsOutput {
    b: HeapSlab<f64>,
    width: usize,
}

impl Mp2PairsOutput {
    /// B_ia, `n_aux × n_vir × n_occ` column-major.
    #[must_use]
    pub fn b(&self) -> &[f64] {
        &self.b
    }

    /// The aux batch the transform ran at, in rows of B: a measurement.
    #[must_use]
    pub fn aux_batch_width(&self) -> usize {
        self.width
    }
}

/// `mp2_pairs.json`'s name.
const PAIRS_RECORD: &str = "mp2_pairs.json";
/// B_ia's file, `n_aux × n_vir × n_occ`.
const B_FILE: &str = "b_occupied_virtual.npy";

/// The field of `mp2_pairs.json` a load reads.
#[derive(Deserialize)]
struct PairsRecord {
    aux_batch_width: usize,
}

/// B_ia's shape at `dims` under `config`: `n_aux × n_vir × n_occ`.
fn b_shape(config: &Config, dims: &Dims) -> Vec<usize> {
    let (_, o, v) = orbitals(config, dims).unwrap_or_default();
    Vec::from([dims.eri.n_aux, v, o])
}

/// `mp2_pairs`' files into `output` when it writes, at its end. Nothing
/// with `output` unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_pairs_files(out: &Mp2PairsOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(Mp2PairsStep::NAME))
    else {
        return Ok(());
    };
    let shape = b_shape(config, &shared.dims);
    write_file::<Mp2PairsStep>(shared, B_FILE, &shape, &out.b)?;
    write_json(
        &dir.join(PAIRS_RECORD),
        &json!({ "aux_batch_width": out.width }),
    )
}

impl Step<MainBus> for Mp2PairsStep {
    const NAME: &'static str = "mp2_pairs";
    type Output = Mp2PairsOutput;
    type Reads = (EriStep, ScfStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2PairsOutput> {
        &bus.mp2_pairs
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// B_ia on the heap, charged whole; the manager's lock and every
    /// GPU's, as any reader of the manager. No scratch of its own: the
    /// transform's batches are tenants of the ERI buffer, which the `eri`
    /// step makes at [`EriManager::transform_least`].
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`, and for an
    /// `mp2_pairs.json` that is not the record. `Unsupported`:
    /// [`EriManager::transform_fits`]'s, a set `[eri] mem_per_gpu` under
    /// the transform's least; and a B_ia past the host cap, naming its
    /// bytes and the cap's, so `--budget-only` says so before the SCF.
    /// There is no disk-backed slab.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2PairsOutput> {
        let (_, o, v) = orbitals_of::<Self>(shared)?;
        aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        let dims = &shared.dims;
        if shared.config.loads(Self::NAME) {
            read_record::<Self, PairsRecord>(shared, PAIRS_RECORD)?;
        }
        EriManager::transform_fits(&dims.eri, (o, v), eri.mem_per_gpu)?;
        let q = dims.eri.n_aux;
        let len = q.checked_mul(o).and_then(|len| len.checked_mul(v));
        let bytes = len.and_then(|len| len.checked_mul(size_of::<f64>()));
        let Some((len, _)) = len
            .zip(bytes)
            .filter(|&(_, bytes)| bytes as u64 <= shared.host_cap)
        else {
            return Err(Error::unsupported(format!(
                "[mp2]: B_ia, {q} aux functions × {o} occupied × {v} virtual orbitals, takes {} \
                 bytes of the host heap, past the host cap's {}; it has no disk-backed slab",
                bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                shared.host_cap
            )));
        };
        lock_eri_and_every_gpu(budget);
        Ok(Mp2PairsOutput {
            b: budget.heap(len),
            width: 0,
        })
    }

    /// The transform at the SCF's C: the active occupied columns on the
    /// left, the smaller block, and the virtual ones on the right; or,
    /// loading, the step's files in its place.
    ///
    /// # Errors
    /// The transform's ([`EriManager::transform`]); the wrapper names the
    /// step. A file's `Io`.
    fn run(
        out: &mut Mp2PairsOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, o, v) = orbitals_of::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            let shape = b_shape(&shared.config, dims);
            read_file::<Self>(shared, B_FILE, &shape, &mut out.b)?;
            out.width = read_record::<Self, PairsRecord>(shared, PAIRS_RECORD)?.aux_batch_width;
            return write_pairs_files(out, shared);
        }
        let n = dims.n_ao;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        out.width = manager.fitted()?.transform(
            &dims.eri,
            &shared.basis,
            held,
            (part(scf.c_device(), n * frozen, n * o), o),
            (part(scf.c_device(), n * dims.n_beta, n * v), v),
            &mut out.b[..],
        )?;
        let (w, q) = (out.width, dims.eri.n_aux);
        log_widths::<Self>(
            format_args!("one transform, its aux batches of at most {w} of the {q} rows"),
            w == 1 && w < q,
        );
        write_pairs_files(out, shared)
    }
}

/// `mp2_pairs.json` and `b_occupied_virtual.npy` (the module doc's "Their
/// files").
impl Files for Mp2PairsStep {
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(PAIRS_RECORD, Vec::new()), (B_FILE, b_shape(config, dims))])
    }
}

impl Report for Mp2PairsStep {
    const STEP: Self = Mp2PairsStep;

    fn lines(out: &Mp2PairsOutput, shared: &Shared) -> Vec<String> {
        let (_, o, v) = orbitals(&shared.config, &shared.dims).unwrap_or_default();
        Vec::from([format!(
            "mp2_pairs: B_ia is {} aux x {v} virtual x {o} occupied on the host, transformed in \
             aux batches of at most {} rows",
            shared.dims.eri.n_aux, out.width
        )])
    }
}

/// The `mp2` step: all-GPU, reading B_ia and the SCF's orbital energies.
#[derive(Clone, Copy)]
pub struct Mp2Step;

/// The closed-shell DF-MP2 energy: with
/// `(ia|jb) = Σ_Q B_Q,ia B_Q,jb` and `Δ = ε_i + ε_j − ε_a − ε_b` over the
/// active occupied orbitals i, j and the virtuals a, b,
///
/// ```text
/// E_os = Σ_ij Σ_ab (ia|jb)² / Δ
/// E_ss = Σ_ij Σ_ab (ia|jb) [(ia|jb) − (ib|ja)] / Δ
/// E_corr = E_os + E_ss            E = E_scf + E_corr
/// ```
///
/// in hartree, each spin part's pair energies beside their sums.
pub struct Mp2Output {
    energy: Energy,
    phase: PairPhase,
}

/// The MP2 energy as a phase leaves it, one type for the two steps that
/// report it: `mp2`'s, and `mp2_density`'s under the calculations that
/// plan no `mp2` (`docs/mp2_gradient.md`, "Steps"). The pair energies on
/// the heap, their two sums, the SCF's energy and the frozen count; it
/// writes `mp2.json` and `pair_energies.npy` under `[mp2] write`, reads
/// them in a load and prints the energy's report lines.
pub(crate) struct Energy {
    pairs: HeapSlab<f64>,
    opposite_spin: f64,
    same_spin: f64,
    scf: f64,
    frozen: usize,
}

impl Energy {
    /// The pair energies charged on the heap, `n_occ × n_occ × 2` at
    /// `shared`'s orbitals, the sums zero until [`finish`](Energy::finish)
    /// or [`load`](Energy::load).
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]`.
    pub(crate) fn budget<S: Step<MainBus>>(shared: &Shared, budget: &Budget<'_>) -> Result<Energy> {
        let (frozen, o, _) = orbitals_of::<S>(shared)?;
        Ok(Energy {
            pairs: budget.heap(2 * o * o),
            opposite_spin: 0.0,
            same_spin: 0.0,
            scf: 0.0,
            frozen,
        })
    }

    /// The pair energies a phase left gathered, `i ≥ j`, into the heap's
    /// buffer, where the caller wrote them: E_os and E_ss summed in the one
    /// order ([`fb_mp2::sum`]), the elements above the diagonal then
    /// filled, the pair energies being symmetric, and the SCF's energy
    /// `scf` beside them.
    pub(crate) fn finish(&mut self, scf: f64) {
        let o = self.n_occ();
        [self.opposite_spin, self.same_spin] = fb_mp2::sum(&self.pairs, o);
        for spin in [0, o * o] {
            for j in 0..o {
                for i in j + 1..o {
                    self.pairs[spin + j + o * i] = self.pairs[spin + i + o * j];
                }
            }
        }
        self.scf = scf;
    }

    /// The heap's buffer of the pair energies, for a phase's gather.
    pub(crate) fn pairs_mut(&mut self) -> &mut [f64] {
        &mut self.pairs
    }

    /// The active occupied orbitals, from the buffer's length.
    fn n_occ(&self) -> usize {
        (self.pairs.len() / 2).isqrt()
    }

    /// `pair_energies.npy` and `mp2.json` read in step `S`'s load.
    ///
    /// # Errors
    /// A file's `Io`; `InvalidConfig` for an `mp2.json` that is not the
    /// record.
    pub(crate) fn load<S: Step<MainBus>>(&mut self, shared: &Shared) -> Status {
        let shape = pairs_shape(&shared.config, &shared.dims);
        read_file::<S>(shared, PAIRS_FILE, &shape, &mut self.pairs)?;
        let record = read_record::<S, Record>(shared, RECORD)?;
        (self.opposite_spin, self.same_spin, self.scf) = (
            record.opposite_spin_energy,
            record.same_spin_energy,
            record.scf_energy,
        );
        Ok(())
    }

    /// `mp2.json`, step `S`'s budget-time check of the record a load
    /// reads.
    ///
    /// # Errors
    /// `InvalidConfig` for an `mp2.json` that is not the record.
    pub(crate) fn check_record<S: Step<MainBus>>(shared: &Shared) -> Status {
        read_record::<S, Record>(shared, RECORD).map(drop)
    }

    /// The two files and their shapes (the module doc's "Their files").
    pub(crate) fn files(config: &Config, dims: &Dims) -> [(&'static str, Vec<usize>); 2] {
        [
            (RECORD, Vec::new()),
            (PAIRS_FILE, pairs_shape(config, dims)),
        ]
    }

    /// `pair_energies.npy` and `mp2.json` into `output` when `[mp2]`
    /// writes, at the reporting step's end: the energies, the SCS ones,
    /// the SCF's, and the orbitals and the blocks the phase ran at.
    /// Nothing with `output` unset.
    ///
    /// # Errors
    /// `Io`, naming the file that cannot be written.
    pub(crate) fn write(&self, shared: &Shared, block_width: usize, resident: bool) -> Status {
        let config = &shared.config;
        let Some(dir) = config
            .output
            .as_ref()
            .filter(|_| config.writes(Mp2Step::NAME))
        else {
            return Ok(());
        };
        let dims = &shared.dims;
        let (_, o, v) = orbitals(config, dims).unwrap_or_default();
        write_file::<Mp2Step>(shared, PAIRS_FILE, &pairs_shape(config, dims), &self.pairs)?;
        let scf = self.scf;
        write_json(
            &dir.join(RECORD),
            &json!({
                "energy": self.energy(),
                "scf_energy": scf,
                "correlation_energy": self.correlation(),
                "opposite_spin_energy": self.opposite_spin,
                "same_spin_energy": self.same_spin,
                "scs_correlation_energy": self.scs_correlation(),
                "scs_energy": scf + self.scs_correlation(),
                "frozen_orbitals": self.frozen,
                "active_occupied_orbitals": o,
                "virtual_orbitals": v,
                "block_width": block_width,
                "resident": resident,
            }),
        )
    }

    /// The energies' two report lines, each opening with `name`.
    pub(crate) fn lines(&self, name: &str) -> [String; 2] {
        [
            format!(
                "{name}: E_os = {:.12}, E_ss = {:.12}, E_corr = {:.12} hartree",
                self.opposite_spin,
                self.same_spin,
                self.correlation()
            ),
            format!(
                "{name}: E = {:.12} hartree; SCS E_corr = {:.12}, E = {:.12}",
                self.energy(),
                self.scs_correlation(),
                self.scf + self.scs_correlation()
            ),
        ]
    }

    /// The pair energies, as [`Mp2Output::pair_energies`] says.
    pub(crate) fn pair_energies(&self) -> &[f64] {
        &self.pairs
    }

    /// E_os.
    pub(crate) fn opposite_spin(&self) -> f64 {
        self.opposite_spin
    }

    /// E_ss.
    pub(crate) fn same_spin(&self) -> f64 {
        self.same_spin
    }

    /// E_corr, `E_os + E_ss`.
    pub(crate) fn correlation(&self) -> f64 {
        self.opposite_spin + self.same_spin
    }

    /// Grimme's SCS correlation energy, `6/5 E_os + 1/3 E_ss`.
    pub(crate) fn scs_correlation(&self) -> f64 {
        1.2 * self.opposite_spin + self.same_spin / 3.0
    }

    /// The SCF's energy plus E_corr.
    pub(crate) fn energy(&self) -> f64 {
        self.scf + self.correlation()
    }

    /// The occupied orbitals left out of the correlation.
    pub(crate) fn frozen(&self) -> usize {
        self.frozen
    }
}

impl Mp2Output {
    /// The pair energies, `n_occ × n_occ × 2` column-major over the active
    /// occupied orbitals: `e_os(i, j)` at `i + n_occ j` and `e_ss(i, j)`
    /// at `n_occ² + i + n_occ j`, each symmetric, an off-diagonal pair's
    /// energy in both its elements, so each spin part's elements sum to
    /// its energy.
    #[must_use]
    pub fn pair_energies(&self) -> &[f64] {
        self.energy.pair_energies()
    }

    /// E_os, the opposite-spin correlation energy.
    #[must_use]
    pub fn opposite_spin(&self) -> f64 {
        self.energy.opposite_spin()
    }

    /// E_ss, the same-spin correlation energy.
    #[must_use]
    pub fn same_spin(&self) -> f64 {
        self.energy.same_spin()
    }

    /// E_corr, `E_os + E_ss`.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        self.energy.correlation()
    }

    /// Grimme's spin-component-scaled correlation energy,
    /// `6/5 E_os + 1/3 E_ss`.
    #[must_use]
    pub fn scs_correlation(&self) -> f64 {
        self.energy.scs_correlation()
    }

    /// The total energy, the SCF's plus E_corr.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy.energy()
    }

    /// The occupied orbitals left out of the correlation.
    #[must_use]
    pub fn frozen(&self) -> usize {
        self.energy.frozen()
    }

    /// The occupied orbitals a pair block holds, chosen within `[mp2]
    /// mem_per_gpu`.
    #[must_use]
    pub fn block_width(&self) -> usize {
        self.phase.width()
    }

    /// Whether B_ia is held whole on each GPU through the pair phase;
    /// otherwise two blocks of it are uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.phase.resident()
    }
}

/// `mp2.json`'s name.
const RECORD: &str = "mp2.json";
/// The pair energies' file, `n_occ × n_occ × 2`.
const PAIRS_FILE: &str = "pair_energies.npy";

/// The fields of `mp2.json` a load reads: the `Output`'s scalars. Its
/// other fields are a report's, never read back.
#[derive(Deserialize)]
struct Record {
    opposite_spin_energy: f64,
    same_spin_energy: f64,
    scf_energy: f64,
}

/// The pair energies' shape at `dims` under `config`.
fn pairs_shape(config: &Config, dims: &Dims) -> Vec<usize> {
    let (_, o, _) = orbitals(config, dims).unwrap_or_default();
    Vec::from([o, o, 2])
}

/// The step's scratch on each GPU, the same on every one, one layout for
/// `mem_budget`'s declaration and `run`'s carving: the active orbital energies, the phase's scratch
/// and the pair energies on the device; pinned, the energies' and the pair
/// energies' host ends and the phase's staging.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// The active occupied orbitals' energies, then the virtuals'.
    eps: Span<f64>,
    scratch: Span<f64>,
    pairs: Span<f64>,
    h_eps: Span<f64>,
    h_pairs: Span<f64>,
    staging: Span<f64>,
}

/// The layout at `o` active occupied orbitals and `v` virtuals.
fn tenants(phase: &PairPhase, o: usize, v: usize) -> Tenants {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    Tenants {
        eps: device.span(o + v),
        scratch: device.span(phase.device_len()),
        pairs: device.span(2 * o * o),
        h_eps: pinned.span(o + v),
        h_pairs: pinned.span(2 * o * o),
        staging: pinned.span(phase.staging_len()),
        device,
        pinned,
    }
}

impl Step<MainBus> for Mp2Step {
    const NAME: &'static str = "mp2";
    /// The ring stream a GPU's share of the pair phase uploads B_ia's
    /// blocks on.
    const STREAMS: usize = 1;
    type Output = Mp2Output;
    type Reads = (ScfStep, Mp2PairsStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2Output> {
        &bus.mp2
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The pair phase cut from `[mp2] mem_per_gpu` ([`PairPhase::new`]),
    /// the one limit every GPU is granted, so its block is the narrowest
    /// any GPU's grant allows: on every GPU its device scratch, B_ia whole
    /// or two blocks of it and V, declared at what the phase takes, with
    /// the orbital energies and that GPU's pair energies beside it and
    /// their pinned ends; every GPU's lock; the pair energies on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]`, for a limit that holds no pair
    /// block, which setup refuses first, and for an `mp2.json` that is not
    /// the record.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2Output> {
        let options = table::<Self, _>(shared.config.mp2.as_ref())?;
        let (_, o, v) = orbitals_of::<Self>(shared)?;
        if shared.config.loads(Self::NAME) {
            Energy::check_record::<Self>(shared)?;
        }
        let dims = &shared.dims;
        let limit = options.limit(dims);
        let grant = usize::try_from(limit).unwrap_or(usize::MAX);
        let phase = PairPhase::new(dims.eri.n_aux, o, v, grant).ok_or_else(|| {
            Error::config(format!(
                "[mp2] mem_per_gpu = {limit} holds no pair block of {o} occupied and {v} virtual \
                 orbitals over {} aux functions",
                dims.eri.n_aux
            ))
        })?;
        let t = tenants(&phase, o, v);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        budget.locks((0..budget.gpus()).map(LockId::Gpu));
        Ok(Mp2Output {
            energy: Energy::budget::<Self>(shared, budget)?,
            phase,
        })
    }

    /// The pair phase over B_ia at the SCF's orbital energies, its block
    /// pairs dealt across the GPUs ([`PairPhase::run_share`]), each GPU's
    /// share enqueued on its thread of the fan-out and its pair energies
    /// read once after its last enqueue; the host gathers them by pair
    /// ([`PairPhase::gather`]) and sums them in the one order
    /// ([`fb_mp2::sum`]), whatever the GPU count. Or, loading, the step's
    /// files in its place.
    ///
    /// # Errors
    /// A share's ([`PairPhase::run_share`]) or a copy's failure, the first
    /// GPU's in GPU order; `InvalidConfig` with no device. A file's `Io`.
    fn run(
        out: &mut Mp2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (frozen, o, v) = orbitals_of::<Self>(shared)?;
        let (width, resident) = (out.block_width(), out.resident());
        if shared.loads(Self::NAME) {
            out.energy.load::<Self>(shared)?;
            return out.energy.write(shared, width, resident);
        }
        if streams.gpus().is_empty() {
            return Err(Error::config("the mp2 step runs on a device"));
        }
        let scf = view.read(ScfStep);
        let pairs = view.read(Mp2PairsStep);
        let b_ia = pairs.b();
        let eps_host = &scf.epsilon()[frozen..frozen + o + v];
        let phase = out.phase;
        let options = table::<Self, _>(shared.config.mp2.as_ref())?;
        let (w, blocks) = (phase.width(), o.div_ceil(phase.width()));
        log_widths::<Self>(
            format_args!(
                "pair blocks of {w} of the {o} active occupied, {blocks} blocks and {} block \
                 pairs, B_ia {}, within {} B ([mp2] mem_per_gpu{})",
                blocks * (blocks + 1) / 2,
                if phase.resident() {
                    "resident"
                } else {
                    "streamed"
                },
                options.limit(&shared.dims),
                if options.mem_per_gpu.is_some() {
                    ""
                } else {
                    " unset: the larger of its default and the least"
                }
            ),
            w == 1 && w < o,
        );
        // A GPU's resources and its ring stream, in GPU order.
        let work: Vec<_> = held.all_gpus().into_iter().zip(streams.gpus()).collect();
        let n = work.len();
        let shares = fan_out(work, |(gpu, its)| {
            let k = gpu.gpu();
            // The layout is every GPU's; a lease carves a span once.
            let t = tenants(&phase, o, v);
            let ring = (its.streams().first())
                .ok_or_else(|| Error::config("the mp2 step has a ring stream a GPU"))?;
            // The active orbital energies, from the SCF's host copy; the
            // `Pending` is dropped, its pinned end a tenant of the lease.
            let mut staged = scratch.pinned(k, t.h_eps);
            staged.copy_from_slice(eps_host);
            let mut eps = scratch.device(k, t.eps);
            drop(gpu.stream().upload(&mut eps, staged)?);
            let mut on_device = scratch.device(k, t.pairs);
            // The staging comes home, its last copy waited for by the phase.
            phase.run_share(
                (k, n),
                gpu,
                ring,
                scratch.pinned(k, t.staging),
                b_ia,
                &part(&eps, 0, o),
                &part(&eps, o, v),
                &mut scratch.device(k, t.scratch),
                &mut on_device,
            )?;
            let read = gpu
                .stream()
                .download(scratch.pinned(k, t.h_pairs), &on_device)?;
            #[allow(
                clippy::disallowed_methods,
                reason = "the mp2 step reads each GPU's pair energies on the host, to gather, sum and write them, after that GPU's last enqueue (docs/gpu_layer.md, \"The runtime\")"
            )]
            let host = read.sync();
            host
        })?;
        // Every pair from the GPU that ran its block pair, laid out by
        // pair: the sum's order holds no trace of the deal.
        let shares: Vec<&[f64]> = shares.iter().map(|host| &host[..2 * o * o]).collect();
        phase.gather(&shares, out.energy.pairs_mut());
        out.energy.finish(scf.energy());
        out.energy.write(shared, width, resident)
    }
}

/// `mp2.json` and `pair_energies.npy` (the module doc's "Their files").
impl Files for Mp2Step {
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from(Energy::files(config, dims))
    }
}

/// The energies, the SCS one beside them, and the frozen orbitals.
impl Report for Mp2Step {
    const STEP: Self = Mp2Step;

    fn lines(out: &Mp2Output, shared: &Shared) -> Vec<String> {
        let (_, o, v) = orbitals(&shared.config, &shared.dims).unwrap_or_default();
        let [energies, total] = out.energy.lines(Mp2Step::NAME);
        Vec::from([
            format!(
                "mp2: {} frozen, {o} active occupied and {v} virtual orbitals; pair blocks of \
                 {} occupied, B_ia {}",
                out.frozen(),
                out.block_width(),
                if out.resident() {
                    "resident"
                } else {
                    "streamed"
                }
            ),
            energies,
            total,
        ])
    }
}
