//! The `ccsd` step (`docs/ccsd.md`, "Steps"): the closed-shell DF-CCSD
//! correlation energy after the SCF and the MO store, `fb-cc`'s three
//! phases (dress, ladder, residual) on every GPU each turn, the Jacobi
//! update, DIIS and the energy on gpu0, `fb_cc::ccsd::iteration::iterate`
//! (`turn.rs` calls it); its table (`options.rs`) and its cut (`cut.rs`)
//! beside it.
//!
//! **Its files** (`docs/step_files.md`, "Files"), written from its
//! `Output` by the generic write at the step's end and read into it by
//! the generic load in place of the iteration: `ccsd.json`, on by default,
//! whose `scf_energy`, `correlation_energy`, `mp2_correlation_energy`,
//! `iterations`, `energy_change` and `update_norm` a load reads; and the
//! amplitudes, `ccsd_t1.npy` (`n_act × n_vir`) and `ccsd_t2.npy`
//! (`n_act × n_act × n_vir × n_vir`), in C order, `t2[i, j, a, b]`,
//! written under `[ccsd] write = true` and read under `load`. A load
//! iterates nothing, so its energy is the writer's bit for bit.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, ScopeTime, Slot, Step, StepStreams, View, WriteScratch};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind};

pub(crate) mod cut;
pub(crate) mod gradient;
pub(crate) mod hessian;
pub(crate) mod options;
mod scopes;
pub(crate) mod turn;

pub(crate) use cut::beside_the_grant;
use cut::{Cut, Phases, cut_of, tenants};
use fb_cc::ccsd::iteration::Work;

/// `ccsd.json`'s name.
const RECORD: &str = "ccsd.json";
/// The amplitudes' files.
const T1_FILE: &str = "ccsd_t1.npy";
const T2_FILE: &str = "ccsd_t2.npy";

/// The `ccsd` step: all-GPU, reading the SCF and the MO store.
#[derive(Clone, Copy)]
pub struct CcsdStep;

/// Holds the closed-shell DF-CCSD energy over the t1-dressed fitted integrals
/// (`docs/ccsd.md`, "The equations").
///
/// Its fields are the converged amplitudes, `t_i^a` and `t_ij^ab` over the
/// active occupied orbitals i, j and the virtuals a, b, and with `τ_ij^ab =
/// t_ij^ab + t_i^a t_j^b`
///
/// ```text
/// E_corr = Σ_ijab (2 τ_ij^ab − τ_ij^ba) (ia|jb)       E = E_scf + E_corr
/// ```
///
/// in hartree, beside the start's, the DF-MP2 correlation energy, and the
/// iteration's record.
pub struct CcsdOutput {
    t1: HeapBuf<f64>,
    t2: HeapBuf<f64>,
    scf: f64,
    mp2: f64,
    correlation: f64,
    iterations: usize,
    energy_change: f64,
    update_norm: f64,
    cut: Cut,
    phases: Phases,
    /// Whether the amplitudes' files are held ([`options::CcsdTable`]'s
    /// `write = true` or `load`).
    amplitudes: bool,
    /// The turn's host buffers, charged here: the dress phase's slabs and
    /// shares, F̃ and the ladder's slices (`docs/ccsd.md`, "What it
    /// holds").
    work: Work,
}

impl CcsdOutput {
    /// `t_i^a`, `n_act × n_vir` row-major.
    #[must_use]
    pub fn t1(&self) -> &[f64] {
        &self.t1
    }

    /// `t_ij^ab`, `n_act × n_act × n_vir × n_vir` row-major, `t2[i, j, a,
    /// b]`.
    #[must_use]
    pub fn t2(&self) -> &[f64] {
        &self.t2
    }

    /// The CCSD correlation energy.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        self.correlation
    }

    /// The start's correlation energy, the DF-MP2 one over the same fit.
    #[must_use]
    pub fn mp2_correlation(&self) -> f64 {
        self.mp2
    }

    /// The SCF's energy.
    #[must_use]
    pub fn scf_energy(&self) -> f64 {
        self.scf
    }

    /// The total energy, the SCF's plus the CCSD correlation energy.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.scf + self.correlation
    }

    /// The occupied orbitals left out of the correlation.
    #[must_use]
    pub fn frozen(&self) -> usize {
        self.cut.f
    }

    /// The turns the iteration took; 0 for a load.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// The last turn's `|ΔE|` and the last update's 2-norm over `[t1, t2]`.
    #[must_use]
    pub fn convergence(&self) -> (f64, f64) {
        (self.energy_change, self.update_norm)
    }

    /// The T1 diagnostic, `‖t1‖ / √(2 n_act)`.
    #[must_use]
    pub fn t1_diagnostic(&self) -> f64 {
        let norm = self.t1.iter().fold(0.0, |sum, x| sum + x * x).sqrt();
        norm / (2.0 * self.cut.o as f64).sqrt()
    }

    /// The dress phase's aux batch, the ladder's virtual block and the
    /// residual phase's occupied block, and whether each of the two reads
    /// `B̃_vv` whole on the device, its own copy or the one held through
    /// the turn: the cut `[ccsd] mem_per_gpu` chose.
    #[must_use]
    pub fn widths(&self) -> ([usize; 3], [bool; 2]) {
        let p = &self.phases;
        (
            [p.dress.width(), p.ladder.width(), p.residual.width()],
            [p.ladder.resident(), p.residual.resident()],
        )
    }

    /// `ccsd.json` (the module doc's "Its files").
    fn record(&self) -> Value {
        json!({
            "energy": self.energy(),
            "scf_energy": self.scf,
            "correlation_energy": self.correlation,
            "mp2_correlation_energy": self.mp2,
            "frozen_orbitals": self.cut.f,
            "active_occupied_orbitals": self.cut.o,
            "virtual_orbitals": self.cut.v,
            "iterations": self.iterations,
            "energy_change": self.energy_change,
            "update_norm": self.update_norm,
            "t1_diagnostic": self.t1_diagnostic(),
        })
    }

    /// The fields of `ccsd.json` a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them.
    fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<CcsdStep, _>(RECORD, record)?;
        self.scf = r.scf_energy;
        self.correlation = r.correlation_energy;
        self.mp2 = r.mp2_correlation_energy;
        self.iterations = r.iterations;
        self.energy_change = r.energy_change;
        self.update_norm = r.update_norm;
        Ok(())
    }
}

/// The fields of `ccsd.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    scf_energy: f64,
    correlation_energy: f64,
    mp2_correlation_energy: f64,
    iterations: usize,
    energy_change: f64,
    update_norm: f64,
}

impl Step<MainBus> for CcsdStep {
    const NAME: &'static str = "ccsd";
    /// The ring stream each phase stages and lands its blocks on.
    const STREAMS: usize = 1;
    type Output = CcsdOutput;
    type Reads = (ScfStep, MoStoreStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdOutput> {
        &bus.ccsd
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The three phases cut from `[ccsd] mem_per_gpu` beside the resident
    /// tensors, the one limit every GPU is granted: on
    /// every GPU the resident tensors and the phases' one scratch, and
    /// their pinned ends; on gpu0 beside them the update's Ω, the
    /// extrapolation and the DIIS ring of `diis_space` pairs; every GPU's
    /// lock; on the heap the amplitudes and the turn's host buffers,
    /// refused past the host cap.
    ///
    /// # Errors
    /// `Unsupported` past the 32-bit extents, and for host buffers past
    /// the host cap, naming their bytes and the cap's; a phase's refusal
    /// of a limit under its least, which setup refuses first; a load's
    /// missing or misshapen amplitudes, `InvalidConfig`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdOutput> {
        let options = shared.options::<Self>();
        let cut = cut_of(shared)?;
        let limit = options.grant(cut.wide());
        let phases = cut
            .phases(limit)
            .map_err(|e| Error::config(format!("[ccsd] mem_per_gpu = {limit}: {}", e.message)))?;
        let t = tenants(&cut, &phases, options.diis_space);
        for gpu in 0..budget.gpus() {
            let (device, pinned) = if gpu == 0 {
                (t.device.bytes(), t.pinned.bytes())
            } else {
                (t.device_common, t.pinned_common)
            };
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        budget.locks((0..budget.gpus()).map(LockId::Gpu));
        let lens = Work::lens(&cut, &phases, budget.gpus());
        let words = lens
            .iter()
            .fold(cut.column(), |sum, len| sum.saturating_add(*len));
        let bytes = (words as u64).saturating_mul(8);
        if bytes > shared.host_cap {
            return Err(Error::unsupported(format!(
                "the ccsd step's amplitudes and host buffers take {bytes} bytes of the host \
                 heap, past the host cap's {}",
                shared.host_cap
            )));
        }
        let out = CcsdOutput {
            t1: budget.heap(cut.o * cut.v),
            t2: budget.heap(cut.l2()),
            scf: 0.0,
            mp2: 0.0,
            correlation: 0.0,
            iterations: 0,
            energy_change: 0.0,
            update_norm: 0.0,
            cut,
            phases,
            amplitudes: options.amplitudes(),
            work: Work::budget(lens, budget),
        };
        files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// The iteration of `docs/ccsd.md`, "The phases", a turn.
    ///
    /// # Errors
    /// A phase's, a copy's or the update's failure; `Unsupported` for a
    /// run that reaches `[ccsd] max_iterations`, naming the last `|ΔE|`
    /// and `‖Δt‖`.
    fn compute(
        out: &mut CcsdOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        turn::iterate(out, view, held, streams, scratch)
    }

    fn load(
        out: &mut CcsdOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `ccsd.json`, and the amplitudes where held (the module doc's "Its
/// files"). Its report: the orbitals and the cut, the energies, the
/// iteration's end and the T1 diagnostic.
impl Entry for CcsdStep {
    type Options = options::CcsdTable;
    const KIND: StepKind = StepKind::Energy;

    fn gauge(_: &Config) -> &'static [&'static str] {
        &[ScfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<CcsdOutput>> {
        let f = config.options::<Self>().frozen(dims);
        let (o, v) = (
            dims.n_beta.saturating_sub(f),
            dims.n_ao.saturating_sub(dims.n_beta),
        );
        let t1: HostArray<CcsdOutput> = (|out| &out.t1, |out| &mut out.t1);
        let t2: HostArray<CcsdOutput> = (|out| &out.t2, |out| &mut out.t2);
        Vec::from([
            File::<CcsdOutput>::record(
                RECORD,
                |out, _| out.record(),
                |out, _, record| out.read(record),
            ),
            File::host(T1_FILE, Vec::from([o, v]), true, t1).kept(|out| out.amplitudes),
            File::host(T2_FILE, Vec::from([o, o, v, v]), true, t2).kept(|out| out.amplitudes),
        ])
    }

    fn lines(out: &CcsdOutput, _: &Shared) -> Vec<String> {
        let (c, p) = (&out.cut, &out.phases);
        let regime = |resident: bool| match (p.held, resident) {
            (true, _) => "held",
            (false, true) => "resident",
            (false, false) => "streamed",
        };
        let (change, norm) = out.convergence();
        Vec::from([
            format!(
                "ccsd: {} frozen, {} active occupied and {} virtual orbitals; dress batches of \
                 {} aux rows, ladder blocks of {} virtuals (B_vv {}), residual blocks of {} \
                 occupied (B_vv {})",
                c.f,
                c.o,
                c.v,
                p.dress.width(),
                p.ladder.width(),
                regime(p.ladder.resident()),
                p.residual.width(),
                regime(p.residual.resident()),
            ),
            format!(
                "ccsd: E_corr(MP2) = {:.12}, E_corr = {:.12} hartree after {} iterations \
                 (|dE| = {change:.1e}, |dt| = {norm:.1e})",
                out.mp2, out.correlation, out.iterations
            ),
            format!(
                "ccsd: E = {:.12} hartree, E_scf = {:.12}; T1 diagnostic {:.6}",
                out.energy(),
                out.scf,
                out.t1_diagnostic()
            ),
        ])
    }

    fn timed(_: &CcsdOutput, shared: &Shared, scopes: &[ScopeTime]) -> Vec<String> {
        scopes::timed(shared, scopes)
    }
}
