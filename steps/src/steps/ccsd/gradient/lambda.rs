//! The `ccsd_lambda` step (`docs/ccsd_gradient.md`, "Λ", "Steps"): the
//! DF-CCSD gradient's multipliers after `ccsd`, `fb-cc`'s Λ phase with
//! the ladder phase over the exchanged `B̃_vv` and the density phase's Λ1
//! on every GPU each turn, the Jacobi update and DIIS on gpu0:
//! `fb_cc::ccsd::lambda::iterate`, which `turn.rs` calls; its cut
//! and layout are that module's.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! from its `Output` by the generic write at the step's end and read into
//! it by the generic load in place of the iteration: `ccsd_lambda.json`,
//! whose `iterations`, `update` and `update_norm` a load reads; and the
//! multipliers, `ccsd_lambda_l1.npy` (`n_act × n_vir`) and
//! `ccsd_lambda_l2.npy` (`n_act × n_act × n_vir × n_vir`), in C order,
//! `λ2[i, j, a, b]`, the residuals' normalisation ("The decisions").

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::ccsd::options::CcsdLambdaTable;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind};

mod turn;

use fb_cc::ccsd::lambda::{Phases, Work, layout_of, least, phases, wide};

/// `ccsd_lambda.json`'s name.
const RECORD: &str = "ccsd_lambda.json";
/// The multipliers' files.
const L1_FILE: &str = "ccsd_lambda_l1.npy";
const L2_FILE: &str = "ccsd_lambda_l2.npy";

/// The `ccsd_lambda` step: all-GPU, reading the SCF, its core
/// Hamiltonian, the MO store and the amplitudes.
#[derive(Clone, Copy)]
pub struct CcsdLambdaStep;

/// Holds the CCSD multipliers at the converged amplitudes
/// (`docs/ccsd_gradient.md`, "Λ") and the iteration's record.
///
/// The multipliers are `λ_ia` and `λ_ij^ab` over the active occupied orbitals
/// i, j and the virtuals a, b, the stationary point of `L = E + Σ λ1·Ω1 + Σ
/// λ2·Ω2` in t, with `λ_ij^ab = λ_ji^ba`. PySCF's are `l1 = ½ λ1` and `l2 =
/// (2 λ2 + λ2ᵀ) / 3`, `ᵀ` exchanging a and b.
pub struct CcsdLambdaOutput {
    l1: HeapBuf<f64>,
    l2: HeapBuf<f64>,
    iterations: usize,
    update: f64,
    update_norm: f64,
    cut: Cut,
    phases: Phases,
    /// The turn's host buffers, charged here (`docs/ccsd_gradient.md`,
    /// "What it holds").
    work: Work,
}

impl CcsdLambdaOutput {
    /// `λ_ia`, `n_act × n_vir` row-major.
    #[must_use]
    pub fn l1(&self) -> &[f64] {
        &self.l1
    }

    /// `λ_ij^ab`, `n_act × n_act × n_vir × n_vir` row-major, `λ2[i, j, a,
    /// b]`.
    #[must_use]
    pub fn l2(&self) -> &[f64] {
        &self.l2
    }

    /// The turns the iteration took; for a load, the record's.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// The last Jacobi update over `[λ2, λ1]`: its largest element's
    /// magnitude, the stopping rule's, and its 2-norm.
    #[must_use]
    pub fn convergence(&self) -> (f64, f64) {
        (self.update, self.update_norm)
    }

    /// The Λ phase's occupied block and whether it holds `B̃_vv` whole,
    /// the ladder's virtual block, and the density phase's aux batch: the
    /// cut `[ccsd] mem_per_gpu` chose.
    #[must_use]
    pub fn widths(&self) -> ([usize; 3], bool) {
        let p = &self.phases;
        (
            [p.lambda.width(), p.ladder.width(), p.density.batch()],
            p.lambda.resident(),
        )
    }

    /// `ccsd_lambda.json` (the module doc's "Its files").
    fn record(&self) -> Value {
        let norm = |x: &[f64]| x.iter().fold(0.0, |s, y| s + y * y).sqrt();
        json!({
            "frozen_orbitals": self.cut.f,
            "active_occupied_orbitals": self.cut.o,
            "virtual_orbitals": self.cut.v,
            "iterations": self.iterations,
            "update": self.update,
            "update_norm": self.update_norm,
            "l1_norm": norm(&self.l1),
            "l2_norm": norm(&self.l2),
        })
    }

    /// The fields of `ccsd_lambda.json` a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them.
    fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<CcsdLambdaStep, _>(RECORD, record)?;
        (self.iterations, self.update, self.update_norm) = (r.iterations, r.update, r.update_norm);
        Ok(())
    }
}

/// The fields of `ccsd_lambda.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    iterations: usize,
    update: f64,
    update_norm: f64,
}

impl Step<MainBus> for CcsdLambdaStep {
    const NAME: &'static str = "ccsd_lambda";
    /// The ring stream each phase stages and lands its blocks on.
    const STREAMS: usize = 1;
    type Output = CcsdLambdaOutput;
    type Reads = (ScfStep, CoreHamiltonianStep, MoStoreStep, CcsdStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdLambdaOutput> {
        &bus.ccsd_lambda
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The five phases cut from `[ccsd] mem_per_gpu` beside the resident
    /// tensors, `λ` among them, the one limit every GPU is granted: on
    /// every GPU the resident tensors and the phases' one scratch, and
    /// their pinned ends; on gpu0 beside them the update's Ω, the
    /// extrapolation and the DIIS ring of `[ccsd] diis_space` pairs, Φ and
    /// h; every GPU's lock; on the heap λ and the turn's host buffers,
    /// refused past the host cap.
    ///
    /// # Errors
    /// `InvalidConfig` for a set `[ccsd] mem_per_gpu` under the step's
    /// least, naming both bytes and λ2's; `Unsupported` past the 32-bit
    /// extents, and for λ and the host buffers past the host cap, naming
    /// their bytes and the cap's; a load's missing or misshapen files,
    /// `InvalidConfig`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdLambdaOutput> {
        let options = shared.options::<CcsdStep>();
        let cut = cut_of(shared)?;
        let least = least(&cut);
        let limit = options.grant(wide(&cut));
        if limit < least {
            return Err(Error::config(format!(
                "[ccsd] mem_per_gpu = {limit} is under the {least} bytes the ccsd_lambda step's \
                 resident tensors and its phases' least take, λ2 {} of them",
                cut.t2_bytes()
            )));
        }
        let phases = phases(&cut, limit)
            .map_err(|e| Error::config(format!("[ccsd] mem_per_gpu = {limit}: {}", e.message)))?;
        let t = layout_of(&cut, &phases, options.diis_space);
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
        let lens = Work::lens(&cut, &phases);
        let words = lens
            .iter()
            .fold(cut.column(), |sum, len| sum.saturating_add(*len));
        let bytes = (words as u64).saturating_mul(8);
        if bytes > shared.host_cap {
            return Err(Error::unsupported(format!(
                "the ccsd_lambda step's λ and host buffers take {bytes} bytes of the host heap, \
                 past the host cap's {}",
                shared.host_cap
            )));
        }
        Ok(CcsdLambdaOutput {
            l1: budget.heap(cut.o * cut.v),
            l2: budget.heap(cut.l2()),
            iterations: 0,
            update: 0.0,
            update_norm: 0.0,
            cut,
            phases,
            work: Work::budget(lens, budget),
        })
    }

    /// The iteration of `docs/ccsd_gradient.md`, "Λ", from `λ = t`.
    ///
    /// # Errors
    /// A phase's, a copy's or the update's failure; `MaxIterationsExceeded` for a run
    /// that reaches `[ccsd_lambda] max_iterations`, naming the last
    /// update's largest element.
    fn compute(
        out: &mut CcsdLambdaOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        turn::iterate(out, view, held, streams, scratch)
    }

    fn load(
        out: &mut CcsdLambdaOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdLambdaOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `ccsd_lambda.json` and the multipliers (the module doc's "Its files").
/// Its report: the cut, the iteration's end and λ's norms.
impl Entry for CcsdLambdaStep {
    type Options = CcsdLambdaTable;
    const KIND: StepKind = StepKind::Intermediate;

    fn gauge(_: &Config) -> &'static [&'static str] {
        &[ScfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<CcsdLambdaOutput>> {
        let f = config.options::<CcsdStep>().frozen(dims);
        let (o, v) = (
            dims.n_beta.saturating_sub(f),
            dims.n_ao.saturating_sub(dims.n_beta),
        );
        let l1: HostArray<CcsdLambdaOutput> = (|out| &out.l1, |out| &mut out.l1);
        let l2: HostArray<CcsdLambdaOutput> = (|out| &out.l2, |out| &mut out.l2);
        Vec::from([
            File::<CcsdLambdaOutput>::record(
                RECORD,
                |out, _| out.record(),
                |out, _, record| out.read(record),
            ),
            File::host(L1_FILE, Vec::from([o, v]), true, l1),
            File::host(L2_FILE, Vec::from([o, o, v, v]), true, l2),
        ])
    }

    fn lines(out: &CcsdLambdaOutput, _: &Shared) -> Vec<String> {
        let p = &out.phases;
        let norm = |x: &[f64]| x.iter().fold(0.0, |s, y| s + y * y).sqrt();
        Vec::from([
            format!(
                "ccsd_lambda: Λ blocks of {} occupied (B_vv {}), ladder blocks of {} virtuals, \
                 density batches of {} aux rows",
                p.lambda.width(),
                if p.lambda.resident() {
                    "resident"
                } else {
                    "streamed"
                },
                p.ladder.width(),
                p.density.batch(),
            ),
            format!(
                "ccsd_lambda: |l1| = {:.12}, |l2| = {:.12} after {} iterations (max |dl| = \
                 {:.1e}, |dl| = {:.1e})",
                norm(&out.l1),
                norm(&out.l2),
                out.iterations,
                out.update,
                out.update_norm
            ),
        ])
    }
}
