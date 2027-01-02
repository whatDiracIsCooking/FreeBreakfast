//! The `eom_left` step (`docs/eom_ccsd.md`, "Steps"), planned under
//! `[eom] properties = true`: the left vectors of the `eom` step's roots,
//! `fb_cc::eom::left::solve`'s Davidson over the left sigma on every GPU
//! started from the right vectors, then `fb_cc::eom::left::biorthonormalize`,
//! `L_k·R_k = 1` and a degenerate group's left vectors biorthonormal to
//! its right ones.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default as an
//! intermediate's, written from its `Output` by the generic write at the
//! step's end under `[eom_left] write = true` and read into it by the
//! generic load in place of the solve under `[eom_left] load`:
//! `eom_left.json`, whose roots' `omega` and `residual_norm`, the
//! pairings `overlaps` (`roots × roots`, `L_j·R_k` a row j) and the
//! solve's `iterations` a load reads; and the vectors, `eom_l1.npy`
//! (`roots × n_act × n_vir`) and `eom_l2.npy` (`roots × n_act × n_act ×
//! n_vir × n_vir`, `t2`'s order a root), in C order.

use fb_cc::ccsd::lambda::{Phases, Work, least, wide};
use fb_cc::eom::left::{self, layout_of};
use fb_core::constants::EV_PER_HARTREE;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use serde::Deserialize;
use serde_json::{Value, json};

use super::EomStep;
use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind};

mod solve;

/// `eom_left.json`'s name.
const RECORD: &str = "eom_left.json";
/// The vectors' files.
const L1_FILE: &str = "eom_l1.npy";
const L2_FILE: &str = "eom_l2.npy";

/// The `eom_left` step: all-GPU, reading the SCF's orbital energies and
/// orbitals, the core Hamiltonian, the MO store, the amplitudes and the
/// right vectors.
#[derive(Clone, Copy)]
pub struct EomLeftStep;

/// Holds the left vectors of the `eom` step's roots (`docs/eom_ccsd.md`, "The
/// eigenproblem").
///
/// They solve `L_k A = ω_k L_k`, `L_k = [L1, L2]` in the right vectors'
/// layout, `L_ij^ab = L_ji^ba`, scaled to `L_k·R_k = 1` over every element
/// and over a degenerate group biorthonormal to its right vectors; the left ω
/// ascending, each root's residual `‖L A − ω L‖` at `‖L‖ = 1` before the
/// scaling, the pairings `L_j·R_k` and the solve's iterations.
pub struct EomLeftOutput {
    omega: HeapBuf<f64>,
    residuals: HeapBuf<f64>,
    l1: HeapBuf<f64>,
    l2: HeapBuf<f64>,
    overlaps: HeapBuf<f64>,
    iterations: usize,
    cut: Cut,
    phases: Phases,
    /// The Davidson's subspace bound, `[eom]`'s.
    subspace: usize,
    /// The preconditioner's orbital-energy differences and the Λ turn's
    /// host buffers, charged here.
    diagonal: HeapBuf<f64>,
    work: Work,
}

impl EomLeftOutput {
    /// The left ω, hartree, a root, ascending.
    #[must_use]
    pub fn omega(&self) -> &[f64] {
        &self.omega
    }

    /// `L_i^a`, `roots × n_act × n_vir` row-major.
    #[must_use]
    pub fn l1(&self) -> &[f64] {
        &self.l1
    }

    /// `L_ij^ab`, `roots × n_act × n_act × n_vir × n_vir` row-major.
    #[must_use]
    pub fn l2(&self) -> &[f64] {
        &self.l2
    }

    /// Each root's residual 2-norm at `‖L‖ = 1`, before the scaling.
    #[must_use]
    pub fn residual_norms(&self) -> &[f64] {
        &self.residuals
    }

    /// The pairings `L_j·R_k`, `roots × roots` row-major by j: one on the
    /// diagonal.
    #[must_use]
    pub fn overlaps(&self) -> &[f64] {
        &self.overlaps
    }

    /// The largest `|L_j·R_k|`, j ≠ k; zero for one root.
    #[must_use]
    pub fn largest_overlap(&self) -> f64 {
        let roots = self.omega.len();
        (self.overlaps.iter().enumerate())
            .filter(|(at, _)| at / roots != at % roots)
            .fold(0.0, |m: f64, (_, x)| m.max(x.abs()))
    }

    /// The Davidson's iterations; for a load, the record's.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// `eom_left.json` (the module doc's "Its files").
    fn record(&self) -> Value {
        let roots = self.omega.len();
        let rows: Vec<Value> = (0..roots)
            .map(|k| {
                json!({
                    "omega": self.omega[k],
                    "omega_ev": self.omega[k] * EV_PER_HARTREE,
                    "residual_norm": self.residuals[k],
                })
            })
            .collect();
        let overlaps: Vec<&[f64]> = self.overlaps.chunks_exact(roots.max(1)).collect();
        json!({
            "roots": rows,
            "overlaps": overlaps,
            "largest_overlap": self.largest_overlap(),
            "frozen_orbitals": self.cut.f,
            "active_occupied_orbitals": self.cut.o,
            "virtual_orbitals": self.cut.v,
            "iterations": self.iterations,
        })
    }

    /// The fields of `eom_left.json` a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them, or of another count of
    /// roots than `[eom] roots`.
    fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<EomLeftStep, _>(RECORD, record)?;
        let roots = self.omega.len();
        if r.roots.len() != roots || r.overlaps.iter().flatten().count() != roots * roots {
            return Err(Error::config(format!(
                "[eom_left] load = true: '{RECORD}' holds {} roots, not [eom] roots = {roots}",
                r.roots.len()
            )));
        }
        for (k, root) in r.roots.iter().enumerate() {
            (self.omega[k], self.residuals[k]) = (root.omega, root.residual_norm);
        }
        for (x, y) in self.overlaps.iter_mut().zip(r.overlaps.iter().flatten()) {
            *x = *y;
        }
        self.iterations = r.iterations;
        Ok(())
    }
}

/// The fields of `eom_left.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    roots: Vec<RootRecord>,
    overlaps: Vec<Vec<f64>>,
    iterations: usize,
}

/// A root's fields of `eom_left.json` a load reads.
#[derive(Deserialize)]
struct RootRecord {
    omega: f64,
    residual_norm: f64,
}

impl Step<MainBus> for EomLeftStep {
    const NAME: &'static str = "eom_left";
    /// The ring stream each phase stages and lands its blocks on.
    const STREAMS: usize = 1;
    type Output = EomLeftOutput;
    type Reads = (ScfStep, CoreHamiltonianStep, MoStoreStep, CcsdStep, EomStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<EomLeftOutput> {
        &bus.eom_left
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The Λ turn's five phases cut from `[ccsd] mem_per_gpu` beside its
    /// resident tensors, as the `ccsd_lambda` step's, the Λ and density
    /// phases on their homogeneous switch: on every GPU the resident
    /// tensors and the phases' one scratch, and their pinned ends; on gpu0
    /// beside them the sum's buffers, Φ and h, and the Davidson's as the
    /// `eom` step's, its V and AV `2 × space × roots` vectors of `o v + o²
    /// v²`, with the start and the Ritz vectors; every GPU's lock; on the
    /// heap ω, L, the pairings, the preconditioner's diagonal and the
    /// turn's host buffers, refused past the host cap.
    ///
    /// # Errors
    /// `InvalidConfig` for a set `[ccsd] mem_per_gpu` under the Λ turn's
    /// least, naming both bytes, and naming `[eom] space` for a subspace
    /// past the projected problem's solver, which setup refuses first;
    /// `Unsupported` past the 32-bit extents, and for host buffers past
    /// the host cap, naming their bytes and the cap's; a load's missing or
    /// misshapen files, `InvalidConfig`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<EomLeftOutput> {
        let eom = shared.options::<EomStep>();
        let cut = cut_of(shared)?;
        let (least, limit) = (least(&cut), shared.options::<CcsdStep>().grant(wide(&cut)));
        if limit < least {
            return Err(Error::config(format!(
                "[ccsd] mem_per_gpu = {limit} is under the {least} bytes the eom_left step's \
                 resident tensors and its phases' least take"
            )));
        }
        let phases = left::homogeneous(&cut, limit)
            .map_err(|e| Error::config(format!("[ccsd] mem_per_gpu = {limit}: {}", e.message)))?;
        let (n, roots) = (cut.column(), eom.roots.unwrap_or(1));
        let subspace = eom.subspace(n);
        let t = layout_of(&cut, &phases, roots, subspace)?.tenants;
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
        let words = (lens.iter()).fold((roots + 1) * n + 2 * roots + roots * roots, |sum, len| {
            sum.saturating_add(*len)
        });
        let bytes = (words as u64).saturating_mul(8);
        if bytes > shared.host_cap {
            return Err(Error::unsupported(format!(
                "the eom_left step's vectors and host buffers take {bytes} bytes of the host \
                 heap, past the host cap's {}",
                shared.host_cap
            )));
        }
        Ok(EomLeftOutput {
            omega: budget.heap(roots),
            residuals: budget.heap(roots),
            l1: budget.heap(roots * cut.o * cut.v),
            l2: budget.heap(roots * cut.l2()),
            overlaps: budget.heap(roots * roots),
            iterations: 0,
            cut,
            phases,
            subspace,
            diagonal: budget.heap(n),
            work: Work::budget(lens, budget),
        })
    }

    /// The left solve and the biorthonormalisation of
    /// `docs/eom_ccsd.md`, "The solver".
    ///
    /// # Errors
    /// A phase's, a copy's or the solve's failure, its statuses among
    /// them; `Numerical` naming the root whose left ω is off its right one
    /// by more than `10 × [eom] tolerance`, or whose left vector is too
    /// ill-conditioned to biorthonormalise; `InvalidConfig` with no
    /// device.
    fn compute(
        out: &mut EomLeftOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        solve::solve(out, view, held, streams, scratch)
    }

    fn load(
        out: &mut EomLeftOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &EomLeftOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `eom_left.json` and the vectors (the module doc's "Its files"). Its
/// report: a line for the solve, then a line a root, its left ω and how
/// far it is from the right one, and the largest `|L_j·R_k|`.
impl Entry for EomLeftStep {
    type Options = StepTable;
    const KIND: StepKind = StepKind::Intermediate;

    fn gauge(_: &Config) -> &'static [&'static str] {
        &[ScfStep::NAME, EomStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<EomLeftOutput>> {
        let f = config.options::<CcsdStep>().frozen(dims);
        let roots = config.options::<EomStep>().roots.unwrap_or(1);
        let (o, v) = (
            dims.n_beta.saturating_sub(f),
            dims.n_ao.saturating_sub(dims.n_beta),
        );
        let l1: HostArray<EomLeftOutput> = (|out| &out.l1, |out| &mut out.l1);
        let l2: HostArray<EomLeftOutput> = (|out| &out.l2, |out| &mut out.l2);
        Vec::from([
            File::<EomLeftOutput>::record(
                RECORD,
                |out, _| out.record(),
                |out, _, record| out.read(record),
            ),
            File::host(L1_FILE, Vec::from([roots, o, v]), true, l1),
            File::host(L2_FILE, Vec::from([roots, o, o, v, v]), true, l2),
        ])
    }

    fn lines(out: &EomLeftOutput, _: &Shared) -> Vec<String> {
        let mut lines = Vec::from([format!(
            "eom_left: {} left vectors after {} iterations, a subspace of at most {} vectors; \
             the largest |L_j.R_k|, j != k, {:.1e}",
            out.omega.len(),
            out.iterations,
            out.subspace,
            out.largest_overlap()
        )]);
        lines.extend((0..out.omega.len()).map(|k| {
            format!(
                "eom_left: root {}: omega = {:.12} hartree, |r| = {:.1e}",
                k + 1,
                out.omega[k],
                out.residuals[k]
            )
        }));
        lines
    }
}
