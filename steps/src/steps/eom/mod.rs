//! The `eom` step (`docs/eom_ccsd.md`, "Steps"): the singlet excitation
//! energies of closed-shell DF-CCSD by EOM-EE-CCSD after `ccsd`,
//! `fb-recipes`' nonsymmetric Davidson on gpu0 over the right sigma's
//! turn on every GPU, `fb_cc::eom::solve`'s, which `solve.rs` calls; its
//! table (`options.rs`) beside it.
//!
//! **Its files** (`docs/step_files.md`, "Files"), written from its
//! `Output` by the generic write at the step's end and read into it by
//! the generic load in place of the solve: `eom.json`, on by default,
//! whose roots' `omega` and `residual_norm` and the solve's `iterations`
//! a load reads; and the vectors, `eom_r1.npy` (`roots × n_act × n_vir`)
//! and `eom_r2.npy` (`roots × n_act × n_act × n_vir × n_vir`, `t2`'s
//! order a root), in C order, written under `[eom] write = true` and read
//! under `load`.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind};

pub mod left;
pub mod options;
mod solve;

use fb_cc::eom::solve::{Phases, Work, layout};

/// `eom.json`'s name.
const RECORD: &str = "eom.json";
/// The vectors' files.
const R1_FILE: &str = "eom_r1.npy";
const R2_FILE: &str = "eom_r2.npy";

/// The hartree in electronvolts (CODATA 2018, the hartree-electron volt
/// relationship 27.211386245988 eV), for `eom.json`'s `omega_ev` and the
/// report.
const EV_PER_HARTREE: f64 = 27.211386245988;

/// The `eom` step: all-GPU, reading the SCF's orbital energies, the MO
/// store and the amplitudes.
#[derive(Clone, Copy)]
pub struct EomStep;

/// The lowest singlet roots of EOM-EE-CCSD (`docs/eom_ccsd.md`, "The
/// eigenproblem"): `A R_k = ω_k R_k`, A the Jacobian of the CCSD residuals
/// at the converged amplitudes, `R_k = [R1, R2]` over the active occupied
/// orbitals i, j and the virtuals a, b, `R_ij^ab = R_ji^ba`, of unit 2-norm
/// over every element; ω ascending, in hartree; each root's residual
/// `‖A R − ω R‖` and the solve's iterations.
pub struct EomOutput {
    omega: HeapSlab<f64>,
    residuals: HeapSlab<f64>,
    r1: HeapSlab<f64>,
    r2: HeapSlab<f64>,
    iterations: usize,
    cut: Cut,
    phases: Phases,
    /// The Davidson's subspace bound, `[eom] space × roots` at most the
    /// operator's order.
    subspace: usize,
    /// Whether the vectors' files are held ([`options::EomTable`]'s `write
    /// = true` or `load`).
    vectors: bool,
    /// The preconditioner's orbital-energy differences in `[R2, R1]`'s
    /// layout, and the sigma's host buffers (`docs/eom_ccsd.md`, "What it
    /// holds"), charged here.
    diagonal: HeapSlab<f64>,
    work: Work,
}

impl EomOutput {
    /// ω, hartree, a root, ascending.
    #[must_use]
    pub fn omega(&self) -> &[f64] {
        &self.omega
    }

    /// `R_i^a`, `roots × n_act × n_vir` row-major.
    #[must_use]
    pub fn r1(&self) -> &[f64] {
        &self.r1
    }

    /// `R_ij^ab`, `roots × n_act × n_act × n_vir × n_vir` row-major,
    /// `r2[k, i, j, a, b]`.
    #[must_use]
    pub fn r2(&self) -> &[f64] {
        &self.r2
    }

    /// Each root's residual 2-norm at `‖R‖ = 1`.
    #[must_use]
    pub fn residual_norms(&self) -> &[f64] {
        &self.residuals
    }

    /// The Davidson's iterations; for a load, the record's.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Root `k`'s singles weight, `‖R1‖² / ‖R‖²`.
    #[must_use]
    pub fn singles_weight(&self, k: usize) -> f64 {
        let (ov, l2) = (self.cut.o * self.cut.v, self.cut.l2());
        let sq = |x: &[f64]| x.iter().fold(0.0, |s, y| s + y * y);
        let singles = sq(&self.r1[k * ov..][..ov]);
        singles / (singles + sq(&self.r2[k * l2..][..l2]))
    }

    /// `eom.json` (the module doc's "Its files").
    fn record(&self) -> Value {
        let roots: Vec<Value> = (0..self.omega.len())
            .map(|k| {
                json!({
                    "omega": self.omega[k],
                    "omega_ev": self.omega[k] * EV_PER_HARTREE,
                    "singles_weight": self.singles_weight(k),
                    "residual_norm": self.residuals[k],
                })
            })
            .collect();
        json!({
            "roots": roots,
            "frozen_orbitals": self.cut.f,
            "active_occupied_orbitals": self.cut.o,
            "virtual_orbitals": self.cut.v,
            "iterations": self.iterations,
        })
    }

    /// The fields of `eom.json` a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them, or of another count of
    /// roots than `[eom] roots`.
    fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<EomStep, _>(RECORD, record)?;
        if r.roots.len() != self.omega.len() {
            return Err(Error::config(format!(
                "[eom] load = true: '{RECORD}' holds {} roots, not [eom] roots = {}",
                r.roots.len(),
                self.omega.len()
            )));
        }
        for (k, root) in r.roots.iter().enumerate() {
            (self.omega[k], self.residuals[k]) = (root.omega, root.residual_norm);
        }
        self.iterations = r.iterations;
        Ok(())
    }
}

/// The fields of `eom.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    roots: Vec<RootRecord>,
    iterations: usize,
}

/// A root's fields of `eom.json` a load reads.
#[derive(Deserialize)]
struct RootRecord {
    omega: f64,
    residual_norm: f64,
}

impl Step<MainBus> for EomStep {
    const NAME: &'static str = "eom";
    /// The ring stream each phase stages and lands its blocks on.
    const STREAMS: usize = 1;
    type Output = EomOutput;
    type Reads = (ScfStep, MoStoreStep, CcsdStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<EomOutput> {
        &bus.eom
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The sigma's phases cut from `[ccsd] mem_per_gpu` beside its
    /// resident tensors, the one limit every GPU is granted: on every GPU
    /// the resident tensors and the phases' one scratch, and their pinned
    /// ends; on gpu0 beside them Φᴿ, the other GPUs' results, and the
    /// Davidson's V and AV, `2 × space × roots` vectors of `o v + o² v²`,
    /// with its projected problem, its workspace, the shifted
    /// preconditioner and the Ritz vectors; every GPU's lock; on the heap
    /// ω, R, the preconditioner's diagonal and the sigma's host buffers,
    /// refused past the host cap.
    ///
    /// # Errors
    /// `InvalidConfig` naming `[ccsd] mem_per_gpu` and the bytes for a
    /// grant under a sigma's least, and naming `[eom] space` for a
    /// subspace past the projected problem's solver, which setup refuses
    /// first; `Unsupported` past the 32-bit extents, and for host buffers
    /// past the host cap, naming their bytes and the cap's; a load's
    /// missing or misshapen vectors, `InvalidConfig`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<EomOutput> {
        let options = shared.options::<Self>();
        let cut = cut_of(shared)?;
        let phases = Phases::new(&cut, shared.options::<CcsdStep>().grant(cut.wide()))?;
        let (n, roots) = (cut.column(), options.roots.unwrap_or(1));
        let subspace = options.subspace(n);
        let t = layout(&cut, &phases, roots, subspace)?.tenants;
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
        let words = (lens.iter()).fold((roots + 1) * n + 2 * roots, |sum, len| {
            sum.saturating_add(*len)
        });
        let bytes = (words as u64).saturating_mul(8);
        if bytes > shared.host_cap {
            return Err(Error::unsupported(format!(
                "the eom step's vectors and host buffers take {bytes} bytes of the host heap, \
                 past the host cap's {}",
                shared.host_cap
            )));
        }
        let out = EomOutput {
            omega: budget.heap(roots),
            residuals: budget.heap(roots),
            r1: budget.heap(roots * cut.o * cut.v),
            r2: budget.heap(roots * cut.l2()),
            iterations: 0,
            cut,
            phases,
            subspace,
            vectors: options.vectors(),
            diagonal: budget.heap(n),
            work: Work::budget(lens, budget),
        };
        files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// The solve of `docs/eom_ccsd.md`, "The solver".
    ///
    /// # Errors
    /// A phase's, a copy's or the solve's failure, its statuses among
    /// them.
    fn compute(
        out: &mut EomOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        solve::solve(out, view, held, streams, scratch)
    }

    fn load(
        out: &mut EomOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &EomOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `eom.json`, and the vectors where held (the module doc's "Its files").
/// Its report: a line for the solve, then a line a root, ω in hartree and
/// electronvolts and its singles weight.
impl Entry for EomStep {
    type Options = options::EomTable;
    const KIND: StepKind = StepKind::Energy;

    fn files(config: &Config, dims: &Dims) -> Vec<File<EomOutput>> {
        let f = config.options::<CcsdStep>().frozen(dims);
        let roots = config.options::<EomStep>().roots.unwrap_or(1);
        let (o, v) = (
            dims.n_beta.saturating_sub(f),
            dims.n_ao.saturating_sub(dims.n_beta),
        );
        let r1: HostArray<EomOutput> = (|out| &out.r1, |out| &mut out.r1);
        let r2: HostArray<EomOutput> = (|out| &out.r2, |out| &mut out.r2);
        Vec::from([
            File::<EomOutput>::record(
                RECORD,
                |out, _| out.record(),
                |out, _, record| out.read(record),
            ),
            File::host(R1_FILE, Vec::from([roots, o, v]), true, r1).kept(|out| out.vectors),
            File::host(R2_FILE, Vec::from([roots, o, o, v, v]), true, r2).kept(|out| out.vectors),
        ])
    }

    fn lines(out: &EomOutput, _: &Shared) -> Vec<String> {
        let c = &out.cut;
        let mut lines = Vec::from([format!(
            "eom: {} roots over {} active occupied and {} virtual orbitals ({} frozen) after {} \
             iterations, a subspace of at most {} vectors",
            out.omega.len(),
            c.o,
            c.v,
            c.f,
            out.iterations,
            out.subspace
        )]);
        lines.extend((0..out.omega.len()).map(|k| {
            format!(
                "eom: root {}: omega = {:.12} hartree = {:.6} eV, singles weight {:.4}, \
                 |r| = {:.1e}",
                k + 1,
                out.omega[k],
                out.omega[k] * EV_PER_HARTREE,
                out.singles_weight(k),
                out.residuals[k]
            )
        }));
        lines
    }
}

/// The context [`crate::run`] puts on a device cap's refusal of a plan
/// under `[eom]`: gpu0's bytes beside the grant, the Davidson's V and AV,
/// `2 × space × roots` vectors, the most of them, so a smaller `space`
/// lowers gpu0's. `None` with no `[eom]`.
pub(crate) fn davidson_beside_the_grant(shared: &Shared) -> Option<String> {
    if !shared.config.written::<EomStep>() {
        return None;
    }
    let options = shared.options::<EomStep>();
    let cut = cut_of(shared).ok()?;
    let phases = Phases::new(&cut, shared.options::<CcsdStep>().grant(cut.wide())).ok()?;
    let (n, roots) = (cut.column(), options.roots.unwrap_or(1));
    let subspace = options.subspace(n);
    let t = layout(&cut, &phases, roots, subspace).ok()?.tenants;
    let davidson = 8 * 2 * subspace * n;
    Some(format!(
        "[eom] space = {}: gpu0 holds the Davidson's V and AV, {davidson} bytes for a subspace \
         of {subspace} vectors, of {} beside the grant of [ccsd] mem_per_gpu; a smaller space \
         lowers gpu0's",
        options.space,
        t.device.bytes() - t.device_common
    ))
}
