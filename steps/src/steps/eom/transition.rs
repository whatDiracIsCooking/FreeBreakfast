//! The `eom_transition` step (`docs/eom_ccsd.md`, "Steps"), planned under
//! `[eom] properties = true` after `eom_left`: each root's transition
//! densities on gpu0 by `fb_cc::eom::transition`, `D^{0k}` from the
//! ground state's Λ and R_k and `D^{k0}` from L_k, their dipole moments
//! `M_0k` and `M_k0` at the coordinate origin, and on the host the
//! oscillator strength `f = (2/3) ω Σ_x M_0k,x M_k0,x` ("The moments and
//! the strength"); its body in `run.rs`.
//!
//! **Its file** (`docs/step_files.md`, "Files"), off by default as an
//! intermediate's, written from its `Output` by the generic write at the
//! step's end under `[eom_transition] write = true` and read into it by
//! the generic load in place of the work under `[eom_transition] load`:
//! `eom_transition.json`, whose roots' `omega`, `m0k`, `mk0`,
//! `oscillator_strength` and `r0` a load reads.

use fb_cc::eom::transition::TransitionPhase;
use fb_core::constants::EV_PER_HARTREE;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use serde::Deserialize;
use serde_json::{Value, json};

use super::EomStep;
use super::left::EomLeftStep;
use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::{self, File, read_back};
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::ccsd::gradient::CcsdLambdaStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, StepKind};

mod run;

/// `eom_transition.json`'s name.
const RECORD: &str = "eom_transition.json";
/// The dipoles' origin, bohr: the coordinate origin.
const ORIGIN: [f64; 3] = [0.0; 3];

/// The `eom_transition` step: gpu0's, reading the SCF's orbitals, the MO
/// store's `(ai|Q)`, the amplitudes, the ground state's Λ and the right
/// and left vectors.
#[derive(Clone, Copy)]
pub struct EomTransitionStep;

/// Holds each root's transition properties (`docs/eom_ccsd.md`, "The moments
/// and the strength").
///
/// They are the electrons' dipole moments of its two transition densities at
/// the coordinate origin, `M_0k,x = −Σ_pq D^{0k}_pq r_x,pq` and `M_k0,x` of
/// `D^{k0}`, in atomic units; its oscillator strength `f_k = (2/3) ω_k Σ_x
/// M_0k,x M_k0,x`; and its reference coefficient `r0 = η·R_k / ω_k`. Neither
/// normalisation of `L_k` or `R_k` enters f.
pub struct EomTransitionOutput {
    omega: HeapBuf<f64>,
    m0k: HeapBuf<f64>,
    mk0: HeapBuf<f64>,
    strength: HeapBuf<f64>,
    r0: HeapBuf<f64>,
    cut: Cut,
}

impl EomTransitionOutput {
    /// ω, hartree, a root, ascending: the `eom` step's.
    #[must_use]
    pub fn omega(&self) -> &[f64] {
        &self.omega
    }

    /// `M_0k`, `roots × 3` row-major (x, y, z), atomic units.
    #[must_use]
    pub fn m0k(&self) -> &[f64] {
        &self.m0k
    }

    /// `M_k0`, `roots × 3` row-major (x, y, z), atomic units.
    #[must_use]
    pub fn mk0(&self) -> &[f64] {
        &self.mk0
    }

    /// The oscillator strengths, a root.
    #[must_use]
    pub fn oscillator_strengths(&self) -> &[f64] {
        &self.strength
    }

    /// Each root's reference coefficient r0.
    #[must_use]
    pub fn r0(&self) -> &[f64] {
        &self.r0
    }

    /// f from the moments and ω, root by root.
    fn strengths(&mut self) {
        for k in 0..self.omega.len() {
            let dot: f64 = (0..3)
                .map(|x| self.m0k[3 * k + x] * self.mk0[3 * k + x])
                .sum();
            self.strength[k] = 2.0 / 3.0 * self.omega[k] * dot;
        }
    }

    /// `eom_transition.json` (the module doc's "Its file").
    fn record(&self) -> Value {
        let roots: Vec<Value> = (0..self.omega.len())
            .map(|k| {
                json!({
                    "omega": self.omega[k],
                    "omega_ev": self.omega[k] * EV_PER_HARTREE,
                    "m0k": &self.m0k[3 * k..3 * k + 3],
                    "mk0": &self.mk0[3 * k..3 * k + 3],
                    "oscillator_strength": self.strength[k],
                    "r0": self.r0[k],
                })
            })
            .collect();
        json!({
            "roots": roots,
            "dipole_origin": ORIGIN,
            "frozen_orbitals": self.cut.f,
            "active_occupied_orbitals": self.cut.o,
            "virtual_orbitals": self.cut.v,
        })
    }

    /// The fields of `eom_transition.json` a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them, or of another count of
    /// roots than `[eom] roots`.
    fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<EomTransitionStep, _>(RECORD, record)?;
        let roots = self.omega.len();
        if r.roots.len() != roots {
            return Err(Error::config(format!(
                "[eom_transition] load = true: '{RECORD}' holds {} roots, not [eom] roots = \
                 {roots}",
                r.roots.len()
            )));
        }
        for (k, root) in r.roots.iter().enumerate() {
            (self.omega[k], self.strength[k], self.r0[k]) =
                (root.omega, root.oscillator_strength, root.r0);
            self.m0k[3 * k..3 * k + 3].copy_from_slice(&root.m0k);
            self.mk0[3 * k..3 * k + 3].copy_from_slice(&root.mk0);
        }
        Ok(())
    }
}

/// The fields of `eom_transition.json` a load reads; the rest are a
/// report's.
#[derive(Deserialize)]
struct Record {
    roots: Vec<RootRecord>,
}

/// A root's fields of `eom_transition.json` a load reads.
#[derive(Deserialize)]
struct RootRecord {
    omega: f64,
    m0k: [f64; 3],
    mk0: [f64; 3],
    oscillator_strength: f64,
    r0: f64,
}

/// gpu0's tenants, one layout for `mem_budget`'s declaration and the
/// body's carving: on the device the store's `(ai|Q)`, the ground state's
/// `[t2, t1, λ2, λ1]`, `(ia|jb)` and F̃_ov, a root's `[R2, R1, L2, L1]`,
/// the dipole matrices in the AO basis, their transform's work and in the
/// orbitals, the two densities, the results (`M_0k`, `M_k0` and r0 a
/// root) and the phase's scratch; pinned, each upload's host end and the
/// results'.
struct Spans {
    b: Span<f64>,
    ground: Span<f64>,
    g: Span<f64>,
    f_ov: Span<f64>,
    root: Span<f64>,
    r_ao: Span<f64>,
    w: Span<f64>,
    r: Span<f64>,
    d0k: Span<f64>,
    dk0: Span<f64>,
    results: Span<f64>,
    work: Span<f64>,
    h_b: Span<f64>,
    h_ground: Span<f64>,
    h_root: Span<f64>,
    h_r: Span<f64>,
    h_stage: Span<f64>,
    h_results: Span<f64>,
}

/// The layouts of `(device, pinned)` and their spans for `roots` roots at
/// `cut`.
fn spans(cut: &Cut, roots: usize) -> (Layout, Layout, Spans) {
    let phase = TransitionPhase::new(cut.f, cut.o, cut.v);
    let (n, n_occ) = (cut.f + cut.o + cut.v, cut.f + cut.o);
    let (ov, l2) = (cut.o * cut.v, cut.l2());
    let (column, store) = (2 * (l2 + ov), cut.q * cut.v * n_occ);
    let (mut d, mut p) = (Layout::new(), Layout::new());
    let s = Spans {
        b: d.span(store),
        ground: d.span(column),
        g: d.span(l2),
        f_ov: d.span(ov),
        root: d.span(column),
        r_ao: d.span(3 * n * n),
        w: d.span(n * n),
        r: d.span(3 * n * n),
        d0k: d.span(n * n),
        dk0: d.span(n * n),
        results: d.span(7 * roots),
        work: d.span(phase.device_len().max(phase.ground_len())),
        h_b: p.span(store),
        h_ground: p.span(column),
        h_root: p.span(column),
        h_r: p.span(3 * n * n),
        h_stage: p.span(phase.staging_len()),
        h_results: p.span(7 * roots),
    };
    (d, p, s)
}

impl Step<MainBus> for EomTransitionStep {
    const NAME: &'static str = "eom_transition";
    /// The ring stream the densities' staging goes up on.
    const STREAMS: usize = 1;
    type Output = EomTransitionOutput;
    type Reads = (
        ScfStep,
        MoStoreStep,
        CcsdStep,
        CcsdLambdaStep,
        EomStep,
        EomLeftStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<EomTransitionOutput> {
        &bus.eom_transition
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// gpu0's tenants (`Spans`): the store's `(ai|Q)`, the ground state's
    /// amplitudes and Λ, a root's vectors, `(ia|jb)`, the dipole matrices
    /// and the two densities, `n_aux n_occ v + 3 (o² v² + o v) + 8 n_mo²`
    /// doubles and the phase's scratch, with their pinned ends, and gpu0's
    /// lock; on the heap ω, the moments, f and r0 a root.
    ///
    /// # Errors
    /// `Unsupported` past the 32-bit extents, `cut_of`'s.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<EomTransitionOutput> {
        let cut = cut_of(shared)?;
        let roots = shared.options::<EomStep>().roots.unwrap_or(1);
        let (device, pinned, _) = spans(&cut, roots);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(EomTransitionOutput {
            omega: budget.heap(roots),
            m0k: budget.heap(3 * roots),
            mk0: budget.heap(3 * roots),
            strength: budget.heap(roots),
            r0: budget.heap(roots),
            cut,
        })
    }

    /// The densities and their moments a root on gpu0, then f on the host
    /// (`docs/eom_ccsd.md`, "The moments and the strength").
    ///
    /// # Errors
    /// A copy's, a gemm's or a contraction's failure; `InvalidConfig`
    /// with no device.
    fn compute(
        out: &mut EomTransitionOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        run::run(out, view, held, streams, scratch)?;
        out.strengths();
        Ok(())
    }

    fn load(
        out: &mut EomTransitionOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &EomTransitionOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `eom_transition.json` (the module doc's "Its file"). Its report: a
/// line a root, ω, f and the two moments.
impl Entry for EomTransitionStep {
    type Options = StepTable;
    const KIND: StepKind = StepKind::Intermediate;

    fn files(_: &Config, _: &Dims) -> Vec<File<EomTransitionOutput>> {
        Vec::from([File::<EomTransitionOutput>::record(
            RECORD,
            |out, _| out.record(),
            |out, _, record| out.read(record),
        )])
    }

    fn lines(out: &EomTransitionOutput, _: &Shared) -> Vec<String> {
        (0..out.omega.len())
            .map(|k| {
                let (a, b) = (&out.m0k[3 * k..3 * k + 3], &out.mk0[3 * k..3 * k + 3]);
                format!(
                    "eom_transition: root {}: omega = {:.12} hartree = {:.6} eV, f = {:.8}, \
                     M_0k = ({:.6}, {:.6}, {:.6}), M_k0 = ({:.6}, {:.6}, {:.6}), r0 = {:.1e}",
                    k + 1,
                    out.omega[k],
                    out.omega[k] * EV_PER_HARTREE,
                    out.strength[k],
                    a[0],
                    a[1],
                    a[2],
                    b[0],
                    b[1],
                    b[2],
                    out.r0[k]
                )
            })
            .collect()
    }
}
