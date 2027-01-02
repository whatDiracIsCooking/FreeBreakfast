//! `Hessian<Casscf>`, the CASSCF's `hessian` (`docs/casscf_hessian.md`,
//! "Steps"; `docs/derivatives.md`, "What a method implements with its own
//! body"), an impl of its own beside the blanket one, a host step and
//! gpu0's eigensolve: the host's one-electron, overlap, metric and
//! nuclear terms at `DfHessian<Casscf>`'s D, W and W_PQ, the sum with its
//! device pieces and `casscf_hessian_response`'s response, its asymmetry
//! and symmetrized form, its sum rule, the dipole derivative, and the
//! harmonic analysis with the IR intensities, with the root, the weights,
//! a state average's z, the dynamic weights' mix and the CP columns'
//! record in place of the CPHF's ([`CasscfHessianRecord`]).
//!
//! **Its files** (the parent module's "Its files"), on by default where
//! planned: `hessian.npy`, the symmetrized total, symmetric, so its
//! Fortran order is its rows', and `hessian.json`, as the DF-RHF
//! Hessian's (`docs/hessian.md`, "What a run writes"), whose `asymmetry`,
//! `sum_rule`, `energy` (the root's), `gradient_norm` (the CASSCF's ‖g‖),
//! `root`, `weights` (with dynamic weights the converged ones), of a
//! state average `z` (`casscf_response`'s `products`, all of them, and
//! largest true `residual`) and with dynamic weights
//! `dynamic_weights_beta` and `mix` (v), and
//! `dipole_derivative` (`3 n_atom` rows of three, e), a load reads,
//! refusing another root, count of roots, β or count of rows, and
//! whose `cp` (the CP columns' `products`, all of them, largest unreduced
//! `residual` and the probe's `rho`), `frequencies`, `intensities` (each
//! internal mode's in km/mol) and
//! `terms` are a report's: a loaded step runs the harmonic analysis again
//! on the total it read, the intensities from the `dipole_derivative` it
//! read. A load beside `[hessian] terms` is refused at setup. Its table
//! is `[hessian]`, whose `load` and `write` are its own.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::whole_terms;
use fb_mcscf::df_hessian::{self, total};

pub use super::files::CasscfHessianRecord;
use super::files::{DW_TERMS, SA_TERMS, TERMS};
use super::response::CasscfHessianResponseStep;
use super::total::total_files;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::root;
use crate::steps::densities::{Casscf, Method};
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian::sum::{Hessian, HessianOutput};
use crate::steps::hessian::{HessianTable, ORIGIN, harmonic_layout};
use crate::steps::hessian_response::DIPOLE;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep;
use crate::steps::nevpt2::hessian::files::nevpt2_files;
use crate::steps::nevpt2::hessian::response::Nevpt2HessianResponseStep;
use crate::steps::nevpt2::hessian::skeleton::Nevpt2HessianSkeletonStep;
use crate::steps::nevpt2::hessian::sum as nevpt2_sum;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, StepKind, aux_basis};

/// The CASSCF's `hessian` step: a host step and gpu0's eigensolve under
/// its lock (`docs/casscf_hessian.md`, "The state-specific Hessian", "The
/// state-averaged Hessian"):
///
/// ```text
/// d²E/dx dy   = E_xy + E_xλ λ^y                                one root
/// d²E_I/dx dy = L_xy + L_xλ λ^y + λ^xᵀ L_λy + λ^xᵀ L_λλ λ^y    a state average's root I
/// ```
///
/// E_xy (of a state average's root L_xy, E_xy at the Lagrangian with z's
/// part folded in) `DfHessian<Casscf>`'s device pieces and, on the host
/// pool, `Σ D (T + V)^xy`, `−Σ W S^xy`, `Σ W_PQ (P|Q)^xy` and V_nn^xy at
/// its D, W and W_PQ; the response `casscf_hessian_response`'s, E_xλ λ^y
/// or the root's four terms summed; each `3 n_atom × 3 n_atom` at
/// `x 3 n_atom + y`, `x = 3 A + k`, in hartree/bohr². The step sums them, takes the
/// sum's asymmetry `max |H − Hᵀ|`, keeps its symmetrized form, each
/// pair's mean, takes its sum rule `max |Σ_A H[3 A + k][y]|`, and runs
/// the harmonic analysis on gpu0 as the DF-RHF `hessian` step does. It
/// forms the dipole derivative
/// ([`HessianOutput::dipole_derivative`]), which a load reads, and
/// hands it to the analysis for the IR intensities
/// ([`HessianOutput::intensities`]). No
/// nuclear gradient is formed, so the frequencies are written whether or
/// not the geometry is stationary.
impl Step<MainBus> for Hessian<Casscf> {
    const NAME: &'static str = "hessian";
    type Output = HessianOutput;
    type Reads = (
        CasscfStep,
        Option<CasscfResponseStep>,
        DfHessian<Casscf>,
        CasscfHessianResponseStep,
        Option<Nevpt2ResponseStep>,
        Option<Nevpt2HessianResponseStep>,
        Option<Nevpt2HessianSkeletonStep>,
        Option<Nevpt2EigenvectorResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<HessianOutput> {
        &bus.hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`) and gpu0's lock; the Hessian, the frequencies, the
    /// weights, the dipole derivative and the
    /// intensities and, under `[hessian] terms`, the parts (three of one
    /// root, five of a state average's) on the heap.
    ///
    /// Beside `[nevpt2]`, the NEVPT2 Hessian's (`nevpt2::hessian::sum`'s
    /// `mem_budget`).
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[hessian] terms`; syevd's size
    /// query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianOutput> {
        if shared.config.written::<Nevpt2Step>() {
            return nevpt2_sum::mem_budget(shared, budget);
        }
        let terms = shared.options::<Self>().terms;
        if shared.options::<Self>().load && terms {
            return Err(Error::config(format!(
                "[{}] load = true: [hessian] terms = true splits parts no file a load reads \
                 holds; a load reads the total alone",
                Self::TABLE
            )));
        }
        let x = 3 * shared.dims.n_atom;
        let casscf = shared.options::<CasscfStep>();
        let roots = casscf.nroots;
        let beta = casscf.dynamic_weights_beta.filter(|_| roots > 1);
        let names: &[&str] = match (roots > 1, beta.is_some()) {
            (false, _) => &TERMS,
            (true, false) => &SA_TERMS,
            (true, true) => &DW_TERMS,
        };
        let lwork = shared.syevd_lwork(budget, x)?;
        let (device, pinned, _) = harmonic_layout(&shared.dims, lwork);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(HessianOutput {
            total: budget.heap(x * x),
            terms: terms.then(|| budget.heap(names.len() * x * x)),
            names,
            frequencies: budget.heap(x),
            derivatives: [budget.heap(DIPOLE * x), budget.heap(0), budget.heap(0)],
            intensities: budget.heap(x),
            polarizability: [0.0; 9],
            d_rel: budget.heap(0),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            gradient_max_abs: 0.0,
            sweeps: 0,
            passes: 0,
            residual: 0.0,
            z_vector: None,
            ccsd: None,
            casscf: Some(CasscfHessianRecord {
                root: root(&shared.config),
                weights: budget.heap(roots),
                beta,
                mix: budget.heap(if beta.is_some() { roots } else { 0 }),
                z: None,
                energy: f64::NAN,
                gradient_norm: f64::NAN,
                cp: (0, f64::NAN, f64::NAN),
                nevpt2: None,
            }),
        })
    }

    /// The sum and its checks on the host, then the analysis on gpu0;
    /// beside `[nevpt2]` the NEVPT2 Hessian's.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the analysis's failures, its
    /// eigensolve's `Numerical`.
    fn compute(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        if beside_nevpt2(out) {
            return nevpt2_sum::compute(out, view, held, scratch);
        }
        sum_parts(out, view)?;
        dipole_derivative(out, view);
        let casscf = view.read(CasscfStep);
        let z = view.read_optional(CasscfResponseStep);
        if let Some(record) = out.casscf.as_mut() {
            record.energy = (casscf.energies().get(record.root).copied()).unwrap_or(f64::NAN);
            record.gradient_norm = casscf.gradient_norm();
            record.weights.copy_from_slice(casscf.weights());
            if let Some(z) = z.as_ref().filter(|_| record.beta.is_some()) {
                record.mix.copy_from_slice(z.mix());
            }
            record.z = z.map(|z| z.report());
        }
        analyse(out, view, held, scratch)
    }

    /// The total and its checks from the files, then the analysis as a
    /// run's.
    fn load(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        if beside_nevpt2(out) {
            return nevpt2_sum::load(out, view, held, streams, scratch);
        }
        files::load(out, view, held, streams, scratch)?;
        analyse(out, view, held, scratch)
    }

    fn write(
        out: &HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// Whether `out` is the NEVPT2 Hessian's, beside `[nevpt2]`.
fn beside_nevpt2(out: &HessianOutput) -> bool {
    out.casscf().is_some_and(|c| c.nevpt2.is_some())
}

/// The step after the total and its checks, a run's and a load's alike:
/// the CP record and the harmonic analysis on gpu0, with the intensities
/// where the dipole derivative is formed.
///
/// # Errors
/// The analysis's failures, its eigensolve's `Numerical`.
fn analyse(
    out: &mut HessianOutput,
    view: &View<'_, MainBus, Hessian<Casscf>>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let cp = view.read(CasscfHessianResponseStep);
    let residual = cp.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));
    if let Some(record) = out.casscf.as_mut() {
        record.cp = (cp.products().iter().sum(), residual, cp.rho());
    }
    let lwork = held.gpu(GPU0).syevd_lwork(3 * shared.dims.n_atom)?;
    let (_, _, harmonic) = harmonic_layout(&shared.dims, lwork);
    let _harmonic = scope!(info, "harmonic analysis");
    let vibrations = harmonic.analyse(
        held.gpu(GPU0),
        scratch,
        (&shared.molecule.masses(), &shared.molecule.positions()),
        &out.total,
        &mut out.frequencies,
        Some((&out.derivatives[0], &mut out.intensities)),
        None,
    )?;
    (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
    Ok(())
}

/// The parts' sum into `out`, the parts under `[hessian] terms`, its
/// asymmetry, its symmetrized form and its sum rule: the step's work
/// before the harmonic analysis. The host terms at `DfHessian<Casscf>`'s
/// D, W and W_PQ are [`whole_terms`]', the rest
/// [`fb_mcscf::df_hessian::total`]'s over them, its pieces and
/// `casscf_hessian_response`'s response.
///
/// # Errors
/// `InvalidConfig` with no `[eri]`.
fn sum_parts(out: &mut HessianOutput, view: &View<'_, MainBus, Hessian<Casscf>>) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<Hessian<Casscf>>(shared)?;
    let x = 3 * shared.dims.n_atom;
    let (df, response) = (
        view.read(DfHessian::<Casscf>(PhantomData)),
        view.read(CasscfHessianResponseStep),
    );
    let stage = scope!("one-electron terms");
    #[expect(
        clippy::disallowed_macros,
        reason = "the five host terms, 3 n_atom × 3 n_atom each: the four arrays the integral \
                  functions returned here before, as the DF-RHF Hessian's terms; budgeting them \
                  would move the dry goldens this move keeps"
    )]
    let mut host = vec![0.0; 5 * x * x];
    {
        let mut parts = host.chunks_exact_mut(x * x);
        let terms = std::array::from_fn(|_| parts.next().unwrap_or_default());
        whole_terms(
            (&shared.basis, aux, &shared.molecule),
            shared.host_pool(),
            (df.d(), df.energy_weighted()),
            &[df.w()],
            terms,
        );
    }
    drop(stage);
    let _sum = scope!("sum and symmetrize");
    let mut host = host.chunks_exact(x * x);
    let host = std::array::from_fn(|_| host.next().unwrap_or_default());
    let mut pieces = df.terms().map(|(_, p)| p);
    let pieces = std::array::from_fn(|_| pieces.next().unwrap_or_default());
    let response_terms: Vec<(&str, &[f64])> = response.terms().collect();
    let names = out.names;
    let table = out.terms.as_deref_mut().map(|t| (names, t));
    (out.asymmetry, out.sum_rule) = total(
        x,
        host,
        pieces,
        (response.response(), &response_terms),
        &mut out.total,
        table,
    );
    Ok(())
}

/// The dipole derivative into `out` ([`HessianOutput::dipole_derivative`]):
/// [`fb_mcscf::df_hessian::dipole_derivative`] at `DfHessian<Casscf>`'s
/// D^AO (at a state average the Lagrangian's relaxed D, so with z's part
/// in, with dynamic weights the mix v's), its field connection and
/// `casscf_hessian_response`'s field block.
fn dipole_derivative(out: &mut HessianOutput, view: &View<'_, MainBus, Hessian<Casscf>>) {
    let shared = view.shared();
    let (df, response) = (
        view.read(DfHessian::<Casscf>(PhantomData)),
        view.read(CasscfHessianResponseStep),
    );
    let _dipole = scope!("dipole derivative");
    df_hessian::dipole_derivative(
        (&shared.basis, &shared.molecule),
        shared.host_pool(),
        (df.d(), ORIGIN),
        (df.field_connection(), response.field()),
        &mut out.derivatives[0],
    );
}

/// `hessian.json` and `hessian.npy` (the module doc's "Its files").
impl Entry for Hessian<Casscf> {
    type Options = HessianTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    /// Beside `[nevpt2]`, the NEVPT2 Hessian's steps (`nevpt2::hessian::sum`'s
    /// `requests`).
    fn requests(shared: &Shared) -> Vec<&'static str> {
        nevpt2_sum::requests(shared)
    }

    /// Beside `[nevpt2]`, the NEVPT2 Hessian's record in `hessian.json`.
    fn files(config: &Config, dims: &Dims) -> Vec<File<HessianOutput>> {
        match config.written::<Nevpt2Step>() {
            true => nevpt2_files(dims),
            false => total_files(dims),
        }
    }

    fn lines(out: &HessianOutput, _: &Shared) -> Vec<String> {
        let Some(c) = &out.casscf else {
            return Vec::new();
        };
        let largest = max_abs(&out.total);
        let modes = out.frequencies();
        if let Some(n) = &c.nevpt2 {
            return nevpt2_sum::lines(out, n);
        }
        Vec::from([format!(
            "hessian: root {}: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, \
             sum rule {:.2e} at |g| = {:.1e}; {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid \
             motions' eigenvalues {:.1e} of the largest",
            c.root,
            out.asymmetry,
            out.sum_rule,
            c.gradient_norm,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }
}
