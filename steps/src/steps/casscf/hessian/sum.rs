//! `casscf_hessian` (`docs/casscf_hessian.md`, "Steps"), a host step and
//! gpu0's eigensolve: the host's one-electron, overlap, metric and
//! nuclear terms at `DfHessian<Casscf>`'s D, W and W_PQ, the sum with its
//! device pieces and `casscf_hessian_response`'s response, its asymmetry
//! and symmetrized form, its sum rule, the dipole derivative, and the
//! harmonic analysis with the IR intensities.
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
//! read. A load beside `[hessian] terms` is refused at setup.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::whole_terms;
use fb_mcscf::df_hessian::{self, total};

pub use super::files::CasscfHessianOutput;
use super::files::{DW_TERMS, SA_TERMS, TERMS};
use super::response::CasscfHessianResponseStep;
use super::total::total_files;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::root;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian::{ORIGIN, harmonic_layout};
use crate::steps::hessian_response::DIPOLE;
use crate::steps::{Entry, GPU0, StepKind, aux_basis};

/// The `casscf_hessian` step: a host step and gpu0's eigensolve under its
/// lock (`docs/casscf_hessian.md`, "The state-specific Hessian", "The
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
/// ([`CasscfHessianOutput::dipole_derivative`]), which a load reads, and
/// hands it to the analysis for the IR intensities
/// ([`CasscfHessianOutput::intensities`]). No
/// nuclear gradient is formed, so the frequencies are written whether or
/// not the geometry is stationary.
#[derive(Clone, Copy)]
pub struct CasscfHessianStep;

impl Step<MainBus> for CasscfHessianStep {
    const NAME: &'static str = "casscf_hessian";
    type Output = CasscfHessianOutput;
    type Reads = (
        CasscfStep,
        Option<CasscfResponseStep>,
        DfHessian<Casscf>,
        CasscfHessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfHessianOutput> {
        &bus.casscf_hessian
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
    /// # Errors
    /// `InvalidConfig` for a load beside `[hessian] terms`; syevd's size
    /// query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfHessianOutput> {
        let terms = shared.options::<Hessian<crate::Scf>>().terms;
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
        Ok(CasscfHessianOutput {
            total: budget.heap(x * x),
            terms: terms.then(|| budget.heap(names.len() * x * x)),
            names,
            root: root(&shared.config),
            weights: budget.heap(roots),
            beta,
            mix: budget.heap(if beta.is_some() { roots } else { 0 }),
            z: None,
            frequencies: budget.heap(x),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            energy: f64::NAN,
            gradient_norm: f64::NAN,
            cp: (0, f64::NAN, f64::NAN),
            dipole_derivative: budget.heap(DIPOLE * x),
            intensities: budget.heap(x),
        })
    }

    /// The sum and its checks on the host, then the analysis on gpu0.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the analysis's failures, its
    /// eigensolve's `Numerical`.
    fn compute(
        out: &mut CasscfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        sum_parts(out, view)?;
        dipole_derivative(out, view);
        let casscf = view.read(CasscfStep);
        out.energy = casscf.energies().get(out.root).copied().unwrap_or(f64::NAN);
        out.gradient_norm = casscf.gradient_norm();
        out.weights.copy_from_slice(casscf.weights());
        let z = view.read_optional(CasscfResponseStep);
        if let Some(z) = z.as_ref().filter(|_| out.beta.is_some()) {
            out.mix.copy_from_slice(z.mix());
        }
        out.z = z.map(|z| z.report());
        analyse(out, view, held, scratch)
    }

    /// The total and its checks from the files, then the analysis as a
    /// run's.
    fn load(
        out: &mut CasscfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        analyse(out, view, held, scratch)
    }

    fn write(
        out: &CasscfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The step after the total and its checks, a run's and a load's alike:
/// the CP record and the harmonic analysis on gpu0, with the intensities
/// where the dipole derivative is formed.
///
/// # Errors
/// The analysis's failures, its eigensolve's `Numerical`.
fn analyse(
    out: &mut CasscfHessianOutput,
    view: &View<'_, MainBus, CasscfHessianStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let cp = view.read(CasscfHessianResponseStep);
    let residual = cp.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));
    out.cp = (cp.products().iter().sum(), residual, cp.rho());
    let lwork = held.gpu(GPU0).syevd_lwork(3 * shared.dims.n_atom)?;
    let (_, _, harmonic) = harmonic_layout(&shared.dims, lwork);
    let _harmonic = scope!(info, "harmonic analysis");
    let vibrations = harmonic.analyse(
        held.gpu(GPU0),
        scratch,
        (&shared.molecule.masses(), &shared.molecule.positions()),
        &out.total,
        &mut out.frequencies,
        Some((&out.dipole_derivative[..], &mut out.intensities[..])),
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
fn sum_parts(out: &mut CasscfHessianOutput, view: &View<'_, MainBus, CasscfHessianStep>) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<CasscfHessianStep>(shared)?;
    let x = 3 * shared.dims.n_atom;
    let (df, response) = (
        view.read(DfHessian::<Casscf>(PhantomData)),
        view.read(CasscfHessianResponseStep),
    );
    let stage = scope!("one-electron terms");
    #[allow(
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

/// The dipole derivative into `out` ([`CasscfHessianOutput::dipole_derivative`]):
/// [`fb_mcscf::df_hessian::dipole_derivative`] at `DfHessian<Casscf>`'s
/// D^AO (at a state average the Lagrangian's relaxed D, so with z's part
/// in, with dynamic weights the mix v's), its field connection and
/// `casscf_hessian_response`'s field block.
fn dipole_derivative(out: &mut CasscfHessianOutput, view: &View<'_, MainBus, CasscfHessianStep>) {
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
        &mut out.dipole_derivative,
    );
}

/// `hessian.json` and `hessian.npy` (the module doc's "Its files").
impl Entry for CasscfHessianStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CasscfHessianOutput>> {
        total_files(dims)
    }

    fn lines(out: &CasscfHessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
        let modes = out.frequencies();
        Vec::from([format!(
            "casscf_hessian: root {}: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, \
             sum rule {:.2e} at |g| = {:.1e}; {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid \
             motions' eigenvalues {:.1e} of the largest",
            out.root,
            out.asymmetry,
            out.sum_rule,
            out.gradient_norm,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }
}
