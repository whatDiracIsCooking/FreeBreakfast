//! `nevpt2_hessian` (`docs/nevpt2_hessian.md`, "Steps", "The
//! single-state assembly"), a host step and gpu0's eigensolve: the sum of
//! E_cas's share and every NEVPT2 part, its asymmetry, symmetrized form
//! and sum rule, and the frequencies. The step's spec is on
//! [`Nevpt2HessianStep`]'s page.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::whole_terms;
use fb_mcscf::df_hessian::total;

use super::coordinates::{project, projector};
use super::eigenvector::Nevpt2EigenvectorResponseStep;
pub use super::files::Nevpt2HessianOutput;
use super::files::{QdRecord, Report, TERMS, total_files};
use super::response::Nevpt2HessianResponseStep;
use super::skeleton::Nevpt2HessianSkeletonStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian::harmonic_layout;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, StepKind, aux_basis};

/// The `nevpt2_hessian` step, `[hessian]`'s target beside `[nevpt2]`: a
/// host step and gpu0's eigensolve under its lock, over a one-root
/// `[casscf]`
///
/// ```text
/// d²E/dx dy = E_xy + E_xλ λ^y + z_lxy + z_lx + z_third + skeleton + hvp
///           + rotation_tau + rotation_kappa + koo_rows + degenerate
/// ```
///
/// and of QD state P of a state average (`docs/nevpt2_hessian.md`, "The
/// QD Hessian"), term (i) at W = R_P R_Pᵀ plus term (ii),
///
/// ```text
/// d²E_P/dx dy = E_xy + cp + root_hessian + z_lx + z_third + zeta + skeleton
///             + hvp + rotation_tau + rotation_kappa + koo_rows + term_ii
/// ```
///
/// E_xy there E_ρ's at the Lagrangian, the Z terms' L_AB folded in, `cp`
/// and `root_hessian` E_ρ's two response places and `zeta` ζ's three
/// shares, `nevpt2_hessian_response`'s, and term (ii)
/// `nevpt2_eigenvector_response`'s.
///
/// E_xy from `DfHessian<Casscf>`'s device pieces and, on the host pool,
/// its one-electron, overlap, metric and nuclear terms; E_xλ λ^y
/// `casscf_hessian_response`'s; the Z terms, the product, the rotation
/// terms, the κ_oo rows and PC's degenerate pairs'
/// `nevpt2_hessian_response`'s; the skeleton
/// `nevpt2_hessian_skeleton`'s; each `3 n_atom × 3 n_atom` at
/// `x 3 n_atom + y`, hartree/bohr², by
/// [`total`](fb_mcscf::df_hessian::total): their sum, its asymmetry
/// `max |H − Hᵀ|`, its symmetrized form, its sum rule
/// `max |Σ_A H[3 A + k][y]|`; then the harmonic analysis on gpu0, with no
/// intensities (the dipole derivative is out of scope).
#[derive(Clone, Copy)]
pub struct Nevpt2HessianStep;

impl Step<MainBus> for Nevpt2HessianStep {
    const NAME: &'static str = "nevpt2_hessian";
    type Output = Nevpt2HessianOutput;
    type Reads = (
        CasscfStep,
        DfHessian<Casscf>,
        CasscfHessianResponseStep,
        Nevpt2ResponseStep,
        Nevpt2HessianResponseStep,
        Nevpt2HessianSkeletonStep,
        Option<Nevpt2EigenvectorResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2HessianOutput> {
        &bus.nevpt2_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 and gpu0's lock; the
    /// Hessian, the summed response, the frequencies and, under `[hessian]
    /// terms`, the parts on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[hessian] terms`; syevd's size
    /// query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2HessianOutput> {
        let terms = shared.options::<Hessian<crate::Scf>>().terms;
        if shared.options::<Self>().load && terms {
            return Err(Error::config(format!(
                "[{}] load = true: [hessian] terms = true splits parts no file a load reads \
                 holds; a load reads the total alone",
                Self::TABLE
            )));
        }
        let x = 3 * shared.dims.n_atom;
        let contraction = shared.options::<Nevpt2Step>().contraction;
        let pc_floor = (contraction == crate::Contraction::Pc)
            .then(|| crate::HessianTable::floor(&shared.config));
        let lwork = shared.syevd_lwork(budget, x)?;
        let (device, pinned, _) = harmonic_layout(&shared.dims, lwork);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(Nevpt2HessianOutput {
            total: budget.heap(x * x),
            response: budget.heap(x * x),
            terms: terms.then(|| budget.heap(TERMS.len() * x * x)),
            contraction,
            frequencies: budget.heap(x),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            energies: (f64::NAN, f64::NAN),
            multipliers: (f64::NAN, f64::NAN, f64::NAN),
            report: Report::default(),
            pc_floor,
            qd: None,
        })
    }

    /// The sum and its checks on the host, then the analysis on gpu0.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the analysis's failures, its
    /// eigensolve's `Numerical`.
    fn compute(
        out: &mut Nevpt2HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        sum_parts(out, view)?;
        analyse(out, view, held, scratch)
    }

    /// The total and its checks from the files, then the analysis as a
    /// run's.
    fn load(
        out: &mut Nevpt2HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        analyse(out, view, held, scratch)
    }

    fn write(
        out: &Nevpt2HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The parts' sum into `out` (the step's doc), with the reports of the
/// Lagrangian and the response.
///
/// # Errors
/// `InvalidConfig` with no `[eri]`.
fn sum_parts(out: &mut Nevpt2HessianOutput, view: &View<'_, MainBus, Nevpt2HessianStep>) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<Nevpt2HessianStep>(shared)?;
    let x = 3 * shared.dims.n_atom;
    let (df, cp) = (
        view.read(DfHessian::<Casscf>(PhantomData)),
        view.read(CasscfHessianResponseStep),
    );
    let (nevpt2, skeleton) = (
        view.read(Nevpt2HessianResponseStep),
        view.read(Nevpt2HessianSkeletonStep),
    );
    let lagrangian = view.read(Nevpt2ResponseStep);
    let term_ii = view.read_optional(Nevpt2EigenvectorResponseStep);
    let stage = scope!("one-electron terms");
    #[allow(
        clippy::disallowed_macros,
        reason = "the five host terms, 3 n_atom × 3 n_atom each, as Hessian<Casscf>'s"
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
    // Fewer coordinates than Cartesians: every Cartesian part into the
    // rows' span, Π P Π (the parent module's "The coordinates"); the
    // response's parts along the coordinates are there already.
    let pi = projector(shared);
    let projected = |p: &[f64]| -> Vec<f64> {
        let mut p = p.to_vec();
        if let Some(pi) = &pi {
            project(pi, &mut p);
        }
        p
    };
    if let Some(pi) = &pi {
        host.chunks_exact_mut(x * x).for_each(|p| project(pi, p));
    }
    let mut host = host.chunks_exact(x * x);
    let host = std::array::from_fn(|_| host.next().unwrap_or_default());
    let pieces: Vec<Vec<f64>> = df.terms().map(|(_, p)| projected(p)).collect();
    let mut pieces = pieces.iter().map(Vec::as_slice);
    let pieces = std::array::from_fn(|_| pieces.next().unwrap_or_default());
    // At a QD state `cp` is E_ρ's L_Ax, `nevpt2_hessian_response`'s:
    // `casscf_hessian_response` solves the CP columns alone there.
    let qd = term_ii.is_some();
    let named: Vec<(&str, Vec<f64>)> = (!qd)
        .then(|| ("cp", cp.response()))
        .into_iter()
        .chain(nevpt2.parts().filter(|(name, _)| qd || *name != "cp"))
        .chain(std::iter::once(("skeleton", skeleton.skeleton())))
        .chain(term_ii.as_ref().map(|t| ("term_ii", t.term())))
        .map(|(name, p)| (name, projected(p)))
        .collect();
    let named: Vec<(&str, &[f64])> = named.iter().map(|(n, p)| (*n, p.as_slice())).collect();
    for (i, r) in out.response.iter_mut().enumerate() {
        *r = named.iter().map(|(_, p)| p[i]).sum();
    }
    let table = out.terms.as_deref_mut().map(|t| (&TERMS[..], t));
    (out.asymmetry, out.sum_rule) = total(
        x,
        host,
        pieces,
        (&out.response, &named),
        &mut out.total,
        table,
    );
    let casscf = view.read(CasscfStep);
    out.energies = (casscf.energy(), lagrangian.correlation_energy());
    let (max_zc, gap) = lagrangian.inactive();
    out.multipliers = (max_zc, gap, lagrangian.residual().0);
    out.report = nevpt2.report();
    out.qd = match (term_ii.as_deref(), lagrangian.state()) {
        (Some(t), Some((state, eigenvalues, [max_zeta, _, _]))) => {
            let (_, vectors) = t.spectrum();
            let n = eigenvalues.len();
            let r = &vectors[state * n..(state + 1) * n];
            let largest = |v: &[f64]| v.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
            let beta = shared.options::<crate::CasscfStep>().dynamic_weights_beta;
            Some(QdRecord {
                state,
                w: (0..n * n).map(|ij| r[ij / n] * r[ij % n]).collect(),
                // ρ = diag W: the Lagrangian's mix is v = ρ + q + u at
                // dynamic weights.
                rho: (0..n).map(|i| r[i] * r[i]).collect(),
                dynamic: beta.map(|b| (b, casscf.weights().to_vec(), lagrangian.mix().to_vec())),
                eigenvalues: eigenvalues.to_vec(),
                max_zeta,
                term_ii_share: largest(t.term()) / largest(&out.total),
                gaps: lagrangian.gaps().unwrap_or_default(),
            })
        }
        _ => None,
    };
    Ok(())
}

/// The harmonic analysis on gpu0, a run's and a load's alike.
///
/// # Errors
/// The analysis's failures, its eigensolve's `Numerical`.
fn analyse(
    out: &mut Nevpt2HessianOutput,
    view: &View<'_, MainBus, Nevpt2HessianStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let lwork = held.gpu(GPU0).syevd_lwork(3 * shared.dims.n_atom)?;
    let (_, _, harmonic) = harmonic_layout(&shared.dims, lwork);
    let _harmonic = scope!(info, "harmonic analysis");
    let vibrations = harmonic.analyse(
        held.gpu(GPU0),
        scratch,
        (&shared.molecule.masses(), &shared.molecule.positions()),
        &out.total,
        &mut out.frequencies,
        None,
        None,
    )?;
    (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
    Ok(())
}

/// `hessian.json` and `hessian.npy` (the parent module's "Its files").
impl Entry for Nevpt2HessianStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Property;

    /// A QD state's term (ii), `nevpt2_eigenvector_response`'s.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        let qd = shared.options::<Nevpt2Step>().quasi_degenerate;
        Vec::from_iter(qd.then_some(Nevpt2EigenvectorResponseStep::NAME))
    }

    fn files(_: &Config, dims: &Dims) -> Vec<File<Nevpt2HessianOutput>> {
        total_files(dims)
    }

    fn lines(out: &Nevpt2HessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
        let modes = out.frequencies();
        Vec::from([format!(
            "nevpt2_hessian: {:?}: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, \
             sum rule {:.2e}; {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid motions' \
             eigenvalues {:.1e} of the largest",
            out.contraction,
            out.asymmetry,
            out.sum_rule,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }
}
