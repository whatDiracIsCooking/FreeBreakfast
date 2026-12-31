//! `Hessian<Casscf>`'s body beside `[nevpt2]` (`docs/nevpt2_hessian.md`,
//! "Steps", "The single-state assembly"; `docs/derivatives.md`, "What a
//! method implements with its own body"): the NEVPT2 Hessian behind
//! `nevpt2_response`, as the gradient is `Gradient<Casscf>`'s. The sum of
//! E_cas's share and every NEVPT2 part, its asymmetry, symmetrized form
//! and sum rule, and the frequencies, the step's `mem_budget`, `compute`
//! and `load` beside `[nevpt2]` ([`mem_budget`]'s page has the spec).

use std::marker::PhantomData;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::whole_terms;
use fb_mcscf::df_hessian::total;

use super::coordinates::{project, projector};
use super::eigenvector::{Nevpt2EigenvectorResponseOutput, Nevpt2EigenvectorResponseStep};
pub use super::files::Nevpt2HessianRecord;
use super::files::{QdRecord, Report, TERMS};
use super::response::Nevpt2HessianResponseStep;
use super::skeleton::Nevpt2HessianSkeletonStep;
use crate::bus::{MainBus, Shared};
use crate::files;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::casscf::hessian::sum::CasscfHessianRecord;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::{DfHessian, DfHessianOutput};
use crate::steps::hessian::harmonic_layout;
use crate::steps::hessian::sum::{Hessian, HessianOutput};
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::response::{Nevpt2ResponseOutput, Nevpt2ResponseStep};
use crate::steps::{GPU0, aux_basis};

/// The view `Hessian<Casscf>`'s body reads through.
type HessianView<'v, 'a> = &'v View<'a, MainBus, Hessian<Casscf>>;

/// `Hessian<Casscf>`'s work beside `[nevpt2]`, `[hessian]`'s target
/// there: a host step and gpu0's eigensolve under its lock, over a
/// one-root `[casscf]`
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
///
/// Its budget: the harmonic analysis's scratch on gpu0 and gpu0's lock;
/// the Hessian, the summed response, the frequencies and, under
/// `[hessian] terms`, the parts on the heap.
///
/// # Errors
/// `InvalidConfig` for a load beside `[hessian] terms`; syevd's size
/// query's failure.
pub(crate) fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianOutput> {
    let options = shared.options::<Hessian<Casscf>>();
    if options.load && options.terms {
        return Err(Error::config(
            "[hessian] load = true: [hessian] terms = true splits parts no file a load reads \
             holds; a load reads the total alone",
        ));
    }
    let x = 3 * shared.dims.n_atom;
    let contraction = shared.options::<Nevpt2Step>().contraction;
    let pc_floor =
        (contraction == crate::Contraction::Pc).then(|| crate::HessianTable::floor(&shared.config));
    let lwork = shared.syevd_lwork(budget, x)?;
    let (device, pinned, _) = harmonic_layout(&shared.dims, lwork);
    budget.scratch(GPU0, Kind::Device, device.bytes());
    budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
    budget.locks([LockId::Gpu(GPU0)]);
    let record = Nevpt2HessianRecord {
        response: budget.heap(x * x),
        contraction,
        energies: (f64::NAN, f64::NAN),
        multipliers: (f64::NAN, f64::NAN, f64::NAN, None),
        max_lambda: f64::NAN,
        report: Report::default(),
        pc_floor,
        qd: None,
    };
    Ok(HessianOutput {
        total: budget.heap(x * x),
        terms: options.terms.then(|| budget.heap(TERMS.len() * x * x)),
        names: &TERMS,
        frequencies: budget.heap(x),
        derivatives: [budget.heap(0), budget.heap(0), budget.heap(0)],
        intensities: budget.heap(0),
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
        casscf: Some(CasscfHessianRecord::beside_nevpt2(shared, budget, record)),
    })
}

/// The sum and its checks on the host, then the analysis on gpu0.
///
/// # Errors
/// `InvalidConfig` with no `[eri]` or a plan without the NEVPT2 Hessian's
/// steps; the analysis's failures, its eigensolve's `Numerical`.
pub(crate) fn compute(
    out: &mut HessianOutput,
    view: HessianView<'_, '_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    sum_parts(out, view)?;
    analyse(out, view, held, scratch)
}

/// The total and its checks from the files, then the analysis as a run's.
///
/// # Errors
/// The load's and the analysis's.
pub(crate) fn load(
    out: &mut HessianOutput,
    view: HessianView<'_, '_>,
    held: &mut Held<'_>,
    streams: &fb_core_gpu::flow::StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    files::load(out, view, held, streams, scratch)?;
    analyse(out, view, held, scratch)
}

/// The parts' sum into `out` (the step's doc), with the reports of the
/// Lagrangian and the response.
///
/// # Errors
/// `InvalidConfig` with no `[eri]`.
fn sum_parts(out: &mut HessianOutput, view: HessianView<'_, '_>) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<Hessian<Casscf>>(shared)?;
    let x = 3 * shared.dims.n_atom;
    let (df, cp) = (
        view.read(DfHessian::<Casscf>(PhantomData)),
        view.read(CasscfHessianResponseStep),
    );
    let (Some(nevpt2), Some(skeleton), Some(lagrangian)) = (
        view.read_optional(Nevpt2HessianResponseStep),
        view.read_optional(Nevpt2HessianSkeletonStep),
        view.read_optional(Nevpt2ResponseStep),
    ) else {
        return Err(Error::config(
            "the hessian step beside [nevpt2]: the plan holds no nevpt2_response, \
             nevpt2_hessian_response or nevpt2_hessian_skeleton",
        ));
    };
    let Some(record) = out.casscf.as_mut().and_then(|c| c.nevpt2.as_mut()) else {
        return Err(Error::config(
            "the hessian step beside [nevpt2]: no NEVPT2 record",
        ));
    };
    let term_ii = view.read_optional(Nevpt2EigenvectorResponseStep);
    let mut host = one_electron_terms(shared, aux, &df, x);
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
    for (i, r) in record.response.iter_mut().enumerate() {
        *r = named.iter().map(|(_, p)| p[i]).sum();
    }
    let table = out.terms.as_deref_mut().map(|t| (&TERMS[..], t));
    (out.asymmetry, out.sum_rule) = total(
        x,
        host,
        pieces,
        (&record.response, &named),
        &mut out.total,
        table,
    );
    let casscf = view.read(CasscfStep);
    record.energies = (casscf.energy(), lagrangian.correlation_energy(0));
    let (max_zc, gap) = lagrangian.inactive(0);
    record.multipliers = (max_zc, gap, lagrangian.residual(0).0, lagrangian.rho());
    let (o, c, t) = cp.lambda();
    record.max_lambda = max_column(o, c, t, shared.dims.n_atom);
    record.report = nevpt2.report();
    let beta = shared.options::<CasscfStep>().dynamic_weights_beta;
    let dynamic = beta.map(|b| (b, casscf.weights()));
    record.qd = (term_ii.as_deref()).and_then(|t| qd_record(t, &lagrangian, dynamic, &out.total));
    Ok(())
}

/// The five host terms, `3 n_atom × 3 n_atom` each, as
/// `Hessian<Casscf>`'s, at `df`'s densities.
fn one_electron_terms(shared: &Shared, aux: &BasisSet, df: &DfHessianOutput, x: usize) -> Vec<f64> {
    let _stage = scope!("one-electron terms");
    #[expect(
        clippy::disallowed_macros,
        reason = "the five host terms, 3 n_atom × 3 n_atom each, as Hessian<Casscf>'s"
    )]
    let mut host = vec![0.0; 5 * x * x];
    let mut parts = host.chunks_exact_mut(x * x);
    let terms = std::array::from_fn(|_| parts.next().unwrap_or_default());
    whole_terms(
        (&shared.basis, aux, &shared.molecule),
        shared.host_pool(),
        (df.d(), df.energy_weighted()),
        &[df.w()],
        terms,
    );
    host
}

/// A QD state's record from term (ii)'s spectrum `t` and the
/// `lagrangian`'s state, beside the sum `total`; `dynamic` is dynamic
/// weights' β and the averaged weights. None at one root.
fn qd_record(
    t: &Nevpt2EigenvectorResponseOutput,
    lagrangian: &Nevpt2ResponseOutput,
    dynamic: Option<(f64, &[f64])>,
    total: &[f64],
) -> Option<QdRecord> {
    let (state, eigenvalues, [max_zeta, _, _]) = lagrangian.state(0)?;
    let (_, vectors) = t.spectrum();
    let n = eigenvalues.len();
    let r = &vectors[state * n..(state + 1) * n];
    Some(QdRecord {
        state,
        w: (0..n * n).map(|ij| r[ij / n] * r[ij % n]).collect(),
        // ρ = diag W: the Lagrangian's mix is v = ρ + q + u at
        // dynamic weights.
        rho: (0..n).map(|i| r[i] * r[i]).collect(),
        dynamic: dynamic.map(|(b, w)| (b, w.to_vec(), lagrangian.mix(0).to_vec())),
        eigenvalues: eigenvalues.to_vec(),
        max_zeta,
        term_ii_share: max_abs(t.term()) / max_abs(total),
        gaps: lagrangian.gaps().unwrap_or_default(),
    })
}

/// The largest of the first `3 n_atom` CP columns' norms, each column
/// its λ_o, λ_c and Θ rows; the stacks' columns past them are the
/// field's (`stack_columns`).
fn max_column(o: &[f64], c: &[f64], t: &[f64], n_atom: usize) -> f64 {
    let n = fb_mcscf::df_hessian::stack_columns(n_atom);
    let column = |v: &'_ [f64], j: usize| {
        let len = v.len() / n;
        v[j * len..(j + 1) * len].iter().map(|e| e * e).sum::<f64>()
    };
    (0..3 * n_atom)
        .map(|j| (column(o, j) + column(c, j) + column(t, j)).sqrt())
        .fold(0.0, f64::max)
}

/// The harmonic analysis on gpu0, a run's and a load's alike.
///
/// # Errors
/// The analysis's failures, its eigensolve's `Numerical`.
fn analyse(
    out: &mut HessianOutput,
    view: HessianView<'_, '_>,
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

/// The NEVPT2 Hessian's steps `Hessian<Casscf>` requests beside
/// `[nevpt2]`, and a QD state's term (ii), `nevpt2_eigenvector_response`'s;
/// none beside `[casscf]` alone.
pub(crate) fn requests(shared: &Shared) -> Vec<&'static str> {
    if !shared.config.written::<Nevpt2Step>() {
        return Vec::new();
    }
    let qd = shared.options::<Nevpt2Step>().quasi_degenerate;
    let mut steps = Vec::from([
        Nevpt2ResponseStep::NAME,
        Nevpt2HessianResponseStep::NAME,
        Nevpt2HessianSkeletonStep::NAME,
    ]);
    steps.extend(qd.then_some(Nevpt2EigenvectorResponseStep::NAME));
    steps
}

/// The step's line beside `[nevpt2]`, its record `n`'s contraction.
pub(crate) fn lines(out: &HessianOutput, n: &Nevpt2HessianRecord) -> Vec<String> {
    let largest = max_abs(&out.total);
    let modes = out.frequencies();
    Vec::from([format!(
        "hessian: {:?}: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, sum rule \
         {:.2e}; {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid motions' eigenvalues {:.1e} of \
         the largest",
        n.contraction,
        out.asymmetry,
        out.sum_rule,
        modes.len(),
        modes.first().copied().unwrap_or(0.0),
        modes.last().copied().unwrap_or(0.0),
        out.projected
    )])
}
