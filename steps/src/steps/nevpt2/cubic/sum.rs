//! `Cubic<Casscf>`'s body beside `[nevpt2]` (`docs/nevpt2_cubic.md`,
//! "Steps", "One root, assembled", "The residuals"; `docs/derivatives.md`,
//! "What a method implements with its own body"): the NEVPT2 cubic behind
//! `nevpt2_response`, as the Hessian is `Hessian<Casscf>`'s. The sum of
//! `df_cubic`'s k = 3, `nevpt2_cubic_skeleton`'s and
//! `nevpt2_cubic_response`'s parts, at a QD state eq. qd3's terms past
//! term (i) with them, its asymmetry, symmetrized form
//! and sum rule, and the normal-mode constants at the `hessian` step's
//! harmonic analysis, the step's `mem_budget` and `compute` beside
//! `[nevpt2]` ([`compute`]'s page has the spec).

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Demands, Held, Step, View};
use fb_core_gpu::scope;
use fb_mrpt::nevpt2::cubic::eigenvalue::{EigenvalueThird, eigenvalue_third};
use fb_mrpt::nevpt2::cubic::response::project;
use fb_recipes::harmonic::cubic::{sum_rule, symmetrize};
use serde_json::{Map, Value, json};

use super::response::{Nevpt2CubicResponseOutput, Nevpt2CubicResponseStep};
use super::skeleton::{Nevpt2CubicSkeletonOutput, Nevpt2CubicSkeletonStep};
use super::terms::{QD_DYNAMIC_TERMS, QD_TERMS, TERMS};
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::roots::CasscfCubicRootsStep;
use crate::steps::casscf::cubic::sum::A_INVERSE_NORM;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::cubic::{Cubic, CubicOutput, budgeted, modes};
use crate::steps::densities::Casscf;
use crate::steps::df_cubic::DfCubic;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::hessian::coordinates::projector;
use crate::steps::nevpt2::hessian::eigenvector::{Nevpt2EigenvectorResponseStep, PairRequest};
use crate::steps::nevpt2::hessian::files::Nevpt2HessianRecord;
use crate::steps::nevpt2::hessian::response::{Nevpt2HessianRequest, Nevpt2HessianResponseStep};
use crate::steps::nevpt2::options::Contraction;
use crate::steps::nevpt2::response::derivative_state;

/// The view `Cubic<Casscf>`'s body reads through.
type CubicView<'v, 'a> = &'v View<'a, MainBus, Cubic<Casscf>>;

/// `Cubic<Casscf>`'s budget beside `[nevpt2]`: `Cubic<Scf>`'s at root 0
/// or the QD state, under `[cubic] terms` [`TERMS`]', [`QD_TERMS`]' or
/// [`QD_DYNAMIC_TERMS`]' arrays.
///
/// # Errors
/// `Cubic<Scf>`'s.
pub(crate) fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CubicOutput> {
    let casscf = shared.options::<CasscfStep>();
    let names: &[_] = match (casscf.nroots, casscf.dynamic_weights_beta) {
        (1, _) => &TERMS,
        (_, None) => &QD_TERMS,
        (_, Some(_)) => &QD_DYNAMIC_TERMS,
    };
    let root = derivative_state(&shared.config);
    budgeted(shared, budget, (None, Some(root)), names)
}

/// `Cubic<Casscf>`'s work beside `[nevpt2]`, over a one-root `[casscf]`
/// under SC or PC: on the host
///
/// ```text
/// E_ABC = e3 + skeleton + cas + z_terms + skeleton_second + rotation + product
///       + koo_rows + multiplier_z + multiplier_zc
/// ```
///
/// and of QD state P of a state average, SC's or PC's, [`QD_TERMS`]' sum, at
/// dynamic weights [`QD_DYNAMIC_TERMS`]': term (i) at W^P, `e3` at ρ's, or
/// the mix v's, relaxed density and the response's twelve parts, and
/// `term_eigen` ([`eigen`]).
///
/// `e3` `DfCubic<Casscf>`'s, `skeleton` `nevpt2_cubic_skeleton`'s, each
/// taken into the coordinates' span on every index where `[hessian]
/// coordinates` gives fewer rows than Cartesians, Π = QᵀQ, the rest
/// `nevpt2_cubic_response`'s parts, projected there already; each
/// `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³. The
/// sum's asymmetry, its symmetrized form and its sum rule; "The
/// residuals"' τ and S, and `hessian.json`'s NEVPT2 keys, SC's or PC's,
/// with `max_zc_response`; then the normal-mode constants on gpu0 at the
/// `hessian` step's (the NEVPT2 Hessian's) analysis.
///
/// # Errors
/// `InvalidConfig` with a plan without the NEVPT2 cubic's steps; the
/// analysis's failures, its eigensolve's `Numerical`.
pub(crate) fn compute(
    out: &mut CubicOutput,
    view: CubicView<'_, '_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    {
        let _sum = scope!("sum and symmetrize");
        sum(out, view)?;
    }
    let _modes = scope!(info, "normal modes");
    let hessian = view.read(Hessian::<Casscf>(PhantomData));
    modes(out, view.shared(), hessian.total(), held, scratch)
}

/// Eq. qd3's terms past term (i) of the run's QD state and its mixing
/// rates ([`eigenvalue_third`]), Cartesian, from
/// `nevpt2_eigenvector_response`'s every pair's h^A and every state's
/// gradient and `nevpt2_hessian_response`'s h^AB_PQ; none at one root.
///
/// # Errors
/// `InvalidConfig` where a step keeps no pairs; [`eigenvalue_third`]'s.
fn eigen(view: CubicView<'_, '_>) -> Result<Option<EigenvalueThird>> {
    let Some(eigenvector) = view.read_optional(Nevpt2EigenvectorResponseStep) else {
        return Ok(None);
    };
    let missing = || {
        Error::config("the cubic step at a QD state: the plan keeps no pair's h^AB_PQ or gradient")
    };
    let response = (view.read_optional(Nevpt2HessianResponseStep)).ok_or_else(missing)?;
    let second = response.couplings().ok_or_else(missing)?;
    let (energies, _) = eigenvector.spectrum();
    let (pairs, gradients) = (eigenvector.couplings(), eigenvector.gradients());
    if gradients.is_empty() {
        return Err(missing());
    }
    let (m, x) = (energies.len(), 3 * view.shared().dims.n_atom);
    let state = derivative_state(&view.shared().config);
    // The pair's row, P < Q in row order.
    let row = |p: usize, q: usize| {
        let (p, q) = (p.min(q), p.max(q));
        p * (2 * m - p - 1) / 2 + q - p - 1
    };
    let first: Vec<f64> = (0..m * m * x)
        .map(|i| {
            let (q, r, a) = (i % m, i / m % m, i / (m * m));
            match q == r {
                true => gradients[q * x + a],
                false => pairs[row(q, r) * x + a],
            }
        })
        .collect();
    let second: Vec<f64> = (0..m)
        .flat_map(|q| {
            let block = (q != state).then(|| &second[row(state, q) * x * x..][..x * x]);
            (0..x * x).map(move |i| block.map_or(0.0, |b| b[i]))
        })
        .collect();
    eigenvalue_third(energies, (&first, &second), state).map(Some)
}

/// The terms' sum into `out` (the [`compute`] doc's), its checks and
/// records.
///
/// # Errors
/// `InvalidConfig` with a plan without the NEVPT2 cubic's steps.
fn sum(out: &mut CubicOutput, view: CubicView<'_, '_>) -> Status {
    let (Some(skeleton), Some(response)) = (
        view.read_optional(Nevpt2CubicSkeletonStep),
        view.read_optional(Nevpt2CubicResponseStep),
    ) else {
        return Err(Error::config(
            "the cubic step beside [nevpt2]: the plan holds no nevpt2_cubic_skeleton or \
             nevpt2_cubic_response",
        ));
    };
    let eigenvalue = total(out, view, &skeleton, &response)?;
    let hessian = view.read(Hessian::<Casscf>(PhantomData));
    let Some(n) = hessian.casscf().and_then(|c| c.nevpt2.as_ref()) else {
        return Err(Error::config(
            "the cubic step beside [nevpt2]: the hessian step holds no NEVPT2 record",
        ));
    };
    out.residuals = Some(residuals(view, &response, n, &out.total));
    out.nevpt2 = Some(records(n, &response, eigenvalue.as_ref()));
    Ok(())
}

/// The terms into `out`'s total and groups, projected where the
/// coordinates are, then its asymmetry, symmetrized form and sum rule;
/// the eigenvalue's terms at a QD state.
///
/// # Errors
/// [`eigen`]'s.
fn total(
    out: &mut CubicOutput,
    view: CubicView<'_, '_>,
    skeleton: &Nevpt2CubicSkeletonOutput,
    response: &Nevpt2CubicResponseOutput,
) -> Result<Option<EigenvalueThird>> {
    let shared = view.shared();
    let x = 3 * shared.dims.n_atom;
    let x3 = x.pow(3);
    let k3 = view.read(DfCubic::<Casscf>(PhantomData));
    let pi = projector(shared);
    #[expect(
        clippy::disallowed_macros,
        reason = "k = 3's two groups and the projection's next, (3 n_atom)³ each on the host"
    )]
    let mut own = vec![0.0; 3 * x3];
    let (cartesian, next) = own.split_at_mut(2 * x3);
    let mut eigenvalue = eigen(view)?;
    if let (Some(e), Some(pi)) = (&mut eigenvalue, &pi) {
        project(&mut e.terms, pi, x, next);
    }
    for (slab, group) in cartesian
        .chunks_exact_mut(x3)
        .zip([k3.k3(), skeleton.skeleton()])
    {
        slab.copy_from_slice(group);
        if let Some(pi) = &pi {
            project(slab, pi, x, next);
        }
    }
    let terms: Vec<&[f64]> = (cartesian.chunks_exact(x3))
        .chain(response.parts().map(|(_, t)| t))
        .chain(eigenvalue.iter().map(|e| &e.terms[..]))
        .collect();
    for (i, v) in out.total.iter_mut().enumerate() {
        *v = terms.iter().map(|t| t[i]).sum();
    }
    if let Some(slabs) = out.groups.as_deref_mut() {
        for (slab, term) in slabs.chunks_exact_mut(x3).zip(&terms) {
            slab.copy_from_slice(term);
        }
    }
    out.asymmetry = symmetrize(&mut out.total, x);
    out.sum_rule = sum_rule(&out.total, x);
    Ok(eigenvalue)
}

/// "The residuals"' τ, the largest of the solves', and estimate S of what
/// they and the converged point leave in `total`, `n` the Hessian's record:
/// the first-order solves through the second-order responses, on the
/// Hessian's scale, and the CASSCF's ‖g‖, at dynamic weights with the held
/// weights' residual, and the Z-vector's residual, which stay on every
/// derivative, through the third-order ones, on `total`'s.
fn residuals(
    view: CubicView<'_, '_>,
    response: &Nevpt2CubicResponseOutput,
    n: &Nevpt2HessianRecord,
    total: &[f64],
) -> [f64; 2] {
    let (_, _, point, rho) = n.multipliers;
    let hessian = view.read(Hessian::<Casscf>(PhantomData));
    let cp = max_abs(view.read(CasscfHessianResponseStep).residuals());
    let tau = cp.max(max_abs(response.residuals().0)).max(point);
    let g = view.read(CasscfStep).gradient_norm() + response.weights_residual();
    // 1/ρ is under ‖A⁻¹‖: the worked value stays its floor.
    let inverse = rho.map_or(A_INVERSE_NORM, |r| A_INVERSE_NORM.max(1.0 / r));
    let first = 3.0 * (tau + g) * max_abs(hessian.total());
    let third = (point + g) * max_abs(total);
    [tau, inverse * (2.0 + response.z_norm()) * (first + third)]
}

/// `cubic.json`'s `nevpt2` record: the Hessian's keys, the response's
/// scalars, a QD state's and the contraction's own.
fn records(
    n: &Nevpt2HessianRecord,
    response: &Nevpt2CubicResponseOutput,
    eigenvalue: Option<&EigenvalueThird>,
) -> Map<String, Value> {
    let (max_zc, gap, ..) = n.multipliers;
    let mut keys = Map::new();
    for (key, value) in [
        ("contraction", json!(n.contraction)),
        ("e_casscf", json!(n.energies.0)),
        ("e_corr", json!(n.energies.1)),
        ("max_zc", json!(max_zc)),
        ("min_inactive_gap", json!(gap)),
        ("max_zc_response", json!(response.max_zc())),
    ] {
        keys.insert(key.to_owned(), value);
    }
    let r = &n.report;
    if let (Some(qd), Some(e)) = (&n.qd, eigenvalue) {
        for (key, value) in [
            ("state", json!(qd.state)),
            ("w", json!(qd.w)),
            ("rho", json!(qd.rho)),
            ("eigenvalues", json!(qd.eigenvalues)),
            ("gaps", json!(qd.gaps)),
            ("max_theta", json!(r.max_theta)),
            ("phi", json!(e.phi)),
            ("chi", json!(e.chi)),
        ] {
            keys.insert(key.to_owned(), value);
        }
        for (key, value) in [
            ("max_theta_response", response.max_theta()),
            ("max_zeta_response", response.max_zeta()),
            ("max_mu_response", response.max_mu()),
        ] {
            if let Some(value) = value {
                keys.insert(key.to_owned(), json!(value));
            }
        }
    }
    if let Some((beta, weights, mix)) = n.qd.as_ref().and_then(|qd| qd.dynamic.as_ref()) {
        keys.insert("dynamic_weights_beta".to_owned(), json!(beta));
        keys.insert("weights".to_owned(), json!(weights));
        keys.insert("mix".to_owned(), json!(mix));
    }
    let own = match n.contraction {
        Contraction::Sc => [
            ("defect", json!(r.defect)),
            ("pairs", json!(r.pairs)),
            ("mix_step", json!(r.mix_step)),
        ]
        .to_vec(),
        Contraction::Pc => [
            ("pc_floor", json!(n.pc_floor)),
            ("kept", json!(r.kept)),
            ("lift_step", json!(r.lift_step)),
            ("degenerate_pairs", json!(r.degenerate_pairs)),
            ("degenerate_clusters", json!(r.degenerate_clusters)),
            ("rotation_shift", json!(r.rotation_shift)),
        ]
        .to_vec(),
    };
    // PC's a ket, at a QD state alone.
    let kets = [
        ("ket_kept", r.ket_kept.as_ref().map(|k| json!(k))),
        ("ket_lift_step", r.ket_lift_step.as_ref().map(|t| json!(t))),
    ];
    let kets = kets.into_iter().filter_map(|(key, v)| Some((key, v?)));
    for (key, value) in own.into_iter().chain(kets) {
        keys.insert(key.to_owned(), value);
    }
    keys
}

/// What `Cubic<Casscf>` asks at a QD state: every pair's h^A with each
/// state's gradient of `nevpt2_eigenvector_response`, and each pair's
/// h^AB_PQ of `nevpt2_hessian_response`; nothing at one root or beside
/// `[casscf]` alone.
pub(crate) fn demands(shared: &Shared, on: &mut Demands<'_, MainBus, Cubic<Casscf>>) {
    let roots = shared.options::<CasscfStep>().nroots;
    if roots == 1 || !shared.config.written::<Nevpt2Step>() {
        return;
    }
    let pairs = PairRequest {
        every_pair: true,
        coupling_pairs: true,
    };
    on.request(Some(Nevpt2EigenvectorResponseStep), pairs);
    let hessian = Nevpt2HessianRequest {
        kept_tangents: false,
        coupling_pairs: true,
    };
    on.request(Some(Nevpt2HessianResponseStep), hessian);
}

/// The NEVPT2 cubic's steps `Cubic<Casscf>` requests beside `[nevpt2]`,
/// at dynamic weights `casscf_cubic_roots` among them, each root's scalars
/// at the Lagrangian's z; none beside `[casscf]` alone.
pub(crate) fn cubic_steps(shared: &Shared) -> Vec<&'static str> {
    if !shared.config.written::<Nevpt2Step>() {
        return Vec::new();
    }
    let casscf = shared.options::<CasscfStep>();
    let dynamic = casscf.nroots > 1 && casscf.dynamic_weights_beta.is_some();
    let mut steps = Vec::new();
    steps.extend(dynamic.then_some(<CasscfCubicRootsStep as Step<MainBus>>::NAME));
    steps.extend([Nevpt2CubicSkeletonStep::NAME, Nevpt2CubicResponseStep::NAME]);
    steps
}
