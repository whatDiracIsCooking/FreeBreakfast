//! `DfHessian<Casscf>`'s body, its step's `compute`: its inputs read from
//! the bus, its scratch carved once by [`BodySpans`](fb_mcscf::df_hessian::BodySpans)
//! and its host first derivatives from `hessian_shell`'s store, around
//! [`BodyTenants::run`], as often as the coupling pairs ask; beside a QD
//! `[nevpt2]` its weights, multipliers and ζ `nevpt2_response`'s, and
//! with dynamic weights its mix v, the walk one-hot on every root.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Step, View};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_mcscf::df_hessian::{
    BodyInputs, BodyOut, BodyTenants, FirstDerivatives, HessianStacks, ResponseZ, ZetaOut,
};
use fb_mcscf::zvector::rotating_pairs;

use super::beside_qd;
use super::dynamic;
use super::tenants::{body_spans, core_first, first_derivatives, layout_weights};
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::{root, space_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian::df::{DfHessian, DfHessianOutput};
use crate::steps::hessian_shell::{HessianShellOutput, HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{GPU0, aux_basis};

/// The host's first derivatives from `hessian_shell`'s store, or built
/// past its host cap (`charges` given), as the body reads them.
struct FromStore<'a> {
    shared: &'a Shared,
    aux: &'a BasisSet,
    store: &'a HessianShellOutput,
    charges: Option<Vec<PointCharge>>,
}

impl FirstDerivatives for FromStore<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        first_derivatives(self.shared, self.aux, self.store, (m1, s_x));
    }

    fn core(&self, atoms: &Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let at = (self.store, self.charges.as_deref());
        core_first(self.shared, at, atoms, (hx, vx));
    }
}

/// ζ a pair r < s in row order, from `nevpt2_response`'s pair matrix,
/// ζ_sr at `r + n s` ([`fb_mcscf::zeta_terms`]' layout).
pub(super) fn zeta_of(pairs: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|r| (r + 1..n).map(move |s| r + n * s))
        .map(|at| pairs[at])
        .collect()
}

/// The step's `compute` (its doc): the body's tenants carved once, then
/// [`pass`] at the bus's own inputs, root I's (or a QD state's ρ) with
/// `casscf_response`'s or `nevpt2_response`'s z and ζ, after the coupling
/// pairs' passes where they are asked for.
pub(super) fn compute(
    out: &mut DfHessianOutput,
    view: &View<'_, MainBus, DfHessian<Casscf>>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let (space, sets) = space_of(shared)?;
    let (laid, dynamic) = layout_weights(shared)?;
    let spans = body_spans(shared, (&space, &sets), out.atoms, (&laid, dynamic))?;
    let tenants = &mut spans.carve(scratch, held, &sets)?;
    super::coupling::run(out, view, held, tenants)?;
    set_one_hot(out, view)?;
    let qd = !out.zeta[0].is_empty();
    // Beside a QD [nevpt2] the Lagrangian's (Z, z, Θ) and ζ, at ρ.
    let lagrangian = view.read_optional(Nevpt2ResponseStep).filter(|_| qd);
    let response = view.read_optional(CasscfResponseStep);
    let r = out.one_hot.len();
    let z = match (&lagrangian, &response) {
        (Some(l), _) => Some(ResponseZ {
            device: l.multipliers(),
            theta: l.theta(0),
        }),
        (None, Some(z)) => Some(ResponseZ {
            device: z.z(),
            theta: z.theta(),
        }),
        (None, None) => None,
    };
    let zeta = (lagrangian.as_ref()).map(|l| zeta_of(l.pairs(0).unwrap_or_default(), r));
    let mix = match (&lagrangian, &response) {
        (Some(l), _) => Some(l.mix(0)),
        (None, Some(r)) => Some(r.mix()),
        (None, None) => None,
    };
    pass(out, view, held, tenants, (z, zeta.as_deref(), mix))
}

/// The body at `out`'s weights (root I's one-hot, or a QD state's ρ) and
/// `z`, ζ `zeta` beside a QD `[nevpt2]`, with dynamic weights at the mix
/// `mix`, into `out`'s stacks, pieces and densities, over `tenants`: the
/// step's own inputs or another's (`super::coupling`'s pairs).
///
/// # Errors
/// [`compute`]'s.
#[allow(
    clippy::too_many_lines,
    reason = "the inputs off the bus, one root's, a state average's root's or a QD state's"
)]
pub(super) fn pass(
    out: &mut DfHessianOutput,
    view: &View<'_, MainBus, DfHessian<Casscf>>,
    held: &mut Held<'_>,
    tenants: &mut BodyTenants<'_>,
    (z, zeta, mix): (Option<ResponseZ<'_>>, Option<&[f64]>, Option<&[f64]>),
) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<DfHessian<Casscf>>(shared)?;
    let dims = &shared.dims;
    let (space, sets) = space_of(shared)?;
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let most = out.atoms;
    let (_, dynamic) = layout_weights(shared)?;
    let (one_hot, into, zeta_out) = out.body_parts();
    let r = one_hot.len();
    let averaged = r > 1;
    let single = [1.0];
    let weights: &[f64] = if averaged { casscf.weights() } else { &single };
    let (n, nc, a) = (dims.n_ao, space.n_core, space.n_act);
    let dim = sets.0.count() * sets.1.count();
    let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
    let manager = eri.fitted()?;
    // A state average's root reads casscf_response's z, a QD state
    // nevpt2_response's in its place.
    if averaged && z.is_none() {
        return Err(Error::config(format!(
            "the {} step: a state average's root reads casscf_response's z, which the \
             plan does not hold",
            DfHessian::<Casscf>::NAME
        )));
    }
    // With dynamic weights the mix v.
    let mix = mix.filter(|_| dynamic);
    // The converged dynamic weights' refusals, before any device work.
    if let (Some(_), Some(beta)) = (mix, shared.options::<CasscfStep>().dynamic_weights_beta) {
        dynamic::refused(weights, beta)?;
    }
    let dw = match mix {
        Some(_) => dynamic::weights(shared)?,
        None => None,
    };
    let store = view.read(HessianShellStep);
    let first = FromStore {
        shared,
        aux,
        store: &store,
        charges: (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule)),
    };
    let input = BodyInputs {
        basis: (&shared.basis, aux),
        molecule: &shared.molecule,
        space: (nc, a),
        sets: &sets,
        most,
        h_c: (part(h.h(), 0, n * n), part(casscf.c(), 0, n * n)),
        roots: (
            part(casscf.vectors(), 0, dim * r),
            weights,
            casscf.energies(),
        ),
        e_nuc: shared.e_nuc,
        origin: ORIGIN,
        metric: part(&metric.gpus()[GPU0], 0, dims.eri.n_aux * dims.eri.n_aux),
        one_hot,
        dynamic,
        z,
        mix: mix.map(|v| (v, dw)),
    };
    tenants.run(
        manager,
        (&dims.eri, dims.n_atom),
        held,
        (shared.host_pool(), &first),
        &input,
        (into, zeta.zip(zeta_out)),
    )?;
    out.spread_theta();
    Ok(())
}

impl DfHessianOutput {
    /// Root I's one-hot weights (beside a QD `[nevpt2]`
    /// the state's ρ) the body reads, and where it writes ([`BodyOut`]):
    /// the stacks the derivative's runs write and the fold reads, the
    /// pieces, W_PQ, D and W, and the store; beside a QD `[nevpt2]` ζ's
    /// shares ([`ZetaOut`]). At fixed weights the root's Θ stack is cut to
    /// the pairs that rotate at those weights, `nroots − 1` at a one-hot
    /// set (its whole length), and at ρ those of the every pair
    /// `mem_budget` sized, which [`Self::spread_theta`] lays out again
    /// over every pair after the body.
    pub(super) fn body_parts(&mut self) -> (&[f64], BodyOut<'_>, Option<ZetaOut<'_>>) {
        let r = self.one_hot.len();
        let [orbital, ci, theta] = &mut self.root_rhs;
        let theta = if r > 1 && self.z_g_x.is_empty() {
            let nx = self.hamiltonian.len() / (r * r);
            let rows = rotating_pairs(&self.one_hot).filter(|&p| p).count();
            &mut theta[..nx * rows]
        } else {
            &mut theta[..]
        };
        let [f, o, c, t] = &mut self.roots;
        let stacks = HessianStacks {
            fock: &mut self.fock,
            rhs_orbital: &mut self.rhs_orbital,
            rhs_ci: &mut self.rhs_ci,
            rhs_theta: &mut self.rhs_theta,
            hamiltonian: &mut self.hamiltonian,
            root_rhs: [orbital, ci, theta],
            roots: [f, o, c, t],
            n_roots: r,
            walked: self.walked,
            z_g_x: &mut self.z_g_x,
            energy_x: &mut self.energy_x,
            field_connection: &mut self.field_connection,
        };
        let out = BodyOut {
            stacks,
            terms: &mut self.terms,
            w_pq: &mut self.w_pq,
            densities: &mut self.densities,
            store: (&mut self.store, &mut self.partner),
        };
        let [skeleton, mixed] = &mut self.zeta;
        let zeta = (!skeleton.is_empty()).then(|| ZetaOut { skeleton, mixed });
        (&self.one_hot, out, zeta)
    }

    /// The root's Θ stack, which [`Self::body_parts`] cut to the pairs
    /// that rotate at ρ, laid out again over every pair r < s a column,
    /// zero where a pair does not rotate: what `mem_budget` sized and the
    /// files hold beside a QD `[nevpt2]`. Nothing where the stack is not
    /// sized for every pair (a one-hot set's `nroots − 1`, dynamic
    /// weights') or every pair rotates.
    pub(super) fn spread_theta(&mut self) {
        let r = self.one_hot.len();
        let (every, nx) = (
            r * r.saturating_sub(1) / 2,
            self.hamiltonian.len() / (r * r),
        );
        let theta = &mut self.root_rhs[2];
        if every == 0 || theta.len() != nx * every || !self.z_g_x.is_empty() {
            return;
        }
        let rotates: Vec<bool> = rotating_pairs(&self.one_hot).collect();
        let rows = rotates.iter().filter(|&&p| p).count();
        if rows == every {
            return;
        }
        // Back to front: a column's rows move to a place at or past their
        // own, so none is overwritten before it is read.
        for x in (0..nx).rev() {
            let mut k = rows;
            for p in (0..every).rev() {
                theta[x * every + p] = if rotates[p] {
                    k -= 1;
                    theta[x * rows + k]
                } else {
                    0.0
                };
            }
        }
    }
}

/// Root I's one-hot weights into `out`: `[hessian] root`'s (or
/// `[gradient] root`'s, whichever `casscf_response` solved), 1 alone for
/// one root; beside a QD `[nevpt2]` the state's mix ρ, `nevpt2_response`'s.
///
/// # Errors
/// `InvalidConfig` beside a QD `[nevpt2]` with no `nevpt2_response` in
/// the plan.
pub(super) fn set_one_hot(
    out: &mut DfHessianOutput,
    view: &View<'_, MainBus, DfHessian<Casscf>>,
) -> Status {
    let shared = view.shared();
    if beside_qd(&shared.config) {
        let Some(lagrangian) = view.read_optional(Nevpt2ResponseStep) else {
            return Err(Error::config(format!(
                "the {} step: a QD state's mix and multipliers are nevpt2_response's, which \
                 the plan does not hold",
                DfHessian::<Casscf>::NAME
            )));
        };
        out.one_hot.copy_from_slice(lagrangian.mix(0));
        return Ok(());
    }
    let at = if out.one_hot.len() > 1 {
        root(&shared.config)
    } else {
        0
    };
    out.one_hot.fill(0.0);
    out.one_hot[at] = 1.0;
    Ok(())
}
