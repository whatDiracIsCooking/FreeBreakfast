//! `nevpt2_response`'s table of divisions in a QD Hessian's run
//! (`docs/nevpt2_hessian.md`, "The QD Hessian", its "What divides, and
//! each one's refusal"): the ensemble's edge, root n + 1 of the CI at the
//! CASSCF's orbitals, by one more `fb_ci::solver` solve over H₀'s sigma
//! (the port of `cpp-final:src/hessian/df_qd_nevpt2.cpp`'s
//! `qd_sc_edge_gap`), and [`refuse`]'s call of
//! [`fb_mcscf::nevpt2::divisions::divisions`] right after H_eff, before the
//! Lagrangian or any CP solve; in a module of its own beside the step.

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::solver::{Solver, Solving};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::flow::Held;
use fb_mcscf::nevpt2::divisions::{Divisions, divisions, spin_states};
use serde::Serialize;

use super::output::Nevpt2ResponseOutput;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;

/// The edge's Davidson: `fb_mcscf::casci`'s relative residual and
/// iterations, the CASCI at fixed orbitals this solve is.
const LIMITS: (f64, usize) = (1e-12, 100);

/// A QD Hessian's divisions' tenants: the edge's solve over n + 1 roots
/// and their vectors, none where the CI has no further root of the roots'
/// spin ([`spin_states`]) or the space no further vector.
pub(super) struct Spans(Option<(Solver, Span<f64>)>);

impl Spans {
    /// In a QD Hessian's run (`[hessian]` beside `[casscf] nroots` past
    /// one) the tenants after what `device` and `pinned` hold, over H₀'s
    /// `sigma` and the strings `sets`, `lwork` syevd's work at an order;
    /// none outside one.
    ///
    /// # Errors
    /// [`Solver::new`]'s.
    pub(super) fn new(
        shared: &Shared,
        (device, pinned): (&mut Layout, &mut Layout),
        sigma: &SigmaSpans,
        sets: &(StringSet, StringSet),
        lwork: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Option<Spans>> {
        let roots = shared.options::<CasscfStep>().nroots;
        let hessian = (shared.config).written::<crate::steps::hessian::sum::Hessian<crate::Scf>>();
        if !hessian || roots < 2 {
            return Ok(None);
        }
        let (na, nb) = (sets.0.n_electrons(), sets.1.n_electrons());
        let states = spin_states(sets.0.n_orbitals(), na + nb, na.abs_diff(nb));
        let dim = sets.0.count() * sets.1.count();
        if (roots + 1) as f64 > states + 0.5 || roots + 1 > dim {
            return Ok(Some(Spans(None)));
        }
        let solver = Solver::new(device, pinned, sigma, (&sets.0, &sets.1), roots + 1, lwork)?;
        Ok(Some(Spans(Some((solver, device.span(dim * (roots + 1)))))))
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    pub(super) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Edge<'a> {
        Edge(
            self.0
                .map(|(solver, vectors)| (solver.carve(scratch), scratch.device(GPU0, vectors))),
        )
    }
}

/// The divisions' tenants, carved.
pub(super) struct Edge<'a>(Option<(Solving<'a>, DeviceScratch<'a, f64>)>);

/// QD state `state`'s table of divisions, `Numerical` before the Lagrangian
/// where two of the CASSCF's `energies`, or its last and the edge, are
/// under 1e-8 Eh apart: the edge root n + 1 solved in `edge` over H₀'s
/// `sigma` and `strings` (none where there is no further root of the
/// spin), then [`divisions`] over H_eff's `eigenvalues` and the forward
/// walk's `min_denominator`, the inactive gap the Lagrangian's to come.
///
/// # Errors
/// The edge's solve's, and [`divisions`]' refusals.
pub(super) fn refuse(
    held: &mut Held<'_>,
    edge: &mut Edge<'_>,
    (sigma, strings): (&Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (energies, eigenvalues, state): (&[f64], &[f64], usize),
    min_denominator: f64,
) -> Result<Divisions> {
    let edge = match edge.0.as_mut() {
        None => None,
        Some((solving, vectors)) => {
            let roots = solving.solve(held, sigma, strings, LIMITS, None, vectors)?;
            Some(roots.energies[energies.len()])
        }
    };
    let given = (f64::INFINITY, min_denominator);
    divisions(energies, edge, eigenvalues, state, given)
}

/// `hessian.json`'s `gaps`, hartree (`docs/nevpt2_hessian.md`, "The QD
/// Hessian", its "What divides, and each one's refusal"), as [`refuse`]
/// refused or reported them before the Lagrangian: the QD gap of the
/// state, the smallest of two CASSCF roots, the ensemble's edge (null
/// where the CI has no further root of the roots' spin), the smallest
/// inactive gap and the smallest perturber denominator.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct Gaps {
    qd_gap: f64,
    root_gap: f64,
    edge_gap: Option<f64>,
    min_inactive_gap: f64,
    min_denominator: f64,
}

impl Nevpt2ResponseOutput {
    /// Of a QD state in a Hessian's run (of one state), its [`Gaps`].
    pub(crate) fn gaps(&self) -> Option<Gaps> {
        let r = self.qd.as_ref()?.report[0];
        Some(Gaps {
            qd_gap: r.qd_gap?,
            root_gap: r.root_gap,
            edge_gap: r.edge_gap,
            min_inactive_gap: self.report[0].min_inactive_gap,
            min_denominator: r.min_denominator?,
        })
    }
}
