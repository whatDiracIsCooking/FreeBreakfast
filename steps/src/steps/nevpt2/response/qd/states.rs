//! The QD states `nevpt2_response` solves ([`states`]), their part of the
//! `Output` ([`budget`]) and each one's report line ([`line`]).

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, Layout, Span};

use super::{Qd, QdReport};
use crate::bus::{Config, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::cubic::Cubic;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::sum::Hessian;

/// `[casscf] nroots`, and past one root the QD states' part of the
/// `Output` on the heap ([`states`]): H_eff's eigenvalues and
/// eigenvectors, and a state each the mix and Θ a root or pair each and
/// ζ's pair matrix `nroots²`, the last three empty of a coupling alone
/// (h_PQ's are its own, [`super::super::solves_state`]).
pub(in crate::steps::nevpt2::response) fn budget(
    shared: &Shared,
    budget: &Budget<'_>,
) -> Result<(usize, Option<Qd>)> {
    let r = shared.options::<CasscfStep>().nroots;
    let states = states(&shared.config);
    // A coupling's mix, ζ and Θ are h_PQ's, its own.
    let solved = usize::from(super::super::nac::solves_state(&shared.config)) * states.len();
    let qd = (r > 1).then(|| Qd {
        eigenvalues: budget.heap(r),
        eigenvectors: budget.heap(r * r),
        mix: budget.heap(solved * r),
        pairs: budget.heap(solved * r * r),
        theta: budget.heap(solved * r * (r - 1) / 2),
        report: states.iter().map(|_| QdReport::default()).collect(),
        states,
    });
    Ok((r, qd))
}

/// Of several states and no coupling, the host end each one's h̄ and X
/// come down through, `n_mo²`, laid in `pinned`.
pub(in crate::steps::nevpt2::response) fn end(
    shared: &Shared,
    coupling: bool,
    pinned: &mut Layout,
) -> Option<Span<f64>> {
    let several = states(&shared.config).len() > 1 && !coupling;
    several.then(|| pinned.span(shared.dims.n_ao.pow(2)))
}

/// The states the step solves, in order: `[gradient] roots`, else one,
/// `[gradient] root`, else `[hessian] root`, else `[cubic] root` (the
/// eigenvector step's state), else of a coupling alone `[nac] states`' bra, else 0.
pub(in crate::steps::nevpt2::response) fn states(config: &Config) -> Vec<usize> {
    if let Some(roots) = &config.options::<Gradient<Scf>>().roots {
        return roots.clone();
    }
    let bra =
        super::super::nac::states(config).filter(|_| !super::super::nac::solves_state(config));
    let root = (config.options::<Gradient<Scf>>().root)
        .or(derivative_root(config))
        .or(bra.map(|s| s.0))
        .unwrap_or(0);
    Vec::from([root])
}

/// The root the Hessian or the cubic names: `[hessian] root`, else
/// `[cubic] root`; the two given together are one.
fn derivative_root(config: &Config) -> Option<usize> {
    (config.options::<Hessian<Scf>>().root).or(config.options::<Cubic<Scf>>().root)
}

/// The QD state P the Hessian's and the cubic's steps are of
/// ([`derivative_root`]), 0 where unset.
pub(in crate::steps::nevpt2) fn derivative_state(config: &Config) -> usize {
    derivative_root(config).unwrap_or(0)
}

/// The QD state's line of the step's report, in a Hessian's run its QD
/// gap and edge gap after it, under the uniform perturber space max |τ|.
pub(in crate::steps::nevpt2::response) fn line(q: &Qd, k: usize) -> String {
    let r = &q.report[k];
    let gaps = r.qd_gap.map_or(String::new(), |g| {
        let edge = r.edge_gap.map_or("none".to_owned(), |e| format!("{e:.3e}"));
        format!(", QD gap {g:.3e}, edge gap {edge}")
    });
    let tau = r
        .tau
        .map_or(String::new(), |t| format!(", max |τ| of |ȳ| {t:.3e}"));
    format!(
        "nevpt2_response: QD state {} of H_eff's {:?}, mix {:?}; max |ζ| {:.3e}, root gap {:.3e}, \
         H_eff gap {:.3e}, smallest denominator {}{gaps}{tau}",
        q.states[k],
        &q.eigenvalues[..],
        &q.mix[q.mix.len() / q.states.len() * k..q.mix.len() / q.states.len() * (k + 1)],
        r.max_zeta,
        r.root_gap,
        r.heff_gap,
        r.min_denominator
            .map_or("none".to_owned(), |d| format!("{d:.3e}"))
    )
}
