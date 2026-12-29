//! `nevpt2_hessian_response`'s second-derivative couplings h^AB_PQ
//! (`docs/nevpt2_cubic.md`, "A QD state", eq. hab), in a module of their
//! own beside the step: under
//! [`Nevpt2HessianRequest::coupling_pairs`](super::request::Nevpt2HessianRequest::coupling_pairs)
//! each pair's term (i) at W^PQ, the sum `Hessian<Casscf>` takes of the
//! state's at W^P, over the pair's parts: `df_hessian`'s E_xy pieces and
//! its D, W and W_PQ's whole terms, `nevpt2_hessian_skeleton`'s skeleton,
//! and the step's own Z terms, E_ρ and ζ parts, product and rotation
//! rows, and at `[casscf] dynamic_weights_beta` its `dynamic_first` and
//! `dynamic_second` (`docs/nevpt2_hessian.md`, "Dynamic weights"; each part
//! then at the pair's mix v, the product with the weight slot), H′ alone
//! not symmetric, the sum symmetrized after. d²V_nn is E[W]'s through tr
//! W, which is 0 at W^PQ.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::flow::{Step, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::whole_terms;
use fb_mcscf::df_hessian::total;

use super::coordinates::{project, projector};
use super::files::Nevpt2HessianResponseOutput;
use super::response::Nevpt2HessianResponseStep;
use super::skeleton::Nevpt2HessianSkeletonStep;
use crate::bus::MainBus;
use crate::steps::aux_basis;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::DfHessian;

/// Each pair's h^AB_PQ into `out`'s couplings, symmetrized, and its
/// asymmetry `max |H − Hᵀ|` into the report, nothing without the request.
///
/// # Errors
/// `InvalidConfig` with no `[eri]`, or where `df_hessian` or
/// `nevpt2_hessian_skeleton` keeps no pairs.
pub(super) fn couplings(
    out: &mut Nevpt2HessianResponseOutput,
    view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
) -> Status {
    let Some(mut into) = out.couplings.take() else {
        return Ok(());
    };
    let _sum = scope!(info, "h^AB_PQ");
    let shared = view.shared();
    let aux = aux_basis::<Nevpt2HessianResponseStep>(shared)?;
    let (x, n) = (3 * shared.dims.n_atom, shared.dims.n_ao);
    let missing = |what: &str| {
        Error::config(format!(
            "the {} step: h^AB_PQ reads {what}, which the plan does not keep",
            Nevpt2HessianResponseStep::NAME
        ))
    };
    let df = view.read(DfHessian::<Casscf>(PhantomData));
    let kept = (df.coupling_pairs()).ok_or_else(|| missing("df_hessian's coupling pairs"))?;
    let skeleton = view.read_optional(Nevpt2HessianSkeletonStep);
    let skeletons = (skeleton.as_deref().and_then(|s| s.pairs()))
        .ok_or_else(|| missing("nevpt2_hessian_skeleton's pairs"))?;
    let (z, rho, rows) = (
        out.z_pairs.as_deref().unwrap_or_default(),
        out.rho_pairs.as_deref().unwrap_or_default(),
        out.product_pairs.as_deref().unwrap_or_default(),
    );
    // At dynamic weights each pair's two corrections, none at fixed ones.
    let corrections = out.dynamic_pairs().map(|[c, _]| c);
    let pi = projector(shared);
    let projected = |p: &[f64]| -> Vec<f64> {
        let mut p = p.to_vec();
        if let Some(pi) = &pi {
            project(pi, &mut p);
        }
        p
    };
    let xx = x * x;
    let pairs = into.len() / xx.max(1);
    let of = |p: &[f64], at: usize| {
        let len = p.len() / pairs.max(1);
        p[at * len..(at + 1) * len].to_vec()
    };
    let mut asymmetry = Vec::new();
    for (at, total_at) in into.chunks_exact_mut(xx).enumerate() {
        // The whole terms at the pair's D, W and W_PQ, d²V_nn zero.
        let densities = of(kept[2], at);
        #[expect(
            clippy::disallowed_macros,
            reason = "the five host terms, 3 n_atom × 3 n_atom each, as Hessian<Casscf>'s"
        )]
        let mut host = vec![0.0; 5 * xx];
        {
            let mut parts = host.chunks_exact_mut(xx);
            let terms = std::array::from_fn(|_| parts.next().unwrap_or_default());
            let (d, w) = densities.split_at(n * n);
            whole_terms(
                (&shared.basis, aux, &shared.molecule),
                shared.host_pool(),
                (d, w),
                &[&of(kept[1], at)],
                terms,
            );
        }
        host[3 * xx..4 * xx].fill(0.0);
        let host: Vec<Vec<f64>> = host.chunks_exact(xx).map(&projected).collect();
        let host = std::array::from_fn(|i| &host[i][..]);
        let pieces: Vec<Vec<f64>> = of(kept[0], at).chunks_exact(xx).map(&projected).collect();
        let pieces = std::array::from_fn(|i| &pieces[i][..]);
        // The step's own and the skeleton's, `files::PARTS`' names.
        let own = [
            (z, ["z_lx", "z_third"].as_slice()),
            (rho, ["cp", "root_hessian", "zeta"].as_slice()),
            (
                rows,
                [
                    "hvp",
                    "rotation_tau",
                    "rotation_kappa",
                    "koo_rows",
                    "degenerate",
                ]
                .as_slice(),
            ),
        ];
        let dynamic =
            (corrections.iter()).map(|c| (*c, ["dynamic_first", "dynamic_second"].as_slice()));
        let named: Vec<(&str, Vec<f64>)> = (own.iter().copied().chain(dynamic))
            .flat_map(|(p, names)| {
                let blocks: Vec<Vec<f64>> = of(p, at).chunks_exact(xx).map(&projected).collect();
                names.iter().copied().zip(blocks)
            })
            .chain(std::iter::once(("skeleton", projected(&of(skeletons, at)))))
            .collect();
        let named: Vec<(&str, &[f64])> = named.iter().map(|(n, p)| (*n, p.as_slice())).collect();
        let whole: Vec<f64> = (0..xx)
            .map(|i| named.iter().map(|(_, p)| p[i]).sum())
            .collect();
        let (off, _) = total(x, host, pieces, (&whole, &named), total_at, None);
        asymmetry.push(off);
    }
    out.couplings = Some(into);
    out.report.coupling_asymmetry = Some(asymmetry);
    Ok(())
}

impl Nevpt2HessianResponseOutput {
    /// At [`Nevpt2HessianRequest::coupling_pairs`](super::request::Nevpt2HessianRequest::coupling_pairs)
    /// every pair's h^AB_PQ, the Hessian's term (i) at its W^PQ, a pair
    /// after another in row order, `3 n_atom × 3 n_atom` at `x 3 n_atom +
    /// y`, symmetrized, hartree/bohr²; none without it.
    #[must_use]
    pub fn couplings(&self) -> Option<&[f64]> {
        self.couplings.as_deref()
    }
}
