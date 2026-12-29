//! `nevpt2_hessian_response`'s E_ρ and ζ parts of a QD state (the step's
//! doc; `docs/nevpt2_hessian.md`, "The QD Hessian"), in a module of their
//! own beside the step's body, which would pass its length's cap with
//! them: one function of (ρ, ζ, the root right-hand side at ρ) over one
//! carve, the x columns fixed, the state's own at `nevpt2_response`'s ρ =
//! diag W^P and ζ, and under [`Nevpt2HessianRequest::coupling_pairs`]
//! each coupling pair's at its trace-0 ρ = diag W^PQ, its kept ζ
//! (`nevpt2_eigenvector_response`'s [`CouplingPair`]) and the root
//! right-hand side `DfHessian<Casscf>` keeps for it, at dynamic weights
//! at its kept mix v = ρ + q + u (`nevpt2_eigenvector_response`'s
//! [`PairWeights`]), of trace 0 as ρ is, and the state's own L_Ax and L_xx
//! through that path beside them. ζ's skeleton and
//! mixed shares are `DfHessian<Casscf>`'s, the state's or the pair's.
//!
//! [`PairWeights`]: super::eigenvector::PairWeights
//!
//! [`CouplingPair`]: super::eigenvector::CouplingPair

use std::marker::PhantomData;

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{Part, part};
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::hessian_response::Columns;

use super::e_rho::{self, ERho, ERhoTenants, Rho, X};
use super::eigenvector::Nevpt2EigenvectorResponseStep;
use super::files::Nevpt2HessianResponseOutput;
use super::qd::{Zeta, ZetaTenants};
use super::response::Nevpt2HessianResponseStep;
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::tenants::space;

/// The parts a call gives, `files::PARTS`' `cp`, `root_hessian`, `zeta`.
pub(super) const PARTS: usize = 3;

/// E_ρ's places and ζ's xx share carved once, over the point's sigma.
pub(super) struct Own<'s, 'l> {
    zeta: Zeta<'l>,
    e_rho: ERho<'s, 'l>,
}

impl<'s, 'l> Own<'s, 'l> {
    /// `(zeta, e)` carved from `scratch`, E_ρ's beside the point's
    /// `reuse`.
    pub(super) fn carve(
        (zeta, e): (ZetaTenants, ERhoTenants),
        scratch: &'l Lease<'_>,
        reuse: e_rho::Reused<'s, 'l>,
    ) -> Self {
        Self {
            zeta: Zeta::carve(zeta, scratch),
            e_rho: ERho::carve(e, scratch, reuse),
        }
    }
}

/// The point the parts are taken at, past `e_rho::Point`: the sigma, the
/// x columns' host parts and Λ, the same columns on gpu0 in the
/// operator's layout.
pub(super) type At<'a, 's> = (
    &'a mut Sigma<'s>,
    ((&'a [f64], &'a [f64], &'a [f64]), Part<'a, f64>),
);

/// The state's own three parts into `parts`, `3 × k²` in `files::PARTS`'
/// order from `cp` (`docs/nevpt2_hessian.md`, "The QD Hessian"), and
/// under [`Nevpt2HessianRequest::coupling_pairs`] each coupling pair's
/// into `pairs`, a pair's three after another in row order: E_ρ's L_Ax
/// and L_xx by [`ERho::places`], the state's at the Lagrangian's mix (at
/// dynamic weights v, its L_xx one-hot), a pair's at its ρ (at dynamic
/// weights its kept v) over the one-hot pieces; and ζ's three shares,
/// `DfHessian<Casscf>`'s ∂²T/∂R∂R and ∂²T/∂R∂λ against x in both orders,
/// then the xx share by [`Zeta::xx`]; each `k × k` row-major at `a k +
/// b`, Cartesian. Under the request at dynamic weights, the state's L_Ax
/// and L_xx through the pairs' path into `state`: its v over the pairs'
/// pieces, at `DfHessian<Casscf>`'s right-hand side rebuilt the pairs'
/// way.
/// `strings` and `active` are the step's strings, core energy and
/// active-space integrals at C. Hands back the largest |element| of the
/// state's ζ's four shares before they are summed, and of the products
/// the xx share's blocks subtract.
///
/// # Errors
/// [`Zeta::xx`]'s and [`ERho::places`]', and `InvalidConfig` with no
/// `[eri]` or no `[casscf]` space, or under the request with no
/// coupling pairs kept by `nevpt2_eigenvector_response` or
/// `DfHessian<Casscf>`.
#[expect(
    clippy::too_many_lines,
    reason = "the state's parts and each pair's through the same tenants, in one record's order"
)]
pub(super) fn state_and_pairs(
    view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
    held: &mut Held<'_>,
    (strings, active): (
        (&DeviceStringSet, &DeviceStringSet),
        (f64, &ActiveSpaceInto<'_>),
    ),
    (sigma, ((x_o, x_c, x_t), columns)): At<'_, '_>,
    own: &mut Own<'_, '_>,
    (parts, pairs, through): (&mut [f64], Option<&mut [f64]>, Option<&mut [f64]>),
) -> Result<f64> {
    let shared = view.shared();
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let (lagrangian, df) = (
        view.read(Nevpt2ResponseStep),
        view.read(DfHessian::<Casscf>(PhantomData)),
    );
    let manager = view.read(EriStep);
    let manager = manager.fitted()?;
    let (space, _) = space(shared)?;
    let (n, k) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
    let weights = casscf.weights();
    let r = weights.len();
    let (count, rows) = (x_o.len() / k.max(1), x_c.len() / k.max(1));
    let point = e_rho::Point {
        h_c: (part(h.h(), 0, n * n), part(casscf.c(), 0, n * n)),
        space: (space.n_core, space.n_act),
        active,
        strings,
        roots: part(casscf.vectors(), 0, rows),
        weights,
        energies: casscf.energies(),
    };
    let lambda = Columns::new((x_o, x_c, x_t), (count, rows), k);
    let x: X<'_> = ((x_o, x_c, x_t), (count, rows));
    let parts_at = |(own, sigma, held): (&mut Own<'_, '_>, &mut Sigma<'_>, &mut Held<'_>),
                    (rho, zeta, rhs): (&Rho<'_>, &[f64], [&[f64]; 3]),
                    [skeleton, mixed]: [&[f64]; 2],
                    into: &mut [f64]| {
        let (xx, pieces) = {
            let _zeta = scope!(info, "zeta xx");
            let (h, c) = point.h_c;
            own.zeta.xx(
                (manager, shared),
                held,
                (sigma, strings),
                (h, c, point.roots),
                active,
                (zeta, r, space.n_act),
                &columns,
            )?
        };
        let (cp, root_hessian) = {
            let _e_rho = scope!(info, "e_rho");
            own.e_rho
                .places((manager, shared), held, (&point, sigma), rho, x, rhs)?
        };
        let mut blocks = into.chunks_exact_mut(k * k);
        let [to_cp, to_root, to_zeta] = std::array::from_fn(|_| blocks.next().unwrap_or_default());
        to_cp.copy_from_slice(&cp);
        to_root.copy_from_slice(&root_hessian);
        let size = mixed.len() / k.max(1);
        let mut shares = pieces;
        for a in 0..k {
            for b in 0..k {
                let (m_a, m_b) = (&mixed[a * size..][..size], &mixed[b * size..][..size]);
                let four = [
                    skeleton[a * k + b],
                    lambda.dot(b, m_a),
                    lambda.dot(a, m_b),
                    xx[a * k + b],
                ];
                shares = four.iter().fold(shares, |l, v| l.max(v.abs()));
                to_zeta[a * k + b] = four.iter().sum();
            }
        }
        Ok::<f64, Error>(shares)
    };

    // The state's own, at its ρ (at dynamic weights the mix v = ρ + q + u,
    // E_ρ's L_xx one-hot).
    let dynamic = (shared.options::<CasscfStep>().dynamic_weights_beta).is_some();
    let mix = lagrangian.mix(0);
    let rho = if dynamic {
        Rho::Mix(mix)
    } else {
        Rho::Mixture(mix)
    };
    let state = (&rho, lagrangian.pairs(0).unwrap_or_default(), df.root_rhs());
    let into = &mut parts[..PARTS * k * k];
    let shares = parts_at((own, sigma, held), state, df.zeta(), into)?;
    let Some(pairs) = pairs else {
        return Ok(shares);
    };

    // Each pair's, over the one-hot pieces, which no pair moves.
    let missing = |what: &str| {
        Error::config(format!(
            "the {} step: the coupling pairs' E_ρ and ζ read {what}, which the plan does not keep",
            Nevpt2HessianResponseStep::NAME
        ))
    };
    let ev = view.read_optional(Nevpt2EigenvectorResponseStep);
    let ev = ev
        .as_deref()
        .ok_or_else(|| missing("nevpt2_eigenvector_response's pairs"))?;
    let kept = (df.coupling_pairs()).ok_or_else(|| missing("df_hessian's coupling pairs"))?;
    let hot = own
        .e_rho
        .hot((manager, shared), held, (&point, sigma), r, x)?;
    let (_, vectors) = ev.spectrum();
    let every = r * r.saturating_sub(1) / 2;
    fn of(p: &[f64], (at, every): (usize, usize)) -> &[f64] {
        let len = p.len() / every.max(1);
        &p[at * len..(at + 1) * len]
    }
    let at_pairs = (0..r).flat_map(|p| (p + 1..r).map(move |q| (p, q)));
    for ((at, (p, q)), into) in at_pairs
        .enumerate()
        .zip(pairs.chunks_exact_mut(PARTS * k * k))
    {
        let pair = ev
            .pair(at)
            .ok_or_else(|| missing("nevpt2_eigenvector_response's pairs"))?;
        // ρ = diag W^PQ, at dynamic weights its kept mix v = ρ + q + u.
        let rho: Vec<f64> = ev.weights(at).map_or_else(
            || {
                (0..r)
                    .map(|s| vectors[s + r * p] * vectors[s + r * q])
                    .collect()
            },
            |w| w.mix.to_vec(),
        );
        let rhs = [
            of(kept[5], (at, every)),
            of(kept[6], (at, every)),
            of(kept[7], (at, every)),
        ];
        let at_pair = (&Rho::Coupling(&rho, &hot), pair.zeta, rhs);
        let shares = [of(kept[3], (at, every)), of(kept[4], (at, every))];
        parts_at((own, sigma, held), at_pair, shares, into)?;
    }
    // At dynamic weights the state's L_Ax and L_xx through the pairs'
    // path: its v over the same pieces, its right-hand side rebuilt.
    if let (Some(through), Some(rebuilt)) = (through, df.coupling_state()) {
        let rhs = [rebuilt[3], rebuilt[4], rebuilt[5]];
        let rho = Rho::Pieces(mix, &hot);
        let (cp, root_hessian) =
            (own.e_rho).places((manager, shared), held, (&point, sigma), &rho, x, rhs)?;
        let (to_cp, to_root) = through.split_at_mut(k * k);
        to_cp.copy_from_slice(&cp);
        to_root.copy_from_slice(&root_hessian);
    }
    Ok(shares)
}

/// The targets [`state_and_pairs`] writes in `out` over `x` Cartesians:
/// the state's three parts, under the request each pair's, and at
/// dynamic weights the state's E_ρ through the pairs' path.
pub(super) fn targets(
    out: &mut Nevpt2HessianResponseOutput,
    x: usize,
) -> (&mut [f64], Option<&mut [f64]>, Option<&mut [f64]>) {
    (
        &mut out.parts[8 * x * x..],
        out.rho_pairs.as_deref_mut(),
        super::pairs_dw::e_rho(&mut out.dynamic),
    )
}
