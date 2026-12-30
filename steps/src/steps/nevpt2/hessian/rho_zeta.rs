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
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::hessian_response::Columns;

use super::e_rho::{self, ERho, ERhoTenants, Rho, X};
use super::eigenvector::{Nevpt2EigenvectorResponseOutput, Nevpt2EigenvectorResponseStep};
use super::files::Nevpt2HessianResponseOutput;
use super::qd::{Zeta, ZetaAt, ZetaTenants};
use super::response::Nevpt2HessianResponseStep;
use crate::bus::{MainBus, Shared};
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
    /// `zeta` and `e` carved from `scratch`, E_ρ's beside the point's
    /// `reuse`.
    pub(super) fn carve(
        zeta: ZetaTenants,
        e: ERhoTenants,
        scratch: &'l Lease<'_>,
        reuse: e_rho::Reused<'s, 'l>,
    ) -> Self {
        Self {
            zeta: Zeta::carve(zeta, scratch),
            e_rho: ERho::carve(e, scratch, reuse),
        }
    }
}

/// The point the parts are taken at.
///
/// The step's strings, core energy and active-space integrals at C, the
/// sigma, the x columns' host parts (λ_o, ξ every root's, θ every
/// pair's) and Λ, the same columns on gpu0 in the operator's layout.
pub(super) struct At<'a, 's> {
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) e_core: f64,
    pub(super) active: &'a ActiveSpaceInto<'a>,
    pub(super) sigma: &'a mut Sigma<'s>,
    pub(super) x_o: &'a [f64],
    pub(super) x_c: &'a [f64],
    pub(super) x_t: &'a [f64],
    pub(super) columns: Part<'a, f64>,
}

/// Where [`state_and_pairs`] writes ([`targets`]).
pub(super) struct Targets<'o> {
    /// The state's three parts.
    parts: &'o mut [f64],
    /// Under the request each pair's.
    pairs: Option<&'o mut [f64]>,
    /// At dynamic weights the state's E_ρ through the pairs' path.
    through: Option<&'o mut [f64]>,
}

/// What every call's parts read: the point, the x columns on the host and
/// on gpu0, and `k` Cartesians.
struct Run<'a> {
    manager: &'a EriManager,
    shared: &'a Shared,
    point: e_rho::Point<'a>,
    columns: Part<'a, f64>,
    lambda: Columns<'a>,
    x: X<'a>,
    k: usize,
}

/// One call's operands: ρ, ζ's pair matrix and the root right-hand side
/// at ρ, then ζ's ∂²T/∂R∂R and ∂²T/∂R∂λ, `DfHessian<Casscf>`'s.
struct Operands<'a> {
    rho: &'a Rho<'a>,
    zeta: &'a [f64],
    rhs: [&'a [f64]; 3],
    skeleton: &'a [f64],
    mixed: &'a [f64],
}

/// What the pairs' parts read past the state's: the kept pairs, the
/// pairs' parts `DfHessian<Casscf>` keeps and the one-hot pieces.
struct Kept<'a> {
    ev: &'a Nevpt2EigenvectorResponseOutput,
    df: &'a [&'a [f64]],
    hot: &'a [Vec<f64>],
}

/// The refusal of a read `what` the plan does not keep.
fn missing(what: &str) -> Error {
    Error::config(format!(
        "the {} step: the coupling pairs' E_ρ and ζ read {what}, which the plan does not keep",
        Nevpt2HessianResponseStep::NAME
    ))
}

impl Run<'_> {
    /// The three parts at `of` into `into`, `3 × k²`; hands back the
    /// largest |element| of ζ's four shares and of the products the xx
    /// share's blocks subtract.
    fn parts_at(
        &self,
        own: &mut Own<'_, '_>,
        sigma: &mut Sigma<'_>,
        held: &mut Held<'_>,
        of: &Operands<'_>,
        into: &mut [f64],
    ) -> Result<f64> {
        let (k, lambda) = (self.k, &self.lambda);
        let (skeleton, mixed) = (of.skeleton, of.mixed);
        let zeta_at = ZetaAt {
            manager: self.manager,
            shared: self.shared,
            point: &self.point,
            columns: &self.columns,
        };
        let (xx, pieces) = {
            let _zeta = scope!(info, "zeta xx");
            own.zeta.xx(held, sigma, &zeta_at, of.zeta)?
        };
        let (cp, root_hessian) = {
            let _e_rho = scope!(info, "e_rho");
            let at = (&self.point, sigma);
            (own.e_rho).places(
                (self.manager, self.shared),
                held,
                at,
                of.rho,
                self.x,
                of.rhs,
            )?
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
        Ok(shares)
    }

    /// Each pair's three parts into `pairs`, a pair's after another in
    /// row order, over the one-hot pieces, which no pair moves.
    fn pairs(
        &self,
        own: &mut Own<'_, '_>,
        sigma: &mut Sigma<'_>,
        held: &mut Held<'_>,
        kept: &Kept<'_>,
        pairs: &mut [f64],
    ) -> Result<()> {
        let (k, r) = (self.k, self.point.weights.len());
        let (_, vectors) = kept.ev.spectrum();
        let every = r * r.saturating_sub(1) / 2;
        let of = |part: usize, at: usize| {
            let p = kept.df[part];
            let len = p.len() / every.max(1);
            &p[at * len..(at + 1) * len]
        };
        let at_pairs = (0..r).flat_map(|p| (p + 1..r).map(move |q| (p, q)));
        for ((at, (p, q)), into) in at_pairs
            .enumerate()
            .zip(pairs.chunks_exact_mut(PARTS * k * k))
        {
            let pair = (kept.ev)
                .pair(at)
                .ok_or_else(|| missing("nevpt2_eigenvector_response's pairs"))?;
            // ρ = diag W^PQ, at dynamic weights its kept mix v = ρ + q + u.
            let rho: Vec<f64> = kept.ev.weights(at).map_or_else(
                || {
                    (0..r)
                        .map(|s| vectors[s + r * p] * vectors[s + r * q])
                        .collect()
                },
                |w| w.mix.to_vec(),
            );
            let at_pair = Operands {
                rho: &Rho::Coupling(&rho, kept.hot),
                zeta: pair.zeta,
                rhs: [of(5, at), of(6, at), of(7, at)],
                skeleton: of(3, at),
                mixed: of(4, at),
            };
            self.parts_at(own, sigma, held, &at_pair, into)?;
        }
        Ok(())
    }

    /// At dynamic weights the state's L_Ax and L_xx through the pairs'
    /// path into `through`: its v `mix` over the pairs' pieces `hot`, at
    /// its right-hand side `rhs` rebuilt.
    fn through(
        &self,
        own: &mut Own<'_, '_>,
        sigma: &mut Sigma<'_>,
        held: &mut Held<'_>,
        rho: &Rho<'_>,
        rhs: [&[f64]; 3],
        through: &mut [f64],
    ) -> Result<()> {
        let k = self.k;
        let at = (&self.point, sigma);
        let (cp, root_hessian) =
            (own.e_rho).places((self.manager, self.shared), held, at, rho, self.x, rhs)?;
        let (to_cp, to_root) = through.split_at_mut(k * k);
        to_cp.copy_from_slice(&cp);
        to_root.copy_from_slice(&root_hessian);
        Ok(())
    }
}

/// The state's own three parts and, under the request, each pair's.
///
/// The state's into `to`'s `parts`, `3 × k²` in `files::PARTS`' order
/// from `cp` (`docs/nevpt2_hessian.md`, "The QD Hessian"), and
/// under [`Nevpt2HessianRequest::coupling_pairs`] each coupling pair's
/// into `pairs`, a pair's three after another in row order: E_ρ's L_Ax
/// and L_xx by [`ERho::places`], the state's at the Lagrangian's mix (at
/// dynamic weights v, its L_xx one-hot), a pair's at its ρ (at dynamic
/// weights its kept v) over the one-hot pieces; and ζ's three shares,
/// `DfHessian<Casscf>`'s ∂²T/∂R∂R and ∂²T/∂R∂λ against x in both orders,
/// then the xx share by [`Zeta::xx`]; each `k × k` row-major at `a k +
/// b`, Cartesian. Under the request at dynamic weights, the state's L_Ax
/// and L_xx through the pairs' path into `through`: its v over the pairs'
/// pieces, at `DfHessian<Casscf>`'s right-hand side rebuilt the pairs'
/// way.
/// Hands back the largest |element| of the
/// state's ζ's four shares before they are summed, and of the products
/// the xx share's blocks subtract.
///
/// # Errors
/// [`Zeta::xx`]'s and [`ERho::places`]', and `InvalidConfig` with no
/// `[eri]` or no `[casscf]` space, or under the request with no
/// coupling pairs kept by `nevpt2_eigenvector_response` or
/// `DfHessian<Casscf>`.
pub(super) fn state_and_pairs(
    view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
    held: &mut Held<'_>,
    at: At<'_, '_>,
    own: &mut Own<'_, '_>,
    to: Targets<'_>,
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
    let (x_o, x_c, x_t, sigma) = (at.x_o, at.x_c, at.x_t, at.sigma);
    let (count, rows) = (x_o.len() / k.max(1), x_c.len() / k.max(1));
    let point = e_rho::Point {
        h_c: (part(h.h(), 0, n * n), part(casscf.c(), 0, n * n)),
        space: (space.n_core, space.n_act),
        active: (at.e_core, at.active),
        strings: at.strings,
        roots: part(casscf.vectors(), 0, rows),
        weights,
        energies: casscf.energies(),
    };
    let run = Run {
        manager,
        shared,
        point,
        columns: at.columns,
        lambda: Columns::new((x_o, x_c, x_t), (count, rows), k),
        x: ((x_o, x_c, x_t), (count, rows)),
        k,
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
    let [skeleton, mixed] = df.zeta();
    let state = Operands {
        rho: &rho,
        zeta: lagrangian.pairs(0).unwrap_or_default(),
        rhs: df.root_rhs(),
        skeleton,
        mixed,
    };
    let into = &mut to.parts[..PARTS * k * k];
    let shares = run.parts_at(own, sigma, held, &state, into)?;
    let Some(pairs) = to.pairs else {
        return Ok(shares);
    };

    // Each pair's, over the one-hot pieces, which no pair moves.
    let ev = view.read_optional(Nevpt2EigenvectorResponseStep);
    let ev = ev
        .as_deref()
        .ok_or_else(|| missing("nevpt2_eigenvector_response's pairs"))?;
    let kept = (df.coupling_pairs()).ok_or_else(|| missing("df_hessian's coupling pairs"))?;
    let at = (&run.point, &mut *sigma);
    let hot = own.e_rho.hot((manager, shared), held, at, r, run.x)?;
    let kept = Kept {
        ev,
        df: &kept,
        hot: &hot,
    };
    run.pairs(own, sigma, held, &kept, pairs)?;
    // At dynamic weights the state's L_Ax and L_xx through the pairs'
    // path: its v over the same pieces, its right-hand side rebuilt.
    if let (Some(through), Some(rebuilt)) = (to.through, df.coupling_state()) {
        let rhs = [rebuilt[3], rebuilt[4], rebuilt[5]];
        run.through(own, sigma, held, &Rho::Pieces(mix, &hot), rhs, through)?;
    }
    Ok(shares)
}

/// The targets [`state_and_pairs`] writes in `out` over `x` Cartesians:
/// the state's three parts, under the request each pair's, and at
/// dynamic weights the state's E_ρ through the pairs' path.
pub(super) fn targets(out: &mut Nevpt2HessianResponseOutput, x: usize) -> Targets<'_> {
    Targets {
        parts: &mut out.parts[8 * x * x..],
        pairs: out.rho_pairs.as_deref_mut(),
        through: super::pairs_dw::e_rho(&mut out.dynamic),
    }
}
