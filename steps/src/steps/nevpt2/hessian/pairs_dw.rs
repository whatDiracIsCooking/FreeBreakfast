//! `nevpt2_hessian_response`'s coupling pairs at `[casscf]
//! dynamic_weights_beta` (`docs/nevpt2_hessian.md`, "Dynamic weights";
//! `docs/nevpt2_cubic.md`, "Steps"), in a module of its own beside the
//! step's body, which would pass its length's cap with it: each pair's
//! product along t, ẇ in its slot as the state's takes it, answering with
//! ṗ; and its `dynamic_first` and `dynamic_second`
//! ([`Weights::corrections_at`]) at its kept a and p
//! (`nevpt2_eigenvector_response`'s [`PairWeights`]), its D_x a_r =
//! z·g_r^(x) + z·H_r·λ^x (`df_hessian`'s and `casscf_hessian_response`'s at
//! its z) and that ṗ. Beside them the state's own through the same path at
//! (P, P), which its own parts check.
//!
//! [`PairWeights`]: super::eigenvector::PairWeights

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf};
use fb_core_gpu::flow::{Read, Step, View};
use fb_mcscf::nevpt2::hessian::Coordinates;

use super::coordinates::coordinates;
use super::dynamic::Weights;
use super::eigenvector::Nevpt2EigenvectorResponseOutput;
use super::files::Nevpt2HessianResponseOutput;
use super::product::Product;
use super::qd_pairs::{BLOCKS, Of};
use super::qd_product::{QdTerms, w_of};
use super::request::Nevpt2HessianRequest;
use super::response::Nevpt2HessianResponseStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::{
    CasscfHessianResponseOutput, CasscfHessianResponseStep,
};
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::{DfHessian, DfHessianOutput};
use crate::steps::hessian::sum::Hessian;
use crate::steps::nevpt2::response::{Nevpt2ResponseOutput, Nevpt2ResponseStep};

/// `nevpt2_hessian_pair_dynamic.npy`, every pair's `dynamic_first` then
/// `dynamic_second`, `pairs × 2 × 3 n_atom × 3 n_atom`, and
/// `nevpt2_hessian_pair_p_dot.npy`, every pair's ṗ, `pairs × k ×
/// n_roots`, in C order.
pub(super) const FILES: [&str; 2] = [
    "nevpt2_hessian_pair_dynamic.npy",
    "nevpt2_hessian_pair_p_dot.npy",
];

/// Every pair's two corrections and ṗ, a pair after another in row
/// order, and the state's own through the pairs' path
/// ([`Nevpt2HessianResponseOutput::dynamic_state`]'s six).
pub(crate) struct Dynamic {
    corrections: HeapBuf<f64>,
    p_dot: HeapBuf<f64>,
    state: [HeapBuf<f64>; 6],
}

/// The heap they take under [`Nevpt2HessianRequest::coupling_pairs`] at
/// a dynamically weighted QD state, none otherwise.
///
/// # Errors
/// The coordinates' (`InvalidConfig` for rows not orthonormal).
pub(super) fn budget(shared: &Shared, budget: &Budget<'_>) -> Result<Option<Dynamic>> {
    let asked = budget.request::<Nevpt2HessianRequest>().coupling_pairs;
    let casscf = shared.options::<CasscfStep>();
    let qd = shared.options::<crate::Nevpt2Step>().quasi_degenerate;
    if !(asked && qd && casscf.dynamic_weights_beta.is_some()) {
        return Ok(None);
    }
    let (x, n, k) = (
        3 * shared.dims.n_atom,
        casscf.nroots,
        coordinates(shared)?.0.k(),
    );
    let pairs = n * n.saturating_sub(1) / 2;
    let state = [2 * x * x, BLOCKS * x * x, k * n, 2 * x * x, n * x, k * n];
    Ok(Some(Dynamic {
        corrections: budget.heap(pairs * 2 * x * x),
        p_dot: budget.heap(pairs * k * n),
        state: state.map(|len| budget.heap(len)),
    }))
}

/// Their files ([`FILES`]), each written where they are kept.
pub(super) fn files(config: &Config, dims: &Dims) -> [File<Nevpt2HessianResponseOutput>; 2] {
    let (x, n) = (3 * dims.n_atom, config.options::<CasscfStep>().nroots);
    let k = (config.options::<Hessian<crate::Scf>>().coordinates)
        .as_ref()
        .map_or(x, Vec::len);
    let pairs = n * n.saturating_sub(1) / 2;
    let corrections: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.dynamic.as_ref().map_or(&[], |d| &d.corrections[..]),
        |o| {
            o.dynamic
                .as_mut()
                .map_or(&mut [], |d| &mut d.corrections[..])
        },
    );
    let p_dot: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.dynamic.as_ref().map_or(&[], |d| &d.p_dot[..]),
        |o| o.dynamic.as_mut().map_or(&mut [], |d| &mut d.p_dot[..]),
    );
    let held = |o: &Nevpt2HessianResponseOutput| o.dynamic.is_some();
    [
        File::host(FILES[0], Vec::from([pairs, 2, x, x]), true, corrections).kept(held),
        File::host(FILES[1], Vec::from([pairs, k, n]), true, p_dot).kept(held),
    ]
}

/// What the pairs' path keeps at dynamic weights, and what it reads: the
/// weight terms, the state's own product, W^P, and the steps whose pairs'
/// a, p and D_x a_r it reads.
pub(super) struct Keep<'a> {
    weights: &'a Weights,
    own: &'a QdTerms,
    kept: &'a mut Dynamic,
    w: Vec<f64>,
    ev: &'a Nevpt2EigenvectorResponseOutput,
    lagrangian: Read<'a, Nevpt2ResponseOutput>,
    df: Read<'a, DfHessianOutput>,
    cp: Read<'a, CasscfHessianResponseOutput>,
}

impl<'a> Keep<'a> {
    /// At a dynamically weighted QD state's `product` under the request
    /// (`kept`), the pairs' path over `view`'s steps; none otherwise.
    ///
    /// # Errors
    /// [`w_of`]'s.
    pub(super) fn of(
        view: &View<'a, MainBus, Nevpt2HessianResponseStep>,
        (weights, product): (Option<&'a Weights>, &'a Product<'_>),
        ev: &'a Nevpt2EigenvectorResponseOutput,
        kept: Option<&'a mut Dynamic>,
    ) -> Result<Option<Self>> {
        let (Some(weights), Product::Qd(own), Some(kept)) = (weights, product, kept) else {
            return Ok(None);
        };
        let lagrangian = view.read(Nevpt2ResponseStep);
        Ok(Some(Keep {
            weights,
            own,
            kept,
            w: w_of(&lagrangian, Some(ev))?,
            ev,
            lagrangian,
            df: view.read(DfHessian::<Casscf>(std::marker::PhantomData)),
            cp: view.read(CasscfHessianResponseStep),
        }))
    }

    /// The product's weight slot, the state's ([`Weights::slot`]).
    pub(super) fn slot(&self, q: &Coordinates) -> Option<Vec<f64>> {
        self.weights.slot(q.rows())
    }

    /// The state at (P, P), at W^P, its z^c and adjoint and the weight
    /// slot `slot`, and where its rows go.
    pub(super) fn state<'s>(&'s mut self, slot: Option<&'s [f64]>) -> (Of<'s>, &'s mut [f64]) {
        let adjoint = self.lagrangian.adjoint(0);
        let of = (&self.w[..], &self.lagrangian.zc[..], adjoint, slot);
        (of, &mut self.kept.state[1][..])
    }

    /// Pair `at`'s ṗ and two corrections from its product's `terms` in
    /// the coordinates `q` (whether keyed beside them), the state's own
    /// through the pairs' path at `None`, with its D_x a_r and its own
    /// product's ṗ.
    ///
    /// # Errors
    /// `InvalidConfig` where a step keeps no pairs' a, p or D_x a_r;
    /// [`Weights::corrections_at`]'s.
    pub(super) fn after(
        &mut self,
        q: (&Coordinates, bool),
        at: Option<usize>,
        terms: &QdTerms,
    ) -> Status {
        let missing = |what: &str| {
            Error::config(format!(
                "the {} step: the coupling pairs' corrections read {what}, which the plan does \
                 not keep",
                Nevpt2HessianResponseStep::NAME
            ))
        };
        let (z, h) = (
            (self.df.coupling_z_g_x()).ok_or_else(|| missing("df_hessian's z·G_s^x"))?,
            (self.cp.pairs_h_lambda())
                .ok_or_else(|| missing("casscf_hessian_response's z·H_r·λ^x"))?,
        );
        let len = h.1.len();
        let ((a, p), (z, h)) = match at {
            Some(at) => {
                let w = (self.ev.weights(at))
                    .ok_or_else(|| missing("nevpt2_eigenvector_response's a and p"))?;
                let one = |s: &[f64]| {
                    let pair = s.get(at * len..(at + 1) * len);
                    pair.map(<[f64]>::to_vec)
                        .ok_or_else(|| missing("this pair's D_x a_r"))
                };
                ((w.a, w.p), (one(z[0])?, one(h.0)?))
            }
            None => {
                let [p, a, _, _] = self.lagrangian.weight_terms();
                ((a, p), (z[1].to_vec(), h.1.to_vec()))
            }
        };
        let d_a: Vec<f64> = z.iter().zip(&h).map(|(g, h)| g + h).collect();
        let Dynamic {
            corrections,
            p_dot,
            state,
        } = &mut *self.kept;
        let (two, k_n) = (state[0].len(), state[2].len());
        let (into, to_p_dot) = match at {
            Some(at) => (
                &mut corrections[at * two..(at + 1) * two],
                &mut p_dot[at * k_n..(at + 1) * k_n],
            ),
            None => {
                let [_, _, to_p_dot, into, to_d_a, own] = state.each_mut();
                let n_x = to_d_a.len();
                to_d_a.copy_from_slice(&d_a[..n_x]);
                copy_or_zero(own, &self.own.p_dot);
                (&mut into[..], &mut to_p_dot[..])
            }
        };
        copy_or_zero(to_p_dot, &terms.p_dot);
        into.fill(0.0);
        self.weights.corrections_at(q, (a, p, &d_a, terms), into)
    }
}

/// `from` into `into` where it is `into`'s length (ṗ, empty in the
/// control without W′), else zero.
fn copy_or_zero(into: &mut [f64], from: &[f64]) {
    match from.len() == into.len() {
        true => into.copy_from_slice(from),
        false => into.fill(0.0),
    }
}

impl Nevpt2HessianResponseOutput {
    /// At [`Nevpt2HessianRequest::coupling_pairs`] and dynamic weights
    /// every pair's `dynamic_first` and `dynamic_second` (`3 n_atom × 3
    /// n_atom` each in Cartesians, as the state's parts) and its ṗ (`k ×
    /// n_roots` at `j n_roots + r` along the coordinates), each a pair
    /// after another in row order; none at fixed weights or without it.
    #[must_use]
    pub fn dynamic_pairs(&self) -> Option<[&[f64]; 2]> {
        (self.dynamic.as_ref()).map(|d| [&d.corrections[..], &d.p_dot[..]])
    }

    /// At [`Nevpt2HessianRequest::coupling_pairs`] and dynamic weights the
    /// state's own through the pairs' path at (P, P), each the layout of
    /// its own: E_ρ's `cp` and `root_hessian` from the one-hot pieces at
    /// its v; the product's and the rotation's five rows (`hvp` to
    /// `degenerate`) and ṗ through the pairs' function; the two
    /// corrections at its D_x a_r rebuilt from the pairs' parts at its z,
    /// that D_x a_r (`n_roots × 3 n_atom`), and its own product's ṗ, which
    /// the pairs' is checked against; none at fixed weights or without it.
    #[must_use]
    pub fn dynamic_state(&self) -> Option<[&[f64]; 6]> {
        (self.dynamic.as_ref()).map(|d| d.state.each_ref().map(|s| &s[..]))
    }
}

/// The state's E_ρ parts through the pairs' path in `dynamic`, to be
/// written, where they are kept.
pub(super) fn e_rho(dynamic: &mut Option<Dynamic>) -> Option<&mut [f64]> {
    dynamic.as_mut().map(|d| &mut d.state[0][..])
}
