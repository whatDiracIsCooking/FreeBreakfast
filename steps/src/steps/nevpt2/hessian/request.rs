//! What a reader asks of `nevpt2_hessian_response`, its
//! [`Step::Request`](fb_core_gpu::flow::Step::Request), in a module of
//! its own beside the step, with what the request demands of the steps
//! before and the files of what it keeps.

use std::marker::PhantomData;

use fb_core_gpu::flow::Demands;

use super::eigenvector::{Nevpt2EigenvectorResponseStep, PairRequest};
use super::files::Nevpt2HessianResponseOutput;
use super::qd_pairs::BLOCKS;
use super::response::Nevpt2HessianResponseStep;
use super::rho_zeta::PARTS;
use super::skeleton::Nevpt2HessianSkeletonStep;
use fb_core_gpu::budget::{Budget, HeapBuf};

use crate::bus::{Dims, MainBus, Shared};
use crate::files::{File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::CouplingPairs;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::DfHessian;

/// Each pair's files, `pairs ×` its blocks `× 3 n_atom × 3 n_atom` in C
/// order: the Z terms, a pair's `z_lx` then `z_third`; the E_ρ and ζ
/// parts, its `cp`, `root_hessian` then `zeta`; and the product and
/// rotation rows, its `hvp` to `degenerate`; and h^AB_PQ, one block.
const PAIRS: [&str; 4] = [
    "nevpt2_hessian_pair_z_terms.npy",
    "nevpt2_hessian_pair_e_rho.npy",
    "nevpt2_hessian_pair_product.npy",
    "nevpt2_hessian_couplings.npy",
];

/// Says what a reader asks of `nevpt2_hessian_response`
/// (`docs/nevpt2_cubic.md`, "Steps").
///
/// With `kept_tangents` the coordinates' tangent stacks and Q kept on the
/// host heap ([`Nevpt2HessianResponseOutput::kept`]), which the NEVPT2
/// cubic's response reads; with `coupling_pairs` each coupling pair's Z
/// terms, E_ρ and ζ parts, and product and rotation rows
/// ([`Nevpt2HessianResponseOutput::z_pairs`],
/// [`Nevpt2HessianResponseOutput::rho_pairs`],
/// [`Nevpt2HessianResponseOutput::product_pairs`]), and at dynamic weights
/// each pair's two corrections and ṗ, the product taking the state's weight
/// slot ([`Nevpt2HessianResponseOutput::dynamic_pairs`]), which term (i) at
/// W^PQ reads. Each folded by union; absent, the step keeps neither.
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::Nevpt2HessianRequest;
///
/// let kept = Nevpt2HessianRequest { kept_tangents: true, coupling_pairs: false };
/// let pairs = Nevpt2HessianRequest { kept_tangents: false, coupling_pairs: true };
/// let mut folded = Nevpt2HessianRequest::default();
/// folded.fold(kept);
/// folded.fold(pairs);
/// assert_eq!(folded, Nevpt2HessianRequest { kept_tangents: true, coupling_pairs: true });
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nevpt2HessianRequest {
    /// The tangents' stacks and Q kept.
    pub kept_tangents: bool,
    /// Each coupling pair's W-dependent parts kept.
    pub coupling_pairs: bool,
}

impl fb_core_gpu::flow::Request for Nevpt2HessianRequest {
    fn fold(&mut self, other: Self) {
        self.kept_tangents |= other.kept_tangents;
        self.coupling_pairs |= other.coupling_pairs;
    }
}

/// Under [`Nevpt2HessianRequest::coupling_pairs`], the pairs kept by
/// `nevpt2_eigenvector_response`, whose multipliers and ζ each pair
/// reads, by `DfHessian<Casscf>`, whose ζ shares, root right-hand sides
/// and passes it reads, by `nevpt2_hessian_skeleton`, whose skeleton
/// h^AB_PQ sums, and at dynamic weights by `casscf_hessian_response`,
/// whose z·H_r·λ^x each pair's D_x a_r takes.
pub(super) fn demands(shared: &Shared, on: &mut Demands<'_, MainBus, Nevpt2HessianResponseStep>) {
    if on.requested().coupling_pairs {
        if (shared.options::<CasscfStep>().dynamic_weights_beta).is_some() {
            on.request(CasscfHessianResponseStep, CouplingPairs(true));
        }
        let pairs = PairRequest {
            every_pair: false,
            coupling_pairs: true,
        };
        on.request(Some(Nevpt2EigenvectorResponseStep), pairs);
        on.request(DfHessian::<Casscf>(PhantomData), CouplingPairs(true));
        on.request(Some(Nevpt2HessianSkeletonStep), CouplingPairs(true));
    }
}

/// Each pair's files ([`PAIRS`]), kept at the request, at `r` roots.
pub(super) fn files(dims: &Dims, r: usize) -> [File<Nevpt2HessianResponseOutput>; 4] {
    let (x, pairs) = (3 * dims.n_atom, r * r.saturating_sub(1) / 2);
    let z: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.z_pairs.as_deref().unwrap_or_default(),
        |o| o.z_pairs.as_deref_mut().unwrap_or_default(),
    );
    let rho: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.rho_pairs.as_deref().unwrap_or_default(),
        |o| o.rho_pairs.as_deref_mut().unwrap_or_default(),
    );
    let hab: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.couplings.as_deref().unwrap_or_default(),
        |o| o.couplings.as_deref_mut().unwrap_or_default(),
    );
    let product: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.product_pairs.as_deref().unwrap_or_default(),
        |o| o.product_pairs.as_deref_mut().unwrap_or_default(),
    );
    [
        File::host(PAIRS[0], Vec::from([pairs, 2, x, x]), true, z).kept(|o| o.z_pairs.is_some()),
        File::host(PAIRS[1], Vec::from([pairs, PARTS, x, x]), true, rho)
            .kept(|o| o.rho_pairs.is_some()),
        File::host(PAIRS[2], Vec::from([pairs, BLOCKS, x, x]), true, product)
            .kept(|o| o.product_pairs.is_some()),
        File::host(PAIRS[3], Vec::from([pairs, x, x]), true, hab).kept(|o| o.couplings.is_some()),
    ]
}

/// Under [`Nevpt2HessianRequest::coupling_pairs`], every pair's `blocks`
/// `3 n_atom × 3 n_atom` blocks on the heap, a pair's after another's;
/// none without it.
pub(super) fn pairs(shared: &Shared, budget: &Budget<'_>, blocks: usize) -> Option<HeapBuf<f64>> {
    let asked = budget.request::<Nevpt2HessianRequest>().coupling_pairs;
    let (x, r) = (
        3 * shared.dims.n_atom,
        shared.options::<CasscfStep>().nroots,
    );
    asked.then(|| budget.heap(r * r.saturating_sub(1) / 2 * blocks * x * x))
}

impl Nevpt2HessianResponseOutput {
    /// At [`Nevpt2HessianRequest::coupling_pairs`] every pair's E_ρ and ζ
    /// parts, a pair after another in row order, its `cp`, `root_hessian`
    /// and `zeta`, `3 n_atom × 3 n_atom` each; none without it.
    #[must_use]
    pub fn rho_pairs(&self) -> Option<&[f64]> {
        self.rho_pairs.as_deref()
    }

    /// At [`Nevpt2HessianRequest::coupling_pairs`] every pair's product
    /// and rotation rows at its W^PQ, a pair after another in row order,
    /// its `hvp`, `rotation_tau`, `rotation_kappa`, `koo_rows` and
    /// `degenerate`, `3 n_atom × 3 n_atom` each in Cartesians; none
    /// without it.
    #[must_use]
    pub fn product_pairs(&self) -> Option<&[f64]> {
        self.product_pairs.as_deref()
    }
}
