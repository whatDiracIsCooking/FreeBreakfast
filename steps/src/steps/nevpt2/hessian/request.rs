//! What a reader asks of `nevpt2_hessian_response`, its
//! [`Step::Request`](fb_core_gpu::flow::Step::Request), in a module of
//! its own beside the step, with what the request demands of the steps
//! before and the files of what it keeps.

use std::marker::PhantomData;

use fb_core_gpu::flow::Demands;

use super::eigenvector::{Nevpt2EigenvectorResponseStep, PairRequest};
use super::files::Nevpt2HessianResponseOutput;
use super::response::Nevpt2HessianResponseStep;
use super::rho_zeta::PARTS;
use crate::bus::{Dims, MainBus};
use crate::files::{File, HostArray};
use crate::steps::casscf::hessian::CouplingPairs;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::DfHessian;

/// Each pair's files, `pairs ×` its blocks `× 3 n_atom × 3 n_atom` in C
/// order: the Z terms, a pair's `z_lx` then `z_third`, and the E_ρ and ζ
/// parts, its `cp`, `root_hessian` then `zeta`.
const PAIRS: [&str; 2] = [
    "nevpt2_hessian_pair_z_terms.npy",
    "nevpt2_hessian_pair_e_rho.npy",
];

/// What a reader asks of `nevpt2_hessian_response` (`docs/nevpt2_cubic.md`,
/// "Steps"): with `kept_tangents` the coordinates' tangent stacks and Q
/// kept on the host heap
/// ([`Nevpt2HessianResponseOutput::kept`]),
/// which the NEVPT2 cubic's response reads; with `coupling_pairs` each
/// coupling pair's Z terms and E_ρ and ζ parts
/// ([`Nevpt2HessianResponseOutput::z_pairs`],
/// [`Nevpt2HessianResponseOutput::rho_pairs`]), which term (i) at W^PQ
/// reads. Each folded by union; absent, the step
/// keeps neither.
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
    /// Each coupling pair's Z terms and E_ρ and ζ parts kept.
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
/// reads, and by `DfHessian<Casscf>`, whose ζ shares and root right-hand
/// sides it reads.
pub(super) fn demands(on: &mut Demands<'_, MainBus, Nevpt2HessianResponseStep>) {
    if on.requested().coupling_pairs {
        let pairs = PairRequest {
            every_pair: false,
            coupling_pairs: true,
        };
        on.request(Some(Nevpt2EigenvectorResponseStep), pairs);
        on.request(DfHessian::<Casscf>(PhantomData), CouplingPairs(true));
    }
}

/// Each pair's files ([`PAIRS`]), kept at the request, at `r` roots.
pub(super) fn files(dims: &Dims, r: usize) -> [File<Nevpt2HessianResponseOutput>; 2] {
    let (x, pairs) = (3 * dims.n_atom, r * r.saturating_sub(1) / 2);
    let z: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.z_pairs.as_deref().unwrap_or_default(),
        |o| o.z_pairs.as_deref_mut().unwrap_or_default(),
    );
    let rho: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.rho_pairs.as_deref().unwrap_or_default(),
        |o| o.rho_pairs.as_deref_mut().unwrap_or_default(),
    );
    [
        File::host(PAIRS[0], Vec::from([pairs, 2, x, x]), true, z).kept(|o| o.z_pairs.is_some()),
        File::host(PAIRS[1], Vec::from([pairs, PARTS, x, x]), true, rho)
            .kept(|o| o.rho_pairs.is_some()),
    ]
}
