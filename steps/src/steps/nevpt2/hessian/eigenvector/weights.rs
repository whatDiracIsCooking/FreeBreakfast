//! What [`PairRequest::coupling_pairs`](super::PairRequest::coupling_pairs)
//! keeps of each pair at `[casscf] dynamic_weights_beta`
//! (`docs/nevpt2_hessian.md`, "Dynamic weights"), in a module of its own
//! beside the step's files: the mix v = ρ + q + u its pass ran at, and
//! a_r = z·g_r and p_r = ∂(E\[W\] + Φ^SA)/∂w_r at its own multipliers and
//! adjoint, every pair in row order and, under
//! [`PairRequest::every_pair`](super::PairRequest::every_pair), every
//! state's (Q, Q) after them; nothing at fixed weights.

use fb_core_gpu::budget::{Budget, HeapBuf};

use super::{Nevpt2EigenvectorResponseOutput, PairRequest};
use crate::bus::{Config, Shared};
use crate::files::{File, HostArray};
use crate::steps::casscf::CasscfStep;

/// `nevpt2_pair_weights.npy`, every pair's v, a then p, `pairs × 3 ×
/// n_roots`, and `nevpt2_state_weights.npy`, every state's, `n_roots × 3
/// × n_roots`, in C order.
pub(super) const FILES: [&str; 2] = ["nevpt2_pair_weights.npy", "nevpt2_state_weights.npy"];

/// Every pair's v, a and p, then every state's, `3 n_roots` an entry.
pub(super) struct Kept {
    pairs: HeapBuf<f64>,
    states: HeapBuf<f64>,
}

/// One pair's (or state's) v, a and p, each `n_roots`.
#[derive(Clone, Copy, Debug)]
pub struct PairWeights<'a> {
    /// The mix v = ρ + q + u the pass ran at, ρ = diag W^PQ; Σ v = tr W.
    pub mix: &'a [f64],
    /// a_r = z·g_r, the solve's Z against each root's orbital gradient.
    pub a: &'a [f64],
    /// p_r = ⟨γ̄_SA + 𝒲, γ_r⟩, the explicit derivative in each root's
    /// weight.
    pub p: &'a [f64],
}

/// Whether the step keeps them: under the request at dynamic weights.
fn kept(config: &Config, request: PairRequest) -> bool {
    request.coupling_pairs
        && config
            .options::<CasscfStep>()
            .dynamic_weights_beta
            .is_some()
}

/// The heap they take, none where they are not kept.
pub(super) fn budget(shared: &Shared, budget: &Budget<'_>, request: PairRequest) -> Option<Kept> {
    let n = shared.options::<CasscfStep>().nroots;
    let states = n * usize::from(request.every_pair);
    kept(&shared.config, request).then(|| Kept {
        pairs: budget.heap(n * n.saturating_sub(1) / 2 * 3 * n),
        states: budget.heap(states * 3 * n),
    })
}

impl Nevpt2EigenvectorResponseOutput {
    /// Entry `at`'s v, a and p: pairs P < Q in row order, then under
    /// [`PairRequest::every_pair`](super::PairRequest::every_pair) each
    /// state's (Q, Q) in H_eff's order; `None` past them, at fixed weights
    /// or without
    /// [`PairRequest::coupling_pairs`](super::PairRequest::coupling_pairs).
    #[must_use]
    pub fn weights(&self, at: usize) -> Option<PairWeights<'_>> {
        let n = self.eigenvalues.len();
        let pairs = n * n.saturating_sub(1) / 2;
        let kept = self.weights.as_ref()?;
        let (from, at) = match at.checked_sub(pairs) {
            None => (&kept.pairs, at),
            Some(state) => (&kept.states, state),
        };
        let entry = from.get(at * 3 * n..(at + 1) * 3 * n)?;
        let (mix, rest) = entry.split_at(n);
        let (a, p) = rest.split_at(n);
        Some(PairWeights { mix, a, p })
    }

    /// Entry `at`'s v, a and p, [`Self::weights`]' order, copied in where
    /// they are kept.
    pub(super) fn keep_weights(&mut self, at: usize, [mix, a, p]: [&[f64]; 3]) {
        let n = self.eigenvalues.len();
        let pairs = n * n.saturating_sub(1) / 2;
        let Some(kept) = self.weights.as_mut() else {
            return;
        };
        let (into, at) = match at.checked_sub(pairs) {
            None => (&mut kept.pairs, at),
            Some(state) => (&mut kept.states, state),
        };
        if let Some(entry) = into.get_mut(at * 3 * n..(at + 1) * 3 * n) {
            for (into, from) in entry.chunks_exact_mut(n).zip([mix, a, p]) {
                into.copy_from_slice(&from[..n]);
            }
        }
    }
}

/// Their files over `n` QD states, each written where it holds an entry.
pub(super) fn files(n: usize) -> [File<Nevpt2EigenvectorResponseOutput>; 2] {
    let pairs: HostArray<Nevpt2EigenvectorResponseOutput> = (
        |o| o.weights.as_ref().map_or(&[], |k| &k.pairs[..]),
        |o| o.weights.as_mut().map_or(&mut [], |k| &mut k.pairs[..]),
    );
    let states: HostArray<Nevpt2EigenvectorResponseOutput> = (
        |o| o.weights.as_ref().map_or(&[], |k| &k.states[..]),
        |o| o.weights.as_mut().map_or(&mut [], |k| &mut k.states[..]),
    );
    let held = |o: &Nevpt2EigenvectorResponseOutput| o.weights.is_some();
    [
        File::host(
            FILES[0],
            Vec::from([n * n.saturating_sub(1) / 2, 3, n]),
            true,
            pairs,
        )
        .kept(held),
        File::host(FILES[1], Vec::from([n, 3, n]), true, states)
            .kept(|o| o.weights.as_ref().is_some_and(|k| !k.states.is_empty())),
    ]
}
