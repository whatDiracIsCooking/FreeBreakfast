//! Computes QD-NEVPT2's functional E\[W\] = Σ_MN W_MN H_MN over a state
//! average and its adjoint, SC's and PC's (`docs/nevpt2_gradient.md`, "The
//! QD functional and its Lagrangian").
//!
//! It is the port of `qd_arrays`, `qd_sc_energy`, `qd_pc_energy`,
//! `qd_adjoint`, `qd_sc_adjoint` and `qd_pc_adjoint`
//! (`cpp-final:src/nevpt2/gradient/qd.cpp`; its README's "SC-QD-NEVPT2:
//! the functional E\[W\] and its adjoint" and PC's). [`builders`] builds
//! every pair's inputs from `(h, B)` and the roots, which
//! `sc_effective_hamiltonian` or `pc_effective_hamiltonian` walk;
//! [`qd_adjoint`] runs either walk backwards at H̄ = W and the builders
//! after it, onto h̄, Λ, every root's ȳ and the weights' bars.
//!
//! # The functional
//!
//! **It mirrors E(h, B, c)'s** ([`super::adjoint`], "The functional") over
//! the shared orbitals. One set of shared arrays, [`super::adjoint`]'s
//! builders over no state, serves every pair: the blocks, B_cc, B_vv's
//! diagonal, h2e, `(tu|vw)`, F^I and the `h1e_v_*`. Their dm3, f3ca and
//! f3ac are zeroed rather than built, since no QD reader takes them: a
//! state's entry reads its own, a transition's its own dm1–dm3 and no f3,
//! and the builders backwards skip the traces. Then:
//!
//! - **Each root r's own RDMs**: dm3, f3ca and f3ac by `fb_ci::rdm::rdm3`
//!   over the shared `(tu|vw)`, dm2 and dm1 dm3's traces `/ N`.
//! - **Each ordered pair (I, J), I ≠ J**: the transition dm3 ⟨I|E E E|J⟩ by
//!   `fb_ci::rdm::trans_rdm3`, dm2 and dm1 its traces `/ N` (Σ_t E_tt is N
//!   on the ket), so its bars fold into dm3's by the traces' adjoint; no
//!   transition f3 is built, since only a state's own entry reads one.
//! - **γ_SA = Σ_r w_r γ_r in the shared dm1**, and g, ε_core and ε_virt
//!   built again over it: ε is the **state-averaged** Fock's diagonal,
//!   rebuilt from the roots at every point. The weights are taken as given,
//!   so the functional is defined, and differentiated, at any weights.
//!
//! The walk's pair inputs are n × n row-major: entry `(I, I)` root I's own
//! RDMs, entry `(I, J)` the pair's transition dm1, dm2 and dm3 with the
//! shared arrays' zeroed f3ca and f3ac (n⁶ long, not read), each over the
//! shared fields and ε_SA. At one root of weight 1 every input a walk reads
//! is [`super::adjoint`]'s through the same operations (γ_SA is 1 · γ).
//!
//! # The modules
//!
//! - `sizes`: the lengths of the arrays, the bars and the scratch.
//! - `forward`: [`builders`] and its [`QdBuilt`].
//! - `dm3_traces` and `reversal`: dm3's traces and a pair's index
//!   reversal.
//! - `entries`: [`qd_adjoint`] and its other forms, under "The reverse
//!   pass"; `body` is their one body and `reverse` the pass itself.
//! - `uniform` and `model_hamiltonian`: the uniform perturber space's
//!   f3s, fold and reverse, under "The uniform perturber space", and its
//!   model-space h.

use super::adjoint;

mod body;
mod dm3_traces;
mod entries;
mod forward;
mod model_hamiltonian;
mod reversal;
mod reverse;
mod sizes;
mod uniform;

pub(super) use body::{Out, Seeded, adjoint_in_seeds};
pub(super) use dm3_traces::traces;
pub(crate) use dm3_traces::traces_adjoint;
pub use entries::{
    Handoff, QdAdjoint, SeedHandoff, qd_adjoint, qd_adjoint_rows, qd_adjoint_rows_seeds,
    qd_adjoint_seeds, qd_adjoint_streamed, qd_adjoint_streamed_seeds,
};
pub(super) use forward::held;
pub use forward::{QdBuilt, builders, builders_streamed};
pub use model_hamiltonian::{active_hamiltonian, pc_effective_hamiltonian_uniform_adjoint};
pub(super) use reversal::{off_diagonal, reverse_dm3_onto, reversed};
pub use reversal::{reversed_f3_adjoint, reversed_f3_adjoint_scratch, reversed_f3_tangent};
pub(super) use sizes::own_len;
pub(crate) use sizes::trace_scratch;
pub use sizes::{adjoint_scratch, arrays_len, streamed_lens, streamed_scratch};
pub use uniform::{
    qd_adjoint_uniform_streamed, uniform_f3s, uniform_pair_fold, uniform_pair_fold_scratch,
    uniform_streamed_scratch,
};
