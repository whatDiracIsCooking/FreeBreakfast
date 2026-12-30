//! Runs the strongly contracted NEVPT2 of one state backwards, class by
//! class.
//!
//! It is the port of `class_energies_adjoint`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The SC
//! reverse pass" and "The sweep"), for the gradient
//! (`docs/nevpt2_gradient.md`, "The module and its edges"). The eight
//! classes backwards are [`class_energies_adjoint`], over the scratch
//! [`class_energies_adjoint_scratch`] sizes; one class's is
//! [`class_energy_adjoint`], over [`adjoint_scratch`]'s. Each adds the
//! class energy's raw partial derivatives onto [`EnergyBars`], a bar a
//! field of [`EnergyInputs`], and onto Λ = ∂E/∂B through each slab's
//! adjoint ([`slab_adjoint`]). SC-QD-NEVPT2's couplings backwards at H̄ =
//! W are [`sc_effective_hamiltonian_adjoint`], over
//! [`sc_effective_hamiltonian_adjoint_scratch`]'s: the same walks, a
//! transition entry's norm walk among them, seeded by the couplings' bars.
//! [`sc_effective_hamiltonian_adjoint_seeds`] is that walk at several W̄
//! at once: the kets, each class's intermediates, slabs and tables and
//! Sijrs's slabs formed once, each seed's finish and bars its own, over
//! [`sc_effective_hamiltonian_adjoint_seeds_scratch`]'s.
//!
//! The class's Eq. 40 share, which no consumer reads, is not formed.
//!
//! # The modules
//!
//! - `bars`: [`EnergyBars`].
//! - `classes`: [`class_energy_adjoint`], [`class_energies_adjoint`] and
//!   their other forms, their scratch and "The batch".
//! - `couplings`: [`sc_effective_hamiltonian_adjoint`] and its seeds'
//!   forms.
//! - `back`: one class's walk, Sijrs's and a one-function class's η,
//!   under "The walk backwards"; `finish` is its finish on the host and
//!   `helpers` what the walks share.
//! - `sweep`: the intermediates backwards.
//! - `einsum_bars`: one term's adjoint, under "The einsum's adjoint".

#[cfg(doc)]
use super::sc::EnergyInputs;
use super::{qd, sc};
#[cfg(doc)]
use crate::integrals::slab_adjoint;

mod back;
mod bars;
mod classes;
mod couplings;
mod einsum_bars;
mod finish;
mod helpers;
mod sweep;
#[cfg(test)]
pub(super) mod tests;

pub(super) use back::Back;
pub use bars::EnergyBars;
pub use classes::{
    adjoint_scratch, class_energies_adjoint, class_energies_adjoint_scratch, class_energy_adjoint,
};
pub(super) use classes::{
    fixed, fixed_into, reverse, reverse_into, reverse_seeds, sijrs_along, sijrs_along_scratch,
};
pub(super) use couplings::{joined, transition_len};
pub use couplings::{
    sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch,
    sc_effective_hamiltonian_adjoint_seeds, sc_effective_hamiltonian_adjoint_seeds_host,
    sc_effective_hamiltonian_adjoint_seeds_scratch,
};
pub(crate) use einsum_bars::{einsum_adjoint, einsum_adjoint_scratch};
pub(super) use einsum_bars::{term_adjoint, term_adjoint_scratch};
pub(super) use finish::{Report, Seed, onto_energies, takes_one_function};
pub(crate) use helpers::{offsets, whole_mut};
pub(super) use sweep::builds_adjoint;
pub(crate) use sweep::rows_adjoint_scratch;
