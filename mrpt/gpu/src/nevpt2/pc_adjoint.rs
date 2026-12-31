//! Runs the partially contracted NEVPT2 of one state backwards, class by
//! class.
//!
//! It is the port of `pc_class_energies_adjoint`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`, "The PC reverse pass"; the
//! energy README's "The PC reverse pass" and "The conditioning floor") at
//! one state, for the gradient (`docs/nevpt2_gradient.md`, "The module and
//! its edges"). One class's reverse is [`class_energy_adjoint`], over the
//! scratch [`adjoint_scratch`] sizes; the eight together are
//! [`class_energies_adjoint`], over [`class_energies_adjoint_scratch`]'s.
//! Each adds the class energy's raw partial derivatives onto
//! [`EnergyBars`](super::sc_adjoint::EnergyBars) and onto Λ through each slab's adjoint
//! ([`slab_adjoint`](crate::integrals::slab_adjoint)). PC-QD-NEVPT2's couplings backwards at H̄ = W are
//! [`pc_effective_hamiltonian_adjoint`], over
//! [`pc_effective_hamiltonian_adjoint_scratch`]'s: the same walk, each
//! ket's with its bras beside it ("PC-QD" in the table below).
//! [`pc_effective_hamiltonian_adjoint_seeds`] is that walk at several W̄
//! at once: each class's intermediates, solve, bras' T, slabs and `y` and
//! the kept span's basis formed once, each seed's multipliers a sum of the
//! batch's terms at its weights ("PC-QD" in the table below) and its bars its own, over
//! [`pc_effective_hamiltonian_adjoint_seeds_scratch`]'s.
//!
//! An item's comment cites a section of this module by its name; each is
//! the header of the module that holds its code:
//!
//! | Section | Module |
//! | --- | --- |
//! | "The solve backwards", "The conditioning floor", "Refusals" | `walk_back` |
//! | "The kept span's rotation" | `span` |
//! | "Onto SC's block bars" | `matrices` |
//! | "The fixed walk" | `one_class` |
//! | "The held set's storage" | `held` |
//! | "PC-QD" | `effective_hamiltonian` |
//! | "The uniform solve backwards" | `uniform` |
//!
//! `plan` sizes a class's walk, `terms` forms a batch's terms on the host,
//! `energies` runs the eight classes of a state and `uniform_walk` walks
//! the stacked pencil.

mod effective_hamiltonian;
mod energies;
mod held;
mod matrices;
mod one_class;
mod plan;
mod span;
mod terms;
mod uniform;
mod uniform_walk;
mod walk_back;

pub use effective_hamiltonian::{
    pc_effective_hamiltonian_adjoint, pc_effective_hamiltonian_adjoint_scratch,
    pc_effective_hamiltonian_adjoint_seeds, pc_effective_hamiltonian_adjoint_seeds_scratch,
};
pub use energies::{class_energies_adjoint, class_energies_adjoint_scratch};
pub use held::{Held, HeldField, HeldPool, Pooled, matrices_len, transition_matrices_len};
pub(super) use held::{Report, Rows};
pub(crate) use matrices::{Basis, MetricBack, matrix_bars, metric_back};
pub(super) use matrices::{class_matrices, class_matrices_scratch};
pub(super) use one_class::couplings_walk;
pub use one_class::{
    class_couplings_walk, class_couplings_walk_pooled, class_energy_adjoint, class_energy_walk,
};
pub use plan::adjoint_scratch;
pub(crate) use plan::{back_scratch, contraction_scratch, swapped};
pub use uniform::{uniform_adjoint_scratch, uniform_class_adjoint, uniform_class_walk};
pub(super) use uniform_walk::uniform_walk;
