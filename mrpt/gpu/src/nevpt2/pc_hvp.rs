//! Computes partially contracted NEVPT2's second order, class by class:
//! the Hessian-vector product of a class energy.
//!
//! It is the tangent of [`super::pc_adjoint`]'s bars along a direction of
//! the class walk's inputs, forward over the reverse pass. The port of
//! `pc_class_energies_hvp`'s first half
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The PC
//! Hessian-vector product"), for the Hessian (`docs/nevpt2_hessian.md`,
//! "The Hessian-vector product"): the class solve's tangent and every
//! class with a solve over it, Sijr, Srsi, Srs, Sij, Sir, Sr and Si
//! (Sijrs, SC's, is [`super::sc_hvp`]'s). One class's product is
//! [`class_energy_hvp_at`] at the adjoint's conditioning floor,
//! [`class_energy_hvp`] at the round-off cut, over the scratch
//! [`hvp_scratch`] sizes.
//!
//! # The two terms
//!
//! With U held, a tuple's energy is `−c yᵀ A⁻¹ y` (a pair's `2 direct −
//! exchange` the same over its partner's or its exchange row), `y = Uᵀ b`,
//! `A = K′ + Δ S′`, `K′ = Uᵀ K U` and `S′ = Uᵀ S U`; at the point S′ = 1
//! and K′ = diag(λ), and with no mode dropped U spans everything, so the
//! energy at U held is the energy, whatever U. Its bars are then the fixed
//! walk's ([`class_energy_walk`](super::pc_adjoint::class_energy_walk)) at the multipliers `g = A⁻¹ y` gives
//! (`ȳ`, `M = Σ a wᵀ`, `M_Δ = Σ Δ a wᵀ` and `R = aᵀ S′ w` onto the orbital
//! energies, `a` and `w` linear in g as [`super::pc_adjoint`] says), so
//! their tangent along ẋ is
//!
//! - **the multipliers' tangent**, one fixed walk at them: the solve
//!   differentiated through its own factorization,
//!
//!   ```text
//!   ġ = (ẏ − Ȧ g) / (λ + Δ),   Ȧ = K̇′ + Δ Ṡ′ + Δ̇ 1,
//!   ```
//!
//!   then ȧ and ẇ by the same linear maps, `Ṁ = Σ (ȧ wᵀ + a ẇᵀ)`, `Ṁ_Δ = Σ
//!   (Δ̇ a wᵀ + Δ (ȧ wᵀ + a ẇᵀ))` and `Ṙ = ȧ·w + a·ẇ + aᵀ Ṡ′ w`, written
//!   analytically: the multipliers are rational in the inputs (the
//!   module's "On the device" says where each runs);
//! - **the bars at fixed multipliers, differentiated**: the fixed walk at
//!   the base point's multipliers along ẋ.
//!
//! No eigenvalue or eigenvector derivative appears: U's rotation within
//! the kept span is the mode-space solve's, carried by ġ.
//!
//! # Where the rest is
//!
//! Each further section is the header of the module that holds its code:
//! "The floor and the kept span" and "PC-QD" `energy`'s, "The kept span's
//! rotation" `span`'s, "Exact by degree, not a difference" `body`'s, "On
//! the device" `algebra`'s, "What it holds" `rows`' and `uniform_slabs`',
//! and "The uniform product" `uniform`'s and `frame_turn`'s.

mod algebra;
mod body;
mod energy;
mod frame_turn;
mod host_end;
mod multipliers;
mod rows;
mod span;
mod uniform;
mod uniform_slabs;

pub(super) use algebra::{add, algebra_len, at_base, norm, put, put_with, scale, with_read};
pub use body::class_couplings_hvp_at;
pub(super) use energy::{ENTRY, laid};
pub use energy::{
    Rotation, class_energy_hvp, class_energy_hvp_at, couplings_hvp_scratch, hvp_scratch,
};
pub(super) use host_end::host_end;
#[cfg(test)]
use multipliers::pair_closed;
pub(super) use multipliers::{Pair, each_tuple};
pub(super) use rows::{rows_len, runs};
pub(super) use span::{FAR, Span, span_bar_dot, span_turn};
pub use uniform::uniform_class_hvp;
pub use uniform_slabs::uniform_hvp_scratch;
pub(super) use uniform_slabs::{UNIFORM_SLABS, uniform_slab_lens};

#[cfg(test)]
mod tests;
