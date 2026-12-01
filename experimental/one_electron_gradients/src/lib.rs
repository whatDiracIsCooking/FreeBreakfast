//! `one_electron_gradients`: the analytic nuclear derivatives of the
//! one-electron tensors, the overlap S, the kinetic energy T, the nuclear
//! attraction V, the dipole and the quadrupole, and of the density-fitting
//! Coulomb metric `(P|Q)`, each contracted with a caller's matrix, on
//! rayon's threads. Plain Rust, no device.
//!
//! One function per tensor:
//!
//! | Function | Returns |
//! |---|---|
//! | [`overlap_gradient`] | `Σ M dS/dR`, `n_atom × 3` |
//! | [`kinetic_gradient`] | `Σ M dT/dR`, `n_atom × 3` |
//! | [`potential_gradient`] | `Σ M dV/dR`, `n_atom × 3`, the nuclei's own motion included |
//! | [`dipole_gradient`] | `Σ M dμ_c/dR`, `n_atom × 3 × 3` |
//! | [`quadrupole_gradient`] | `Σ M dQ_cd/dR`, `n_atom × 3 × 6` |
//! | [`metric_gradient`] | `Σ M d(P\|Q)/dR` over an aux basis, `n_atom × 3` |
//!
//! Every matrix is spherical, `nao_sphe²` column-major, and need not be
//! symmetric: each tensor is, so only `(M + Mᵀ) / 2` reaches it. The
//! basis is placed `primitive_normalized()`, as `fb-integrals-host`'s.
//! [`dipole`] and [`quadrupole`] form the multipole matrices themselves,
//! which the tests difference.
//!
//! **Spherical matrices, Cartesian primitives, one shell pair at a time.**
//! Each shell pair carries its block of the matrix to its Cartesian
//! functions, `U_a M_ab U_bᵀ`, with each shell's solid-harmonic block, and
//! the primitives are summed against that (the DF-RHF gradient
//! prototype's host route).
//! No basis-wide transform or Cartesian matrix is formed. Rayon's tasks
//! are the unordered shell pairs, each folding into its thread's own
//! accumulator.

mod boys;
mod hermite;
mod kinetic;
mod metric;
mod multipole;
mod overlap;
mod potential;
mod shell;

pub use kinetic::kinetic_gradient;
pub use metric::metric_gradient;
pub use multipole::{
    DIPOLE, QUADRUPOLE, dipole, dipole_gradient, moments, moments_gradient, quadrupole,
    quadrupole_gradient,
};
pub use overlap::overlap_gradient;
pub use potential::potential_gradient;
