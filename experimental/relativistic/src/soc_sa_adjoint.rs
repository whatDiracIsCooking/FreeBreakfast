//! The nuclear gradient of a spin-orbit coupling and of a spin-orbit level
//! over SA-CASSCF orbitals shared by singlets and triplets, one Z-vector
//! solve each (#6177; `notes/soc_sa_adjoint.md` is the account, with the
//! map onto `fb-mcscf`'s Z-vector).
//!
//! The scalar X is an [`Adjoint`] at a point whose orbitals are the
//! SA-CASSCF's, as in [`crate::soc_sa_tangent`], whose derivative along a
//! direction is
//!
//! ```text
//! dX/dt = explicit · d + ½ ⟨g, U⟩ + Σ_I ⟨r_I, dc_I/dt⟩ + Σ_I w_I dE_I/dt.
//! ```
//!
//! The responses solve one symmetric system, so its solve at the
//! right-hand sides `(g, r_I, w_I)` stands for all `3 n_atom` of them. The
//! three are [`Adjoint::orbital_rhs`], [`Adjoint::ci_rhs`] and
//! [`Adjoint::weights`]; the solve is `reference/sa_response.py
//! --adjoint`'s (`notes/sa_response.md`), which returns [`Multipliers`].
//! [`gradient`] contracts them:
//!
//! ```text
//! dX/dR = explicit + ⟨C P Cᵀ, ∂T + ∂V⟩ + ⟨C W Cᵀ, ∂S⟩ + generator,
//! ```
//!
//! P the density, W the overlap's multiplier and the generator's part the
//! two-electron derivative and the nuclear repulsion. The operator's own
//! derivative and the reorthonormalization are the explicit term. What a
//! CASCI in RHF orbitals changes is in the solve alone, so this is
//! [`Adjoint::gradient`] at other multipliers.

use crate::soc_adjoint::{Adjoint, Multipliers};
use crate::soc_tangent::Point;

/// The whole nuclear gradient of `scalar`, built at `point`: `3 n_atom` at
/// `3 A + k`, from the multipliers of its one solve over the SA-CASSCF's
/// response equations. The core Hamiltonian is `T + V`.
#[must_use]
pub fn gradient(scalar: &Adjoint, point: &Point<'_>, multipliers: &Multipliers<'_>) -> Vec<f64> {
    scalar.gradient(point, multipliers)
}
