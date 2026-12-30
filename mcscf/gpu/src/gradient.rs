//! Builds the CASSCF gradient's densities and runs its one
//! derivative-integral pass.
//!
//! It is the state-specific half of `cpp-final:src/mcscf/gradient`, in the
//! store form of `docs/casscf_gradient.md` ("The gradient", "The store and
//! the pairs") in place of the C++ tree's own Γ and W. At converged orbitals
//! C and one functional
//!
//! ```text
//! E_ω(γ, Γ) = ω E_cc + E_act(γ, Γ),      dE/dR = Σ D dh − Σ W dS + Σ Γ_P,mn d(mn|P)/dR
//!                                                 + Σ W_PQ d(P|Q)/dR + ω dV_nn
//! ```
//!
//! [`build`] leaves what the derivative integrals are contracted with:
//!
//! | Quantity | Where | From |
//! |---|---|---|
//! | `D = ω D_c + D_a`, `D_c = 2 C_core C_coreᵀ`, `D_a = C_act γ C_actᵀ` | gpu0, the caller's | gemms and one `geam` |
//! | `W = C sym(F) Cᵀ` | gpu0, the caller's | one `geam`, two gemms; F the functional's generalized Fock |
//! | T, `T_Q,xy = (C_occᵀ B_Q C_occ)_xy` | the host, the caller's partner | [`EriManager::transform`] |
//! | the store S⁰, `n_aux × n_occ × n_occ`, scale −1 | the host, the caller's | the page's table, from T, γ, Γ and ω; T and S⁰ alone are [`store`], which a caller with a pass of its own calls as often as it likes |
//! | d_{D_c}, d_{D_a} and `ω d_{D_c} + d_{D_a}` | the host, its pinned scratch | two [`EriManager::coulomb_vector`]s |
//! | `Σ Γ d(mn\|P)/dR` and W_PQ | the caller's [`GradientInto`] | one [`EriManager::gradient_stores`] |
//!
//! **The store**, element `(Q, x, y)` at `Q + n_aux (x + n_occ y)`, x the
//! left factor's orbital, both factors C_occ: core row i is
//! `Σ_p T_Q,ip G_py`, `G = diag(ω 1_core, γ)` (the core exchange, the
//! DF-RHF's at ω = 1 and γ = 0), active row t against active u is
//! `−½ Σ_vw Γ_tuvw T_Q,vw`, and active rows against core columns are zero.
//! [`EriManager::gradient_stores`] fits it in place against its partner T,
//! so `Γᴷ = −2 Σ S C_occ C_occ` and `Wᴷ = W[S⁰, T]`.
//!
//! **The Coulomb pairs** are `(ω d_{D_c} + d_{D_a}, D_c)` beside
//! `d_{D_c}` and `(d_{D_c}, D_a)` beside `d_{D_a}`: the derivative of
//! `½ ω (D_c|D_c) + (D_c|D_a)`, with no large core term cancelling and ω
//! one factor.
//!
//! **ω switches the core's own part**: D_c in D, the store's core–core
//! block and the first pair's `ω d_{D_c}`; 1 for a root, 0 for a
//! coupling's transition densities or a mix summing to 0. The one-electron
//! terms (`Σ D dh`, `−Σ W dS`, `ω dV_nn`) and `Σ W_PQ d(P|Q)/dR` are the
//! host's, as the gradient steps contract them.

#[cfg(doc)]
use fb_integrals::df_eri::EriManager;
#[cfg(doc)]
use fb_integrals::df_eri::GradientInto;

mod adjoint;
mod assemble;
mod root_pairs;
mod sizes;
mod spans;
mod state_specific;
mod tenants;
mod widened;

pub use adjoint::MoAdjoint;
pub use root_pairs::split_pairs;
pub use sizes::{adjoint_fits, adjoint_least, fits, lagrangian_fits, lagrangian_least, least};
pub use spans::Spans;
pub(crate) use state_specific::{add_coulomb_weight, whole};
pub use state_specific::{build, store};
pub use tenants::Tenants;
pub(crate) use widened::widened_store;

/// The GPU the densities are formed on: the privileged one.
const GPU0: usize = 0;

/// The Coulomb pairs a gradient hands [`EriManager::gradient_stores`].
const PAIRS: usize = 2;
/// The Lagrangian's: over D_c, `D_a^L + D_aL`, D_cL and `D_a^SA`.
const LAGRANGIAN_PAIRS: usize = 4;

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::split_pairs;
    use super::tenants::omega_of;

    /// A mix summing to 1 is a functional with the core's own part, one
    /// summing to 0 one without, any sign each; one summing to neither, or
    /// of the wrong length, is refused.
    #[test]
    fn a_mix_sums_to_one_or_to_zero() {
        assert_eq!(omega_of(&[0.0, 1.0, 0.0], 3).unwrap(), 1.0);
        assert_eq!(omega_of(&[1.5, -0.75, 0.25], 3).unwrap(), 1.0);
        assert_eq!(omega_of(&[0.5, -0.25, -0.25], 3).unwrap(), 0.0);
        assert!(omega_of(&[0.5, 0.25, 0.0], 3).is_err());
        assert!(omega_of(&[0.5, 0.5], 3).is_err());
        assert!(omega_of(&[f64::NAN, 1.0, 0.0], 3).is_err());
    }

    /// Two roots of equal weights under the 1e-8 hartree floor apart are
    /// refused, `Numerical`, naming both, whatever ȳ; at unequal weights
    /// the same gap is a rotation row and no refusal, its ζ zero.
    #[test]
    fn equal_roots_within_the_floor_are_refused_naming_both() {
        let overlaps = [0.3, -0.2, 0.1, 0.4, 0.5, -0.6, 0.7, 0.8, -0.9];
        let energies = [-1.0, -0.9, -0.9 + 5e-9];
        let (mut tau, mut zeta) = ([0.0; 3], [0.0; 3]);
        let equal = [1.0 / 3.0; 3];
        let err = split_pairs(&overlaps, (&equal, &energies), (&mut tau, &mut zeta)).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Numerical);
        assert!(err.message.contains("roots 1 and 2"), "{}", err.message);
        let unequal = [0.5, 0.3, 0.2];
        split_pairs(&overlaps, (&unequal, &energies), (&mut tau, &mut zeta)).unwrap();
        assert_eq!(zeta, [0.0; 3]);
        // τ_sr = M[s + 3 r] − M[r + 3 s], pairs (0, 1), (0, 2), (1, 2).
        assert_eq!(tau, [-0.2 - 0.4, 0.1 - 0.7, -0.6 - 0.8]);
    }
}
