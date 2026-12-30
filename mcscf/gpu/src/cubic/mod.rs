//! Holds the passes of the CASSCF cubic force constants, the third
//! derivative of the CASSCF energy along the nuclear coordinates
//! (`docs/casscf_cubic.md`, "The equations").
//!
//! Each tensor is `(3 n_atom)³` in hartree/bohr³ at `(x 3 n_atom + y) 3
//! n_atom + z`, `x = 3 A + k`, the DF-RHF cubic's layout.
//!
//! - [`densities`]: the first-order densities 𝔡^z k = 2 runs at, each a
//!   generator on base RDMs plus transition RDMs.
//! - [`dynamic`]: eq. dw's scalar products at dynamic weights, on the
//!   host.
//! - [`explicit`]: the third-derivative integrals at a gradient's fixed
//!   densities and fitted store, `⟨I^(xyz), d⟩`.
//! - [`exyz`]: eq. exyz's Fock terms against the connection, `2 ⟨F,
//!   τ^xyz⟩` and `Σ_(xy|z) 2 ⟨F[I^(z)], τ^xy⟩`.
//! - [`k0`]: the group k = 0's 𝒯 terms, ∇³_λ E on three columns of
//!   the parameters.
//! - [`k1`]: the products a·𝒜^z b of the Hessian's operator at the
//!   derivative integrals, the group k = 1's.
//! - [`k2`]: the group k = 2, the Hessian's E_xy at a run of weighted
//!   first-order densities.
//! - [`response`]: b^x and z^x, the multiplier's first-order response.
//! - [`rotation`]: eq. elim's sums over the equal-weight block's ℍ^x.

#![forbid(unsafe_code)]

pub mod densities;
pub mod dynamic;
pub mod explicit;
pub mod exyz;
pub mod k0;
pub mod k1;
pub mod k2;
pub mod response;
pub mod rotation;
