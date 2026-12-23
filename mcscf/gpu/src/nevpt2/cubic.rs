//! The NEVPT2 cubic's own parts, for the steps to assemble
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! "One root, assembled"): each `(3 n_atom)³` in the coordinates the
//! caller's stacks are in, at `(A n + B) n + C`, symmetric in (A, B, C)
//! by its sum over the six orderings.
//!
//! - [`rotation`]: eq. rot3, t's parts with κ and no second- or
//!   third-derivative integral, at N's adjoint and at each coordinate's
//!   first-order adjoint, and the CI vectors' jets.

pub mod rotation;
