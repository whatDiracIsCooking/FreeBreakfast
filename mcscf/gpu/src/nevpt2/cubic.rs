//! The NEVPT2 cubic's own parts, for the steps to assemble
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! "One root, assembled"): each `(3 n_atom)³` in the coordinates the
//! caller's stacks are in, at `(A n + B) n + C`, symmetric in (A, B, C)
//! by its sum over the six orderings.
//!
//! - [`rotation`]: eq. rot3, t's parts with κ and no second- or
//!   third-derivative integral, at N's adjoint and at each coordinate's
//!   first-order adjoint, and the CI vectors' jets.
//! - [`koo`]: eq. koo3, the κ_oo rows, what κ_oo adds to Ψ's third path
//!   derivative and the multiplier term past their parts along (κ_nr, c).
//! - [`eigenvalue`]: eq. qd3, a QD state's eigenvalue terms past term (i)
//!   from the couplings and the gaps, with its gap and mixing refusals.
//! - [`product`]: N‴ over every triple, `product_terms`, by polarization
//!   of a caller's second line tangent along t_A and t_A ± t_B, with SC's
//!   refusal of a coordinate that populates an empty perturber.
//! - [`skeleton_second`]: k = 2 of N, `adjoint_xy`'s build at each
//!   coordinate's first-order adjoint and its one-index term.
//! - [`dynamic`]: eq. dw3, the dynamic weights' W′, W″ and W‴ products
//!   and μ^C's, from per-root scalars.

pub mod dynamic;
pub mod eigenvalue;
pub mod koo;
pub mod product;
pub mod rotation;
pub mod skeleton_second;
