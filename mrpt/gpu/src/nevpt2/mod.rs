//! NEVPT2 over the CASSCF's or CASCI's orbitals and roots, density fitted
//! over the SCF's `EriManager` and its aux set, on gpu0: the port of
//! `cpp-final:src/nevpt2`, `docs/nevpt2/nevpt2.tex` its derivation.
//!
//! - **The integrals** ([`integrals`]): the MO blocks of the fitted B
//!   that the classes read, the active `h2e`, and the ten external
//!   four-index slabs, each built over a batch of its batch axis so no
//!   whole external block need exist.
//! - **The intermediates** ([`intermediates`]): the strongly contracted
//!   classes' RDM-only blocks, each the C++'s einsum strings lowered onto
//!   `fb_recipes::einsum`'s pairwise contraction, its slice-adds permutes
//!   into a strided block.
//! - **Strongly contracted NEVPT2** ([`sc`]): a state's inputs, and its
//!   eight classes and their total, each walked over its slabs in batches,
//!   a given width or the widest its scratch holds, and finished on the
//!   host as PySCF's `_norm_to_energy`.
//! - **Strongly contracted NEVPT2 backwards** ([`sc_adjoint`]): a class
//!   energy's raw partial derivatives onto a bar a field of its inputs
//!   and onto Λ, each term's einsum run with the output and an operand
//!   swapping roles, for the gradient.
//! - **The functional E(h, B, c)** ([`adjoint`]): every array the
//!   class walks read built from the integrals in the MO basis of the
//!   orbitals and the CI vector, ε rebuilt from them, a frozen core split
//!   by reader, and SC's energy over them, for the gradient.
//! - **The QD functional E\[W\]** ([`qd_adjoint`]): every pair's inputs
//!   over a state average's roots, ε the state-averaged Fock's diagonal,
//!   and E\[W\]'s adjoint around either QD walk backwards, for the gradient.
//! - **SC-QD-NEVPT2's couplings** ([`qd`]): ⟨I|V|Ψ_J⁽¹⁾⟩ of every
//!   class over n states' pair inputs, the diagonal SC's own classes and
//!   each transition entry's norms walked as SC's.
//! - **Partially contracted NEVPT2** ([`pc`]): a class's metric and Dyall
//!   block solved once into the eigenbasis of the one over the other's
//!   kept range, then walked over its slabs as SC's, each tuple finished
//!   on the host in that basis.
//! - **Partially contracted NEVPT2 backwards** ([`pc_adjoint`]): a
//!   class's solve run backwards at its eigenbasis held, its bars onto
//!   SC's block bars and through [`sc_adjoint`]'s sweep, for the gradient.
//! - **The state-specific result** ([`state`]): every root of a
//!   reference canonicalized over its own Fock, its blocks, RDMs and
//!   classes, SC's or PC's, the body of `fb-steps`' `[nevpt2]`.
//! - **The builders' tangent** ([`tangent`]): the functional's builders
//!   and f's inactive blocks at a point and their forward tangent along
//!   directions of (h, B, c), each term by its product rule and the RDMs
//!   exactly, for the Hessian.
//! - **Strongly contracted NEVPT2's second order** ([`sc_hvp`]): a class
//!   energy's Hessian-vector product, the tangent of [`sc_adjoint`]'s bars
//!   along a direction of its inputs, forward over the reverse pass at
//!   fixed multipliers, for the Hessian.
//! - **Strongly contracted NEVPT2's third order** ([`sc_second`]): a
//!   class's bars' second tangent along a line of its inputs, forward over
//!   forward over the reverse pass, the multipliers' second tangent
//!   analytic, for the cubic.
//! - **Partially contracted NEVPT2's second order** ([`pc_hvp`]): a
//!   class energy's Hessian-vector product through the class solve's
//!   tangent, for every class with a solve, forward over [`pc_adjoint`]'s
//!   reverse pass at fixed multipliers, for the Hessian.
//! - **Partially contracted NEVPT2's third order** ([`pc_second`]): a
//!   class's bars' second tangent along a line of its inputs at the kept
//!   span held, the class solve's second tangent through its own
//!   factorization, for the cubic.
//! - **PC's Schur lift** ([`pc_lift`]): how a class metric's null modes
//!   rise at second order along a path of the CI vector, and a ket's
//!   null modes' overlap with each bra, for the Hessian's refusal.
//! - **QD-NEVPT2's second order** ([`qd_hvp`]): the couplings'
//!   Hessian-vector product, SC's and PC's, the tangent of the QD reverse
//!   pass's bars along directions of every pair's inputs, forward over it
//!   at fixed multipliers, for the QD Hessian.
//! - **QD-NEVPT2's third order** ([`qd_second`]): the couplings' bars'
//!   second tangent along a line of every pair's inputs, SC's and PC's,
//!   forward over forward over the QD reverse pass, SC's finish and PC's
//!   solve differentiated analytically, for a QD state's cubic.
//! - **The QD Hessian's divisions** ([`divisions`]): two CASSCF roots and
//!   the ensemble's edge under 1e-8 Eh refused, the QD gap, the smallest
//!   inactive gap and the smallest denominator reported, on the host
//!   before anything runs.
//! - **The Hessian's own parts** ([`hessian`]): the coordinates,
//!   Σ ⟨t, product t⟩ with SC's partnered pairs, the rotation cross terms
//!   and κ_oo rows, SC's mixing refusal, PC's degenerate inactive pairs,
//!   a QD state's term (ii) in closed form, and the dynamic weights' two
//!   corrections, for the steps to assemble.
//! - **The Hessian-vector product** ([`hessian_product`]): the tangent of
//!   [`adjoint::sc_adjoint`]'s h̄, Λ and y and of Φ's along directions of
//!   (h, B, c), forward over the reverse pass, SC's and PC's, of one root
//!   and of a QD state at W with its weight slot, for the Hessian.
//! - **The cubic's product** ([`cubic_product`]): the second line
//!   tangent of [`hessian_product`]'s adjoint and source term along a line
//!   of (h, B, c), forward over forward over the reverse pass, SC's, for
//!   the cubic.
//! - **The parameter response and total tangent** ([`hessian_tangents`]):
//!   κ_oo by one division a core or virtual pair from the builders'
//!   tangent of f, under the degenerate-pair rule, and t_x of (h, B, c)
//!   from the derivative integrals and the CP-CASSCF columns, of one root
//!   and over a state average with Θ, and the dynamic weights' ẇ, for the
//!   Hessian.
//! - **E_ρ's share of the QD Hessian** ([`hessian_share`]): the CP
//!   right-hand side at ρ against x and x's coupled product at ρ, x with
//!   every pair's rotation, for the Hessian.
//! - **The cubic's multiplier responses** ([`cubic_response`]): b^A's
//!   shares and the first-order multipliers they give, one submodule a
//!   piece, for the cubic.
//! - **The cubic's own parts** ([`cubic`]): the NEVPT2 cubic force
//!   constants' pieces, one submodule each, for the steps to assemble.
//! - **The inactive multipliers** ([`zc`]): z^c, one division a core or
//!   virtual pair from A and ε under the degenerate-pair rule, and
//!   Φ = ⟨z^c, f⟩ over the generalized Fock at γ_SA with its adjoints, for
//!   the gradient.
//! - **The coupling's pieces** ([`nac`]): the PT2 transition density
//!   D^PT2 = Σ T_MN ⟨Ψ⁽¹⁾_M|E_xy|N⟩ over an antisymmetric T, SC's and
//!   PC's, from the QD walk's kets and the T-weighted transition dm1 and
//!   dm2, QD states P and Q's coupling matrices W^PQ and T^PQ from
//!   H_eff, and the coupling d_PQ summed on the host from its derivative
//!   passes, for the coupling.
//! - **The Lagrangians** ([`lagrangian`]): the single state's and a QD
//!   state's in the W form, at fixed and at dynamic weights, the
//!   functional's adjoints and Φ's summed field by field, the Z-vector's
//!   right-hand sides, its block solve on the caller's H̃ and the
//!   symmetry gate, for the gradient and the coupling's numerator.
//!
//! The Hessian's skeleton and a QD state's ζ term are the crate's
//! [`fb_mcscf::adjoint_xy`] and [`fb_mcscf::zeta_terms`], and its CASSCF parts
//! the CASSCF Hessian's (`docs/nevpt2_hessian.md`, "The module and its
//! edges").
//!
//! Safe Rust, as the rest of the crate: it launches no kernel of its own.
//! Its permute and contraction are `fb_recipes::einsum`'s, its gemms the
//! guard's.

pub mod adjoint;
pub mod cubic;
pub mod cubic_product;
pub mod cubic_response;
pub mod divisions;
pub mod hessian;
pub mod hessian_product;
pub mod hessian_share;
pub mod hessian_tangents;
pub mod integrals;
pub mod intermediates;
pub mod lagrangian;
pub mod nac;
pub mod pc;
pub mod pc_adjoint;
pub mod pc_hvp;
pub mod pc_lift;
pub mod pc_second;
pub mod qd;
pub mod qd_adjoint;
pub mod qd_hvp;
pub mod qd_second;
pub mod sc;
pub mod sc_adjoint;
pub mod sc_hvp;
pub mod sc_second;
pub mod state;
pub mod tangent;
pub mod zc;
