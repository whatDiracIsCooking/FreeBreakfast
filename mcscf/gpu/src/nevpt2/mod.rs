//! NEVPT2 over the CASSCF's or CASCI's orbitals and roots, density fitted
//! over the SCF's `EriManager` and its aux set, on gpu0: the port of
//! `cpp-final:src/nevpt2`, `docs/nevpt2/nevpt2.tex` its derivation.
//!
//! - **The integrals** ([`integrals`]): the MO blocks of the fitted B
//!   that the classes read, the active `h2e`, and the ten external
//!   four-index slabs, each built over a batch of its batch axis so no
//!   whole external block need exist.
//!
//! Safe Rust, as the rest of the crate: it launches no kernel of its own.
//! Its permute and contraction are `fb_recipes::einsum`'s, its gemms the
//! guard's.

pub mod integrals;
