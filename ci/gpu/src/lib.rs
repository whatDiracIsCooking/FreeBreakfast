//! The determinant CI over an active space, from plain arrays: a number of
//! orbitals and the electrons of each spin, and later the integrals over
//! them. Its first module is [`strings`], the occupation strings of one
//! spin, their addresses and their single-replacement lists, on the host
//! and as the one device copy the GPU consumers read.
//!
//! **It knows nothing of a basis, the integrals' crates or a step**: it
//! never depends on `fb-integrals`, `fb-basis` or `fb-io`, and a method
//! that runs a CI hands it arrays. **One crate, not a module of a
//! neighbour** (`docs/testing.md`, "Selection: the workspace graph is the
//! selection graph"): it links, through `fb-core-gpu`, where `fb-core`
//! beside it does not, and none of the crates that link reads it.

#![forbid(unsafe_code)]

pub mod strings;
