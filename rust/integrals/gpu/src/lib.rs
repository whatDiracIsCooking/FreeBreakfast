//! `integrals/gpu`: the integrals built on the GPUs, one module each, over
//! `fb-integrals-sys`' launches and `fb_core_gpu::flow`'s rings. The host
//! integrals are `fb-integrals-host`'s: this crate links the library, and
//! that one links nothing (`docs/testing.md`, "Selection: the workspace
//! graph is the selection graph").
//!
//! - [`df_eri`]: the density-fitted ERI's method code, the `EriManager`
//!   that `fb-steps`' `eri` step outputs.
//!
//! Its code runs inside a step's `run`, so the crate's `clippy.toml` is
//! `fb-steps`' lint list (`docs/memory.md`, "The budget").

#![forbid(unsafe_code)]

pub mod df_eri;
