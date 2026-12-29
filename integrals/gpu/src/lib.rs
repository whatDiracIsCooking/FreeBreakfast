//! `integrals/gpu`: the integrals built on the GPUs, one module each, over
//! `fb-integrals-sys`' launches and `fb_core_gpu::flow`'s rings. The host
//! integrals are `fb-integrals-host`'s: this crate links the library, and
//! that one links nothing (`docs/testing.md`, "Selection: the workspace
//! graph is the selection graph").
//!
//! - [`df_eri`]: the density-fitted ERI's method code, the `EriManager`
//!   that `fb-steps`' `eri` step outputs.
//! - [`conventional`]: the conventional ERI's method code, the
//!   `ConventionalManager`, its slabs' build and the triangle pass over
//!   them.
//!
//! Beside it, crate-private, `records`: the shell-pair records an
//! integral family over bra records reads first (the shell and pair
//! tables, each class's records and the screen), laid out by
//! `fb-integrals-sys`' table sizes and offsets.
//!
//! Its code runs inside a step's body, so the crate's `clippy.toml` is
//! `fb-steps`' lint list (`docs/memory.md`, "The budget").

#![forbid(unsafe_code)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "style milestone: casts not yet converted"
)]
#![expect(
    clippy::too_long_first_doc_paragraph,
    reason = "style milestone: not yet converted"
)]

pub mod conventional;
pub mod df_eri;
mod records;
