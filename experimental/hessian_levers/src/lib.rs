//! The harness the analytic Hessians' prototypes run in (milestone 139).
//!
//! - [`Spec`] and [`converge`]: a molecule and its method's tables, run
//!   through `fb-steps`, and the [`Reference`] it hands over, owned host
//!   arrays. The run is dropped first, so the card is free.
//! - [`Fit`], [`EriStep`] and [`fitted`]: B built afresh over a reference,
//!   in a prototype's own bus or brought to the host.
//! - [`Row`] and [`provenance`]: the row every page's table holds.
//!
//! A prototype is a binary of its own under `src/bin/`; nothing of one is
//! named here.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a harness's own plans and host arrays; it reads its results back"
)]

mod fitted;
mod reference;
mod report;

pub use fitted::{Eri, EriBus, EriPlan, EriStep, Fit, checked, fitted, mo_block};
pub use reference::{
    Active, Ccsd, Mp2, Nevpt2, Reference, Spec, converge, repository, scratch_directory,
};
pub use report::{Row, provenance, table};
