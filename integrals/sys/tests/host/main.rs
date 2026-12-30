//! `fb-integrals-sys`' host cases, one module a former file of `tests/`, in
//! one binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(clippy::unwrap_used, reason = "a test binary")]

#[path = "../common/mod.rs"]
mod common;

mod mmd;
