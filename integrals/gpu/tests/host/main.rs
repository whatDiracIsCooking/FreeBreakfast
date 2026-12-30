//! `fb-integrals`' host cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(clippy::unwrap_used, clippy::print_stdout, reason = "a test binary")]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod conventional_refusal;
mod eri_host;
