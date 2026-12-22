//! `fb-integrals-sys`' device cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#[path = "../common/mod.rs"]
mod common;

mod conventional;
mod record_bound;
mod records_and_gather;
mod three_center_spherical;
mod transpose_squares;
mod unpack_lower;
