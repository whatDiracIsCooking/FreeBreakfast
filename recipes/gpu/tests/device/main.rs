//! `fb-recipes`' device cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    clippy::float_cmp,
    reason = "a test binary"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

#[path = "../common/mod.rs"]
mod common;

mod axpby_dot;
mod congruence;
mod davidson_nonsymmetric;
mod davidson_residual;
mod davidson_shift;
mod davidson_start;
mod davidson_within;
mod diis_ring;
mod diis_solve;
mod einsum;
mod hessenberg_qr;
mod identity;
mod jacobi;
mod launch;
mod linear_operator;
mod orient_columns;
mod other_device;
mod pcg_flexible;
mod symmetric;
mod transpose;
