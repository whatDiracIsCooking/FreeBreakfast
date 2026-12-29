//! `fb-integrals`' device cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

#[path = "../common/mod.rs"]
mod common;

mod active_space_device;
mod coulomb_vector_device;
mod cubic_explicit_device;
mod cubic_first_order_device;
mod cubic_jk_derivative_device;
mod deep_contractions;
mod df_gradient_device;
mod df_hessian_device;
mod gradient_device;
mod hessian_run_device;
mod jk_derivative_densities_device;
mod jk_derivative_device;
mod jk_many_device;
mod lambda_derivative_device;
mod lambda_device;
mod rhf_cubic_fit_device;
mod three_center_cubic;
mod three_center_derivative;
mod three_center_gradient;
mod three_center_hessian;
mod three_center_run_device;
mod transform_derivative_device;
mod transform_device;
