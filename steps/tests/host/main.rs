//! `fb-steps`' host cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::float_cmp,
    clippy::let_underscore_must_use,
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

mod casci_host;
mod caspt2_gradient_host;
mod caspt2_host;
mod casscf_coupled_host;
mod casscf_cubic_host;
mod casscf_gradient_host;
mod casscf_hessian_host;
mod casscf_host;
mod casscf_nac_host;
mod ccsd_density_host;
mod ccsd_gradient_host;
mod ccsd_gradient_reference_host;
mod ccsd_hessian_host;
mod ccsd_hessian_reference_host;
mod ccsd_host;
mod ccsd_lambda_host;
mod ccsd_reference_host;
mod ccsd_response_host;
mod chain_host;
mod conventional_host;
mod cubic_reference_guard;
mod eom_host;
mod eom_left_host;
mod eri_host;
mod gradient_files_host;
mod guess_files_host;
mod hessian_host;
mod mp2_density_host;
mod mp2_df_hessian_host;
mod mp2_gradient_host;
mod mp2_gradient_steps_host;
mod mp2_hessian_amplitudes_host;
mod mp2_hessian_host;
mod mp2_hessian_response_host;
mod mp2_host;
mod multipoles_host;
mod nevpt2_cubic_host;
mod nevpt2_gradient_host;
mod nevpt2_hessian_host;
mod nevpt2_hessian_light_reference_host;
mod nevpt2_host;
mod property_traits_host;
mod rasci_host;
mod rasscf_host;
mod scf_files_host;
mod stability_host;
mod step_files_host;
mod step_tables_host;
mod steps_host;
mod write_host;
