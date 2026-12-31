//! `fb-mcscf`' device cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    clippy::float_cmp,
    clippy::panic_in_result_fn,
    reason = "a test binary"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

#[path = "../common/mod.rs"]
mod common;

mod adjoint_xy_device;
mod adjoint_xyz_device;
mod canonical_device;
mod casci_device;
mod casscf_dw_hessian_device;
// `fb-mrpt`'s device binary compiles this file too, by path.
#[expect(
    dead_code,
    reason = "each of the two binaries uses its own part of the plan"
)]
mod casscf_dw_plan;
mod casscf_dw_qd_nevpt2_device;
mod coupled_device;
mod cubic_densities_device;
mod cubic_densities_second_device;
mod cubic_explicit_device;
mod cubic_explicit_fit_device;
mod cubic_explicit_rotated_device;
mod cubic_exyz_device;
mod cubic_exyz_rotated_device;
mod cubic_k0_device;
mod cubic_k1_device;
mod cubic_k2_device;
mod cubic_response_device;
mod cubic_response_dynamic_device;
mod cubic_rotation_device;
mod derivative_device;
mod df_cubic_device;
mod df_cubic_dynamic_device;
mod df_cubic_k10_device;
mod df_cubic_k10_sa_device;
mod df_cubic_k2_device;
mod df_cubic_k2_sa_device;
mod df_cubic_k2_z_device;
mod df_cubic_k3_device;
mod df_cubic_k3_sa_device;
mod df_cubic_k3_sa_harness_device;
mod df_cubic_mixture_device;
mod df_cubic_response_sa_device;
mod df_cubic_z_terms_device;
mod dw_solve_device;
mod dw_solve_ras_device;
mod dynamic_response_device;
mod exy_device;
mod fock_device;
mod followed_device;
mod fourth_derivative_device;
mod fourth_derivative_q_device;
mod gradient_adjoints_device;
mod gradient_device;
mod hessian_block_pass_timing_device;
mod hessian_device;
mod hessian_explicit_device;
mod hessian_ras_device;
mod integral_derivative_device;
mod lagrangian_device;
mod nac_device;
mod orbital_pairs;
mod relaxed_hessian_blocks_device;
mod relaxed_hessian_device;
mod relaxed_hessian_ras_device;
mod root_i_dynamic_device;
mod root_path_dynamic_device;
mod root_rotation_device;
mod root_third_dynamic_device;
mod rotation;
mod rotation_device;
mod sa_points_device;
mod sa_terms_device;
mod sa_terms_one_root_device;
mod sa_terms_transition_device;
mod sa_terms_z_c_every_device;
mod solve_device;
mod solve_hexs_device;
mod solve_ras_device;
mod state_overlap_device;
mod third_derivative_device;
mod third_derivative_z_device;
mod transition_dipoles_device;
mod zeta_terms_device;
mod zeta_terms_k0_device;
mod zeta_terms_third_device;
mod zeta_terms_xx_device;
mod zeta_terms_xx_r_device;
mod zeta_terms_xxl_device;
mod zeta_terms_xyz_device;
mod zvector_carried_device;
mod zvector_device;
mod zvectors_device;
