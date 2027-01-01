//! `fb-steps`' device cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::use_debug,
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

mod casci_device;
mod caspt2_casci_device;
mod caspt2_device;
mod caspt2_doublet_device;
mod caspt2_doublet_gradient_device;
mod caspt2_gradient_device;
mod caspt2_nac_device;
mod caspt2_nac_dynamic_device;
mod caspt2_outside_ras_device;
mod caspt2_ras_device;
mod caspt2_ras_xms_device;
mod caspt2_ras_xms_start_device;
mod caspt2_root_gradient_device;
mod caspt2_xdw_device;
mod caspt2_xdw_gradient_device;
mod caspt2_xdw_nac_device;
mod caspt2_xms_device;
mod caspt2_xms_gradient_device;
mod casscf_coupled_device;
mod casscf_cubic_converged_point_device;
mod casscf_cubic_device;
mod casscf_cubic_directional_device;
mod casscf_cubic_response_device;
mod casscf_cubic_roots_qd_dynamic_device;
mod casscf_device;
mod casscf_df_cubic_device;
mod casscf_dw_cubic_term_device;
mod casscf_dw_gradient_device;
mod casscf_dw_hessian_device;
mod casscf_gradient_device;
mod casscf_gradient_files_device;
mod casscf_hessian_device;
mod casscf_nac_device;
mod casscf_sa_cubic_device;
mod casscf_sa_equal_cubic_device;
mod casscf_start_device;
mod ccsd_density_device;
mod ccsd_device;
mod ccsd_df_hessian_device;
mod ccsd_gradient_device;
mod ccsd_hessian_amplitudes_device;
mod ccsd_hessian_device;
mod ccsd_hessian_response_device;
mod ccsd_lambda_device;
mod ccsd_response_device;
mod ccsd_scopes_device;
mod chain_device;
mod controls_device;
mod conventional_device;
mod core_hamiltonian_files_device;
mod cubic_device;
mod cubic_files_device;
mod cubic_response_device;
mod df_cubic_device;
mod df_gradient_device;
mod eom_device;
mod eom_left_device;
mod eom_mo_store_device;
mod eom_transition_device;
mod eri_device;
mod eri_files_device;
mod examples;
mod explicit_orbital_hessian_device;
mod gradient_device;
mod gradient_files_device;
mod gradient_gpus;
mod guess_device;
mod guess_orbitals_device;
mod hessian_device;
mod hessian_files_device;
mod hessian_response_device;
mod hessian_response_files_device;
mod hessian_shell_device;
mod host_waits_device;
mod localization_device;
mod localization_files_device;
mod mp2_density_device;
mod mp2_device;
mod mp2_df_hessian_device;
mod mp2_gradient_device;
mod mp2_gradient_scopes_device;
mod mp2_hessian_amplitudes_device;
mod mp2_hessian_device;
mod mp2_hessian_response_device;
mod mp2_hessian_scopes_device;
mod mp2_phase_scopes_device;
mod multipoles_device;
mod multipoles_mp2_device;
mod nevpt2_cubic_converged_point_device;
mod nevpt2_cubic_skeleton_device;
mod nevpt2_device;
mod nevpt2_dw_hessian_device;
mod nevpt2_empty_core_gradient_device;
mod nevpt2_gradient_device;
mod nevpt2_hessian_device;
mod nevpt2_naf_device;
mod nevpt2_open_shell_hessian_device;
mod nevpt2_pc_qd_floor_device;
mod nevpt2_qd_device;
mod nevpt2_sc_nh3_refusal_device;
mod nevpt2_scopes_device;
mod nevpt2_uniform_device;
mod one_electron_cubic_device;
mod one_electron_gradient_device;
mod one_electron_hessian_device;
mod open_localization_device;
mod orbital_signs_device;
mod orthogonalizer_metric_files_device;
mod population_device;
mod qd_nevpt2_b_mo_resident_device;
mod qd_nevpt2_carried_start_device;
mod qd_nevpt2_coupled_device;
mod qd_nevpt2_coupling_hessian_device;
mod qd_nevpt2_coupling_pairs_device;
mod qd_nevpt2_cubic_divisions_device;
mod qd_nevpt2_dw_coupling_hessian_device;
mod qd_nevpt2_dw_term_p_device;
mod qd_nevpt2_eigenvector_device;
mod qd_nevpt2_extrapolated_start_device;
mod qd_nevpt2_gamma_stores_resident_device;
mod qd_nevpt2_gradient_and_nac_device;
mod qd_nevpt2_gradient_device;
mod qd_nevpt2_lambda_resident_device;
mod qd_nevpt2_nac_device;
mod qd_nevpt2_roots_gradient_device;
mod qd_nevpt2_roots_response_device;
mod qd_nevpt2_roots_sum_device;
mod qd_nevpt2_shared_pass_device;
mod qd_nevpt2_term_p_device;
mod qd_nevpt2_uniform_gradient_device;
mod qd_nevpt2_uniform_hessian_device;
mod qd_nevpt2_uniform_nac_device;
mod qd_nevpt2_write_lambda_device;
mod rasci_device;
mod rasscf_device;
mod recorded_device;
mod rohf_device;
mod rohf_ediis_device;
mod rohf_unwritten_device;
mod runs_device;
mod scf_files_device;
mod scf_limits_device;
mod schwarz_device;
mod step_files_device;
mod steps_device;
mod write_device;
