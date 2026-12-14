//! `fb-mcscf`' device cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#[path = "../common/mod.rs"]
mod common;
mod nevpt2_reference;

mod adjoint_xy_device;
mod canonical_device;
mod casci_device;
mod casscf_hessian_roots_device;
mod derivative_device;
mod dw_solve_device;
mod dynamic_response_device;
mod exy_device;
mod fock_device;
mod gradient_device;
mod hessian_device;
mod hessian_explicit_device;
mod integral_derivative_device;
mod lagrangian_device;
mod nac_device;
mod nevpt2_adjoint_device;
mod nevpt2_coupling_device;
mod nevpt2_device;
mod nevpt2_gradient_device;
mod nevpt2_hessian_product_device;
mod nevpt2_hessian_tangents_device;
mod nevpt2_integrals_adjoint_device;
mod nevpt2_integrals_device;
mod nevpt2_integrals_mo_blocks_device;
mod nevpt2_lagrangian_device;
mod nevpt2_lagrangian_stationarity_device;
mod nevpt2_nac_antisymmetry_device;
mod nevpt2_nac_device;
mod nevpt2_open_shell_device;
mod nevpt2_pc_adjoint_device;
mod nevpt2_pc_device;
mod nevpt2_qd_adjoint_device;
mod nevpt2_qd_coupling_device;
mod nevpt2_qd_device;
mod nevpt2_qd_functional_device;
mod nevpt2_qd_lagrangian_device;
mod nevpt2_qd_lagrangian_dynamic_device;
mod nevpt2_qd_lagrangian_dynamic_stationarity_device;
mod nevpt2_qd_lagrangian_stationarity_device;
mod nevpt2_sc_adjoint_device;
mod nevpt2_sc_device;
mod nevpt2_sc_hvp_device;
mod nevpt2_sc_hvp_empty_device;
mod nevpt2_tangent_device;
mod nevpt2_zc;
mod nevpt2_zc_device;
mod orbital_pairs;
mod relaxed_hessian_blocks_device;
mod relaxed_hessian_device;
mod root_rotation_device;
mod rotation;
mod rotation_device;
mod sa_points_device;
mod sa_terms_device;
mod sa_terms_one_root_device;
mod solve_device;
mod third_derivative_device;
mod zvector_device;
mod zvector_transposed_device;
mod zvectors_device;
