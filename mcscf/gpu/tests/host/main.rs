//! `fb-mcscf`' host cases, one module a former file of `tests/`, in one
//! binary: one process and one link (`docs/testing.md`, "Running on a
//! card: the process model").

#[path = "../common/mod.rs"]
mod common;

mod caspt2_core_excited_refusal;
mod caspt2_xdw_weights;
mod casscf_cubic_reference_guard;
mod cubic_dynamic;
mod cubic_rotation;
mod df_cubic_layouts;
mod dynamic_hessian;
mod dynamic_weights_third;
mod exy_spans;
mod fd_generator_contracts;
mod nevpt2_cubic_dynamic;
mod nevpt2_cubic_eigenvalue;
mod nevpt2_cubic_koo;
mod nevpt2_cubic_reference_guard;
mod nevpt2_divisions;
mod nevpt2_dynamic_weights;
mod nevpt2_eigenvector_response;
mod nevpt2_gate_scratch;
mod nevpt2_hessian_references;
mod nevpt2_hessian_share;
mod nevpt2_hessian_tangents;
mod nevpt2_pc_degenerate_pairs;
mod nevpt2_plan_parity;
mod nevpt2_sc_hessian;
mod nevpt2_tile_cap;
mod ras;
