//! `fb_mcscf::nevpt2::hessian_product::qd_sc_hessian_product` and
//! `qd_pc_hessian_product` at a coupling's trace-0 W^PQ = ½ (R_P R_Qᵀ +
//! R_Q R_Pᵀ), R_P = (0.8, 0.6) and R_Q = (−0.6, 0.8), as the QD Hessian's
//! term (i) takes them there (tier 4, `docs/nevpt2_hessian.md`, "The QD
//! Hessian"; `docs/nevpt2_cubic.md`, "A QD state", eq. hab): W^PQ's
//! diagonal is (−0.48, 0.48), so Sijrs, which SC and PC take once at tr W,
//! runs at 0, and every pair walk at a W no mixture is.
//!
//! - **Each of the product's ḣ̄, Λ̇, ẏ, Ẋ and Ȧ against the five-point
//!   difference of `qd_adjoint` plus `zc::adjoint` at W^PQ**, by
//!   `nevpt2_qd_hessian_product_fd_device.rs`'s probe, check and bars on
//!   its point, z and four directions (`TAKEN`), SC's pair walk and PC's at
//!   `common::water`'s `SA_PC_FLOOR` (its dropped counts the point's at
//!   every stencil point, the generator asserts): the committed differences
//!   `tests/data/nevpt2_qd_coupling_hessian_product_fd_device_fd.json`,
//!   its `sc` and `pc` cases (the generator below). Each element within
//!   1e-7 of its output's largest, the contraction of its term scale.
//! - **The control:** the product at the state's W = R_P R_Pᵀ misses the
//!   same differences by more than ten bars, so the leg tells the W apart.

use std::collections::BTreeMap;

use common::fd;
use common::nevpt2_water::Contraction;

use crate::common;
use crate::nevpt2_qd_hessian_product_fd_device::{TAKEN, W, check, generate};

const TEST: &str = "nevpt2_qd_coupling_hessian_product_fd_device";
/// W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ) at R_P = (0.8, 0.6), R_Q = (−0.6, 0.8).
const W_PQ: [f64; 4] = [-0.48, 0.14, 0.14, 0.48];

/// SC's leg, over one run (the module's doc).
///
/// Slow: `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_a_couplings_w_the_qd_product_is_the_difference_of_the_adjoint() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = fd::read(TEST, &TAKEN, "sc");
    check(TEST, (Contraction::Sc, W_PQ, Some(W)), &reference);
}

/// PC's leg, over one run (the module's doc).
///
/// Slow: `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_a_couplings_w_the_qd_pc_product_is_the_difference_of_the_adjoint() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = fd::read(TEST, &TAKEN, "pc");
    check(TEST, (Contraction::Pc, W_PQ, Some(W)), &reference);
}

/// The generator: SC's and PC's differences at W^PQ ([`generate`]), their
/// ladders printed, and the guard's quantities.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let cases = BTreeMap::from([
        ("sc".to_owned(), generate(Contraction::Sc, W_PQ)),
        ("pc".to_owned(), generate(Contraction::Pc, W_PQ)),
    ]);
    fd::write(TEST, &TAKEN, &cases);
}
