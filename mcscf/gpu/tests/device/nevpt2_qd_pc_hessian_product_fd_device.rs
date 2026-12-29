//! `fb_mcscf::nevpt2::hessian_product::qd_pc_hessian_product` against the
//! five-point difference (tier 4, `docs/nevpt2_hessian.md`, "The
//! Hessian-vector product", "PC"): PC-QD's product of E\[W\] + Φ^SA in
//! (h, B, {c_r}) at fixed weights, on `nevpt2_qd_hessian_product_fd_device.rs`'s
//! point, W, z and four directions (`TAKEN`), its probe and checks with
//! PC's pair walk in SC's place, every pair at `common::water`'s
//! `SA_PC_FLOOR`, 2e-2 of each metric's largest eigenvalue: at
//! `[hessian] pc_floor`'s 1e-10 the `Sa` points' spectra are dense, and a
//! step lifts a mode through the cut (`SA_PC_FLOOR`'s doc), so the
//! difference would change branch. PC is invariant to an inactive
//! rotation, so the mixing moves none of its metrics.
//!
//! - **Each of the product's ḣ̄, Λ̇, ẏ, Ẋ and Ȧ against the five-point
//!   difference of `qd_adjoint` plus `zc::adjoint`** over
//!   `pc_adjoint::pc_effective_hamiltonian_adjoint` at the floor, the
//!   committed difference `tests/data/nevpt2_qd_pc_hessian_product_fd_device_fd.json`
//!   (the generator below), as SC's: each element within 1e-7 of its
//!   output's largest, the contraction of its term scale. The generator
//!   asserts every element's dropped counts the point's at every stencil
//!   point, and the guard holds them with the energies, Φ^SA and the base
//!   adjoint's contractions within 1e-9.
//! - The smallest t* of each direction's lifts is printed: the stencil's
//!   2h is far under it.

use std::collections::BTreeMap;

use common::fd;
use common::nevpt2_water::Contraction;

use crate::common;
use crate::nevpt2_qd_hessian_product_fd_device::{TAKEN, W, check, generate};

const TEST: &str = "nevpt2_qd_pc_hessian_product_fd_device";

/// Every check, over one run (the module's doc).
///
/// Slow: `nevpt2_qd_hessian_product_device.rs`'s
/// `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_pc_product_is_the_difference_of_the_adjoint() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(
        TEST,
        (Contraction::Pc, W, None),
        &fd::read(TEST, &TAKEN, "qd"),
    );
}

/// The generator: the five-point difference over PC's pair walk at the
/// floor, its ladder printed, and the guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let case = generate(Contraction::Pc, W);
    fd::write(TEST, &TAKEN, &BTreeMap::from([("qd".to_owned(), case)]));
}
