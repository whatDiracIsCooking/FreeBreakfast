//! `caspt2_ras_xms_device.rs`' XMS-RASPT2 example with its `[rasscf]`
//! started from `rasscf_df.json`'s `nh3_str2_631g_ras121_sa2` minimum
//! ([`minimum_start`]), its family's representative on the gate (tier 4):
//! the chain's DF-RHF, a RASSCF of a macro iteration or two in place of
//! the route from the RHF, and XMS-RASPT2, against the same goldens.
//!
//! **The bar** is that file's, 1e-10 hartree on each RASSCF root's energy
//! and each of H_eff's eigenvalues, by the same analysis: it rests on the
//! converged orbitals' ‖g‖ under the example's `conv_tol_grad` of 1e-12
//! and on the minimum being the one the route from the RHF reaches (the
//! reference's uniqueness check, `docs/rasscf.md`, "The bars"), not on
//! where the loop began.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStart, RasscfStep, run};

use crate::caspt2_ras_xms_device::{example, holds_the_goldens};
use crate::rasscf_device::minimum_start;

/// The example's chain with its `[rasscf]` started from the reference's
/// minimum reaches the goldens' case: each RASSCF root's energy and each
/// of H_eff's eigenvalues within the bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a warm start from the reference's own orbitals and CI, the
// example's DF-RHF beneath it.
fn the_xms_raspt2_example_from_the_references_minimum_is_the_goldens() {
    let mut config = example();
    config.input = Some(minimum_start("caspt2_ras_xms_start"));
    config.options_mut::<RasscfStep>().start = CasscfStart::Input;
    let ran = run(config, Backing::Real).expect("the chain from the minimum runs");
    println!(
        "from the minimum: {} macro iterations",
        ran.plan.output(RasscfStep).macro_iterations()
    );
    holds_the_goldens(&ran);
}
