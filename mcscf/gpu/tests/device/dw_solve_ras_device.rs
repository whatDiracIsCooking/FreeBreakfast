//! `fb_mcscf::solve` with dynamic weights over a restricted space (tier 4,
//! `docs/rasscf.md`, "Dynamic weights"): `rasscf_df.json`'s
//! `nh3_str2_631g_ras121_sa2`, ammonia with two N–H bonds stretched,
//! 6-31G over cc-pVDZ-JKFIT, the two lowest singlets over `ras = [1, 2,
//! 1]` at one hole and one electron, from the SCF's orbitals the fixture
//! carries, at β = 3 Eh⁻¹, against `dw_rasscf_df.json` (`tools/emit/dw_rasscf_reference.py`:
//! `rasscf_reference.py`'s fixed-weight route in an outer loop that
//! resets the weights from its roots, the same fixed point by other code,
//! reached from three starts and guarded at its final weights). The plan and the checks are `solve_device.rs`'s
//! ([`check_case`]) at the bars of `docs/rasscf.md`, "The bars":
//!
//! - **Each root's energy at 1e-8 hartree**, at `conv_tol_grad` 1e-9.
//! - **The weights at 1e-6**: a weight moves by at most β times a root
//!   energy's error, 1e-7 at β = 10, with a decade over it.
//! - **The final weights the weight function of the final energies at
//!   1e-8**, the loop's convergence condition's own bound.
//!
//! No larger β is held: at 5, 6, 8 and 10 the case has more than one
//! fixed point (`docs/rasscf.md`, "The references"). The case is slow, and
//! returns at once under `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`,
//! "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own fixture reads; the harness waits"
)]

use fb_mcscf::dynamic_weights::DynamicWeights;

use crate::solve_device::{check_case, data, fast_tests, floats};
use crate::solve_ras_device::case;

/// The two singlets' case, the reference's.
const CASE: &str = "nh3_str2_631g_ras121_sa2";

/// β = 3 Eh⁻¹: the fixed-weight case's start and spec, the reference's
/// fixed point's energies and weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ammonia_average_at_beta_3_reaches_the_reference() {
    if fast_tests() {
        return;
    }
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("dw_rasscf_df.json")).expect("the fixture"),
    )
    .expect("the fixture");
    assert_eq!(doc["case"], CASE);
    let point = &doc["cases"].as_array().expect("cases")[0];
    let beta = point["beta"].as_f64().expect("a beta");
    assert_eq!(beta, 3.0);
    let mut ammonia = case(CASE);
    ammonia.weights = floats(&point["weights"]);
    ammonia.energies = Some((
        point["energy"].as_f64().expect("the energy"),
        floats(&point["energies"]),
    ));
    ammonia.dynamic = Some(DynamicWeights::new(beta).expect("a positive beta"));
    check_case(&format!("{CASE} beta {beta}"), ammonia, None);
}
