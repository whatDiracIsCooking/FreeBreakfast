//! The uniform PC-QD-NEVPT2's physical points (tier 4): `nevpt2_reference`'s
//! [`gradient::uniform`] arm, the reference's SA-CASSCF from `scf.json`'s
//! rows and E\[W\]'s elements forward over the streamed tenants, at every
//! case of `qd_nevpt2_uniform_gradient/` (the data README's row; this
//! tree's own `[nevpt2] perturbers = "uniform"` through the binary):
//!
//! - `h2co_skew_ccpvdz_sa3`'s `equal` (SA-3 at equal weights), `beta3`
//!   (`dynamic_weights_beta = 3`) and `frozen` (the C and O 1s frozen),
//!   from `h2co_skew_ccpvdz`'s frontier CAS(4,3);
//! - `psb3_meci_ccpvdz_sa3`'s `equal`, PSB3 at its CASSCF S1/S0
//!   intersection, from `psb3_meci_ccpvdz`'s frontier CAS(6,6), solved
//!   from its SCF each run (no committed point: its CI stalls under the
//!   points' |g| of 1e-11);
//! - `h2o_skew_cation_sto3g_sa3`'s `qd`, the water cation's SA-3 of its
//!   three lowest doublets, from `water_cation_skew_sto3g`'s CAS(5,4) at
//!   N_α = 3, N_β = 2.
//!
//! **The bars, by analysis, one run.** The union solve's dropped counts,
//! class by class, the reference's exactly: a count. The reference's CASSCF roots
//! within [`ENERGY_BAR`], and H_eff's eigenvalues ascending against its R0
//! uniform QD energies (`pc.energies`) within [`ENERGY_BAR`]: 1e-7, the
//! reference's own (its R0 energies within 2.2e-11 of
//! `qd_nevpt2_uniform.json`'s), NEVPT2 linear in the reference's error
//! and each CASSCF converged to |g| under 1e-9, the energy second order in
//! it. PSB3's degenerate pair turns freely between solves, and the uniform
//! eigenvalues do not move with it (`docs/nevpt2.md`, "The uniform
//! perturber space").
//!
//! PSB3's case is slow (`docs/testing.md`, "Slow cases"): its SA-CASSCF
//! solved from the SCF, 3.5 s; the H₂CO and cation cases are the gate's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test builds its asks on the plain heap"
)]

use crate::nevpt2_reference::{self, Ask, Reference, System, Variant, gradient};

/// The roots' and the QD energies' bar, hartree.
const ENERGY_BAR: f64 = 1e-7;

/// The JSON array `v` as doubles.
fn doubles(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The case `variant` of `qd_nevpt2_uniform_gradient/<file>.json` from
/// `scf.json`'s row `row`, the arm's roots and eigenvalues against it.
fn the_forward_is_the_reference(file: &str, variant: &str, row: &str) {
    let json = nevpt2_reference::json(&format!("qd_nevpt2_uniform_gradient/{file}.json"));
    let case = (json["cases"].as_array().expect("cases").iter())
        .find(|c| c["variant"] == variant)
        .expect("the case");
    let size = |key: &str| json[key].as_u64().expect("a size") as usize;
    // An open shell's (N_α, N_β), a closed shell's count.
    let nelecas = match json["nelecas"].as_array() {
        Some(spins) => spins.iter().map(|x| x.as_u64().expect("a count")).sum(),
        None => json["nelecas"].as_u64().expect("a count"),
    } as usize;
    let mut system = System::scf(row, (size("ncas"), nelecas));
    if file.starts_with("psb3") {
        system = system.full_solve();
    }
    let weights = doubles(&case["weights"]);
    let got = gradient::uniform(Ask {
        system,
        reference: Reference::Casscf {
            roots: size("nroots"),
            weights: match case["beta"].as_f64() {
                Some(_) => Vec::new(),
                None => weights.clone(),
            },
            beta: case["beta"].as_f64(),
        },
        variants: vec![Variant {
            pc: true,
            frozen: case["n_frozen"].as_u64().map_or(0, |n| n as usize),
        }],
        qd: true,
    });
    let label = format!("{file} {variant}");
    let want: Vec<usize> = (case["pc"]["dropped"][0]
        .as_array()
        .expect("root 0's counts"))
    .iter()
    .map(|x| x.as_u64().expect("a count") as usize)
    .collect();
    println!(
        "{label}: the union solve's dropped counts {:?}",
        got.dropped
    );
    assert_eq!(
        got.dropped[..],
        want[..],
        "{label}: the dropped counts are the reference's"
    );
    for (what, have, want) in [
        ("root", &got.roots, doubles(&case["casscf_energies"])),
        (
            "QD state",
            &got.eigenvalues,
            doubles(&case["pc"]["energies"]),
        ),
    ] {
        assert_eq!(have.len(), want.len(), "{label}: one {what} each");
        for (k, (h, w)) in have.iter().zip(&want).enumerate() {
            let miss = (h - w).abs();
            println!("{label}: {what} {k} {h:.10} against {w:.10}, {miss:.1e}");
            assert!(miss <= ENERGY_BAR, "{label}: {what} {k} misses by {miss:e}");
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_at_equal_weights_is_the_reference() {
    the_forward_is_the_reference("h2co_skew_ccpvdz_sa3", "equal", "h2co_skew_ccpvdz");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_at_beta_3_is_the_reference() {
    the_forward_is_the_reference("h2co_skew_ccpvdz_sa3", "beta3", "h2co_skew_ccpvdz");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_with_a_frozen_core_is_the_reference() {
    the_forward_is_the_reference("h2co_skew_ccpvdz_sa3", "frozen", "h2co_skew_ccpvdz");
}

/// Slow ("Slow cases"): its SA-CASSCF solved from the SCF.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn psb3_at_its_intersection_is_the_reference() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    the_forward_is_the_reference("psb3_meci_ccpvdz_sa3", "equal", "psb3_meci_ccpvdz");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_is_the_reference() {
    the_forward_is_the_reference("h2o_skew_cation_sto3g_sa3", "qd", "water_cation_skew_sto3g");
}
