//! The `multipoles` step's MP2 record on the card (tier 4): water's
//! dipole, quadrupole and octupole about a non-zero origin over the
//! relaxed DF-MP2 density, `[mp2]` with `[gradient]` from the SCF
//! loaded from the committed run `runs/h2o_skew_ccpvdz`, against PySCF's
//! relaxed DF-MP2 density over the same basis and aux set
//! (`tests/data/multipoles_mp2.json`, `multipoles_mp2_reference.py`); and
//! the `mp2` record's round trip through a load. The record is MP2's
//! alone: a flat property reports the run's method, no more and no less
//! (`docs/step.md`, "The spelling").
//!
//! **The bar, by analysis, one run.** A moment is `−tr(D_rel M^e)` plus a
//! constant, first order in the density's error:
//! `|Δ| ≤ max|ΔD_rel| Σ_μν |M_μν|`. `D_rel = D + P_AO` errs in two parts:
//!
//! - **`P_AO`, the relaxed correction**, held elementwise to 1e-8 against
//!   PySCF's by `fb-mp2`'s `mp2_density_device.rs` (`docs/mp2_gradient.md`,
//!   "The bars"): the orbitals' first-order error over a denominator of order
//!   0.1 Eh, the Z-vector's stopping tolerance, `[mp2_response] tolerance`
//!   1e-10 over the operator's lowest eigenvalue (0.35 Eh here), under it.
//!   So `1e-8 Σ|M|`, the reference's `abs_m`, in the tree's normalization.
//! - **D, the SCF's**, rotated from the exact solution by `κ ≤ (‖F_vo‖ +
//!   ‖F_vo‖_PySCF) / λ_min`, a moment moved by at most `4 κ ‖M'_vo‖_F`, the
//!   SCF record's term (`multipoles_device.rs`).
//!
//! and the contraction's rounding, `2 n_ao² ε Σ |D_rel M|`. The fit and
//! the Schwarz screen are the reference's (the fixture's
//! `schwarz_threshold = 0`), so the fit adds nothing to the miss.
//!
//! The round trip is bitwise: a load reads the bytes serde_json wrote in
//! their shortest round-trip form.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use std::marker::PhantomData;

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_integrals_host::r_moment::components;
use fb_steps::{Config, Mp2, Mp2Step, Multipoles, ScfStep, run};

/// The fixture the SCF is loaded from (`tests/data/runs`).
const CASE: &str = "h2o_skew_ccpvdz";

/// Each order's name in `multipoles.json`.
const ORDERS: [&str; 3] = ["dipole", "quadrupole", "octupole"];

/// The bar on the relaxed correction's elements against PySCF's
/// (`fb-mp2`'s `mp2_density_device.rs`'s `DENSITY_BAR`).
const DENSITY_BAR: f64 = 1e-8;

/// `multipoles_mp2.json` (`tests/data/multipoles_mp2_reference.py`).
fn reference() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(common::data("multipoles_mp2.json")).unwrap())
        .unwrap()
}

/// A JSON array of numbers.
fn numbers(value: &serde_json::Value) -> Vec<f64> {
    (value.as_array().unwrap().iter())
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// The fixture's config under `[mp2]` with `[gradient]`, every
/// electron correlated, its SCF loaded, with `[multipoles]` about
/// `origin`, writing into a fresh `name`.
fn config(origin: [f64; 3], name: &str) -> Config {
    let mut config = common::loaded(CASE, "[mp2]\n");
    // Every electron correlated, as the reference's case.
    config.options_mut::<Mp2Step>().frozen_core = Some(0);
    if !config.written::<fb_steps::Mp2Step>() {
        config.set_table("mp2", "").unwrap();
    }
    config.set_table("gradient", "").unwrap();
    config.set_table("multipoles", "").unwrap();
    config.options_mut::<Multipoles<Mp2>>().origin = origin;
    config.output = Some(common::fresh_output(name));
    config
}

/// Water's MP2 moments through the octupole about the reference's origin,
/// each total component against PySCF's relaxed DF-MP2 at the module's
/// bar; then `multipoles.json` loaded in a fresh run, `input` the first
/// run's output (its SCF files too), the record the first run's bitwise
/// and the file its bytes, which hold the `mp2` record and no `scf` one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_mp2_moments_match_pyscfs_relaxed_df_mp2_and_round_trip() {
    let _card = common::hold_the_card();
    let reference = reference();
    let origin: [f64; 3] = numbers(&reference["origin"]).try_into().unwrap();
    let case = &reference["cases"][CASE];
    let ran = run(config(origin, "multipoles_mp2_ran"), Backing::Real).unwrap();
    assert!(ran.loaded("scf"), "the SCF is the fixture's");
    let shared = ran.plan.bus().shared();
    let n = shared.dims.n_ao;
    assert_eq!(n as u64, case["nao"].as_u64().unwrap(), "the basis");
    let residual = ran.plan.output(ScfStep).residual();
    let f_vo = residual / (2.0 * std::f64::consts::SQRT_2) + case["f_vo"].as_f64().unwrap();
    let kappa = f_vo / case["lambda_min"].as_f64().unwrap();
    println!("residual {residual:.2e}, |kappa| <= {kappa:.2e}");
    let out = ran.plan.output(Multipoles::<Mp2>(PhantomData));
    let moments = out.moments();
    assert_eq!(moments.max_order(), 3, "the default order");
    for (k, name) in ORDERS.iter().enumerate() {
        let order = k + 1;
        let want = &case["orders"][order.to_string()];
        let [total, vo, abs_m, abs] =
            ["total", "vo_norm", "abs_m", "abs_sum"].map(|key| numbers(&want[key]));
        for (c, power) in components(order).into_iter().enumerate() {
            let bar = DENSITY_BAR * abs_m[c]
                + 4.0 * kappa * vo[c]
                + 2.0 * (n * n) as f64 * f64::EPSILON * abs[c];
            let got = moments.total(order)[c];
            let off = (got - total[c]).abs();
            println!("mp2 {name} {power:?}: {got:.12} off {off:.2e} (bar {bar:.2e})");
            assert!(
                off <= bar,
                "mp2 {name} {power:?}: {got} against {}",
                total[c]
            );
        }
    }

    let ran_dir = shared.config.output.clone().unwrap();
    let mut config = config(origin, "multipoles_mp2_loaded");
    config.input = Some(ran_dir.clone());
    config.options_mut::<Multipoles<Mp2>>().load = true;
    let loaded_dir = config.output.clone().unwrap();
    let loaded = run(config, Backing::Real).unwrap();
    assert!(loaded.loaded("multipoles"), "the moments are the file's");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let back = loaded.plan.output(Multipoles::<Mp2>(PhantomData));
    let back = back.moments();
    for order in 1..=3 {
        assert_eq!(
            bits(moments.electronic(order)),
            bits(back.electronic(order))
        );
        assert_eq!(bits(moments.nuclear(order)), bits(back.nuclear(order)));
        assert_eq!(bits(moments.total(order)), bits(back.total(order)));
    }
    assert_eq!(
        std::fs::read(loaded_dir.join("multipoles.json")).unwrap(),
        std::fs::read(ran_dir.join("multipoles.json")).unwrap(),
        "the loaded step writes the bytes it read"
    );
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(ran_dir.join("multipoles.json")).unwrap())
            .unwrap();
    assert_eq!(json["mp2"]["octupole"]["components"][9], "zzz");
    assert!(json["mp2"]["traceless_quadrupole"].is_array());
    assert!(json.get("scf").is_none(), "the run's method's record alone");
}
