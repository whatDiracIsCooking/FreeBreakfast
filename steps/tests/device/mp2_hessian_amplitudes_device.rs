//! `mp2_hessian_amplitudes` on a card (tier 4, `docs/mp2_hessian.md`, "The
//! first-order response", "The Hessian", "The bars"): the DF-MP2 Hessian's
//! amplitudes' loop through `[mp2]` with `[hessian]`'s own plan,
//! `hessian_response` keeping its whole stacks for it.
//!
//! The SCF is loaded from `h2o_skew_ccpvdz`, the dense script's skew water
//! in cc-pVDZ / cc-pVDZ-JKFIT, converged to 1e-12 Eh and a commutator of
//! 1e-10; the CPHF at `common::TIGHT_CPHF`, 1e-10.
//!
//! **The bars, by analysis, one run.**
//!
//! - **Each coordinate's first-order unrelaxed density in the AO basis**,
//!   `C U_a P_ij C_aᵀ + C_a P_ij (C U_a)ᵀ + C_a P^(x)_ij C_aᵀ` and the same
//!   over the virtuals, against `mp2_hessian.json`'s Richardson central
//!   difference (`data/mp2_hessian_reference.py`), **within 1e-6 on its
//!   largest element**: PySCF's density at the SCF's 1e-10 commutator over
//!   a gap of order 0.1 Eh, 1e-9, over h = 1e-3 bohr; every electron
//!   correlated and oxygen's 1s frozen.
//! - **The amplitudes' part against the dense script's
//!   (`mp2_hessian_terms.json`) within 1e-9 of its largest element**, the
//!   page's bar on each part (the fit's solves at the JKFIT set's
//!   conditioning), which holds 1e-7 hartree/bohr² (the two CPHF
//!   tolerances through the right-hand sides, the part being first order
//!   in U) a hundredfold on a part of 0.32: both analytic over one fit.
//! - **One atom a batch at the narrowest buffers, and two logical GPUs,
//!   against the plain run, within 1e-10 of each array's largest
//!   element**: the same arithmetic but for the order of the sums.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;

use fb_core::primitives::max_abs;
use fb_core_gpu::flow::{Bus, Plan};
use fb_steps::{
    Config, EriStep, HessianResponseStep, MainBus, Mp2DensityStep, Mp2HessianAmplitudesStep,
    Mp2Step, ScfStep,
};
use serde_json::Value;

/// The first-order unrelaxed density against the reference, absolute.
const DENSITY_BAR: f64 = 1e-6;
/// The amplitudes' part against the dense script's, of its largest
/// element.
const PART_BAR: f64 = 1e-9;
/// A placement against the plain run, of each array's largest element.
const PLACEMENT_BAR: f64 = 1e-10;

/// The skew water's config under `[mp2]` with `[hessian]`, its SCF
/// loaded, `frozen` orbitals out of the correlation, `[hessian]` at the
/// tight CPHF.
fn water(frozen: usize) -> Config {
    let config = common::mp2_hessian(common::loaded("h2o_skew_ccpvdz", "[hessian]\n"), frozen);
    assert_eq!(
        config.options::<fb_steps::HessianResponseStep>().tolerance,
        Some(common::TIGHT_CPHF)
    );
    config
}

/// The case of `file` whose `key` is `value`.
fn case(file: &str, key: &str, value: &Value) -> Value {
    let text = std::fs::read_to_string(common::data(file)).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| &c[key] == value)
        .unwrap_or_else(|| panic!("no case of {file} at {key} = {value}"))
        .clone()
}

/// A row-major matrix of `case[key]`.
fn rows(case: &Value, key: &str) -> Vec<f64> {
    case[key]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// U^x over every orbital pair, `n × n` column-major, from
/// `hessian_response`'s stacks (`docs/mp2_hessian.md`, "The first-order
/// response").
fn orbital_response(plan: &Plan<MainBus>, x: usize) -> Vec<f64> {
    let shared = plan.bus().shared();
    let d = &shared.dims;
    let (n, o) = (d.n_ao, d.n_beta);
    let nf = shared.config.options::<Mp2Step>().frozen(d);
    let v = n - o;
    let response = plan.output(HessianResponseStep);
    let (cphf, fa) = (response.u(), response.frozen_active());
    let s = &response.stacks()[0][n * n * x..][..n * n];
    let mut u = vec![0.0; n * n];
    for q in 0..n {
        for p in 0..n {
            u[p + n * q] = if p >= o && q < o {
                cphf[(p - o) + v * q + v * o * x]
            } else if p < o && q >= o {
                -cphf[(q - o) + v * p + v * o * x] - s[p + n * q]
            } else if p < nf && (nf..o).contains(&q) {
                fa[p + nf * (q - nf) + nf * (o - nf) * x]
            } else if q < nf && (nf..o).contains(&p) {
                -fa[q + nf * (p - nf) + nf * (o - nf) * x] - s[q + n * p]
            } else {
                -0.5 * s[p + n * q]
            };
        }
    }
    u
}

/// `d/dx (C_r P C_rᵀ)` over the orbitals `r`: `C U_r P C_rᵀ + C_r P (C
/// U_r)ᵀ + C_r P^x C_rᵀ`, added into `into`, `n × n` column-major.
fn add_block(
    n: usize,
    (c, u): (&[f64], &[f64]),
    r: std::ops::Range<usize>,
    (p, px): (&[f64], &[f64]),
    into: &mut [f64],
) {
    let m = r.len();
    // C U over the block's columns, and C over them.
    let cu: Vec<f64> = (0..m)
        .flat_map(|j| {
            (0..n).map(move |mu| {
                (0..n)
                    .map(|q| c[mu + n * q] * u[q + n * (r.start + j)])
                    .sum()
            })
        })
        .collect();
    let cr = &c[n * r.start..n * r.end];
    for nu in 0..n {
        for mu in 0..n {
            let mut sum = 0.0;
            for j in 0..m {
                for i in 0..m {
                    let (pij, pxij) = (p[i + m * j], px[i + m * j]);
                    sum += cu[mu + n * i] * pij * cr[nu + n * j]
                        + cr[mu + n * i] * pij * cu[nu + n * j]
                        + cr[mu + n * i] * pxij * cr[nu + n * j];
                }
            }
            into[mu + n * nu] += sum;
        }
    }
}

/// The skew water with every electron and with its 1s frozen: each
/// coordinate's first-order unrelaxed density within [`DENSITY_BAR`] of
/// the central difference's, and the amplitudes' part within
/// [`PART_BAR`] of the dense script's largest element.
///
/// Slow: `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_first_order_density_and_amplitudes_part_match_the_references() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    for (frozen, name) in [(0, "h2o_ccpvdz"), (1, "h2o_ccpvdz_fc")] {
        let plan = common::planned_and_run(water(frozen));
        let shared = plan.bus().shared();
        let d = &shared.dims;
        let (n, o, x_all) = (d.n_ao, d.n_beta, 3 * d.n_atom);
        let nf = shared.config.options::<Mp2Step>().frozen(d);
        assert_eq!(nf, frozen);
        let (a, v) = (o - nf, n - o);
        let out = plan.output(Mp2HessianAmplitudesStep);
        let density = plan.output(Mp2DensityStep);
        let c = plan.output(ScfStep).c().to_vec();

        // The first-order unrelaxed density against the central difference.
        let reference = case("mp2_hessian.json", "name", &Value::from(name));
        let file = reference["unrelaxed_derivative"].as_str().unwrap();
        let mut want = vec![f64::NAN; n * n * x_all];
        fb_io::npy::read_npy_into(&common::data(file), &[n, n, x_all], &mut want).unwrap();
        let mut worst = 0.0_f64;
        for x in 0..x_all {
            let u = orbital_response(&plan, x);
            let mut got = vec![0.0; n * n];
            add_block(
                n,
                (&c, &u),
                nf..o,
                (density.p_ij(), &out.p_ij()[a * a * x..][..a * a]),
                &mut got,
            );
            add_block(
                n,
                (&c, &u),
                o..n,
                (density.p_ab(), &out.p_ab()[v * v * x..][..v * v]),
                &mut got,
            );
            worst = worst.max(common::max_abs_difference(
                &got,
                &want[n * n * x..][..n * n],
            ));
        }
        println!(
            "{name}: the first-order unrelaxed density {worst:.2e} off the central difference, \
             of {:.3e} (bar {DENSITY_BAR:e})",
            max_abs(&want)
        );
        assert!(worst <= DENSITY_BAR, "{name}: the density off by {worst:e}");

        // The amplitudes' part against the dense script's.
        let terms = case("mp2_hessian_terms.json", "frozen", &Value::from(frozen));
        let part = rows(&terms, "amplitudes");
        assert_eq!(out.rows().len(), part.len());
        assert!(out.rows().iter().all(|h| h.is_finite()));
        let off = common::max_abs_difference(out.rows(), &part);
        let largest = max_abs(&part);
        println!(
            "{name}: the amplitudes' part {off:.2e} off the dense script's, of {largest:.3e} \
             ({:.2e}; bar {PART_BAR:e} of it)",
            off / largest
        );
        assert!(off <= PART_BAR * largest, "{name}: the part off by {off:e}");
    }
}

/// Water with its core frozen at one atom a batch and the narrowest
/// buffers (the least `[mp2]` and `[eri] mem_per_gpu`), and at the plain
/// limits on two logical GPUs of one card, each against the plain run
/// within [`PLACEMENT_BAR`] of each array's largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain three times;
/// `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference`, the
/// total over every part, is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_atom_a_batch_and_two_gpus_give_the_plain_amplitudes_part() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let arrays = |plan: &Plan<MainBus>| {
        let out = plan.output(Mp2HessianAmplitudesStep);
        [
            out.rows().to_vec(),
            out.p_ij().to_vec(),
            out.p_ab().to_vec(),
            out.y().to_vec(),
            out.rotated().to_vec(),
        ]
    };
    let plain = common::planned_and_run(water(1));
    assert_eq!(plain.output(Mp2HessianAmplitudesStep).atoms(), 3);
    let want = arrays(&plain);
    let mut narrow = water(1);
    narrow.options_mut::<EriStep>().mem_per_gpu = Some(common::mp2_hessian_least_eri(&narrow, 1));
    let (q, a, v) = {
        let d = &plain.bus().shared().dims;
        (d.eri.n_aux, d.n_beta - 1, d.n_ao - d.n_beta)
    };
    narrow.options_mut::<Mp2Step>().mem_per_gpu = Some(common::mp2_hessian_least_mp2(q, a, v));
    let mut two = water(1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("one atom a batch", narrow), ("two GPUs", two)] {
        let plan = common::planned_and_run(config);
        if what == "one atom a batch" {
            assert_eq!(plan.output(Mp2HessianAmplitudesStep).atoms(), 1);
        }
        for (name, (got, want)) in ["rows", "P_ij", "P_ab", "Y", "rotated"]
            .into_iter()
            .zip(arrays(&plan).iter().zip(&want))
        {
            let (off, largest) = (common::max_abs_difference(got, want), max_abs(want));
            println!("{what}, {name}: {off:.2e} off the plain run, of {largest:.3e}");
            assert!(off <= PLACEMENT_BAR * largest, "{what}, {name}: {off:e}");
        }
    }
}
