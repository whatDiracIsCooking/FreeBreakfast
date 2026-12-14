//! The SC-NEVPT2 Hessian's chain on a card (tier 4,
//! `docs/nevpt2_hessian.md`, "The bars"): `[hessian]` beside `[nevpt2]`
//! from the config on `h2co_skew_sto3g` (`tests/data/nevpt2_hessian/`'s
//! fragment, `fb-mcscf`'s carried reference of that name: skewed
//! formaldehyde, STO-3G / cc-pVDZ-JKFIT, CAS(4,4) over `[6, 7, 8, 9]`), in
//! Cartesians, the one chain run of the target, its number the chain's
//! sum, which no `fb-mcscf` function forms.
//!
//! **The bars, by analysis, one run:**
//! - **Every element within the reference's recorded bar**, `sc.bar[i][j]`
//!   (1.8e-7 hartree/bohr² at its largest): the semi-numerical Hessian's
//!   own error, the ladder's floor, which the analytic one's (its solves'
//!   residuals at 1e-10 through the first-order form, ~1e-9) is far under.
//! - **The asymmetry before symmetrizing under 1e-9 of max |H|, and the
//!   sum over the atoms per axis under 1e-7 hartree/bohr²** (the page's
//!   rows; both under the largest recorded bar, 1.8e-7): each is zero in
//!   exact arithmetic, the CP and Z-vector residuals reaching the first
//!   through the first-order form and the device's rounding the second.
//! - **The CASSCF's energy the reference's within 1e-8 hartree**: the
//!   guard that the run's root is the reference's.
//!
//! **The three steps' files round trip** (`docs/step_files.md`, "The
//! round-trip tests"), a slow case: each through [`common::round_trip`],
//! its `Output` the writer's bitwise where read from a file, the
//! frequencies rebuilt at 1e-3 cm⁻¹, and for the two the sum reads the
//! loading run's Hessian within 1e-10 of its largest element, the
//! summation's order and the loading run's own CASSCF all that differ.
//!
//! Its inputs are the run's own SCF and CASSCF, so the CASSCF's CI phase
//! and orbital signs are a backend's eigensolver's; the Hessian is
//! invariant to both, and the reference is no function of them.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{
    CasscfStep, Config, Nevpt2HessianResponseStep, Nevpt2HessianSkeletonStep, Nevpt2HessianStep,
    Run, run,
};

/// The CASSCF's energy against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// The asymmetry's bar, relative to max |H|.
const ASYMMETRY: f64 = 1e-9;
/// The sum over the atoms' bar, hartree/bohr².
const SUM_RULE: f64 = 1e-7;

/// `fb-mcscf`'s carried reference `h2co_skew_sto3g.json`.
fn reference() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_hessian/h2co_skew_sto3g.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A reference matrix, row-major.
fn square(value: &serde_json::Value) -> Vec<f64> {
    (value.as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter())
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// `[hessian]` beside `[nevpt2]` on the fragment, from its own SCF: every
/// element within its bar, the asymmetry and the sum rule under theirs,
/// and the CASSCF's energy the reference's.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's geometry has no committed run directory, and the
// chain reads the CASSCF's solution, which none holds.
fn the_sc_hessian_of_skew_formaldehyde_matches_the_reference() {
    let want = reference();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_skew_sto3g.toml")).unwrap();
    let mut config = Config::parse(&format!("{text}[hessian]\nterms = true\n"), &dir).unwrap();
    config.output = Some(common::fresh_output("nevpt2_hessian_sc"));
    let ran = run(config, Backing::Real).expect("the Hessian's run");
    let casscf = ran.plan.output(CasscfStep).energy();
    let e_casscf = want["energies"]["casscf"].as_f64().unwrap();
    println!("E_CASSCF {casscf:.12} against {e_casscf:.12}");
    assert!((casscf - e_casscf).abs() <= ENERGY_BAR, "E_CASSCF {casscf}");
    let out = ran.plan.output(Nevpt2HessianStep);
    let (hessian, bar) = (square(&want["sc"]["hessian"]), square(&want["sc"]["bar"]));
    let largest = bar.iter().fold(0.0_f64, |l, b| l.max(*b));
    for (name, part) in out.terms() {
        let top = part.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!("{name}: max |part| {top:.6e}");
    }
    let casscf_ref = square(&want["casscf"]["hessian"]);
    let e_cas: Vec<f64> = (out.terms().filter(|(n, _)| ["exy", "cp"].contains(n)))
        .fold(vec![0.0; hessian.len()], |acc, (_, p)| {
            acc.iter().zip(p).map(|(a, b)| a + b).collect()
        });
    let cas_miss = (e_cas.iter().zip(&casscf_ref)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
    println!("E_cas's share against the reference's CASSCF Hessian: {cas_miss:.2e}");
    let total = out.total();
    let mut worst = (0.0_f64, 0);
    for (i, ((got, want), bar)) in total.iter().zip(&hessian).zip(&bar).enumerate() {
        let ratio = (got - want).abs() / bar;
        if ratio > worst.0 {
            worst = (ratio, i);
        }
    }
    let n = (hessian.len() as f64).sqrt() as usize;
    let (ratio, at) = worst;
    println!(
        "worst element ({}, {}): {:.10} against {:.10}, {ratio:.3} of its bar {:.2e}; asymmetry \
         {:.2e}, sum rule {:.2e}, largest bar {largest:.2e}; frequencies {:?}",
        at / n,
        at % n,
        total[at],
        hessian[at],
        bar[at],
        out.asymmetry(),
        out.sum_rule(),
        out.frequencies()
    );
    assert!(ratio <= 1.0, "element {at} at {ratio} of its bar");
    let top = common::max_abs(total);
    let asymmetry = out.asymmetry();
    assert!(
        asymmetry <= ASYMMETRY * top && asymmetry <= largest,
        "asymmetry {asymmetry:e}"
    );
    let sum_rule = out.sum_rule();
    assert!(
        sum_rule <= SUM_RULE && sum_rule <= largest,
        "sum rule {sum_rule:e}"
    );
}

/// The fragment over `tests/data`'s geometries, as [`common::round_trip`]
/// parses it, with `[hessian]` and `tables` after it.
// FULL CHAIN: the committed run directories hold the SCF alone, and the
// steps read the CASSCF's solution, which none holds.
fn round_trip_text(tables: &str) -> String {
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_skew_sto3g.toml")).unwrap();
    let xyz = dir.join("h2co_skew_sto3g.xyz");
    let text = text.replace(
        "xyz = \"h2co_skew_sto3g.xyz\"",
        &format!("xyz = \"{}\"", xyz.display()),
    );
    format!("{text}[hessian]\n{tables}")
}

/// The Hessian of `run`.
fn total(run: &Run) -> Vec<f64> {
    run.plan.output(Nevpt2HessianStep).total().to_vec()
}

/// The Hessians of two runs within 1e-10 of the largest element.
fn same_hessian(what: &str, (a, b): (&Run, &Run)) {
    let (a, b) = (total(a), total(b));
    let top = common::max_abs(&a);
    let off = common::max_abs_difference(&a, &b);
    println!("{what}: the loading run's Hessian off by {off:.2e} of {top:.3e}");
    assert!(off <= 1e-10 * top, "{what}: {off:e}");
}

/// The round trips of `nevpt2_hessian_response`, `nevpt2_hessian_skeleton`
/// and `nevpt2_hessian` (the module's list).
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the committed run directories hold the SCF alone, and the
// steps read the CASSCF's solution, which none holds.
fn the_nevpt2_hessians_steps_round_trip_through_their_files() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let files = ["nevpt2_hessian_response.json", "nevpt2_hessian_parts.npy"];
    let text = round_trip_text("[nevpt2_hessian_response]\n");
    let (ran, loaded) = common::round_trip::<Nevpt2HessianResponseStep>(
        &text,
        Backing::Real,
        "nevpt2_hessian_response",
        &files,
    );
    let (a, b) = (
        ran.plan.output(Nevpt2HessianResponseStep),
        loaded.plan.output(Nevpt2HessianResponseStep),
    );
    assert_eq!(a.report(), b.report());
    assert!(a.parts().zip(b.parts()).all(|(x, y)| x == y));
    drop((a, b));
    same_hessian("nevpt2_hessian_response", (&ran, &loaded));
    drop((ran, loaded));

    let text = round_trip_text("[nevpt2_hessian_skeleton]\n");
    let (ran, loaded) = common::round_trip::<Nevpt2HessianSkeletonStep>(
        &text,
        Backing::Real,
        "nevpt2_hessian_skeleton",
        &["nevpt2_hessian_skeleton.npy"],
    );
    assert_eq!(
        ran.plan.output(Nevpt2HessianSkeletonStep).skeleton(),
        loaded.plan.output(Nevpt2HessianSkeletonStep).skeleton()
    );
    same_hessian("nevpt2_hessian_skeleton", (&ran, &loaded));
    drop((ran, loaded));

    let text = round_trip_text("[nevpt2_hessian]\n");
    let (ran, loaded) = common::round_trip_reporting::<Nevpt2HessianStep>(
        &text,
        Backing::Real,
        "nevpt2_hessian",
        &["hessian.json", "hessian.npy"],
        &["hessian.json"],
    );
    let (a, b) = (
        ran.plan.output(Nevpt2HessianStep),
        loaded.plan.output(Nevpt2HessianStep),
    );
    assert_eq!(a.total(), b.total());
    assert_eq!(
        (a.asymmetry(), a.sum_rule(), a.energies()),
        (b.asymmetry(), b.sum_rule(), b.energies())
    );
    let modes = common::max_abs_difference(a.frequencies(), b.frequencies());
    assert!(modes <= 1e-3, "the frequencies off by {modes:e} cm⁻¹");
}
