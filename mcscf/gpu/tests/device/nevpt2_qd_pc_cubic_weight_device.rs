//! `fb_mcscf::nevpt2::cubic_product`'s `qd_pc_cubic_product` with its
//! weight slot on GPU 0 (tier 4): PC-QD's second line tangent of E\[W\] +
//! Φ^SA's adjoint at fixed multipliers z along straight lines of the raw
//! inputs and the weights, (h + s ḣ, B + s Ḃ, c + s ċ, w + s ẇ), and p̈, the
//! second line tangent of p_r = ⟨γ̄_SA + 𝒲, γ_r⟩
//! (`docs/nevpt2_cubic.md`, "Dynamic weights"). The point, W, the floor
//! and the lines are `nevpt2_qd_pc_cubic_product_device`'s, each with a
//! seeded ẇ = (x, −x), x in [0.15, 0.35] (`TAKEN`'s seed).
//!
//! - **Check (a), against the difference of the first tangent**: each of
//!   ḧ̄, Λ̈, Ÿ, Ẍ, Ä and p̈ whole, against the committed five-point central
//!   difference at h = `TAKEN.h` of the raw first tangent along the line
//!   at the inputs and the weights moved along it, within 1e-7 of that
//!   output's largest element plus ε / kept of it, kept the least kept
//!   metric eigenvalue over its largest of any ket's class
//!   (`docs/nevpt2_cubic.md`, "The bars"). The first tangent is
//!   `qd_pc_hessian_product`'s body at raw roots with its weight slot,
//!   `nevpt2_qd_pc_cubic_product_device`'s, and its ṗ with Φ^SA's share,
//!   ⟨𝒲̇, γ_r⟩ + ⟨𝒲, γ̇_r⟩. The generator asserts every ket's dropped
//!   counts the point's at every rung.
//! - **The term is what the case tests**: with ẇ dropped from the line,
//!   some output misses by more than ten times the bar.
//!
//! The guard is E\[W\] and Φ^SA at the point, within 1e-10. Both
//! lines are slow: the push gate's are `nevpt2_qd_pc_cubic_product_device`'s
//! CI line, with no weight slot, and `nevpt2_qd_sc_cubic_weight_device`'s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap: the harness allocates, not a step's body"
)]

use std::collections::BTreeMap;
use std::time::Instant;

use crate::common::fd;
use crate::nevpt2_qd_pc_cubic_product_device::{Ask, Eval, evaluate, qd_pc_point};
use crate::nevpt2_qd_sc_cubic_product_device::{WEIGHTS, line};
use crate::nevpt2_sc_cubic_product_device::{BAR, GUARD, NAMES, key};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::max_abs_diff;

const TEST: &str = "nevpt2_qd_pc_cubic_weight_device";
/// Check (a)'s step, `nevpt2_qd_pc_cubic_product_device`'s 2⁻¹⁵ (the kept
/// span's rotation near the floor), ẇ's seed and the lines' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.051_757_812_5e-5,
    seed: 5243,
    directions: [52_331, 52_332],
};

/// ẇ = (x, −x), x seeded in [0.15, 0.35].
fn w_dot() -> Vec<f64> {
    let x = 0.25 + 0.1 * fd::direction(TAKEN.seed, 2)[0];
    vec![x, -x]
}

/// The weights at s along ẇ.
fn weights_at(s: f64) -> Vec<f64> {
    WEIGHTS
        .iter()
        .zip(w_dot())
        .map(|(w, d)| w + s * d)
        .collect()
}

/// The six outputs, p's last.
fn outputs(got: &Eval) -> Vec<&[f64]> {
    got.outputs
        .iter()
        .map(Vec::as_slice)
        .chain([got.p.as_slice()])
        .collect()
}

/// The worst output's miss of the difference along line `k`, in bars.
fn misses(k: usize, got: &Eval, reference: &fd::Case, what: &str) -> f64 {
    let names = NAMES.iter().copied().chain(["p̈"]);
    let mut from = 0;
    let mut most = 0.0_f64;
    for (name, output) in names.zip(outputs(got)) {
        let diff = &reference.difference[0][from..from + output.len()];
        from += output.len();
        let (off, big) = (max_abs_diff(output, diff), max_abs(diff));
        let bar = (BAR + f64::EPSILON / got.kept) * big;
        eprintln!("line {k} (a{what}) {name}: off {off:.1e} of its largest element {big:.1e}");
        most = most.max(off / bar);
    }
    most
}

/// Check (a) along line `k`, and with `dropped` that ẇ is what it tests.
fn check(k: usize, dropped: bool) {
    let at = qd_pc_point();
    let d = line(k, &at);
    let wd = w_dot();
    let reference = fd::read(TEST, &TAKEN, &key(k));
    let started = Instant::now();
    let got = evaluate(&at, &d, Ask::Cubic, (&WEIGHTS, Some(&wd)));
    eprintln!(
        "line {k}: the second line tangent in {:.2} s; dropped {:?}, kept {:.2e}",
        started.elapsed().as_secs_f64(),
        got.dropped,
        got.kept
    );
    fd::guard(TEST, &reference, &[got.energy, got.phi], GUARD);
    let most = misses(k, &got, &reference, "");
    assert!(
        most <= 1.0,
        "line {k}: an output's second tangent is {most:.2} bars off the difference"
    );
    if dropped {
        let without = evaluate(&at, &d, Ask::Cubic, (&WEIGHTS, None));
        let most = misses(k, &without, &reference, ", ẇ dropped");
        assert!(
            most > 10.0,
            "line {k}: with ẇ dropped the worst output misses by {most:.2} bars, not past ten"
        );
    }
}

/// The CI line (0, 0, {ċ_r}, ẇ), beside the slow whole line.
///
/// Slow (`docs/testing.md`, "Slow cases"): two products of the CI line;
/// `the_qd_pc_ci_lines_second_tangent_matches_the_differences` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_pc_ci_lines_weight_slot_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        return;
    }
    check(1, false);
}

/// Slow: the line (ḣ, Ḃ, {ċ_r}, ẇ) moves every builder, and with ẇ
/// dropped it misses.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_pc_whole_lines_weight_slot_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(0, true);
}

/// Check (a)'s five-point differences of the raw first tangent along each
/// line, E\[W\] and Φ^SA at the point their guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed"); every
/// ket's dropped counts at every rung the point's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let at = qd_pc_point();
    let wd = w_dot();
    let mut cases = BTreeMap::new();
    for k in 0..2 {
        let d = line(k, &at);
        let started = Instant::now();
        let base = evaluate(&at, &d, Ask::Tangent, (&WEIGHTS, Some(&wd)));
        eprintln!(
            "line {k}: one first tangent in {:.2} s; dropped {:?}, kept {:.2e}",
            started.elapsed().as_secs_f64(),
            base.dropped,
            base.kept
        );
        let tangent = |s: f64| -> Vec<f64> {
            let weights = weights_at(s);
            let got = evaluate(&at.moved(&d, s), &d, Ask::Tangent, (&weights, Some(&wd)));
            assert_eq!(
                got.dropped, base.dropped,
                "line {k}: the cut moved at s = {s:e}"
            );
            outputs(&got).concat()
        };
        let five = |h: f64| -> Vec<f64> { FIRST_5.accumulate(h, |k| tangent(f64::from(k) * h)) };
        let (one, half, twice) = (five(TAKEN.h), five(TAKEN.h / 2.0), five(2.0 * TAKEN.h));
        eprintln!(
            "line {k} (a): the difference's largest {:.3e}, moved at h / 2 by {:.1e}, at 2h by \
             {:.1e}",
            max_abs(&one),
            max_abs_diff(&one, &half),
            max_abs_diff(&one, &twice)
        );
        cases.insert(
            key(k),
            fd::Case {
                value: vec![base.energy, base.phi],
                difference: vec![one],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
