//! `fb_mcscf::nevpt2::cubic::qd_response` at dynamic weights (tier 4;
//! `docs/nevpt2_cubic.md`, "Dynamic weights", "The bars"): the pieces in
//! order at the harness's dynamic point under SC, every Cartesian a
//! coordinate, in `nevpt2_cubic_qd_response_device`'s plan, the roots'
//! scalars `nevpt2_cubic_qd_dynamic_casscf_device`'s root paths'.
//!
//! - **b^A** against `qd_dynamic_b_sc` within twice its bar, every
//!   (κ_nr, {ξ_r}, Θ) and κ_oo row, the weights' share
//!   (`qd_weight_share`) among them.
//! - **The multiplier responses** against `qd_dynamic_responses_*_sc`:
//!   z^c,A within twice its bar, (Z, {z_r}, Θ)^A within twice its bar plus
//!   ‖J⁻ᵀ‖ τ, and μ^A within twice its bar plus ‖J⁻ᵀ‖ τ ‖g_r‖₁,
//!   `nevpt2_cubic_dynamic_response_device`'s bars, over the built b^A.
//! - **Check (a)**, along `qd_dynamic_total_sc`'s three rows: the parts'
//!   sum and k = 3, N's and the mix's, against aᵀ R(v) b less eq. qd3's
//!   terms within [`energies_bar`]; without the W‴ term the third row
//!   misses by more than ten bars.
//! - **The refusals**: two weights alike and one under the floor, each
//!   before any device work, are `qd_dynamic`'s unit case.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own host arrays, outside any step's body"
)]

use std::time::Instant;

use fb_mcscf::nevpt2::cubic::accumulate;

use crate::common;
use crate::nevpt2_cubic_qd_body_device::{
    COLUMNS, CONTROL, DYNAMIC_NAMES, EIGENVALUE, REFERENCE, k3_at,
};
use crate::nevpt2_cubic_qd_body_functional_device::contract;
use crate::nevpt2_cubic_qd_dynamic_casscf_device::dynamic_side;
use crate::nevpt2_cubic_qd_dynamic_couplings_device::unit;
use crate::nevpt2_cubic_qd_dynamic_total_device::{ROWS, energies_bar};
use crate::nevpt2_cubic_qd_response_device::{Got, TAU, check_responses, run};
use crate::nevpt2_cubic_qd_solve_device::worst;
use crate::nevpt2_cubic_qd_unequal_straight_device::directions;

use common::nevpt2_cubic::qd::body_probe::{self, Rates};
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::total;
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};

/// The point's fixtures.
const AT: &str = "qd_dynamic";

/// μ^A against its set (the module's doc).
fn check_mu(p: &Point, got: &Got, rates: &Rates) {
    let set = "qd_dynamic_responses";
    let (_, mu) = read_in(set, &format!("{set}_mu_sc.npy"));
    let third = mu.len() / 3;
    let norm = Manifest::read(set).doc["record"]["operator"]["j_inverse_norm"]
        .as_f64()
        .expect("‖J⁻ᵀ‖");
    let one = (rates
        .gradients
        .chunks(rates.gradients.len() / p.weights.len()))
    .map(|g| g.iter().map(|x| x.abs()).sum::<f64>())
    .fold(0.0_f64, f64::max);
    let bar = (&mu[..third], &mu[third..2 * third]);
    let most = worst("μ^A", &got.report.mu, bar, norm * TAU * one);
    println!("|μ^A − the harness's| at most {most:.2e} of its bar");
}

/// Check (a) and the W‴ control (the module's doc), at the mix's k = 3.
fn check_total(p: &Point, got: &Got, k3_mix: &[f64]) {
    let n = p.coordinates();
    let qd = &p.qd[0];
    let k3 = k3_at(p, qd);
    let mut whole = vec![0.0; n.pow(3)];
    let own = got.parts.each_ref().map(|part| &part[..]);
    accumulate(&own, &mut whole, n);
    let [a, b, c] = directions(p);
    let dirs = [a, b, c, unit(n)];
    let v = Reference::read_case(&format!("{AT}_"), qd.contraction).direction;
    let set = format!("{AT}_total");
    let (shape, rows) = read_in(&set, &format!("{set}_sc.npy"));
    assert_eq!(shape, [ROWS.len(), COLUMNS], "the total's rows");
    let extra = Manifest::read(&set).doc["record"]["sc"]["extra"]
        .as_f64()
        .expect("the rows' S");
    let mut past = Vec::new();
    for (row, (&(i, j), line)) in ROWS.iter().zip(rows.chunks(COLUMNS)).enumerate() {
        let d = [&dirs[i][..], &dirs[j][..], &v[..]];
        let mine = contract(&whole, d) + contract(&k3, d) + contract(k3_mix, d);
        let (want, bar) = (
            line[REFERENCE.0] - line[EIGENVALUE.0],
            energies_bar(line, extra),
        );
        let third = total::weight_third(
            p.dynamic.expect("dynamic weights"),
            (&p.energies, &p.mu[0], &p.responses.total),
            d,
        );
        let table: Vec<String> = (DYNAMIC_NAMES.iter().zip(&own))
            .map(|(name, part)| format!("{name} {:+.6e}", body_probe::along(part, d)))
            .collect();
        println!("row {row}: {}", table.join(", "));
        let miss = mine - want;
        let without = (miss - third).abs() / bar;
        println!(
            "row {row}: term (i) {mine:+.10e} against the energies' {want:+.10e}, off \
             {miss:+.3e}, {:.4} of the bar {bar:.3e}; without the W‴ term {without:.1} bars",
            miss.abs() / bar
        );
        if miss.abs() > bar {
            past.push(format!("row {row}: off {miss:e}, past {bar:e}"));
        }
        if row == PAIRS.len() && without <= CONTROL {
            past.push(format!("row {row}: without the W‴ term {without:.1} bars"));
        }
    }
    assert!(past.is_empty(), "past their bars: {past:#?}");
}

/// The module's checks, one plan, the roots' scalars' and N's k = 3's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_qd_response_meets_the_committed_responses_and_the_energies_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::dynamic();
    let (side, k3_mix) = dynamic_side(&p, 0);
    let rates = side.rates.expect("dynamic weights");
    println!("the point: {:.1} s", start.elapsed().as_secs_f64());
    let got = run(&p, p.qd[0].clone(), Some(rates.clone()));
    println!("the response: {:.1} s", start.elapsed().as_secs_f64());
    check_responses(&p, &got, (AT, "sc"), "j_inverse_norm");
    check_mu(&p, &got, &rates);
    check_total(&p, &got, &k3_mix);
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
}
