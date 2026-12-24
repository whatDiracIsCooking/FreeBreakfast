//! `fb_mcscf::nevpt2::cubic_response::qd_source` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "A QD state", "The
//! bars"): b^A at the unequal-weight QD point, SC and PC, the sum of its
//! shares.
//!
//! - **Check (a)**: at `Point::unequal`, N's, E_ρ's at ρ = diag W^P, Z's
//!   joint and frame parts and the pairs' at p_sr = 2 (w_r − w_s) Θ_sr +
//!   ζ_sr, each from its own case's probe, summed by `qd_source`, against
//!   `qd_unequal_b_<sc|pc>.npy` within twice its `_error_bar.npy`, every
//!   coordinate and every row, κ_oo's included in `b::inactive_pairs`'
//!   order; the skew H₂CO is C₁, so every row is kept.
//! - **Every share is seen**: the sum with any one of the five dropped
//!   misses b^A by more than ten times the bar on some row.
//! - **At equal weights** (`Point::equal`, every pair an equal one, its row
//!   the rotation θ_sr, p_sr = ζ_sr), the same against `qd_equal_b`, and
//!   each share (N, E_ρ, Z's two parts summed, the pairs') against
//!   `qd_equal_b_shares`' part within twice that part's bar. The θ rows are
//!   seen: the sum with them dropped misses b^A by more than ten bars, and
//!   so does each share's against its part but E_ρ's, whose θ rows are zero
//!   to rounding (printed).
//!
//! Slow: no fast representative; `nevpt2_cubic_qd_unequal_b_shares_device`'s
//! fast case is the harness's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own host arrays; it reads its results back"
)]

use fb_mcscf::nevpt2::cubic_response::qd_source::qd_source;
use fb_mcscf::nevpt2::cubic_response::z_share::ZShare;

use crate::common;
use crate::nevpt2_cubic_qd_equal_b_device::{array, theta_rows};
use crate::nevpt2_cubic_qd_n_share_device::{n_share_at, rho_share_at};
use crate::nevpt2_cubic_qd_pairs_share_device::{coefficients, pairs_share_at};
use crate::nevpt2_cubic_qd_unequal_b_shares_device::committed_b;
use crate::nevpt2_cubic_qd_unequal_lx_device::key;
use crate::nevpt2_cubic_qd_z_share_device::{Extra, Probe};

use common::nevpt2_cubic::b::inactive_pairs;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::{b_shares, lx};
use common::water;

/// The shares `qd_source` sums, in its order: what a dropped one is called.
const SHARES: [&str; 5] = ["N", "E_ρ", "Z's joint", "Z's frame", "the pairs'"];

/// Z's share under each of the point's QD states, in `p.qd`'s order.
pub(crate) fn z_shares_at(p: &Point) -> Vec<ZShare> {
    let r = &p.responses;
    let extra = Extra {
        c: p.water.c.clone(),
        weights: p.weights.clone(),
        lambdas: (p.qd.iter())
            .map(|qd| (qd.z_o.clone(), qd.z_c.clone()))
            .collect(),
        h_x: r.h_x.clone(),
        tau: r.tau.clone(),
        w: r.w.clone(),
        kappa: p.tangents.kappa.clone(),
        c_dot: p.tangents.c_dot.clone(),
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let (shares, solved) =
        (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
    let off = (solved.iter().zip(&p.roots)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    assert!(
        off < 1e-6,
        "the Z probe's roots are off the point's by {off:e}"
    );
    shares
}

/// Check (a) at `p` (the module's doc): `qd_source` against `b_set`'s
/// arrays, read by `read`, within twice their bar, each share dropped
/// missing by ten bars; at equal weights also each share against
/// `shares_set`'s part and the θ rows seen.
#[allow(
    clippy::too_many_lines,
    reason = "the shares' probes, then each contraction's rows"
)]
fn check(p: &Point, b_set: &str, read: fn(&str) -> Vec<f64>, shares_set: Option<&str>) {
    let w = &p.water;
    let m = w.n_mo;
    let oo = inactive_pairs(m, (w.n_core, w.n_act));
    let n_param = lx::n_param(p);
    let per = n_param - oo.len();
    let n3 = p.coordinates();
    let theta = theta_rows(p);
    let start = std::time::Instant::now();
    let z_shares = z_shares_at(p);
    println!("Z's shares: {:.1} s", start.elapsed().as_secs_f64());
    for ((qd, z), contraction) in p.qd.iter().zip(&z_shares).zip(CONTRACTIONS) {
        assert_eq!(qd.contraction, contraction, "the point's QD states' order");
        let start = std::time::Instant::now();
        let n = n_share_at(p, qd);
        let rho = rho_share_at(p, qd);
        let pairs = pairs_share_at(p, qd, &coefficients(p, qd, true));
        println!(
            "{contraction:?}: N's, E_ρ's and the pairs' shares, {:.1} s",
            start.elapsed().as_secs_f64()
        );
        assert_eq!(n.rows.len(), per * n3, "{contraction:?}: the CAS rows");
        assert_eq!(n.koo.len(), m * m * n3, "{contraction:?}: the κ_oo rows");
        // Each share's entry at (row i, coordinate x), in SHARES' order.
        let entry = |i: usize, x: usize| -> [f64; 5] {
            match i < per {
                true => {
                    let at = x * per + i;
                    [
                        n.rows[at],
                        rho.rows[at],
                        z.joint[at],
                        z.frame[at],
                        pairs.rows[at],
                    ]
                }
                false => {
                    let (pp, qq) = oo[i - per];
                    let at = x * m * m + pp + m * qq;
                    [n.koo[at], rho.koo[at], 0.0, 0.0, pairs.koo[at]]
                }
            }
        };
        let source = qd_source(n.clone(), &rho, z, &pairs);
        let at = key(contraction);
        let b = read(&format!("{b_set}_{at}.npy"));
        let bar = read(&format!("{b_set}_{at}_error_bar.npy"));
        assert_eq!(b.len(), n_param * n3, "{contraction:?}: b^A's shape");
        let parts = shares_set.map(|set| b_shares::read(set, contraction));
        let (mut worst, mut worst_oo, mut dropped, mut checked) =
            (0.0_f64, 0.0_f64, [0.0_f64; 5], 0);
        // Each part's worst over twice its bar, and its θ rows' size over
        // its bar: N, E_ρ, Z, the pairs'.
        let (mut part_worst, mut part_theta) = ([0.0_f64; 4], [0.0_f64; 4]);
        let mut theta_dropped = 0.0_f64;
        let mut failures = Vec::new();
        for x in 0..n3 {
            for i in 0..n_param {
                let got = match i < per {
                    true => source.rows[x * per + i],
                    false => {
                        let (pp, qq) = oo[i - per];
                        source.koo[x * m * m + pp + m * qq]
                    }
                };
                let (want, bar) = (b[i * n3 + x], bar[i * n3 + x]);
                let allowance = 2.0 * bar;
                let ratio = (got - want).abs() / allowance;
                if ratio > 1.0 {
                    failures.push(format!(
                        "row {i}, coordinate {x}: qd_source {got:e}, b^A {want:e}, bar {bar:e}"
                    ));
                }
                match i < per {
                    true => worst = worst.max(ratio),
                    false => worst_oo = worst_oo.max(ratio),
                }
                let shares = entry(i, x);
                for (d, share) in dropped.iter_mut().zip(shares) {
                    *d = d.max((got - share - want).abs() / bar);
                }
                if theta.contains(&i) {
                    theta_dropped = theta_dropped.max(want.abs() / bar);
                }
                if let Some(parts) = &parts {
                    let mine = [shares[0], shares[1], shares[2] + shares[3], shares[4]];
                    for (k, share) in mine.into_iter().enumerate() {
                        let (want, bar) = (parts.value[k][i * n3 + x], parts.bar[k][i * n3 + x]);
                        let allowance = 2.0 * bar;
                        let ratio = (share - want).abs() / allowance;
                        if ratio > 1.0 {
                            failures.push(format!(
                                "{}: row {i}, coordinate {x}: share {share:e}, part {want:e}, \
                                 bar {bar:e}",
                                b_shares::PARTS[k]
                            ));
                        }
                        part_worst[k] = part_worst[k].max(ratio);
                        if theta.contains(&i) {
                            part_theta[k] = part_theta[k].max(want.abs() / bar);
                        }
                    }
                }
                checked += 1;
            }
        }
        println!(
            "{contraction:?}: {checked} components, |qd_source − b^A| at most {worst:.2e} of \
             twice the bar, {worst_oo:.2e} on the κ_oo rows; each share dropped misses by {:?} \
             bars ({SHARES:?})",
            dropped.map(|d| format!("{d:.2e}"))
        );
        assert!(
            failures.is_empty(),
            "{contraction:?}: {} rows past twice the bar, the first {:#?}",
            failures.len(),
            &failures[..failures.len().min(12)]
        );
        for (name, d) in SHARES.iter().zip(dropped) {
            assert!(
                d > 10.0,
                "{contraction:?}: with {name} share dropped the sum is within {d:.2e} bars of b^A"
            );
        }
        if parts.is_some() {
            println!(
                "{contraction:?}: each share against its part at most {:?} of twice its bar; the \
                 θ rows dropped miss b^A by {theta_dropped:.2e} bars and each part by {:?} \
                 ({:?})",
                part_worst.map(|d| format!("{d:.2e}")),
                part_theta.map(|d| format!("{d:.2e}")),
                b_shares::PARTS
            );
            assert!(
                theta_dropped > 10.0,
                "{contraction:?}: the θ rows dropped are within {theta_dropped:.2e} bars of b^A"
            );
            // E_ρ's θ rows are zero to rounding.
            for k in [0, 2, 3] {
                assert!(
                    part_theta[k] > 10.0,
                    "{contraction:?}: {}'s θ rows dropped are within {:.2e} bars of its part",
                    b_shares::PARTS[k],
                    part_theta[k]
                );
            }
        }
    }
}

/// Check (a) at unequal weights (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_source_is_qd_unequal_b_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    check(&p, "qd_unequal_b", committed_b, None);
}

/// Check (a) at equal weights, every share against its part and the θ
/// rows seen (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_source_is_qd_equal_b_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    check(
        &p,
        "qd_equal_b",
        |file| array(file).1,
        Some("qd_equal_b_shares"),
    );
}
