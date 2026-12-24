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
use crate::nevpt2_cubic_qd_n_share_device::{n_share_at, rho_share_at};
use crate::nevpt2_cubic_qd_pairs_share_device::{coefficients, pairs_share_at};
use crate::nevpt2_cubic_qd_unequal_b_shares_device::committed_b;
use crate::nevpt2_cubic_qd_unequal_lx_device::key;
use crate::nevpt2_cubic_qd_z_share_device::{Extra, Probe};

use common::nevpt2_cubic::b::inactive_pairs;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::water;

/// The shares `qd_source` sums, in its order: what a dropped one is called.
const SHARES: [&str; 5] = ["N", "E_ρ", "Z's joint", "Z's frame", "the pairs'"];

/// Z's share under each of the point's QD states, in `p.qd`'s order.
fn z_shares_at(p: &Point) -> Vec<ZShare> {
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

/// Check (a) (the module's doc): `qd_source` is `qd_unequal_b` within
/// twice its bar, and each share dropped misses it by ten bars.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the shares' probes, then each contraction's rows"
)]
fn qd_source_is_qd_unequal_b_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let w = &p.water;
    let m = w.n_mo;
    let oo = inactive_pairs(m, (w.n_core, w.n_act));
    let n_param = lx::n_param(&p);
    let per = n_param - oo.len();
    let n3 = p.coordinates();
    let start = std::time::Instant::now();
    let z_shares = z_shares_at(&p);
    println!("Z's shares: {:.1} s", start.elapsed().as_secs_f64());
    for ((qd, z), contraction) in p.qd.iter().zip(&z_shares).zip(CONTRACTIONS) {
        assert_eq!(qd.contraction, contraction, "the point's QD states' order");
        let start = std::time::Instant::now();
        let n = n_share_at(&p, qd);
        let rho = rho_share_at(&p, qd);
        let pairs = pairs_share_at(&p, qd, &coefficients(&p, qd, true));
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
        let b = committed_b(&format!("qd_unequal_b_{at}.npy"));
        let bar = committed_b(&format!("qd_unequal_b_{at}_error_bar.npy"));
        assert_eq!(b.len(), n_param * n3, "{contraction:?}: b^A's shape");
        let (mut worst, mut worst_oo, mut dropped, mut checked) =
            (0.0_f64, 0.0_f64, [0.0_f64; 5], 0);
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
                for (d, share) in dropped.iter_mut().zip(entry(i, x)) {
                    *d = d.max((got - share - want).abs() / bar);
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
    }
}
