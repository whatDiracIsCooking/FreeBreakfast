//! `fb_mcscf::nevpt2::cubic::n_parts::n_parts` (tier 4;
//! `docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! eq. nabc, "One root, assembled", "The bars"): N's parts at one root,
//! `skeleton_second`, `rotation` and `product`, over every coordinate at
//! the harness's one-root point (`common::nevpt2_cubic::point`), SC and PC
//! (PC at `point::PC_FLOOR`), in one plan there: the skeleton's tenants at
//! the region's start, then the CASCI.
//!
//! - **The inputs**, as a step holds them: every coordinate's tangent
//!   (`Point::along` at its unit direction: ḣ, Ḃ, ċ off the root and κ the
//!   total), N's adjoint (h̄, Λ, y) by `sc_adjoint` over the contraction's
//!   walk plus `zc::adjoint` at the point's z^c, and each first-order
//!   adjoint 𝔞^C the Hessian's product along t_C at that z^c.
//! - **The coordinates under SC**: the point is Cs and SC's E_corr is not
//!   differentiable along an a′–a″ κ, so each coordinate is its unit
//!   direction less its share along the molecule's normal, not
//!   renormalized: a tensor over them contracted with in-plane directions
//!   is the Cartesian one's, since Σ_C d_C P e_C = P d = d.
//! - **Check (a)**: the `k3_adjoint` set's k = 3 (`k3_adjoint_<sc|pc>.npy`,
//!   R(h) and its bar) plus the three parts, symmetrized
//!   (`cubic::accumulate`), along the straight set's triples
//!   (`straight::directions`, in the plane under SC)
//!   against `third_<sc|pc>.npy`'s E_corr and Φ rows summed, within twice
//!   both sides' error: the two rows' recorded bars, and k = 3's by the
//!   run's rule for a third difference, its ladder's spread
//!   |D(h) − D(2h)| contracted along the triple (D linear in the
//!   directions) plus each element's rounding (its bar less its spread)
//!   through Σ |a_A b_B c_C|. k = 3's rounding at 2⁻¹² bohr dominates.
//!   The sum's asymmetry, each part's share and whether each part is past
//!   the allowance are printed.
//! - **The guard**: the `third` and `skeleton` sets' inputs unchanged
//!   (`nevpt2_cubic::Manifest::stale`).
//!
//! Slow (`docs/testing.md`, "Slow cases"): n² product lines a contraction.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_mcscf::nevpt2::cubic::accumulate;

use crate::common;

use common::nevpt2_cubic::assembly::n_probe::{Extra, Probe, stacks};
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::straight::{TRIPLES, directions};
use common::nevpt2_cubic::{Manifest, read};
use common::nevpt2_water::{self as water, Contraction};

/// `third`'s columns: the value and its error bar; its terms' rows,
/// E_corr and Φ (`third::TERMS`).
const THIRD: (usize, usize, [usize; 2]) = (0, 1, [2, 5]);

/// Σ_ABC |a_A b_B c_C| t_ABC, or with `abs` unset the contraction itself.
fn contract(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64]), abs: bool) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            for (l, cl) in c.iter().enumerate() {
                let v = t[(i * n + j) * n + l];
                sum += match abs {
                    true => (ai * bj * cl * v).abs(),
                    false => ai * bj * cl * v,
                };
            }
        }
    }
    sum
}

/// Check (a) and the guard under `contraction` (the module's doc).
fn n_parts_are_the_third_less_k3(contraction: Contraction) {
    let tag = match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    for set in ["third", "skeleton"] {
        Manifest::read(set)
            .stale()
            .unwrap_or_else(|e| panic!("{e}"));
    }
    let start = Instant::now();
    let p = Point::build(contraction);
    let k = p.coordinates();
    let extra = Extra {
        contraction,
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        root: p.root.clone(),
        zc: p.multipliers.zc.clone(),
        stacks: stacks(p),
    };
    let water = p.water_at(&vec![0.0; k], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    let got = got.expect("the probe ran");
    println!(
        "{contraction:?}: the point and the probe in {:.1} s, the parts in {:.1} s, {} lines",
        start.elapsed().as_secs_f64(),
        got.seconds,
        k * k
    );
    for (what, (mine, want)) in [
        ("h̄", (&got.adjoint[0], &p.multipliers.h_bar)),
        ("Λ", (&got.adjoint[1], &p.multipliers.lambda)),
    ] {
        let off = (mine.iter().zip(want)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
        let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!(
            "{contraction:?}: N's {what} against the Lagrangian's: off {off:.2e} of {largest:.2e}"
        );
    }

    let (shape, k3) = read(&format!("k3_adjoint_{tag}.npy"));
    let k3_len = k * k * k;
    assert_eq!(shape, [5, k, k, k], "{tag}'s k3_adjoint");
    let (k3_value, k3_bar) = (&k3[..k3_len], &k3[k3_len..2 * k3_len]);
    let rung = |r: usize| &k3[(2 + r) * k3_len..(3 + r) * k3_len];
    // Each element's rounding, its bar less its ladder's spread.
    let k3_rounding: Vec<f64> = (0..k3_len)
        .map(|e| (k3_bar[e] - (rung(0)[e] - rung(1)[e]).abs()).max(0.0))
        .collect();
    let mut total = vec![0.0; k3_len];
    let [skeleton, rotation, product] = &got.parts;
    let (asymmetry, sum_rule) = accumulate(&[k3_value, skeleton, rotation, product], &mut total, k);
    let largest = total.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    println!(
        "{contraction:?}: the sum's asymmetry {asymmetry:.3e} and sum rule {sum_rule:.3e} of its \
         largest {largest:.3e}; the product's raw asymmetry {:.3e}",
        got.asymmetry
    );

    let (shape, third) = read(&format!("third_{tag}.npy"));
    assert_eq!(shape, [TRIPLES.len(), 6, 6], "{tag}'s third");
    let dirs = directions(p);
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|i| dirs[i].as_slice());
        let d = (d[0], d[1], d[2]);
        let at = |term: usize, col: usize| third[(row * 6 + term) * 6 + col];
        let want: f64 = THIRD.2.iter().map(|&t| at(t, THIRD.0)).sum();
        let third_bar: f64 = THIRD.2.iter().map(|&t| at(t, THIRD.1)).sum();
        let spread = (contract(rung(0), d, false) - contract(rung(1), d, false)).abs();
        let rounding = contract(&k3_rounding, d, true);
        let value = contract(&total, d, false);
        let shares = [k3_value, skeleton, rotation, product].map(|t| contract(t, d, false));
        let miss = (value - want).abs();
        let allowance = 2.0 * (third_bar + spread + rounding);
        let seen = shares[1..]
            .iter()
            .all(|v| (value - v - want).abs() > allowance);
        println!(
            "{contraction:?} (a) {triple:?}: {value:.10e} against {want:.10e}, miss {miss:.3e}, \
             {:.3} of the allowance {allowance:.3e} (third's bar {third_bar:.2e}, k = 3's \
             spread {spread:.2e} and rounding {rounding:.2e}); k = 3 {:.6e}, skeleton_second \
             {:.6e}, rotation {:.6e}, product {:.6e}; each part past the allowance: {seen}",
            miss / allowance,
            shares[0],
            shares[1],
            shares[2],
            shares[3]
        );
        assert!(
            miss <= allowance,
            "{contraction:?} (a) {triple:?}: {value:e} against {want:e}, past {allowance:e}"
        );
    }
    println!(
        "{contraction:?}: done in {:.1} s",
        start.elapsed().as_secs_f64()
    );
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_n_parts_are_the_thirds_e_corr_and_phi_less_k3() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    n_parts_are_the_third_less_k3(Contraction::Sc);
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_n_parts_are_the_thirds_e_corr_and_phi_less_k3() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    n_parts_are_the_third_less_k3(Contraction::Pc);
}
