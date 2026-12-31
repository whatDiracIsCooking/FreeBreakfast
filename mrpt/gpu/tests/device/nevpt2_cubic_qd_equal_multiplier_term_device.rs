//! `fb_mrpt::nevpt2::cubic::qd_body::casscf`'s multiplier term at the
//! harness's equal-weight QD point (tier 4; `docs/nevpt2_cubic.md`, "A QD
//! state", "The κ_oo rows at third order", "The bars"), SC and PC, along
//! the straight set's `TRIPLES`: `qd::body_casscf`'s
//! probe and inputs, `casscf` run at the fixtures' (Z, {z_r}, Θ)^C and ζ^C
//! and again at ζ^C − s alone, s `cas_parts::zeta_shifts`. `casscf` adds
//! s, the Lagrangian's and no part of this term, to the ζ^C it is given, so
//! the second call's `zeta_hessian` is at ζ^C, and at ζ^C − s it is twice
//! that less the first's.
//!
//! **ζ^C's share**, at ζ^C − s: what it moves, `zeta_hessian` and
//! `koo_rows`' share (W^A's ζ^A ∇_K T, the second call less
//! `cas_parts::rows` at b^A's shares alone), contracted along the triple,
//! against the harness's (ζ^C − s)·D_AB g along the whole path, κ_oo in it
//! (`qd::second`'s committed D_ab g, each pair's row ⟨c_s|H|c_r⟩, by
//! `Second::term` over the triple's three pairings). The bar: twice the
//! term's Richardson bar, plus ζ^C's bars through |R_ab g|, the
//! `zeta_hessian` case's. A triple whose term is within its bar is
//! printed and not counted.
//!
//! **Check (a), the whole multiplier term**: the call at λ^C and ζ^C less
//! `rows` at the shares alone, `multiplier_z`'s λ^C share (every pair's
//! θ^A in its CP columns), against `qd_equal_multiplier_<sc|pc>`'s g_cas
//! share (`cas`), at twice the row's difference error plus b^A's shares'
//! bars through `rows` (`qd::rows_bar`) plus S = ‖A⁻¹‖ τ of the larger
//! side, under PC plus ε / kept of the larger. Both sides are at the same
//! committed λ^C and ζ^C, so the responses' own bars, which `cas_error`
//! carries, cancel. A triple the fixture records within its difference
//! error is printed and not counted.
//!
//! **The set** `qd_equal_multiplier_term`, D_ab g along the whole path and
//! with κ_oo out of it, is this file's generator's (`qd::second`).
//!
//! Slow: the point's plan and this one;
//! `the_committed_second_is_the_points_and_its_guard_fails_on_a_changed_share`
//! is the fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use common::fd;
use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::multiplier::Term;
use common::nevpt2_cubic::qd::b_shares;
use common::nevpt2_cubic::qd::body_casscf::{
    Bare, combined, probe_at, shifted, zeta_along, zeta_shifts,
};
use common::nevpt2_cubic::qd::body_probe::{along, tag};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar;
use common::nevpt2_cubic::qd::second::{self as qd_second, Path};
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_water::Contraction;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::cubic::cas_parts;

use crate::common;

/// `qd_equal_multiplier`'s row: its difference error, its g_cas share,
/// and the row's length.
const CAS: (usize, usize, usize) = (2, 3, 11);
/// The response's residual τ, every column's (the one-root
/// `nevpt2_cubic_multiplier_z_device`'s).
const TAU: f64 = 1e-10;
/// `casscf`'s `koo_rows`, `multiplier_z` and `zeta_hessian`.
const KOO: usize = 4;
const MZ: usize = 5;
const ZETA: usize = 6;
/// b^A's E_ρ, Z and pairs shares (`qd::b_shares::PARTS`).
const SHARES: std::ops::Range<usize> = 1..4;

/// The committed D_ab g: its inputs are unchanged, and its guard fails on
/// a ten-thousandth's change of any share of g.
#[test]
fn the_committed_second_is_the_points_and_its_guard_fails_on_a_changed_share() {
    qd_second::the_guard_fails_on_a_changed_share();
}

/// The generator: D_ab g along each path and the guard
/// (`qd::second::write`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    qd_second::write();
}

/// Check (a) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the fixtures, then each triple's ζ^C share and whole term"
)]
fn the_qd_multiplier_term_and_its_zeta_share_close_at_equal_weights_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let mut p = Point::equal();
    assert!(
        rotating_pairs(&p.weights).all(|rotates| !rotates),
        "every pair is an equal one"
    );
    // Ahead of the probe, so that a stale set fails first.
    let seconds = qd_second::read(&mut p, Path::Whole);
    let got = probe_at(&p, "qd_equal", &[Bare::Zeta]);
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (k, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {k}: the plan's is not the point's, overlap {overlap}"
        );
    }
    let w = &p.water;
    let orbital_pairs = Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the pairs");
    let (n, count) = (p.coordinates(), orbital_pairs.count());
    let kappa = split(&p.tangents.kappa, &orbital_pairs, w.n_mo);
    let inverse_norm =
        Manifest::read("qd_equal_responses").doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let dirs = directions(&p);
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    let mut past = Vec::new();
    for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(contraction);
        let (_, zetax) = read_in(
            "qd_equal_responses",
            &format!("qd_equal_responses_zetax_{t}.npy"),
        );
        let shifts = zeta_shifts(&p, k);
        let along_d: Vec<_> = (dirs.iter())
            .map(|d| shifted(zeta_along(&p, &zetax, d), -1.0, &combined(&shifts, d)))
            .collect();
        let (_, multiplier) = read_in(
            "qd_equal_multiplier",
            &format!("qd_equal_multiplier_{t}.npy"),
        );
        let least_kept = match contraction {
            Contraction::Sc => None,
            Contraction::Pc => Reference::read_case("qd_equal_", contraction).least_kept,
        };
        let doc = Manifest::read("qd_equal_multiplier").doc["record"].clone();
        let shares_bar = rows_bar("qd_equal_b_shares", &p, k, SHARES);
        let b = b_shares::read("qd_equal_b_shares", contraction);
        let shares: Vec<f64> = (0..n * count)
            .map(|e| {
                let (c, at) = (e / count, e % count);
                SHARES.map(|q| b.value[q][at * n + c]).sum()
            })
            .collect();
        let zero = vec![0.0; n * count];
        let alone = cas_parts::rows(
            &orbital_pairs,
            w.n_mo,
            &p.qd[k].x,
            (&kappa.0, &kappa.1),
            (&shares, &zero),
        );
        let whole = &got.parts[k];
        let bare = &got.bare[k][0];
        let (mut counted, mut whole_counted) = (0, 0);
        for (row, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| &dirs[i][..]);
            let abs_d = triple.map(|i| dirs[i].iter().map(|v| v.abs()).collect::<Vec<f64>>());
            let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
            let koo_alone = along(&alone, d);
            // ζ^C's share against the whole path's.
            let at_zeta = along(&bare[ZETA], d);
            let (koo_zeta, zeta) = (
                along(&bare[KOO], d) - koo_alone,
                2.0 * at_zeta - along(&whole[ZETA], d),
            );
            let [i, j, l] = *triple;
            let term = [(i, j, l), (j, l, i), (i, l, j)]
                .iter()
                .map(|&(a, b, c)| second(a, b).term(&along_d[c].value(), Some(&along_d[c].bar())))
                .fold(Term::default(), |s, t| s.plus(&t));
            let (want, richardson) = term.richardson(2);
            let propagated = term.propagated.iter().sum::<f64>();
            let bar = 2.0 * (richardson - propagated) + propagated;
            let analytic = koo_zeta + zeta;
            let (miss, visible) = ((analytic - want).abs(), want.abs() > bar);
            println!(
                "{contraction:?} {triple:?}: ζ^C's share {analytic:+.10e} (κ_oo rows \
                 {koo_zeta:+.6e}, zeta_hessian {zeta:+.6e}) against {want:+.10e} ± {bar:.3e}; \
                 miss {miss:.3e}, {:.3} of the bar{}",
                miss / bar,
                if visible {
                    ""
                } else {
                    "; within its bar, not counted"
                }
            );
            if visible {
                counted += 1;
                if miss > bar {
                    past.push(format!(
                        "{contraction:?} {triple:?}: ζ^C's share {analytic:e} against {want:e}, \
                         off {miss:e}, past {bar:e}"
                    ));
                }
            }
            // The whole term.
            let (koo, mz) = (
                along(&whole[KOO], d) - koo_alone,
                along(&whole[MZ], d) - along(&bare[MZ], d),
            );
            let analytic = koo + mz + at_zeta;
            let (difference, cas) = (
                multiplier[row * CAS.2 + CAS.0],
                multiplier[row * CAS.2 + CAS.1],
            );
            let larger = analytic.abs().max(cas.abs());
            let s = inverse_norm * TAU * larger;
            let kept = least_kept.map_or(0.0, |kept| f64::EPSILON / kept * larger);
            let bar = 2.0 * difference + along(&shares_bar, abs_d) + s + kept;
            let (miss, seen) = (
                (analytic - cas).abs(),
                (doc[t]["visibility"][row][1].as_f64()).unwrap_or(0.0),
            );
            println!(
                "{contraction:?} {triple:?}: the whole term {analytic:+.10e} (κ_oo rows \
                 {koo:+.6e}, multiplier_z {mz:+.6e}) against cas {cas:+.10e}, off {:+.3e}, {:.3} \
                 of the bar {bar:.3e}; visibility {seen:.1}",
                analytic - cas,
                miss / bar
            );
            if seen <= 1.0 {
                println!("{contraction:?} {triple:?}: within its difference error, not counted");
                continue;
            }
            whole_counted += 1;
            if miss > bar {
                past.push(format!(
                    "{contraction:?} {triple:?}: the whole term {analytic:e} against {cas:e}, \
                     off {miss:e}, past {bar:e}"
                ));
            }
        }
        assert!(
            whole_counted > 0,
            "{contraction:?}: no triple's whole term is visible"
        );
        assert!(
            counted > 0,
            "{contraction:?}: no triple's ζ^C share is visible"
        );
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
