//! `fb_mrpt::nevpt2::cubic::qd_body::casscf` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third order",
//! "One root, assembled", "The bars"), SC and PC, at the harness's
//! unequal-weight QD point (`qd::point::Point::unequal`), every pair
//! rotating, and at its equal-weight one (`Point::equal`), every pair an
//! equal one, both contractions' W in one plan at each.
//!
//! **Check (a) at unequal weights**, along the straight set's seeded triples (its `SEEDS`
//! and `TRIPLES`, full directions: the skew H₂CO is C₁): the six parts,
//! E_ρ's k = 2, 1 and 0 at ρ = diag W^P, `z_terms`, `koo_rows` and
//! `multiplier_z`, symmetrized and contracted along the triple, plus the
//! k = 3 of the relaxed functional (`qd_unequal_skeleton_relaxed_<sc|pc>`,
//! its moved term taken out as `df_cubic`'s k = 3 leaves it), against
//! `qd_unequal_third_<sc|pc>`'s e_rho, orbital, ci and pairs rows plus
//! `qd_unequal_multiplier_<sc|pc>`'s g_cas share (`cas`). The bar, the
//! differences' own: twice the rows' recorded bars and the multiplier
//! row's `difference_error` summed (the parts take the same committed
//! multipliers, so their bars are no part of it), plus the k = 3 row's
//! bar, plus b^A's shares' bars through the κ_oo rows (`qd::rows_bar`),
//! plus S = ‖A⁻¹‖ τ of the larger of the multiplier term's two sides
//! (‖A⁻¹‖ `qd_unequal_responses.json`'s), under PC plus ε / kept of the
//! largest summand (`directional.json`'s `qd_unequal_pc` kept span). A
//! triple with a compared term the fixtures record within its own error
//! (visibility at most 1) is reported and not counted.
//! Each part's share is printed, not held: the κ_oo rows span the third
//! terms and the multiplier term, so the side is checked as a sum.
//! `zeta_hessian` is zero there, every ζ^C zero.
//!
//! **Check (a) at equal weights**, along the same triples: `zeta_hessian`
//! contracted along the triple against the harness's multiplier term at
//! λ^C zero but its pairs' rows ζ^C (`qd_equal_responses_zetax_<sc|pc>`):
//! `qd::multiplier::second`'s D_ab g, each pair's row ⟨c_s|H|c_r⟩, by
//! `Second::term` summed over the triple's three pairings, live, at ζ^C
//! with `cas_parts::zeta_shifts`' shift, as the part takes it. Its path
//! is the point's with κ_oo taken out of the tangents: the side's ζ is
//! unturned, so its share is D_AB (ζ^C·T) along (κ_nr, c) alone, and the
//! κ_oo products of T are `koo_rows`' through G. The bar: twice the
//! term's Richardson bar, plus ζ^C's bars through |R_ab g|. A triple
//! whose term is within its bar is printed and not counted.
//!
//! **The whole side at equal weights**, along the same triples: the parts
//! with `zeta_third` (T's moved term and k = 2, 1 and 0 at the
//! Lagrangian's ζ) and
//! `qd_equal_skeleton_relaxed_<sc|pc>`'s k = 3, against
//! `qd_equal_third_<sc|pc>`'s e_rho, orbital, ci and pairs rows (the pairs
//! row ζ's) and `qd_equal_multiplier_<sc|pc>`'s `cas`, at the unequal
//! case's bar over these fixtures, S of `multiplier_z` and `zeta_hessian`
//! together. **The Lagrangian's group** alone: the side at λ^C and ζ^C
//! zero less E_ρ's parts and its κ_oo rows (`qd_equal_skeleton_root`'s
//! k = 3), against the orbital, ci and pairs rows, at the parts file's
//! third group's bar. A triple with a compared row the fixtures record
//! within its error (the multiplier row's within its `difference_error`)
//! is printed and not counted. **The controls**, each from the same calls:
//! - the side less ζ's shares, `zeta_third` and what ζ^C moves of
//!   `zeta_hessian`, misses past the bar, and by more than ten times the
//!   side's own miss, at every counted triple;
//! - the group with `z_terms` at a zero equal pair's θ^x, and that less
//!   the CI chart's multipliers too (`zeta_shifts`' part of `zeta_hessian`,
//!   and `chart_multipliers`' term by `Second::term`), and with those
//!   multipliers alone out: each term is under the bar, so the three are
//!   told from the whole at [`GROUP_FLOOR`]: the group is within it and
//!   each of the three past it, at every counted triple.
//!
//! **Inputs**: the probe's, `qd::body_casscf`'s.
//!
//! Slow: the point's plan and this one.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;
use std::time::Instant;

use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::cubic::cas_parts;

use crate::common;

use common::nevpt2_cubic::Manifest;
use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::multiplier::{Along, Second, Term, pairs};
use common::nevpt2_cubic::qd::b_shares;
use common::nevpt2_cubic::qd::body_casscf::{
    Bare, H, chart_inputs, combined, probe_at, probe_of, seen_in, shifted, third_seen, x_rho,
    zeta_along, zeta_shifts,
};
use common::nevpt2_cubic::qd::body_probe::{along, tag};
use common::nevpt2_cubic::qd::multiplier as qd_multiplier;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::read_in;
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_water::Contraction;

/// The parts `casscf` returns, in its order, then `zeta_third`'s.
const NAMES: [&str; 8] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "zeta_hessian",
    "zeta_third",
];
/// `qd_unequal_third`'s rows the parts are: e_rho, orbital, ci and pairs,
/// of its seven terms, each value then its bar.
const ROWS: [usize; 4] = [1, 3, 4, 5];
const TERMS: usize = 7;
const COLUMNS: usize = 6;
/// `qd_unequal_multiplier`'s row: its g_cas share, the difference's own
/// error, and the row's length.
const CAS: (usize, usize, usize) = (3, 2, 11);
/// The response's residual τ, every column's (the one-root
/// `nevpt2_cubic_multiplier_z_device`'s).
const TAU: f64 = 1e-10;
/// What tells the Lagrangian's group from one with a term out at equal
/// weights, hartree/bohr³. The group's own miss is the committed k = 3
/// rows' rounding: `relaxed` less `root` at steps of 0.75 to 2 times
/// their 2⁻⁷ scatters about its even fit in h by up to 1.1e-6 a D(2⁻⁷),
/// 4/3 of it in R, against 1e-7 of `qd_equal_third`'s rows and 1e-10 from
/// run to run. The floor is 2.7 of that; the least term out is 9.6e-6.
const GROUP_FLOOR: f64 = 4e-6;
/// Check (a) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the fixtures, then each triple's sum"
)]
fn the_qd_casscf_side_is_the_whole_paths_at_unequal_weights_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let got = probe_at(&p, "qd_unequal", &[]);
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (k, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {k}: the plan's is not the point's, overlap {overlap}"
        );
    }
    let inverse_norm =
        Manifest::read("qd_unequal_responses").doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let multiplier_doc = Manifest::read("qd_unequal_multiplier").doc["record"].clone();
    let dirs = directions(&p);
    let mut past = Vec::new();
    for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(contraction);
        let (_, third) = read_in("qd_unequal_third", &format!("qd_unequal_third_{t}.npy"));
        let (_, multiplier) = read_in(
            "qd_unequal_multiplier",
            &format!("qd_unequal_multiplier_{t}.npy"),
        );
        let skeleton = |array: &str| {
            let (shape, v) = read_in(
                "qd_unequal_skeleton",
                &format!("qd_unequal_skeleton_{array}_{t}.npy"),
            );
            assert_eq!(shape[0], 5, "the skeleton set's columns");
            (shape[1], v)
        };
        let (rows, relaxed) = skeleton("relaxed");
        let (_, moved) = skeleton("relaxed_moved");
        // b^A's E_ρ, Z and pairs shares (`b_shares::PARTS`).
        let shares_bar = rows_bar("qd_unequal_b_shares", &p, k, 1..4);
        let mut counted = 0;
        let least_kept = match contraction {
            Contraction::Sc => None,
            Contraction::Pc => Reference::read_case("qd_unequal_", contraction).least_kept,
        };
        for (row, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| &dirs[i][..]);
            let parts: Vec<f64> = got.parts[k].iter().map(|part| along(part, d)).collect();
            let (k3, k3_bar) = (relaxed[row], relaxed[rows + row]);
            let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
            let (cas, difference_error) = (
                multiplier[row * CAS.2 + CAS.0],
                multiplier[row * CAS.2 + CAS.1],
            );
            let want = ROWS.iter().map(|&t| at(t, 0)).sum::<f64>() + cas;
            let analytic = k3 + parts.iter().sum::<f64>();
            let summands = (parts.iter().chain([&k3]))
                .chain(ROWS.iter().map(|&t| &third[(row * TERMS + t) * COLUMNS]))
                .fold(cas.abs(), |l, v| l.max(v.abs()));
            let s = inverse_norm * TAU * parts[5].abs().max(cas.abs());
            let kept = least_kept.map_or(0.0, |kept| f64::EPSILON / kept * summands);
            let rows_error = ROWS.iter().map(|&t| at(t, 1)).sum::<f64>();
            let abs_d = d.map(|v| v.iter().map(|x| x.abs()).collect::<Vec<f64>>());
            let koo_bar = along(&shares_bar, [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]]);
            let bar = 2.0 * (rows_error + difference_error) + k3_bar + koo_bar + s + kept;
            let miss = (analytic - want).abs();
            println!(
                "{contraction:?} {triple:?}: k3 {k3:+.8e} (its moved term {:+.3e}), {}; sum \
                 {analytic:+.10e} against {want:+.10e} (e_rho {:+.6e}, orbital {:+.6e}, ci \
                 {:+.6e}, pairs {:+.6e}, cas {cas:+.6e}); miss {miss:.3e}, {:.3} of the bar \
                 {bar:.3e} (rows {rows_error:.1e}, difference_error {difference_error:.1e}, k3 \
                 {k3_bar:.1e}, S {s:.1e}, kept {kept:.1e})",
                moved[row],
                (NAMES.iter().zip(&parts))
                    .map(|(name, v)| format!("{name} {v:+.6e}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                at(1, 0),
                at(3, 0),
                at(4, 0),
                at(5, 0),
                miss / bar
            );
            println!("{contraction:?} {triple:?}: the κ_oo rows' bar {koo_bar:.3e}");
            let seen = (["e_rho", "orbital", "ci", "pairs"].iter())
                .map(|term| third_seen(t, term, *triple))
                .chain(multiplier_doc[t]["visibility"][row][0].as_f64())
                .fold(f64::INFINITY, f64::min);
            if seen <= 1.0 {
                println!("{contraction:?} {triple:?}: visibility {seen:.1}, not counted");
                continue;
            }
            counted += 1;
            if miss > bar {
                past.push(format!(
                    "{contraction:?} {triple:?}: the CASSCF side {analytic:e} against {want:e}, \
                     off {miss:e}, past {bar:e}"
                ));
            }
        }
        assert!(counted > 0, "{contraction:?}: no triple is visible");
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}

/// Check (a) at equal weights (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_casscf_sides_zeta_hessian_is_the_pairs_multiplier_term_at_equal_weights_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let mut p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    assert!(
        rotating_pairs(&p.weights).all(|rotates| !rotates),
        "every pair is an equal one"
    );
    let got = probe_at(&p, "qd_equal", &[]);
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (k, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {k}: the plan's is not the point's, overlap {overlap}"
        );
    }
    // The reference's path along (κ_nr, c) alone.
    let w = &p.water;
    let orbital_pairs = Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the pairs");
    p.tangents.kappa = split(&p.tangents.kappa, &orbital_pairs, w.n_mo).0;
    let dirs = directions(&p);
    let seconds: HashMap<(usize, usize), Second> = (pairs().into_iter())
        .map(|(i, j)| {
            let begun = Instant::now();
            let second = qd_multiplier::second(&p, (&dirs[i], &dirs[j]), H);
            println!(
                "D_ab g along ({i}, {j}): {:.1} s",
                begun.elapsed().as_secs_f64()
            );
            ((i, j), second)
        })
        .collect();
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(contraction);
        let (_, zetax) = read_in(
            "qd_equal_responses",
            &format!("qd_equal_responses_zetax_{t}.npy"),
        );
        let shifts = zeta_shifts(&p, k);
        let along_d: Vec<Along> = (dirs.iter())
            .map(|d| shifted(zeta_along(&p, &zetax, d), 1.0, &combined(&shifts, d)))
            .collect();
        let mut counted = 0;
        for triple in TRIPLES {
            let [i, j, l] = triple;
            let term = [(i, j, l), (j, l, i), (i, l, j)]
                .iter()
                .map(|&(a, b, c)| second(a, b).term(&along_d[c].value(), Some(&along_d[c].bar())))
                .fold(Term::default(), |s, t| s.plus(&t));
            let (want, richardson) = term.richardson(2);
            let propagated = term.propagated.iter().sum::<f64>();
            let bar = 2.0 * (richardson - propagated) + propagated;
            let analytic = along(&got.parts[k][6], triple.map(|i| &dirs[i][..]));
            let (miss, visible) = ((analytic - want).abs(), want.abs() > bar);
            println!(
                "{contraction:?} {triple:?}: zeta_hessian {analytic:+.10e} against \
                 {want:+.10e} ± {bar:.3e} (ζ^C's {propagated:.1e}); miss {miss:.3e}, {:.3} of the \
                 bar{}",
                miss / bar,
                if visible {
                    ""
                } else {
                    "; within its bar, not counted"
                }
            );
            if visible {
                counted += 1;
                assert!(
                    miss <= bar,
                    "{contraction:?} {triple:?}: ζ's Hessian share {analytic:e} against \
                     {want:e}, off {miss:e}, past {bar:e}"
                );
            }
        }
        assert!(counted > 0, "{contraction:?}: no triple's term is visible");
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_casscf_side_is_the_whole_paths_at_equal_weights_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    equal_side(0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_casscf_side_is_the_whole_paths_at_equal_weights_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    equal_side(1);
}

/// Check (a) of the whole side and of the Lagrangian's group at equal
/// weights, with their controls (the module's doc), under
/// [`CONTRACTIONS`]' `k`.
#[allow(
    clippy::too_many_lines,
    reason = "the fixtures, then each triple's sum, its group and the controls"
)]
fn equal_side(k: usize) {
    let start = Instant::now();
    let mut p = Point::equal();
    assert!(
        rotating_pairs(&p.weights).all(|rotates| !rotates),
        "every pair is an equal one"
    );
    let got = probe_of(&p, "qd_equal", &[k], &[Bare::Lagrangian, Bare::Still]);
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (k, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {k}: the plan's is not the point's, overlap {overlap}"
        );
    }
    let inverse_norm =
        Manifest::read("qd_equal_responses").doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let multiplier_doc = Manifest::read("qd_equal_multiplier").doc["record"].clone();
    let dirs = directions(&p);
    let (m, n) = (p.water.n_mo, p.coordinates());
    let orbital_pairs = Pairs::new(m, p.water.n_core, p.water.n_act).expect("the pairs");
    let count = orbital_pairs.count();
    let kappa = split(&p.tangents.kappa, &orbital_pairs, m);
    let bars = [1..4, 2..4].map(|parts| rows_bar("qd_equal_b_shares", &p, k, parts));
    // D_ab g along (κ_nr, c) alone, the path `multiplier_z` takes.
    p.tangents.kappa = kappa.0.clone();
    let seconds: HashMap<(usize, usize), Second> = (pairs().into_iter())
        .map(|(i, j)| ((i, j), qd_multiplier::second(&p, (&dirs[i], &dirs[j]), H)))
        .collect();
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    println!("D_ab g: {:.1} s", start.elapsed().as_secs_f64());
    let mut past = Vec::new();
    let contraction = CONTRACTIONS[k];
    let t = tag(contraction);
    let (_, third) = read_in("qd_equal_third", &format!("qd_equal_third_{t}.npy"));
    let (_, multiplier) = read_in(
        "qd_equal_multiplier",
        &format!("qd_equal_multiplier_{t}.npy"),
    );
    let skeleton = |array: &str| {
        let (shape, v) = read_in(
            "qd_equal_skeleton",
            &format!("qd_equal_skeleton_{array}_{t}.npy"),
        );
        assert_eq!(shape[0], 5, "the skeleton set's columns");
        (shape[1], v)
    };
    let (rows, relaxed) = skeleton("relaxed");
    let (_, root) = skeleton("root");
    let least_kept = match contraction {
        Contraction::Sc => None,
        Contraction::Pc => Reference::read_case("qd_equal_", contraction).least_kept,
    };
    // E_ρ's κ_oo rows, at −X_ρ and b^A's E_ρ share alone.
    let shares = b_shares::read("qd_equal_b_shares", contraction);
    let rho_share: Vec<f64> = (0..n * count)
        .map(|e| shares.value[1][(e % count) * n + e / count])
        .collect();
    let minus: Vec<f64> = x_rho(&got.focks, &p.qd[k].w).iter().map(|v| -v).collect();
    let zero = vec![0.0; n * count];
    let rho_rows = cas_parts::rows(
        &orbital_pairs,
        m,
        &minus,
        (&kappa.0, &kappa.1),
        (&rho_share, &zero),
    );
    // The CI chart's rows along each direction.
    let (extents, columns, z) = chart_inputs(&p, k);
    let chart = cas_parts::chart_multipliers(extents, &columns, &z, &p.weights);
    let chart_d: Vec<Along> = (dirs.iter())
        .map(|d| {
            let mut z_o = combined(&chart, d);
            let z_c = z_o.split_off(count);
            let zeros = |v: &[f64]| vec![0.0; v.len()];
            Along {
                bar: [zeros(&z_o), zeros(&z_c), zeros(&p.h_mo)],
                zc: zeros(&p.h_mo),
                z_o,
                z_c,
            }
        })
        .collect();
    let whole = &got.parts[k];
    let [lagrangian, still] = &got.bare[k][..] else {
        panic!("the two bare calls");
    };
    let (mut counted, mut control_least) = (0, f64::INFINITY);
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|i| &dirs[i][..]);
        let abs_d = triple.map(|i| dirs[i].iter().map(|v| v.abs()).collect::<Vec<f64>>());
        let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
        let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
        let parts: Vec<f64> = whole.iter().map(|part| along(part, d)).collect();
        let bare: Vec<f64> = lagrangian.iter().map(|part| along(part, d)).collect();
        let (k3, k3_bar) = (relaxed[row], relaxed[rows + row]);
        let (r3, r3_bar) = (root[row], root[rows + row]);
        let (difference_error, cas) = (
            multiplier[row * CAS.2 + CAS.1],
            multiplier[row * CAS.2 + CAS.0],
        );
        println!(
            "{contraction:?} {triple:?}: k3 {k3:+.6e}, root k3 {r3:+.6e}, {}",
            (NAMES.iter().zip(&parts))
                .map(|(name, v)| format!("{name} {v:+.6e}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let rounding = |summands: &[f64]| {
            let largest = summands.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            least_kept.map_or(0.0, |kept| f64::EPSILON / kept * largest)
        };
        // The Lagrangian's group.
        let koo = bare[4] - along(&rho_rows, d);
        let rest = [3, 4, 5];
        let want: f64 = rest.iter().map(|&t| at(t, 0)).sum();
        let group = bare[3] + koo + bare[5] + bare[6] + parts[7] + (k3 - r3);
        let bar = 2.0 * rest.iter().map(|&t| at(t, 1)).sum::<f64>()
            + k3_bar
            + r3_bar
            + along(&bars[1], abs_d)
            + rounding(&[bare[3], koo, bare[5], bare[6], parts[7], k3, r3, want]);
        let still_group = group - bare[3] + along(&still[3], d);
        let [i, j, l] = *triple;
        let (rows_term, _) = [(i, j, l), (j, l, i), (i, l, j)]
            .iter()
            .map(|&(a, b, c)| second(a, b).term(&chart_d[c].value(), None))
            .fold(Term::default(), |s, t| s.plus(&t))
            .richardson(2);
        let neither = still_group - bare[6] - rows_term;
        let unshifted = group - bare[6] - rows_term;
        println!(
            "{contraction:?} {triple:?}: the Lagrangian's group against {want:+.10e} \
             (orbital {:+.4e}, ci {:+.4e}, pairs {:+.4e}), bar {bar:.3e}: off {:+.3e}; with \
             no equal pair's θ in z_terms {:+.3e}; without the chart's terms {:+.3e}; with \
             neither {:+.3e} \
             (chart rows {rows_term:+.4e}, ζ shift {:+.4e})",
            at(3, 0),
            at(4, 0),
            at(5, 0),
            group - want,
            still_group - want,
            unshifted - want,
            neither - want,
            bare[6]
        );
        println!(
            "{contraction:?} {triple:?}: the group's parts: z_terms {:+.6e} (still {:+.6e}), \
             κ_oo rows {koo:+.6e}, multiplier_z {:+.6e}, zeta_hessian {:+.6e}, zeta_third \
             {:+.6e}, k3 {:+.6e}",
            bare[3],
            along(&still[3], d),
            bare[5],
            bare[6],
            parts[7],
            k3 - r3
        );
        // The whole side.
        let side = k3 + parts.iter().sum::<f64>();
        let side_want = want + at(1, 0) + cas;
        let side_bar = 2.0 * (ROWS.iter().map(|&t| at(t, 1)).sum::<f64>() + difference_error)
            + k3_bar
            + along(&bars[0], abs_d)
            + inverse_norm * TAU * (parts[5] + parts[6]).abs().max(cas.abs())
            + rounding(&[&parts[..], &[k3, at(1, 0), want, cas]].concat());
        let miss = (side - side_want).abs();
        let control = (side - parts[7] - (parts[6] - bare[6]) - side_want).abs();
        let seen = (["e_rho", "orbital", "ci", "pairs"].iter())
            .map(|term| seen_in("qd_equal_third", t, term, *triple))
            .chain(multiplier_doc[t]["visibility"][row][1].as_f64())
            .fold(f64::INFINITY, f64::min);
        println!(
            "{contraction:?} {triple:?}: the side {side:+.10e} against {side_want:+.10e}, off \
             {:+.3e}, {:.3} of the bar {side_bar:.3e}; without ζ's shares {control:.3e}, \
             {:.1} of the bar; visibility {seen:.1}",
            side - side_want,
            miss / side_bar,
            control / side_bar
        );
        if seen <= 1.0 {
            println!("{contraction:?} {triple:?}: within a row's error, not counted");
            continue;
        }
        counted += 1;
        control_least = control_least.min(control / side_bar);
        if control <= side_bar || control <= 10.0 * miss {
            past.push(format!(
                "{contraction:?} {triple:?}: without ζ's shares the side misses by only \
                 {control:e}, its bar {side_bar:e} and own miss {miss:e}"
            ));
        }
        let own = (group - want).abs();
        if own > GROUP_FLOOR {
            past.push(format!(
                "{contraction:?} {triple:?}: the Lagrangian's group off {own:e}, past the floor \
                 {GROUP_FLOOR:e} its controls are told from it by"
            ));
        }
        for (what, left) in [
            ("no equal pair's θ in z_terms", still_group),
            ("none of the chart's terms", unshifted),
            ("neither", neither),
        ] {
            let out = (left - want).abs();
            println!(
                "{contraction:?} {triple:?}: with {what} {:.1} floors, its own miss {:.2}",
                out / GROUP_FLOOR,
                own / GROUP_FLOOR
            );
            if out <= GROUP_FLOOR {
                past.push(format!(
                    "{contraction:?} {triple:?}: with {what} the group misses by only {out:e}, \
                     within the floor {GROUP_FLOOR:e}"
                ));
            }
        }
        for (what, miss, bar) in [
            ("the side", miss, side_bar),
            ("the Lagrangian's group", own, bar),
        ] {
            if miss > bar {
                past.push(format!(
                    "{contraction:?} {triple:?}: {what} off {miss:e}, past {bar:e}"
                ));
            }
        }
    }
    println!("{contraction:?}: without ζ's shares at least {control_least:.1} times the bar");
    if counted == 0 {
        past.push(format!("{contraction:?}: no triple is visible"));
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
