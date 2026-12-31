//! `fb_mrpt::nevpt2::cubic::qd_body::casscf` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third order",
//! "One root, assembled", "The bars"), SC and PC, at the harness's
//! equal-weight QD point (`qd::point::Point::equal`), every pair an equal
//! one, along the straight set's seeded `TRIPLES`, full directions: the
//! skew H₂CO is C₁. One plan runs both contractions
//! (`qd::body_casscf`'s probe), each at (λ^C, ζ^C) and at (0, ζ^C − s), s
//! `cas_parts::zeta_shifts`, which `casscf` adds to the ζ^C it is given.
//! Its parts are affine in (λ^C, ζ^C), so the two give the call at zero:
//! `z_terms` takes neither, `koo_rows` is `cas_parts::rows` at b^A's
//! shares alone, `multiplier_z` the second call's, and `zeta_hessian` at s
//! the first's less the second's.
//!
//! **ζ's Hessian share**: `zeta_hessian` against the harness's multiplier
//! term at λ^C zero but its pairs' rows ζ^C + s: `qd::second`'s committed
//! D_ab g by `Second::term` over the triple's three pairings, κ_oo out of
//! the path: the side's ζ is unturned, so its share is along (κ_nr, c)
//! alone, and the κ_oo products of T are `koo_rows`' through G. The bar:
//! twice the term's Richardson bar, plus ζ^C's bars through |R_ab g|.
//! **The multiplier term**: ζ^C − s's share, `zeta_hessian` and what it
//! moves of `koo_rows`, against that term along the whole path, at the
//! same bar; and all λ^C and ζ^C move against
//! `qd_equal_multiplier_<sc|pc>`'s `cas`, at twice its difference error
//! plus b^A's shares' bars (`qd::rows_bar`), S = ‖A⁻¹‖ τ of the larger
//! side and under PC ε / kept of it. Both sides take the committed λ^C and
//! ζ^C, so their own bars cancel.
//!
//! **The whole side**: the parts with `zeta_third` and the relaxed
//! functional's k = 3 (`qd_equal_skeleton`), against `qd_equal_third`'s
//! e_rho, orbital, ci and pairs rows and `cas`, at the parts file's whole
//! side's bar, S of `multiplier_z` and `zeta_hessian` together. **The
//! Lagrangian's group**: the side at λ^C and ζ^C zero less E_ρ's parts,
//! κ_oo rows and k = 3, against the orbital, ci and pairs rows, at the
//! parts file's third group's bar. **The controls**: the side less ζ's
//! shares misses past the bar and by ten times its own miss; and the group
//! with `z_terms` at a zero equal pair's θ^x, without the CI chart's
//! multipliers (`zeta_shifts`' part and `chart_multipliers`' term), and
//! with neither, each a term under the bar, is told from the whole at
//! [`GROUP_FLOOR`]: the group within it and each of the three past it.
//!
//! A triple with a term or a compared row within its own error is printed
//! and not counted, and each check counts one at least.
//!
//! Slow: the point's plan and this one, once for SC and PC.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;
use std::time::Instant;

use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::multiplier::{Along, Second, Term};
use common::nevpt2_cubic::qd::body_casscf::{
    Bare, chart_inputs, combined, probe_at, seen_in, shifted, x_rho, zeta_along, zeta_shifts,
};
use common::nevpt2_cubic::qd::body_probe::{along, tag};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::qd::{b_shares, second as qd_second};
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_water::Contraction;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::cubic::cas_parts;

use crate::common;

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
/// `qd_equal_third`'s rows the parts are: e_rho, orbital, ci and pairs,
/// of its seven terms, each value then its bar.
const ROWS: [usize; 4] = [1, 3, 4, 5];
const TERMS: usize = 7;
const COLUMNS: usize = 6;
/// `qd_equal_multiplier`'s row: its g_cas share, the difference's own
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
/// `casscf`'s `koo_rows`, `multiplier_z` and `zeta_hessian`.
const KOO: usize = 4;
const MZ: usize = 5;
const ZETA: usize = 6;

/// What [`multiplier_term`] reads at one contraction.
struct TermInputs<'a> {
    contraction: Contraction,
    /// The triples' directions.
    dirs: &'a [Vec<f64>],
    /// The parts at (λ^C, ζ^C) and at (0, ζ^C − s).
    whole: &'a [Vec<f64>; 8],
    zeta: &'a [Vec<f64>; 8],
    /// `cas_parts::rows` at b^A's shares alone.
    alone: &'a [f64],
    /// D_ab g along the whole path, and ζ^C − s along each direction.
    seconds: &'a HashMap<(usize, usize), Second>,
    along_d: Vec<Along>,
    /// `qd_equal_multiplier`'s rows, and each one's visibility.
    multiplier: &'a [f64],
    visibility: &'a serde_json::Value,
    /// b^A's shares' bars through the rows, ‖A⁻¹‖ and PC's least kept.
    shares_bar: &'a [f64],
    inverse_norm: f64,
    least_kept: Option<f64>,
}

/// The multiplier term's two checks (the module's doc) along every triple:
/// what is past its bar.
fn multiplier_term(of: &TermInputs<'_>) -> Vec<String> {
    let (contraction, dirs) = (of.contraction, of.dirs);
    let mut past = Vec::new();
    let (mut counted, mut whole_counted) = (0, 0);
    for (row, triple) in TRIPLES.iter().enumerate() {
        let at = format!("{contraction:?} {triple:?}");
        let d = triple.map(|i| &dirs[i][..]);
        let abs_d = triple.map(|i| dirs[i].iter().map(|v| v.abs()).collect::<Vec<f64>>());
        let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
        let koo_alone = along(of.alone, d);
        // ζ^C's share against the whole path's.
        let at_zeta = along(&of.zeta[ZETA], d);
        let (koo_zeta, zeta) = (
            along(&of.zeta[KOO], d) - koo_alone,
            2.0 * at_zeta - along(&of.whole[ZETA], d),
        );
        let [i, j, l] = *triple;
        let term = [(i, j, l), (j, l, i), (i, l, j)]
            .iter()
            .map(|&(a, b, c)| {
                let l = &of.along_d[c];
                of.seconds[&(a.min(b), a.max(b))].term(&l.value(), Some(&l.bar()))
            })
            .fold(Term::default(), |s, t| s.plus(&t));
        let (want, richardson) = term.richardson(2);
        let propagated = term.propagated.iter().sum::<f64>();
        let bar = 2.0 * (richardson - propagated) + propagated;
        let analytic = koo_zeta + zeta;
        let (miss, visible) = ((analytic - want).abs(), want.abs() > bar);
        println!(
            "{at}: ζ^C's share {analytic:+.10e} (κ_oo rows \
             {koo_zeta:+.6e}, zeta_hessian {zeta:+.6e}) against {want:+.10e} ± {bar:.3e}; miss \
             {miss:.3e}, {:.3} of the bar{}",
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
                    "{at}: ζ^C's share {analytic:e} against {want:e}, off \
                     {miss:e}, past {bar:e}"
                ));
            }
        }
        // The whole term.
        let (koo, mz) = (
            along(&of.whole[KOO], d) - koo_alone,
            along(&of.whole[MZ], d) - along(&of.zeta[MZ], d),
        );
        let analytic = koo + mz + at_zeta;
        let (cas, difference) = (
            of.multiplier[row * CAS.2 + CAS.0],
            of.multiplier[row * CAS.2 + CAS.1],
        );
        let larger = analytic.abs().max(cas.abs());
        let kept = (of.least_kept).map_or(0.0, |kept| f64::EPSILON / kept * larger);
        let bar =
            2.0 * difference + along(of.shares_bar, abs_d) + of.inverse_norm * TAU * larger + kept;
        let (miss, seen) = (
            (analytic - cas).abs(),
            of.visibility[row][1].as_f64().unwrap_or(0.0),
        );
        println!(
            "{at}: the whole term {analytic:+.10e} (κ_oo rows {koo:+.6e}, \
             multiplier_z {mz:+.6e}) against cas {cas:+.10e}, off {:+.3e}, {:.3} of the bar \
             {bar:.3e}; visibility {seen:.1}",
            analytic - cas,
            miss / bar
        );
        if seen <= 1.0 {
            println!("{at}: within its difference error, not counted");
            continue;
        }
        whole_counted += 1;
        if miss > bar {
            past.push(format!(
                "{at}: the whole term {analytic:e} against {cas:e}, off \
                 {miss:e}, past {bar:e}"
            ));
        }
    }
    if whole_counted == 0 {
        past.push(format!(
            "{contraction:?}: no triple's whole term is visible"
        ));
    }
    if counted == 0 {
        past.push(format!("{contraction:?}: no triple's ζ^C share is visible"));
    }
    past
}

/// Check (a) of ζ's Hessian share, of the multiplier term, of the whole
/// side and of the Lagrangian's group, with their controls (the module's
/// doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the fixtures, then each triple's share, sum, group and controls"
)]
fn the_qd_casscf_side_is_the_whole_paths_at_equal_weights_sc_and_pc() {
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
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    // D_ab g along the whole path and along (κ_nr, c) alone, the path
    // `multiplier_z` takes, ahead of the probe, so that a stale set fails
    // first.
    let [whole_path, seconds] = qd_second::read(&mut p);
    let got = probe_at(&p, "qd_equal", &[Bare::Zeta, Bare::Still]);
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
    let bars =
        [0, 1].map(|k| [1..4, 2..4].map(|parts| rows_bar("qd_equal_b_shares", &p, k, parts)));
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    let mut past = Vec::new();
    for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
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
        // The side's κ_oo rows at λ^C and ζ^C zero.
        let summed: Vec<f64> = (0..n * count)
            .map(|e| {
                (1..4)
                    .map(|q| shares.value[q][(e % count) * n + e / count])
                    .sum()
            })
            .collect();
        let alone = cas_parts::rows(
            &orbital_pairs,
            m,
            &p.qd[k].x,
            (&kappa.0, &kappa.1),
            (&summed, &zero),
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
        // ζ^C along each direction, with the chart's shift of it.
        let (_, zetax) = read_in(
            "qd_equal_responses",
            &format!("qd_equal_responses_zetax_{t}.npy"),
        );
        let shifts = zeta_shifts(&p, k);
        let along_d: Vec<Along> = (dirs.iter())
            .map(|d| shifted(zeta_along(&p, &zetax, d), 1.0, &combined(&shifts, d)))
            .collect();
        let whole = &got.parts[k];
        let [zeta_alone, still] = &got.bare[k][..] else {
            panic!("the two bare calls");
        };
        past.extend(multiplier_term(&TermInputs {
            contraction,
            dirs: &dirs,
            whole,
            zeta: zeta_alone,
            alone: &alone,
            seconds: &whole_path,
            along_d: (dirs.iter())
                .map(|d| shifted(zeta_along(&p, &zetax, d), -1.0, &combined(&shifts, d)))
                .collect(),
            multiplier: &multiplier,
            visibility: &multiplier_doc[t]["visibility"],
            shares_bar: &bars[k][0],
            inverse_norm,
            least_kept,
        }));
        let (mut counted, mut control_least) = (0, f64::INFINITY);
        let mut zeta_counted = 0;
        for (row, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| &dirs[i][..]);
            let abs_d = triple.map(|i| dirs[i].iter().map(|v| v.abs()).collect::<Vec<f64>>());
            let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
            let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
            let parts: Vec<f64> = whole.iter().map(|part| along(part, d)).collect();
            // The call at λ^C and ζ^C zero, from the two (the module's doc).
            let koo_bare = along(&alone, d);
            let mz_bare = along(&zeta_alone[MZ], d);
            let zeta_of_c = along(&zeta_alone[ZETA], d);
            let shift = parts[ZETA] - zeta_of_c;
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
            // ζ's Hessian share.
            let [i, j, l] = *triple;
            let term = [(i, j, l), (j, l, i), (i, l, j)]
                .iter()
                .map(|&(a, b, c)| second(a, b).term(&along_d[c].value(), Some(&along_d[c].bar())))
                .fold(Term::default(), |s, t| s.plus(&t));
            let (zeta_want, richardson) = term.richardson(2);
            let propagated = term.propagated.iter().sum::<f64>();
            let zeta_bar = 2.0 * (richardson - propagated) + propagated;
            let (zeta_miss, visible) = ((parts[6] - zeta_want).abs(), zeta_want.abs() > zeta_bar);
            println!(
                "{contraction:?} {triple:?}: zeta_hessian {:+.10e} against {zeta_want:+.10e} ± \
                 {zeta_bar:.3e} (ζ^C's {propagated:.1e}); miss {zeta_miss:.3e}, {:.3} of the \
                 bar{}",
                parts[6],
                zeta_miss / zeta_bar,
                if visible {
                    ""
                } else {
                    "; within its bar, not counted"
                }
            );
            if visible {
                zeta_counted += 1;
                // A NaN miss is past it too, as the bare assertion had it.
                if zeta_miss > zeta_bar || zeta_miss.is_nan() {
                    past.push(format!(
                        "{contraction:?} {triple:?}: ζ's Hessian share {:e} against \
                         {zeta_want:e}, off {zeta_miss:e}, past {zeta_bar:e}",
                        parts[6]
                    ));
                }
            }
            let rounding = |summands: &[f64]| {
                let largest = summands.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
                least_kept.map_or(0.0, |kept| f64::EPSILON / kept * largest)
            };
            // The Lagrangian's group.
            let koo = koo_bare - along(&rho_rows, d);
            let rest = [3, 4, 5];
            let want: f64 = rest.iter().map(|&t| at(t, 0)).sum();
            let group = parts[3] + koo + mz_bare + shift + parts[7] + (k3 - r3);
            let bar = 2.0 * rest.iter().map(|&t| at(t, 1)).sum::<f64>()
                + k3_bar
                + r3_bar
                + along(&bars[k][1], abs_d)
                + rounding(&[parts[3], koo, mz_bare, shift, parts[7], k3, r3, want]);
            let still_group = group - parts[3] + along(&still[3], d);
            let (rows_term, _) = [(i, j, l), (j, l, i), (i, l, j)]
                .iter()
                .map(|&(a, b, c)| second(a, b).term(&chart_d[c].value(), None))
                .fold(Term::default(), |s, t| s.plus(&t))
                .richardson(2);
            let neither = still_group - shift - rows_term;
            let unshifted = group - shift - rows_term;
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
                shift
            );
            println!(
                "{contraction:?} {triple:?}: the group's parts: z_terms {:+.6e} (still {:+.6e}), \
                 κ_oo rows {koo:+.6e}, multiplier_z {:+.6e}, zeta_hessian {:+.6e}, zeta_third \
                 {:+.6e}, k3 {:+.6e}",
                parts[3],
                along(&still[3], d),
                mz_bare,
                shift,
                parts[7],
                k3 - r3
            );
            // The whole side.
            let side = k3 + parts.iter().sum::<f64>();
            let side_want = want + at(1, 0) + cas;
            let side_bar = 2.0 * (ROWS.iter().map(|&t| at(t, 1)).sum::<f64>() + difference_error)
                + k3_bar
                + along(&bars[k][0], abs_d)
                + inverse_norm * TAU * (parts[5] + parts[6]).abs().max(cas.abs())
                + rounding(&[&parts[..], &[k3, at(1, 0), want, cas]].concat());
            let miss = (side - side_want).abs();
            let control = (side - parts[7] - zeta_of_c - side_want).abs();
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
        if zeta_counted == 0 {
            past.push(format!("{contraction:?}: no triple's term is visible"));
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
