//! `fb_mrpt::nevpt2::cubic::cas_parts::groups` (tier 4;
//! `docs/nevpt2_cubic.md`, "One root, assembled", "The κ_oo rows at third
//! order"), SC and PC, at the harness's one-root point, in one plan there.
//! One case holds the three checks, over one point and one `groups` probe
//! a contraction; each prints its every row, and they are asserted in the
//! order below once the last has printed.
//!
//! **Check (a)**: at the committed CP columns (`responses`) and the
//! Lagrangian's (Z, z), `cas` plus `z_terms`, symmetrized and contracted
//! along the straight set's triples, plus the skeleton set's k = 3 at the
//! relaxed density (`k3_relaxed_<scheme>.npy`, E_cas's share `k3_root` and
//! Z's `k3_relaxed − k3_root`), against the `third_nr` set's e_cas,
//! orbital and ci rows (`third_nr_<scheme>.npy`), within twice the sum of
//! the rows' recorded bars and the k = 3 array's, contracted. Both sides
//! are along (κ_nr, c), the multipliers' terms in the global form.
//!
//! **The frame check**: `multiplier_z` at ½ λ_M^C
//! (`cas_parts::frame_multipliers` at the tangents' κ_nr^C, the
//! Lagrangian's Z and the root), contracted along the same triples,
//! against `third_nr_own` less `third_nr`'s orbital and ci rows, Ψ^nr's
//! own frame less the global form at the same evaluations, within twice
//! the sum of both arrays' bars.
//!
//! **The whole sum** (eq. koo3 with eq. frame): the k = 3 array, `cas`,
//! `z_terms`, `multiplier_z` at λ̃^C = λ^C + `frame_multipliers` at
//! κ_oo^C + ½ κ_nr^C, and `cas_parts::rows` (eq. wsh's W^A from b^A's
//! E_cas and Z shares, `b_shares_<scheme>.npy`, and the operator's
//! orbital rows at λ^C, X_N the Lagrangian's),
//! λ^C the committed (Z, z)^C (`responses_zx_<scheme>.npy`), against
//! the whole path's: `third_<scheme>.npy`'s e_cas, orbital and ci rows
//! plus `multiplier_<scheme>.npy`'s g_cas share, within twice the sum of
//! the arrays' bars, the k = 3 array's contracted.
//!
//! Slow: `nevpt2_cubic_third_nr_device`'s fast case is the harness's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::nevpt2_cubic;
use common::nevpt2_cubic::assembly::cas_probe::probe_at;
use common::nevpt2_cubic::assembly::{split, z_probe as multiplier_z};
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::read;
use common::nevpt2_cubic::straight::{TRIPLES, directions};
use common::nevpt2_cubic::third::{THIRD, THIRD_NR, THIRD_NR_OWN, rows};
use common::nevpt2_water::Contraction;
use fb_ci::strings::StringSet;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::cubic::cas_parts;

use crate::common;

/// `third_nr`'s rows the parts are: e_cas, orbital and ci, of its six
/// terms, each value then its bar.
const ROWS: [usize; 3] = [1, 3, 4];
const TERMS: usize = 6;
const COLUMNS: usize = 6;

/// `t` `n³` at `(A n + B) n + C` along (a, b, c), averaged over the six
/// orderings: the symmetrized tensor's.
fn along(t: &[f64], [a, b, c]: [&[f64]; 3]) -> f64 {
    let n = a.len();
    let once = |[a, b, c]: [&[f64]; 3]| -> f64 {
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    sum += t[(i * n + j) * n + k] * a[i] * b[j] * c[k];
                }
            }
        }
        sum
    };
    [
        [a, b, c],
        [a, c, b],
        [b, a, c],
        [b, c, a],
        [c, a, b],
        [c, b, a],
    ]
    .map(once)
    .iter()
    .sum::<f64>()
        / 6.0
}

/// The skeleton set's k = 3 at the relaxed density, `[5][n³]`: the value,
/// then its bar.
fn k3_relaxed(p: &Point, tag: &str) -> Vec<f64> {
    let n = p.coordinates();
    let mut k3 = vec![0.0; 5 * n.pow(3)];
    fb_io::npy::read_npy_c_into(
        &nevpt2_cubic::path(&format!("k3_relaxed_{tag}.npy")),
        &[5, n, n, n],
        &mut k3,
    )
    .expect("the skeleton set's k3_relaxed");
    k3
}

/// Check (a)'s rows (the module's doc), printed; the triples past their bar.
fn nr_third_misses(p: &Point, k3: &[f64], parts: &[Vec<f64>; 2]) -> Vec<String> {
    let contraction = p.contraction;
    let n3 = p.coordinates().pow(3);
    let (k3_value, k3_bar) = (&k3[..n3], &k3[n3..2 * n3]);
    let fd = rows(&THIRD_NR, contraction);
    let dirs = directions(p);
    let mut misses = Vec::new();
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|k| &dirs[k][..]);
        let abs = d.map(|v| v.iter().map(|x| x.abs()).collect::<Vec<f64>>());
        let [cas, z_terms] = [0, 1].map(|k| along(&parts[k], d));
        let k3 = along(k3_value, d);
        let k3_error = along(k3_bar, [&abs[0][..], &abs[1][..], &abs[2][..]]);
        let at = |term: usize, column: usize| fd[(row * TERMS + term) * COLUMNS + column];
        let want: f64 = ROWS.iter().map(|&t| at(t, 0)).sum();
        let bar = 2.0 * (ROWS.iter().map(|&t| at(t, 1)).sum::<f64>() + k3_error);
        let analytic = k3 + cas + z_terms;
        let miss = (analytic - want).abs();
        println!(
            "{contraction:?} {triple:?}: k3 {k3:+.10e} ± {k3_error:.1e}, cas {cas:+.10e}, \
             z_terms {z_terms:+.10e}; sum {analytic:+.10e} against third_nr's {want:+.10e} \
             (e_cas {:+.6e}, orbital {:+.6e}, ci {:+.6e}); miss {miss:.3e}, {:.3} of the \
             bar {bar:.3e}",
            at(1, 0),
            at(3, 0),
            at(4, 0),
            miss / bar
        );
        // A NaN miss is past its bar.
        if miss.partial_cmp(&bar).is_none_or(std::cmp::Ordering::is_gt) {
            misses.push(format!(
                "{contraction:?} {triple:?}: k3 + cas + z_terms {analytic:e} against third_nr's \
                 {want:e}, off {miss:e}, past {bar:e}"
            ));
        }
    }
    misses
}

/// The frame check's rows (the module's doc), `frame` `multiplier_z`'s
/// tensor at ½ λ_M, printed; the triples past their bar.
fn frame_misses(p: &Point, frame: &[f64]) -> Vec<String> {
    let contraction = p.contraction;
    let (own, global) = (
        rows(&THIRD_NR_OWN, contraction),
        rows(&THIRD_NR, contraction),
    );
    let dirs = directions(p);
    let mut misses = Vec::new();
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|k| &dirs[k][..]);
        let frame = along(frame, d);
        let at = |v: &[f64], term: usize, column: usize| v[(row * TERMS + term) * COLUMNS + column];
        let want: f64 = [3, 4]
            .iter()
            .map(|&t| at(&own, t, 0) - at(&global, t, 0))
            .sum();
        let bar = 2.0
            * [3, 4]
                .iter()
                .map(|&t| at(&own, t, 1) + at(&global, t, 1))
                .sum::<f64>();
        let miss = (frame - want).abs();
        println!(
            "{contraction:?} {triple:?}: multiplier_z at ½ λ_M {frame:+.10e} against own − \
             global {want:+.10e} (orbital {:+.6e}, ci {:+.3e}); miss {miss:.3e}, {:.3} of \
             the bar {bar:.3e}",
            at(&own, 3, 0) - at(&global, 3, 0),
            at(&own, 4, 0) - at(&global, 4, 0),
            miss / bar
        );
        if miss.partial_cmp(&bar).is_none_or(std::cmp::Ordering::is_gt) {
            misses.push(format!(
                "{contraction:?} {triple:?}: the frame term {frame:e} against own − global \
                 {want:e}, off {miss:e}, past {bar:e}"
            ));
        }
    }
    misses
}

/// The whole sum's rows (the module's doc), `parts` the tensors summed
/// (k = 3's value, `cas`, `z_terms`, `multiplier_z` at λ̃ and
/// `cas_parts::rows`) and `k3_bar` k = 3's, printed; the triples past
/// their bar.
fn whole_misses(p: &Point, tag: &str, parts: [&[f64]; 5], k3_bar: &[f64]) -> Vec<String> {
    let contraction = p.contraction;
    let third = rows(&THIRD, contraction);
    let (_, multiplier) = read(&format!("multiplier_{tag}.npy"));
    let dirs = directions(p);
    let mut misses = Vec::new();
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|k| &dirs[k][..]);
        let abs = d.map(|v| v.iter().map(|x| x.abs()).collect::<Vec<f64>>());
        let parts = parts.map(|t| along(t, d));
        let k3_error = along(k3_bar, [&abs[0][..], &abs[1][..], &abs[2][..]]);
        let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
        let (cas, cas_error) = (multiplier[row * 11 + 3], multiplier[row * 11 + 4]);
        let want = ROWS.iter().map(|&t| at(t, 0)).sum::<f64>() + cas;
        let bar = 2.0 * (ROWS.iter().map(|&t| at(t, 1)).sum::<f64>() + cas_error + k3_error);
        let analytic: f64 = parts.iter().sum();
        let miss = (analytic - want).abs();
        println!(
            "{contraction:?} {triple:?}: k3 {:+.8e}, cas {:+.8e}, z_terms {:+.8e}, \
             multiplier_z at λ̃ {:+.8e}, rows {:+.8e}; sum {analytic:+.10e} against \
             {want:+.10e} (the multiplier set's {cas:+.6e}); miss {miss:.3e}, {:.3} of \
             the bar {bar:.3e}",
            parts[0],
            parts[1],
            parts[2],
            parts[3],
            parts[4],
            miss / bar
        );
        if miss.partial_cmp(&bar).is_none_or(std::cmp::Ordering::is_gt) {
            misses.push(format!(
                "{contraction:?} {triple:?}: the whole sum {analytic:e} against {want:e}, off \
                 {miss:e}, past {bar:e}"
            ));
        }
    }
    misses
}

/// Eq. wsh's rows at `p`: W^A's covectors, b^A's E_cas and Z shares
/// (`b_shares_<tag>.npy`) and the operator's orbital rows at λ^A (`hats`,
/// `multiplier_z`'s Ĝ at the committed λ), through `cas_parts::rows`.
fn koo_rows(
    p: &Point,
    tag: &str,
    pairs: &Pairs,
    nr: &[f64],
    oo: &[f64],
    hats: &[Vec<f64>],
) -> Vec<f64> {
    let (m, n, count) = (p.water.n_mo, p.coordinates(), pairs.count());
    let (shape, shares) = read(&format!("b_shares_{tag}.npy"));
    let n_param = shape[1];
    assert_eq!(shape, [3, n_param, n], "b_shares_{tag}.npy's shape");
    let mut shares_cas_z = vec![0.0; n * count];
    let mut gamma = vec![0.0; n * count];
    for c in 0..n {
        for q in 0..m {
            for pp in q + 1..m {
                if let Some(at) = pairs.position(pp, q) {
                    shares_cas_z[c * count + at] =
                        shares[(n_param + at) * n + c] + shares[(2 * n_param + at) * n + c];
                    gamma[c * count + at] = hats[c][pp + m * q];
                }
            }
        }
    }
    cas_parts::rows(
        pairs,
        m,
        &p.multipliers.x,
        (nr, oo),
        (&shares_cas_z, &gamma),
    )
}

/// Check (a), the frame check and the whole sum (the module's doc), SC
/// and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn cas_parts_are_the_nr_paths_third_the_frame_and_the_whole_paths_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let w = &p.water;
        let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
        let pairs = Pairs::new(m, nc, a).expect("the pairs");
        let (n, size) = (p.coordinates(), pairs.count() + p.root.len());
        let sets = (
            StringSet::new(a, w.electrons.0).expect("the α strings"),
            StringSet::new(a, w.electrons.1).expect("the β strings"),
        );
        let (nr, oo) = split(&p.tangents.kappa, &pairs, m);
        let turn = |kappa: &[f64]| {
            cas_parts::frame_multipliers(
                &pairs,
                (m, nc, a),
                kappa,
                &p.multipliers.z_o,
                (&p.root, &[1.0], (&sets.0, &sets.1)),
            )
        };
        // The frame check's ½ λ_M, and the whole sum's λ and λ̃.
        let frame: Vec<f64> = turn(&nr).iter().map(|v| 0.5 * v).collect();
        let (_, zx) = read(&format!("responses_zx_{tag}.npy"));
        let lambda = &zx[..n * size];
        let half: Vec<f64> = (oo.iter().zip(&nr)).map(|(o, r)| o + 0.5 * r).collect();
        let tilde: Vec<f64> = (lambda.iter().zip(turn(&half)))
            .map(|(l, t)| l + t)
            .collect();

        let groups = probe_at(p);
        let at_frame = multiplier_z::probe_at(p, &frame);
        let at_lambda = multiplier_z::probe_at(p, lambda);
        let at_tilde = multiplier_z::probe_at(p, &tilde);
        let overlap: f64 = (groups.root.iter().zip(&p.root)).map(|(u, v)| u * v).sum();
        println!(
            "{contraction:?}: the point and the probes, {:.1} s; the roots' overlap {overlap}",
            start.elapsed().as_secs_f64()
        );

        let k3 = k3_relaxed(p, tag);
        let n3 = n.pow(3);
        let koo = koo_rows(p, tag, &pairs, &nr, &oo, &at_lambda.hats);
        println!("{contraction:?}: check (a)");
        let nr_third = nr_third_misses(p, &k3, &groups.parts);
        println!("{contraction:?}: the frame check");
        let frame = frame_misses(p, &at_frame.a);
        println!("{contraction:?}: the whole sum");
        let [cas, z_terms] = &groups.parts;
        let whole = whole_misses(
            p,
            tag,
            [&k3[..n3], cas, z_terms, &at_tilde.a, &koo],
            &k3[n3..2 * n3],
        );
        println!(
            "{contraction:?}: done in {:.1} s",
            start.elapsed().as_secs_f64()
        );

        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "{contraction:?}: the plan's root is not the point's, overlap {overlap}"
        );
        assert!(
            nr_third.is_empty(),
            "check (a), k3 + cas + z_terms against third_nr's rows:\n{}",
            nr_third.join("\n")
        );
        assert!(
            frame.is_empty(),
            "the frame check, multiplier_z at ½ λ_M against own − global:\n{}",
            frame.join("\n")
        );
        assert!(
            whole.is_empty(),
            "the whole sum against the whole path's:\n{}",
            whole.join("\n")
        );
    }
}
