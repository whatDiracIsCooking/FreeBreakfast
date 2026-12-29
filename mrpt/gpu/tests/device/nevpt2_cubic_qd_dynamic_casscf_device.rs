//! `fb_mrpt::nevpt2::cubic::qd_dynamic::casscf` (tier 4;
//! `docs/nevpt2_cubic.md`, "Dynamic weights", "The bars"), SC, at the
//! harness's dynamic-weight QD point (`qd::point::Point::dynamic`).
//!
//! **Check (a)** along the straight set's seeded triples: the eight parts,
//! symmetrized and contracted along the triple, plus the library's k = 3,
//! `k3_averaged` at the mix v = ρ + W′ᵀ b and the Lagrangian's z, against
//! `qd_dynamic_third_sc`'s e_rho, orbital, ci, pairs and weights rows plus
//! `qd_dynamic_multiplier_sc`'s g_cas share (`cas`, the weights' constraint
//! in it). `qd_dynamic_skeleton_relaxed_sc` is no k = 3 here: it holds
//! μ·(ω − w(E)) whole, W″ and W‴ with it, which are `dynamic_third`'s; its
//! difference from the library's is printed. The bar is
//! `nevpt2_cubic_qd_body_casscf_device`'s over these sets, S at ‖J⁻ᵀ‖,
//! without the k = 3 row's. **The controls**, from the same call: the sum
//! without the cross terms and without `dynamic_third`, each past the bar
//! at a triple. Both terms are small here, 9e-3 and 2e-2 hartree/bohr³ at
//! the largest against bars of 4e-3 and more, so neither misses by ten
//! bars; the exact model of `test_nevpt2_cubic_dynamic_formula.py` is what
//! sees each a thousand bars off.
//!
//! **Inputs**: `qd::dynamic_side`'s
//! (`tests/common/nevpt2_cubic/qd/dynamic_side.rs`), the fixtures' own and
//! its runs'.
//!
//! **The phases**: the root paths' plan re-solves the CASSCF, whose c_r may
//! be −1 times the point's, z_r and Θ_sr odd in it. With a root planted at
//! the other phase the scalars and the k = 3 are the same.
//!
//! Slow: the point's plan, the root paths' and the probe's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;

use crate::common;
use common::nevpt2_cubic::qd::body_casscf::seen_in;
use common::nevpt2_cubic::qd::dynamic_side::{mix, scalars, side};
use common::nevpt2_cubic::qd::straight::directions;

use common::nevpt2_cubic::qd::b_shares;
use common::nevpt2_cubic::qd::body_probe::{self, along};
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::rows_bar::rows_bar_of;
use common::nevpt2_cubic::straight::TRIPLES;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_water::Contraction;

/// The eight parts, in `casscf`'s order.
const NAMES: [&str; 8] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "cross",
    "dynamic_third",
];
/// `qd_dynamic_third`'s rows the parts are, of its eight terms, each value
/// then its bar.
const ROWS: [(usize, &str); 5] = [
    (1, "e_rho"),
    (3, "orbital"),
    (4, "ci"),
    (5, "pairs"),
    (7, "weights"),
];
const TERMS: usize = 8;
const COLUMNS: usize = 6;
/// `qd_dynamic_multiplier`'s row: its g_cas share, the difference's own
/// error, and the row's length.
const CAS: (usize, usize, usize) = (3, 2, 11);
/// The response's residual τ, every column's.
const TAU: f64 = 1e-10;
/// What a control misses by, in bars.
const CONTROL: f64 = 1.0;
/// The planted phase's bar, relative: one CP solve against another, each
/// at a residual of 1e-10.
const PHASE: f64 = 1e-8;
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;
/// Check (a) and the controls (the module's doc), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the inputs, then each triple's sum and controls"
)]
fn the_qd_casscf_side_is_the_whole_paths_at_dynamic_weights_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let k = 0;
    assert_eq!(p.qd[k].contraction, Contraction::Sc, "SC is the first");
    let qd = &p.qd[k];
    let r = p.weights.len();
    let mix = mix(&p, k);
    let z = || [qd.z_o.clone(), qd.z_c.clone(), qd.theta.clone()];
    let seen = scalars(&p, z(), &mix, None);
    for root in 0..r {
        let other = scalars(&p, z(), &mix, Some(root));
        for (name, a, b) in [
            ("D_AB E_s", &seen.second, &other.second),
            ("D_AB a_r", &seen.a_second, &other.a_second),
            ("k = 3", &seen.third, &other.third),
        ] {
            let (off, largest) = (max_abs_diff(a, b), max_abs(a));
            println!("root {root} at the other phase: {name} {off:.1e} off, of {largest:.1e}");
            assert!(off <= PHASE * largest, "root {root}: {name} is {off:e} off");
        }
    }
    let side = side(&p, k, &seen);
    let calls = vec![side];
    let got = body_probe::run(&p, calls, Vec::new());
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / r;
    for (root, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {root}: the plan's is not the point's, overlap {overlap}"
        );
    }

    let inverse_norm =
        Manifest::read("qd_dynamic_responses").doc["record"]["operator"]["j_inverse_norm"]
            .as_f64()
            .expect("‖J⁻ᵀ‖");
    let multiplier_doc = Manifest::read("qd_dynamic_multiplier").doc["record"].clone();
    let (_, third) = read_in("qd_dynamic_third", "qd_dynamic_third_sc.npy");
    let (_, multiplier) = read_in("qd_dynamic_multiplier", "qd_dynamic_multiplier_sc.npy");
    let (shape, relaxed) = read_in("qd_dynamic_skeleton", "qd_dynamic_skeleton_relaxed_sc.npy");
    assert_eq!(shape[0], 5, "the skeleton set's columns");
    let shares = b_shares::read_parts::<5>("qd_dynamic_b_shares", Contraction::Sc);
    let shares_bar = rows_bar_of(&p, k, &shares.bar[1..]);
    let dirs = directions(&p);
    let (mut past, mut counted) = (Vec::new(), 0);
    let mut controls = [0.0_f64; 2];
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|i| &dirs[i][..]);
        let parts: Vec<f64> = (got.parts[0][..6].iter().chain(&got.dynamic[0]))
            .map(|part| along(part, d))
            .collect();
        let k3 = along(&seen.third, d);
        let k3_bar = FIT * k3.abs();
        let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
        let (cas, cas_error) = (
            multiplier[row * CAS.2 + CAS.0],
            multiplier[row * CAS.2 + CAS.1],
        );
        let want = ROWS.iter().map(|&(t, _)| at(t, 0)).sum::<f64>() + cas;
        let sum = k3 + parts.iter().sum::<f64>();
        let rows_error = ROWS.iter().map(|&(t, _)| at(t, 1)).sum::<f64>();
        let s = inverse_norm * TAU * parts[5].abs().max(cas.abs());
        let abs_d = d.map(|v| v.iter().map(|x| x.abs()).collect::<Vec<f64>>());
        let koo_bar = along(&shares_bar, [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]]);
        let bar = 2.0 * (rows_error + cas_error) + k3_bar + koo_bar + s;
        let miss = (sum - want).abs();
        println!(
            "SC {triple:?}: k3 {k3:+.8e} (the relaxed row less it {:+.4e}), {}; sum {sum:+.10e} against {want:+.10e} (cas \
             {cas:+.6e}); miss {miss:.3e}, {:.3} of the bar {bar:.3e} (rows {rows_error:.1e}, \
             cas {cas_error:.1e}, k3 {k3_bar:.1e}, κ_oo rows {koo_bar:.1e}, S {s:.1e})",
            relaxed[row] - k3,
            (NAMES.iter().zip(&parts))
                .map(|(name, v)| format!("{name} {v:+.6e}"))
                .collect::<Vec<_>>()
                .join(", "),
            miss / bar
        );
        let seen = (ROWS.iter())
            .map(|(_, term)| seen_in("qd_dynamic_third", "sc", term, *triple))
            .chain(multiplier_doc["sc"]["visibility"][row][0].as_f64())
            .fold(f64::INFINITY, f64::min);
        if seen <= 1.0 {
            println!("SC {triple:?}: visibility {seen:.1}, not counted");
            continue;
        }
        counted += 1;
        for (control, part) in controls.iter_mut().zip(&parts[6..]) {
            let without = (sum - part - want).abs() / bar;
            println!("SC {triple:?}: without it {without:.1} bars");
            *control = control.max(without);
        }
        if miss > bar {
            past.push(format!(
                "SC {triple:?}: the CASSCF side {sum:e} against {want:e}, off {miss:e}, past {bar:e}"
            ));
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(counted > 0, "no triple is visible");
    assert!(past.is_empty(), "past their bars: {past:#?}");
    for (name, control) in NAMES[6..].iter().zip(controls) {
        assert!(control > CONTROL, "without {name}: {control:.1} bars off");
    }
}
