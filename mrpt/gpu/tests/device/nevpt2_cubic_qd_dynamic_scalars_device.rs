//! `common::nevpt2_cubic::qd::scalars` (tier 4; `docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The bars"): the per-root path scalars the dynamic
//! weights' third derivative reads (`nevpt2::cubic::dynamic::Roots`) at the
//! QD point at dynamic weights, its set `qd_dynamic_scalars`, over
//! `qd_dynamic_point.json`.
//!
//! - **The first array** (`qd_dynamic_scalars_first.npy`, `[4 R, 3
//!   n_atom]` in C order, beside it `qd_dynamic_scalars_first_error_bar.npy`):
//!   along each Cartesian coordinate A, the inputs moved along (A, x^A) at
//!   the one parametrization (`qd::scalars::along`), the Richardson
//!   difference R(h) = (4 D(h) − D(2h)) / 3 of `D(k) = (f(+k) − f(−k)) /
//!   2k` at k = h, 2h, 4h of the rows [`ROWS`]' each root's: E_s, SC's and
//!   PC's a_r at their converged z, and w(E). These are D_A E_s, D_A a_r at
//!   the converged z (the product's D_A a_r less z^A·g_r, which needs the
//!   multiplier responses), and ẇ^A. The error bar is `|R(h) − R(2h)|` plus
//!   1.5 ε / h, ε a value's rounding ([`EPSILON`]).
//! - **The second array** (`qd_dynamic_scalars_second.npy`, `[3 R, 4]`, and
//!   its bar): the rows' first three blocks' D_ab along the straight set's
//!   direction pairs ([`PAIRS`] over `nevpt2_cubic_straight_device`'s
//!   `SEEDS`, full directions: the skew H₂CO is C₁), D_ab = (D²_{a+b} −
//!   D²_{a−b}) / 4 and D_aa = D²_a. D² is the Richardson second difference
//!   along the line u at k = h, 2h, 4h of `(f(+k) − 2 f(0) + f(−k)) / k²`.
//!   A line's bar is `|R(h) − R(2h)|` plus 6 ε / h²; a pair's is its
//!   lines' sum over 4.
//! - **The steps**: h = 2⁻¹⁰ bohr for both arrays ([`H_FIRST`],
//!   [`H_SECOND`]). Along coordinate 1, E is smooth but strongly quartic,
//!   its fourth difference at 2⁻⁹ 1.1e-7 Eh and its fifth 1.2e-9. At 2⁻⁸,
//!   D(k)'s h⁴ term turns it by 4h = 2⁻⁶, a ratio of −0.8. At 2⁻¹⁰ the
//!   fit D₀ + A k² + B k⁴ to the 2⁻⁹ grid gives a ratio of 3.8 and leaves R
//!   3e-11 from D₀. A value's rounding is ε = 1e-12, a bound. Two plans at
//!   one point agree within 6e-14, but at 2⁻¹⁰ along coordinate 8 E's
//!   ladder reads a ratio of 2.9 from differences of 2.4e-9 and 6.7e-9,
//!   which ε puts under its resolution. At 2⁻¹⁰ D's rounding is 1e-9 and
//!   D²'s 4e-6.
//! - **The ladder**: for every component above ten times its bar whose
//!   differences resolve (`|D(h) − D(2h)|` past ten times D(h)'s rounding),
//!   `(D(4h) − D(2h)) / (D(2h) − D(h))` lies within 4 ± a fifth, or nothing
//!   is written.
//! - **Check (a)**: D_A E_s against the point's analytic dE_s/dx
//!   (`qd_dynamic_point.json`'s record `total`, the dynamically weighted
//!   CP's), and ẇ^A against its `w_dot`, each within the component's bar
//!   plus 1e-7 of its block's largest ([`BAR`]). The generator holds it, and
//!   so does the fast case on the committed arrays.
//! - **The guard** (`qd_dynamic_scalars.json`, `nevpt2_cubic::Manifest`):
//!   `qd_dynamic_point.json` and the arrays by SHA-256, and the scalars at
//!   R₀ and at R₀ + [`H_FIRST`] along each check coordinate within
//!   [`GUARD`]. Its
//!   fast case fails it on a changed `qd_dynamic_point.json`, the message
//!   naming the command.
//!
//! Slow: `the_qd_dynamic_scalars_guard_fails_on_a_changed_point` is its
//! fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_core::testing::fd::extrapolated;
use fb_mcscf::dynamic_weights::DynamicWeights;
use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::{KS, RATIO_WINDOW, check_coordinates, numbers, unit};
use common::fd;
use common::nevpt2_cubic::qd::point::{DYNAMIC, Point};
use common::nevpt2_cubic::qd::scalars::{self, At};
use common::nevpt2_cubic::straight::SEEDS;
use common::nevpt2_cubic::{self, Manifest};
use fb_core::primitives::max_abs;

/// The set.
const SET: &str = "qd_dynamic_scalars";
/// The rows' blocks, a root each: the first array's all four, the
/// second's the first three.
const ROWS: [&str; 4] = ["energy", "a_sc", "a_pc", "weight"];
/// The steps, bohr: 2⁻¹⁰ for each array (the module's doc).
const H_FIRST: f64 = 1.0 / 1024.0;
const H_SECOND: f64 = 1.0 / 1024.0;
/// A value's rounding, hartree (the module's doc).
const EPSILON: f64 = 1e-12;
/// The direction pairs, as indices into `SEEDS`: those of the straight
/// set's triples (a, a, a), (a, a, b) and (a, b, c).
const PAIRS: [[usize; 2]; 4] = [[0, 0], [0, 1], [0, 2], [1, 2]];
/// Check (a)'s relative part, of its block's largest.
const BAR: f64 = 1e-7;
/// The guard's bar: the same arithmetic at the same inputs.
const GUARD: f64 = 1e-9;

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The rows of [`ROWS`] at one point: each block's roots in order.
fn rows(at: &At, dynamic: DynamicWeights) -> Vec<f64> {
    let mut v = at.energies.clone();
    v.extend(&at.a[0]);
    v.extend(&at.a[1]);
    v.extend(dynamic.weights(&at.energies));
    v
}

/// The straight set's seeded unit directions.
fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| fd::direction(seed, p.coordinates()))
}

/// A committed array.
fn array(file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = nevpt2_cubic::path(file);
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(SET)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    (shape, v)
}

/// The guard's names and bars.
fn bars() -> Vec<(String, f64)> {
    vec![("at_point".to_owned(), GUARD), ("at_h".to_owned(), GUARD)]
}

/// The guard's values: the rows at R₀, and at R₀ + h along each check
/// coordinate.
fn guard(p: &Point) -> BTreeMap<String, Vec<f64>> {
    let dynamic = p.dynamic.expect("the dynamic point");
    let n3 = p.coordinates();
    let at_h = check_coordinates(n3)
        .iter()
        .flat_map(|&x| rows(&scalars::along(p, &unit(n3, x), H_FIRST), dynamic))
        .collect();
    BTreeMap::from([
        (
            "at_point".to_owned(),
            rows(&scalars::along(p, &unit(n3, 0), 0.0), dynamic),
        ),
        ("at_h".to_owned(), at_h),
    ])
}

/// Check (a) on the first array (the module's doc): each of D_A E_s and ẇ^A
/// against the point's `total` and `w_dot` (`R × 3 n_atom` at `s + R A`),
/// the largest miss of each against its bar.
fn check_a((value, bar): (&[f64], &[f64]), n3: usize, (total, w_dot): (&[f64], &[f64])) -> Value {
    let nr = total.len() / n3;
    let mut out = serde_json::Map::new();
    for (name, block, want) in [("total", 0, total), ("w_dot", 3, w_dot)] {
        let limit = BAR * max_abs(want);
        let (mut worst, mut worst_bar) = (0.0_f64, 0.0_f64);
        for s in 0..nr {
            for x in 0..n3 {
                let i = (block * nr + s) * n3 + x;
                let off = (value[i] - want[s + nr * x]).abs();
                let allowed = bar[i] + limit;
                assert!(
                    off <= allowed,
                    "check (a): {name} of root {s} along coordinate {x}: the difference {:e}, \
                     the point's {:e}, off {off:e} past {allowed:e}",
                    value[i],
                    want[s + nr * x]
                );
                if off / allowed > worst / worst_bar.max(f64::MIN_POSITIVE) {
                    (worst, worst_bar) = (off, allowed);
                }
            }
        }
        println!("check (a): {name}: the largest miss {worst:.2e} against {worst_bar:.2e}");
        out.insert(name.to_owned(), json!({"off": worst, "bar": worst_bar}));
    }
    Value::Object(out)
}

/// The point's analytic `total` and `w_dot` (`qd_dynamic_point.json`'s
/// record).
fn analytic() -> (Vec<f64>, Vec<f64>) {
    let record = &Manifest::read("qd_dynamic_point").doc["record"];
    (numbers(&record["total"]), numbers(&record["w_dot"]))
}

/// The scalars at R₀ and at the check coordinates' R₀ + h against the
/// guard (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_scalars_hold_their_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let manifest = Manifest::read(SET);
    let all = bars();
    let named: Vec<(&str, f64)> = all.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let moved = manifest.hold(&guard(&p), &named);
    println!("the guard moved {moved:.2e}");
}

/// The guard holds the committed manifest and fails it on a changed
/// `qd_dynamic_point.json`; the committed arrays hold check (a), their
/// ratios are in the window and some component is ten bars clear.
#[test]
fn the_qd_dynamic_scalars_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    let mut doc = manifest.doc.clone();
    let point = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_dynamic_point.json"))
        .expect("qd_dynamic_point.json is an input")
        .clone();
    doc["inputs"][&point] = json!("0".repeat(64));
    let e = Manifest {
        set: SET.to_owned(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&command) && e.contains(&point),
        "the digest's message names qd_dynamic_point.json and the command: {e}"
    );
    let record = &manifest.doc["record"];
    assert_eq!(record["beta"].as_f64(), Some(DYNAMIC), "the set's β");
    let (shape, value) = array(&format!("{SET}_first.npy"));
    let (_, bar) = array(&format!("{SET}_first_error_bar.npy"));
    let (total, w_dot) = analytic();
    check_a((&value, &bar), shape[1], (&total, &w_dot));
    for which in ["first", "second"] {
        let (shape, value) = array(&format!("{SET}_{which}.npy"));
        let (bar_shape, bar) = array(&format!("{SET}_{which}_error_bar.npy"));
        assert_eq!(shape, bar_shape, "{which}: the array and its bar");
        let visible = (value.iter().zip(&bar))
            .filter(|(v, e)| v.abs() > 10.0 * **e)
            .count();
        assert!(visible > 0, "{which}: no component is ten bars clear");
        let worst = numbers(&record["ratio"][which]["range"]);
        assert!(
            RATIO_WINDOW.0 < worst[0] && worst[1] < RATIO_WINDOW.1,
            "{which}: the ladder's ratios span {worst:?}"
        );
    }
}

/// One ladder's components: R(h), its bar, the ratios' range and count,
/// and the components ten bars clear.
struct Ladder {
    value: Vec<f64>,
    bar: Vec<f64>,
    ratios: (f64, f64, usize),
    visible: usize,
}

impl Ladder {
    fn new(len: usize) -> Ladder {
        Ladder {
            value: vec![0.0; len],
            bar: vec![0.0; len],
            ratios: (f64::INFINITY, f64::NEG_INFINITY, 0),
            visible: 0,
        }
    }

    /// Component `i` from D(h), D(2h), D(4h), D(h)'s rounding `round` and
    /// R's `r_round`; the ratio checked where it resolves.
    fn take(&mut self, i: usize, [d1, d2, d4]: [f64; 3], (round, r_round): (f64, f64), at: &str) {
        // R's rounding comes in whole and the ratio reads past ten bars: not fd's.
        let (r1, r2) = (extrapolated(d1, d2), extrapolated(d2, d4));
        self.value[i] = r1;
        self.bar[i] = (r1 - r2).abs() + r_round;
        if r1.abs() > 10.0 * self.bar[i] {
            self.visible += 1;
            if (d1 - d2).abs() > 10.0 * round {
                let r = (d4 - d2) / (d2 - d1);
                assert!(
                    RATIO_WINDOW.0 < r && r < RATIO_WINDOW.1,
                    "{at}: the ratio is {r:.3} (D {d1:e}, {d2:e}, {d4:e})"
                );
                let o = &mut self.ratios;
                *o = (o.0.min(r), o.1.max(r), o.2 + 1);
            }
        }
    }
}

/// The generator: the first array over every coordinate, the second over
/// the pairs, check (a), and the manifest into `qd_dynamic_scalars.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the first array, the second, check (a), then the files, in order"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let p = point();
    let dynamic = p.dynamic.expect("the dynamic point");
    let n3 = p.coordinates();
    let nr = p.weights.len();
    let start = std::time::Instant::now();
    let centre = rows(&scalars::along(&p, &unit(n3, 0), 0.0), dynamic);
    println!("one evaluation: {:.2} s", start.elapsed().as_secs_f64());
    let len = centre.len();

    // The first array: D_A, every coordinate.
    let mut first = Ladder::new(len * n3);
    for x in 0..n3 {
        let e = unit(n3, x);
        let d: Vec<Vec<f64>> = KS
            .iter()
            .map(|k| {
                let s = k * H_FIRST;
                let (plus, minus) = (
                    rows(&scalars::along(&p, &e, s), dynamic),
                    rows(&scalars::along(&p, &e, -s), dynamic),
                );
                (plus.iter().zip(&minus))
                    .map(|(a, b)| (a - b) / (2.0 * s))
                    .collect()
            })
            .collect();
        for i in 0..len {
            first.take(
                i * n3 + x,
                [d[0][i], d[1][i], d[2][i]],
                (EPSILON / H_FIRST, 1.5 * EPSILON / H_FIRST),
                &format!("first: row {i} ({}), coordinate {x}", ROWS[i / nr]),
            );
        }
    }

    // The second array: D² along each line, then the pairs by polarization.
    let dirs = directions(&p);
    let mut line_ratios = (f64::INFINITY, f64::NEG_INFINITY, 0);
    let mut line = |u: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let mut ladder = Ladder::new(len);
        let d: Vec<Vec<f64>> = KS
            .iter()
            .map(|k| {
                let s = k * H_SECOND;
                let (plus, minus) = (
                    rows(&scalars::along(&p, u, s), dynamic),
                    rows(&scalars::along(&p, u, -s), dynamic),
                );
                (0..len)
                    .map(|i| (plus[i] - 2.0 * centre[i] + minus[i]) / (s * s))
                    .collect()
            })
            .collect();
        for (i, ((&d1, &d2), &d4)) in d[0].iter().zip(&d[1]).zip(&d[2]).enumerate() {
            ladder.take(
                i,
                [d1, d2, d4],
                (
                    4.0 * EPSILON / (H_SECOND * H_SECOND),
                    6.0 * EPSILON / (H_SECOND * H_SECOND),
                ),
                &format!("second: row {i} along a line"),
            );
        }
        let (o, r) = (&mut line_ratios, ladder.ratios);
        *o = (o.0.min(r.0), o.1.max(r.1), o.2 + r.2);
        (ladder.value, ladder.bar)
    };
    let second_len = 3 * nr;
    let mut second = Ladder::new(second_len * PAIRS.len());
    let mut lines = Vec::new();
    for (k, [a, b]) in PAIRS.iter().enumerate() {
        let (value, bar): (Vec<f64>, Vec<f64>) = if a == b {
            line(&dirs[*a])
        } else {
            let sum: Vec<f64> = dirs[*a].iter().zip(&dirs[*b]).map(|(x, y)| x + y).collect();
            let diff: Vec<f64> = dirs[*a].iter().zip(&dirs[*b]).map(|(x, y)| x - y).collect();
            let ((vp, bp), (vm, bm)) = (line(&sum), line(&diff));
            (
                vp.iter().zip(&vm).map(|(p, m)| (p - m) / 4.0).collect(),
                bp.iter().zip(&bm).map(|(p, m)| (p + m) / 4.0).collect(),
            )
        };
        for i in 0..second_len {
            second.value[i * PAIRS.len() + k] = value[i];
            second.bar[i * PAIRS.len() + k] = bar[i];
            if value[i].abs() > 10.0 * bar[i] {
                second.visible += 1;
            }
        }
        lines.push(json!({"pair": [SEEDS[*a], SEEDS[*b]], "value": &value[..second_len]}));
        println!(
            "second: pair {:?}: D_ab E {:?}",
            [SEEDS[*a], SEEDS[*b]],
            &value[..nr]
        );
    }
    println!("generated: {:.1} s", start.elapsed().as_secs_f64());
    // The ratios are each line's own, gathered.
    second.ratios = line_ratios;
    let (total, w_dot) = analytic();
    let checked = check_a((&first.value, &first.bar), n3, (&total, &w_dot));
    assert!(
        first.visible > 0 && second.visible > 0,
        "a component ten bars clear"
    );
    println!(
        "first: max |R| {:.3e}, max bar {:.3e}, {} ten bars clear, ratios {:?}; second: max |R| \
         {:.3e}, max bar {:.3e}, {} ten bars clear",
        max_abs(&first.value),
        max_abs(&first.bar),
        first.visible,
        first.ratios,
        max_abs(&second.value),
        max_abs(&second.bar),
        second.visible
    );

    let mut files = Vec::new();
    for (which, ladder, shape) in [
        ("first", &first, [len, n3]),
        ("second", &second, [second_len, PAIRS.len()]),
    ] {
        for (file, v) in [
            (format!("{SET}_{which}.npy"), &ladder.value),
            (format!("{SET}_{which}_error_bar.npy"), &ladder.bar),
        ] {
            let path = nevpt2_cubic::path(&file);
            fb_io::npy::write_npy_c(&path, &shape, v).unwrap();
            println!("wrote {}", path.display());
            files.push(path);
        }
    }
    let record = json!({
        "case": p.case.name,
        "beta": DYNAMIC,
        "weights": p.weights,
        "ks": KS,
        "h": {"first": H_FIRST, "second": H_SECOND},
        "epsilon": EPSILON,
        "rows": ROWS,
        "layout": {
            "first": {"shape": [len, n3], "rows": "each of `rows`' roots in order", "columns": "3 A + k"},
            "second": {"shape": [second_len, PAIRS.len()], "rows": "`rows`' first three blocks", "columns": "the pairs, in `pairs`' order"},
        },
        "pairs": PAIRS.map(|[a, b]| [SEEDS[a], SEEDS[b]]),
        "ratio": {
            "first": {"range": [first.ratios.0, first.ratios.1], "checked": first.ratios.2},
            "second": {"range": [second.ratios.0, second.ratios.1], "checked": second.ratios.2},
        },
        "ratio_window": [RATIO_WINDOW.0, RATIO_WINDOW.1],
        "visible": {"first": first.visible, "second": second.visible},
        "check_a": checked,
        "check_a_bar": BAR,
        "lines": lines,
    });
    let mut inputs = p.case.inputs();
    inputs.push(nevpt2_cubic::path("qd_dynamic_point.json"));
    inputs.extend(files);
    Manifest::write(SET, &inputs, &guard(&p), record);
}
