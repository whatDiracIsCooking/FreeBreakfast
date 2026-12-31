//! `common::nevpt2_cubic::qd::b_shares` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. bx, "A QD state", "The bars"): b^A apart by
//! L[W^P]'s parts at the unequal-weight QD point, SC and PC, its set
//! `qd_unequal_b_shares`.
//!
//! - **The arrays** (`qd_unequal_b_shares_<sc|pc>.npy`, `4 × n_param × 3
//!   n_atom` in C order, the parts in `b_shares::PARTS`' order, the rows as
//!   `lx::n_param` lays them; beside it `_error_bar.npy`): each part's share
//!   of L_x (`b_shares::parts`) differenced on `qd_unequal_b`'s ladder,
//!   its steps the record's, R(h) = (4 D(h) − D(2h)) / 3 at k = h, 2h, 4h
//!   over the same evaluations as the total's, its bar b^A's form, `|R(h) −
//!   R(2h)|` plus `1.5 ε / h` at L_x's rounding ε (`qd_unequal_b`'s
//!   `epsilon`). Every component above ten times its bar whose differences
//!   resolve has its ratio within 4 ± a fifth, and every part is ten bars
//!   clear in some component, or nothing is written.
//! - **The sum**: in the generator the parts sum to the same run's b^A
//!   within twice the rounding `1.5 ε / h`, and to the committed b^A
//!   (`qd_unequal_b_<sc|pc>.npy`, another process's) within b^A's
//!   committed bar, there and in the fast case.
//! - **Check (a)**: at R₀ ± h A for `qd_unequal_b`'s two check coordinates
//!   A and `qd_unequal_lx`'s two parameter directions v, each of L's six
//!   terms' share of L_x dotted with v against the five-point difference of
//!   that term of L\[W^P\] along v at its own step (`qd_unequal_b`'s
//!   `steps_v`: E_corr 2⁻¹⁵, its 2t under SC's least w along v, E_cas 2⁻⁸
//!   under SC and 2⁻¹⁰ under PC, the rest 2⁻¹¹), within 1e-7 of the
//!   largest term's difference ([`BAR`]): in the generator and, fresh, in
//!   the slow case.
//! - **b^A's own checks** (`qd_unequal_b`'s, its module's doc): the slow
//!   case's evaluations hold L_x beside its shares, so it holds fresh L_x·v
//!   to `qd_unequal_b.json`'s differences and that set's guard too.
//! - **The guard** (`qd_unequal_b_shares.json`, `nevpt2_cubic::Manifest`):
//!   `qd_unequal_point.json`, `qd_unequal_b.json`, b^A's arrays and the
//!   shares' by SHA-256, and each part's share of L_x at R₀ + h A for each
//!   check coordinate dotted with each direction, within [`GUARD`]. The
//!   fast case fails it on a changed `qd_unequal_point.json` and on a
//!   changed `qd_unequal_b.json`, the message naming the command.
//!
//! Slow: `the_qd_unequal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::fd;
use common::nevpt2_cubic::qd::b_shares::{self, PARTS, TERMS};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point, Qd};
use common::nevpt2_cubic::qd::{b as qd_b, lx};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::fd::extrapolated;
use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::{
    BAR, KS, RATIO_WINDOW, bars as b_bars, check_coordinates, check_moves, dot, epsilon,
    meets_the_difference, named, numbers, steps_v, unit,
};
use crate::nevpt2_cubic_qd_unequal_lx_device::{DIRECTIONS, directions, key};

/// The set.
pub(crate) const SET: &str = "qd_unequal_b_shares";
/// b^A's set, whose ladder this one takes.
const B: &str = "qd_unequal_b";
/// The guard's bar: the same arithmetic at the same inputs.
const GUARD: f64 = 1e-9;
/// The terms' names, `lx::Evaluated::shares`' order.
pub(crate) const TERM_NAMES: [&str; 6] = ["e_cas", "e_corr", "orbital", "ci", "pairs", "phi"];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// A committed `[n_param, 3 n_atom]` array of b^A's set.
pub(crate) fn committed_b(file: &str) -> Vec<f64> {
    let at = nevpt2_cubic::path(file);
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(B)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    v
}

/// The largest miss of the parts' sum from `b`, of `bar` (each component's
/// allowance): at most 1 where it holds.
pub(crate) fn sum_off(parts: &[Vec<f64>; 4], b: &[f64], bar: &[f64]) -> f64 {
    (0..b.len())
        .map(|i| {
            (parts.iter().map(|p| p[i]).sum::<f64>() - b[i]).abs() / bar[i].max(f64::MIN_POSITIVE)
        })
        .fold(0.0, f64::max)
}

/// Check (a) at one evaluation: each term's share of L_x along each of
/// `vs` against its five-point difference along v at its own step, from
/// the values at `check_moves(vs, all)`; the largest miss over 1e-7 of the
/// largest term's difference (at most 1 where it holds), and the misses.
pub(crate) fn check_a(
    got: &lx::Evaluated,
    vs: &[Vec<f64>],
    (all, of): (&[f64], [usize; 6]),
) -> (f64, Vec<Value>) {
    let per = all.len() * FIRST_5.points().len();
    let mut worst = 0.0_f64;
    let mut rows = Vec::new();
    for (j, v) in vs.iter().enumerate() {
        let values = &got.values[j * per..(j + 1) * per];
        let differences: [f64; 6] = std::array::from_fn(|t| {
            let at = &values[of[t] * FIRST_5.points().len()..(of[t] + 1) * FIRST_5.points().len()];
            let mut at = at.iter();
            FIRST_5.accumulate(all[of[t]], |_| {
                [at.next().expect("a value at each offset")[t + 1]]
            })[0]
        });
        let shares: [f64; 6] = std::array::from_fn(|t| dot(&got.shares[t], v));
        let limit = BAR * max_abs(&differences);
        let off: [f64; 6] = std::array::from_fn(|t| (shares[t] - differences[t]).abs());
        worst = worst.max(max_abs(&off) / limit);
        rows.push(json!({
            "direction": DIRECTIONS[j],
            "shares": shares,
            "differences": differences,
            "off": off,
            "bar": limit,
        }));
    }
    (worst, rows)
}

/// Each part's share at `got` dotted with each of `vs`, part by part.
pub(crate) fn held(got: &lx::Evaluated, vs: &[Vec<f64>]) -> Vec<f64> {
    let parts = b_shares::parts(&got.shares);
    parts
        .iter()
        .flat_map(|part| vs.iter().map(move |v| dot(part, v)))
        .collect()
}

/// The guard's bars by name.
fn bars() -> Vec<(String, f64)> {
    CONTRACTIONS
        .iter()
        .map(|c| (format!("parts_{}", key(*c)), GUARD))
        .collect()
}

/// Check (a)'s coordinates and the steps along every coordinate under the
/// contraction `at`, the same in a b^A set, `b`, and its `shares`' set.
///
/// # Panics
/// If the two sets' steps differ, or `b`'s coordinates are not
/// [`check_coordinates`]'.
pub(crate) fn check_steps([b, shares]: [&Manifest; 2], at: &str) -> ([usize; 2], Vec<f64>) {
    let (b, shares) = (&b.doc["record"], &shares.doc["record"]);
    let hs = numbers(&shares["h"][at]);
    assert_eq!(hs, numbers(&b["h"][at]), "{at}: both sets' steps");
    let checks = check_coordinates(hs.len());
    assert_eq!(
        checks.map(|x| x as f64)[..],
        numbers(&b["check_a"]["coordinates"])[..],
        "check (a)'s coordinates are the generator's"
    );
    (checks, hs)
}

/// Both sets' checks under `qd`'s contraction at R₀ ± h along each check
/// coordinate's `line`, one evaluation a geometry, its moves the directions
/// `vs` at the steps `all`, term t's `all[of[t]]`: L_x·v against b^A's
/// set's committed difference ([`meets_the_difference`]) and check (a) over
/// the shares. The two guards' values, b^A's then the shares'.
///
/// # Panics
/// If a check misses, or [`check_steps`]'s.
pub(crate) fn fresh(
    p: &Point,
    qd: &Qd,
    sets: [&Manifest; 2],
    vs: &[Vec<f64>],
    line: impl Fn(usize) -> Vec<f64>,
    all: &'static [f64],
    of: [usize; 6],
) -> [Vec<f64>; 2] {
    let at = key(qd.contraction);
    let (checks, hs) = check_steps(sets, at);
    let moves = check_moves(vs, all);
    let (mut worst, mut guards) = (0.0_f64, [Vec::new(), Vec::new()]);
    for (c, &x) in checks.iter().enumerate() {
        for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
            let start = std::time::Instant::now();
            let got = qd_b::evaluate(p, qd, (sign * hs[x], &line(x)), &moves);
            let (w, _) = check_a(&got, vs, (all, of));
            let here = format!("{at}: coordinate {x} at {:+.3e}", sign * hs[x]);
            println!(
                "{here}: check (a)'s worst miss {w:.3} of its bar ({:.1} s)",
                start.elapsed().as_secs_f64()
            );
            worst = worst.max(w);
            let differences = &sets[0].doc["record"]["check_a"][at][c]["at_h"][side];
            let along = meets_the_difference(&here, differences, &got.gradient, vs);
            if side == 0 {
                guards[0].extend(along);
                guards[1].extend(held(&got, vs));
            }
        }
    }
    assert!(worst <= 1.0, "{at}: check (a) misses by {worst} of its bar");
    guards
}

/// Both sets' guards, b^A's then its shares', over each contraction's
/// values, [`fresh`]'s.
///
/// # Panics
/// If either fails, with its message.
pub(crate) fn hold_both(sets: [&Manifest; 2], got: &[(Contraction, [Vec<f64>; 2])]) {
    let names = [("directional", b_bars()), ("parts", bars())];
    for (k, (manifest, (name, all))) in sets.into_iter().zip(names).enumerate() {
        let guard: BTreeMap<String, Vec<f64>> = (got.iter())
            .map(|(c, values)| (format!("{name}_{}", key(*c)), values[k].clone()))
            .collect();
        let moved = manifest.hold(&guard, &named(&all));
        println!("{}'s guard moved {moved:.2e}", manifest.set);
    }
}

/// Check (a) and L_x·v's difference fresh at the check geometries, and
/// both sets' guards (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_unequal_shares_are_their_terms_differences_and_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let (b, shares) = (Manifest::read(B), Manifest::read(SET));
    let sets = [&b, &shares];
    let vs = directions(&p);
    let mut got = Vec::new();
    for qd in &p.qd {
        let line = |x| unit(p.coordinates(), x);
        let (all, of, _) = steps_v(qd.contraction);
        got.push((qd.contraction, fresh(&p, qd, sets, &vs, line, all, of)));
    }
    hold_both(sets, &got);
}

/// The guard holds the committed manifest and fails it on a changed
/// `qd_unequal_point.json` or `qd_unequal_b.json`; the committed parts
/// sum to the committed b^A within its bar, and each is ten bars clear in
/// some component.
#[test]
fn the_qd_unequal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    for input in ["qd_unequal_point.json", "qd_unequal_b.json"] {
        let mut doc = manifest.doc.clone();
        let name = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{input}")))
            .unwrap_or_else(|| panic!("{input} is an input"))
            .clone();
        doc["inputs"][&name] = json!("0".repeat(64));
        let e = Manifest {
            set: SET.to_owned(),
            doc,
        }
        .stale()
        .unwrap_err();
        assert!(
            e.contains(&command) && e.contains(&name),
            "the digest's message names {input} and the command: {e}"
        );
    }
    for c in CONTRACTIONS {
        let at = key(c);
        let shares = b_shares::read(SET, c);
        let b = committed_b(&format!("{B}_{at}.npy"));
        let bar = committed_b(&format!("{B}_{at}_error_bar.npy"));
        assert_eq!(
            b.len(),
            shares.shape[0] * shares.shape[1],
            "{at}: b^A's shape"
        );
        let off = sum_off(&shares.value, &b, &bar);
        println!("{at}: the parts' sum misses the committed b^A by {off:.3} of its bar");
        assert!(
            off <= 1.0,
            "{at}: the parts' sum misses b^A by {off} of its bar"
        );
        for (k, name) in PARTS.iter().enumerate() {
            let visible = (shares.value[k].iter().zip(&shares.bar[k]))
                .filter(|(v, e)| v.abs() > 10.0 * **e)
                .count();
            assert!(
                visible > 0,
                "{at}: no component of {name} is ten bars clear"
            );
        }
    }
}

/// The generator: each contraction's parts on b^A's ladder into
/// `qd_unequal_b_shares_<sc|pc>.npy` and its bar, the sums, check (a) at
/// the check geometries, and the manifest into `qd_unequal_b_shares.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the ladder, the sums, check (a), then the files, in order"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let p = point();
    let n3 = p.coordinates();
    let rows = lx::n_param(&p);
    let checks = check_coordinates(n3);
    let vs = directions(&p);
    let b_record = Manifest::read(B).doc["record"].clone();

    let mut files = vec![
        nevpt2_cubic::path("qd_unequal_point.json"),
        nevpt2_cubic::path(&format!("{B}.json")),
    ];
    let (mut guard, mut record) = (BTreeMap::new(), serde_json::Map::new());
    for qd in &p.qd {
        let at = key(qd.contraction);
        let hs = numbers(&b_record["h"][at]);
        let eps = epsilon(qd.contraction);
        let (all, of, _) = steps_v(qd.contraction);
        let check_moves_v = check_moves(&vs, all);
        let mut value: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; rows * n3]);
        let mut bar: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; rows * n3]);
        let mut b_run = vec![0.0; rows * n3];
        let (mut visible, mut ratios) = ([0_usize; 4], (f64::INFINITY, f64::NEG_INFINITY, 0));
        let (mut same_run, mut worst_a, mut checked, mut values) =
            (0.0_f64, 0.0_f64, Vec::new(), Vec::new());
        for (x, &h) in hs.iter().enumerate() {
            let start = std::time::Instant::now();
            let e = unit(n3, x);
            let check = checks.contains(&x);
            let moves = if check {
                check_moves_v.clone()
            } else {
                Vec::new()
            };
            // D(k) of each part and of L_x, at k = h, 2h, 4h.
            let (mut d, mut d_total) = (Vec::new(), Vec::new());
            for k in KS {
                let s = k * h;
                let plus = qd_b::evaluate(&p, qd, (s, &e), &moves);
                let minus = qd_b::evaluate(&p, qd, (-s, &e), &moves);
                let (pp, pm) = (
                    b_shares::parts(&plus.shares),
                    b_shares::parts(&minus.shares),
                );
                let diff = |a: &[f64], b: &[f64]| -> Vec<f64> {
                    a.iter().zip(b).map(|(a, b)| (a - b) / (2.0 * s)).collect()
                };
                d.push([0, 1, 2, 3].map(|q| diff(&pp[q], &pm[q])));
                d_total.push(diff(&plus.gradient, &minus.gradient));
                if check && k == 1.0 {
                    for (got, sign) in [(&plus, 1.0), (&minus, -1.0)] {
                        let (w, rows) = check_a(got, &vs, (all, of));
                        println!(
                            "{at}: check (a) at coordinate {x}, {:+.3e}: worst miss {w:.3} of its \
                             bar",
                            sign * s
                        );
                        assert!(w <= 1.0, "{at}: check (a) at coordinate {x} misses by {w}");
                        worst_a = worst_a.max(w);
                        checked.push(json!({"coordinate": x, "s": sign * s, "rows": rows}));
                    }
                    values.extend(held(&plus, &vs));
                }
            }
            for i in 0..rows {
                let at_i = i * n3 + x;
                b_run[at_i] = extrapolated(d_total[0][i], d_total[1][i]);
                for q in 0..4 {
                    let (d1, d2, d4) = (d[0][q][i], d[1][q][i], d[2][q][i]);
                    let (r, bars) = fb_core::testing::fd::Ladder {
                        d: [&[d1], &[d2], &[d4]],
                        h,
                        derivative: 1,
                        sigma: &[eps],
                    }
                    .richardson();
                    let (r1, b) = (r[0], bars[0]);
                    value[q][at_i] = r1;
                    bar[q][at_i] = b;
                    if r1.abs() > 10.0 * b {
                        visible[q] += 1;
                        if (d1 - d2).abs() > 10.0 * eps / h {
                            let r = (d4 - d2) / (d2 - d1);
                            assert!(
                                RATIO_WINDOW.0 < r && r < RATIO_WINDOW.1,
                                "{at}: {} row {i}, coordinate {x}: the ratio is {r:.3} (D {d1:e}, \
                                 {d2:e}, {d4:e})",
                                PARTS[q]
                            );
                            ratios = (ratios.0.min(r), ratios.1.max(r), ratios.2 + 1);
                        }
                    }
                }
                let sum: f64 = (0..4).map(|q| value[q][at_i]).sum();
                same_run = same_run.max((sum - b_run[at_i]).abs() / (2.0 * 1.5 * eps / h));
            }
            println!(
                "{at}: coordinate {x} at h {h:.3e}: {:.1} s",
                start.elapsed().as_secs_f64()
            );
        }
        let committed = committed_b(&format!("{B}_{at}.npy"));
        let committed_bar = committed_b(&format!("{B}_{at}_error_bar.npy"));
        let off = sum_off(&value, &committed, &committed_bar);
        println!(
            "{at}: the parts' sum misses the same run's b^A by {same_run:.3} of twice its \
             rounding and the committed b^A by {off:.3} of its bar; visible {visible:?}; ratios \
             {ratios:?}; check (a)'s worst {worst_a:.3} of its bar"
        );
        assert!(
            same_run <= 1.0,
            "{at}: the parts miss the run's b^A by {same_run}"
        );
        assert!(
            off <= 1.0,
            "{at}: the parts miss the committed b^A by {off}"
        );
        for (q, name) in PARTS.iter().enumerate() {
            assert!(
                visible[q] > 0,
                "{at}: no component of {name} is ten bars clear"
            );
        }
        let stem = b_shares::stem(SET, qd.contraction);
        for (file, of) in [
            (format!("{stem}.npy"), &value),
            (format!("{stem}_error_bar.npy"), &bar),
        ] {
            let path = nevpt2_cubic::path(&file);
            fb_io::npy::write_npy_c(&path, &[4, rows, n3], &of.concat()).unwrap();
            println!("wrote {}", path.display());
            files.push(path);
        }
        files.extend([
            nevpt2_cubic::path(&format!("{B}_{at}.npy")),
            nevpt2_cubic::path(&format!("{B}_{at}_error_bar.npy")),
        ]);
        guard.insert(format!("parts_{at}"), values);
        record.insert(
            at.to_owned(),
            json!({
                "h": hs,
                "visible": visible,
                "ratio": {"range": [ratios.0, ratios.1], "checked": ratios.2},
                "same_run_sum": same_run,
                "committed_sum": off,
                "check_a": {"worst": worst_a, "at": checked},
            }),
        );
    }
    let h: serde_json::Map<String, Value> = CONTRACTIONS
        .iter()
        .map(|c| (key(*c).to_owned(), record[key(*c)]["h"].clone()))
        .collect();
    record.insert("h".to_owned(), Value::Object(h));
    record.insert("parts".to_owned(), json!(PARTS));
    record.insert(
        "part_terms".to_owned(),
        json!(
            TERMS
                .iter()
                .map(|t| t.iter().map(|&k| TERM_NAMES[k]).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        ),
    );
    record.insert("ks".to_owned(), json!(KS));
    record.insert(
        "layout".to_owned(),
        json!({"shape": [4, rows, n3], "blocks": lx::blocks(&p), "columns": "3 A + k"}),
    );
    record.insert(
        "check_a".to_owned(),
        json!({
            "coordinates": checks,
            "directions": DIRECTIONS,
            "bar": BAR,
            "terms": TERM_NAMES,
            "steps": CONTRACTIONS.map(|c| {
                let (all, of, _) = steps_v(c);
                json!({"contraction": key(c), "step_of": of.map(|s| all[s])})
            }),
        }),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
}
