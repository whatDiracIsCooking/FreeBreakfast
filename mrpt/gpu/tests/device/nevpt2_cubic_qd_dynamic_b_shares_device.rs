//! `common::nevpt2_cubic::qd::b_shares` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. bx, "A QD state", "Dynamic weights", "The bars"):
//! b^A apart by L's parts at the QD point at dynamic weights, SC and PC,
//! its set `qd_dynamic_b_shares`, by `qd_unequal_b_shares`' arrays, sums,
//! check (a) and guard (`nevpt2_cubic_qd_unequal_b_shares_device.rs`'s
//! module doc) over `qd_dynamic_point.json` and `qd_dynamic_b.json`:
//!
//! - **Five parts** (`b_shares::PARTS_DYNAMIC`): the fixed-weight four,
//!   then the weights' term μ·(ω − w(E)) at the held μ, over
//!   `lx::n_param_dynamic`'s rows, ω's last (`qd::b::evaluate_dynamic`),
//!   `5 × n_param × 3 n_atom` in C order. Each part's largest ω-row share
//!   and bar is recorded.
//! - **The sum**: the parts sum to the same run's b^A within twice the
//!   rounding, as `qd_unequal_b_shares`' do, but to the committed b^A
//!   (another process's) within its bar plus the parts' own bars: under PC
//!   b^A's roots' CI rows move from one process to the next by up to 1.2
//!   of `qd_dynamic_b`'s bar, which is one run's ladder spread and
//!   rounding, so two runs' estimates are held to both runs' bars.
//! - **The ladder and the steps** are `qd_dynamic_b`'s: its steps along
//!   each coordinate (the record's `h`), its directions v over the dynamic
//!   rows and each of L's seven terms' own step along each v
//!   (`nevpt2_cubic_qd_dynamic_b_device`'s `steps_v`), check (a) over the
//!   seven, the weights' term the seventh.
//! - **b^A's own checks** (`qd_dynamic_b`'s, its module's doc): the slow
//!   case holds L_x at the point ([`stationary_at_the_point`], one
//!   evaluation more), and from the evaluations at the check geometries
//!   fresh L_x·v to `qd_dynamic_b.json`'s differences and that set's guard.
//!
//! Slow: `the_qd_dynamic_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::nevpt2_cubic::qd::b as qd_b;
use common::nevpt2_cubic::qd::b_shares::{self, PARTS_DYNAMIC as PARTS, TERMS_DYNAMIC as TERMS};
use common::nevpt2_cubic::qd::lx::{self, EvaluatedDynamic};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point, Qd};
use common::nevpt2_cubic::{self, Manifest};
use common::{fd, nevpt2_water as water};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::fd::extrapolated;
use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_dynamic_b_device::{
    TERMS as TERM_NAMES, check_moves, directions, steps_v,
};
use crate::nevpt2_cubic_qd_unequal_b_device::{
    BAR, KS, RATIO_WINDOW, check_coordinates, dot, epsilon, meets_the_difference, numbers, unit,
};
use crate::nevpt2_cubic_qd_unequal_b_shares_device::{check_steps, committed_b, hold_both};
use crate::nevpt2_cubic_qd_unequal_lx_device::{DIRECTIONS, key};

/// The set.
const SET: &str = "qd_dynamic_b_shares";
/// b^A's set, whose ladder this one takes.
const B: &str = "qd_dynamic_b";

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The ω block's rows in `lx::n_param_dynamic`'s order.
fn omega_rows(p: &Point) -> std::ops::Range<usize> {
    let rows = lx::n_param_dynamic(p);
    rows - p.weights.len()..rows
}

/// The largest miss of the parts' sum from another process's `b`, of the
/// sum of `b`'s bar and the parts' (the module's "The sum"): at most 1
/// where it holds.
fn sum_off(
    (parts, part_bars): (&[Vec<f64>; 5], &[Vec<f64>; 5]),
    (b, bar): (&[f64], &[f64]),
) -> f64 {
    (0..b.len())
        .map(|i| {
            let allowed = bar[i] + part_bars.iter().map(|p| p[i]).sum::<f64>();
            (parts.iter().map(|p| p[i]).sum::<f64>() - b[i]).abs() / allowed.max(f64::MIN_POSITIVE)
        })
        .fold(0.0, f64::max)
}

/// Check (a) at one evaluation: each of L's seven terms' share of L_x
/// along each of `vs` against its five-point difference along v at its own
/// step, from the values at `check_moves(vs, all)`; the largest miss over
/// 1e-7 of the largest term's difference (at most 1 where it holds), and
/// the misses.
fn check_a(
    got: &EvaluatedDynamic,
    vs: &[Vec<f64>],
    (all, of): (&[f64], [[usize; 7]; 2]),
) -> (f64, Vec<Value>) {
    let per = all.len() * FIRST_5.points().len();
    let value = |k: usize, t: usize| {
        if t < 6 {
            got.evaluated.values[k][t + 1]
        } else {
            got.weights_term[k]
        }
    };
    let mut worst = 0.0_f64;
    let mut rows = Vec::new();
    for (j, v) in vs.iter().enumerate() {
        let differences: [f64; 7] = std::array::from_fn(|t| {
            let from = j * per + of[j][t] * FIRST_5.points().len();
            let mut at = (from..from + FIRST_5.points().len()).map(|k| value(k, t));
            FIRST_5.accumulate(all[of[j][t]], |_| {
                [at.next().expect("a value at each offset")]
            })[0]
        });
        let shares: [f64; 7] = std::array::from_fn(|t| dot(&got.evaluated.shares[t], v));
        let limit = BAR * max_abs(&differences);
        let off: [f64; 7] = std::array::from_fn(|t| (shares[t] - differences[t]).abs());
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
fn held(got: &EvaluatedDynamic, vs: &[Vec<f64>]) -> Vec<f64> {
    let parts = b_shares::parts_dynamic(&got.evaluated.shares);
    parts
        .iter()
        .flat_map(|part| vs.iter().map(move |v| dot(part, v)))
        .collect()
}

/// L_x at the point is the Lagrangian's residual under `qd`'s contraction:
/// the Z-vector's residual at or under `water::TOLERANCE`, and every
/// block's norm of L_x at R₀, ω's among them, at or under it plus √len ε
/// (`qd_dynamic_b`'s module doc).
fn stationary_at_the_point(p: &Point, qd: &Qd) {
    let at = key(qd.contraction);
    assert!(
        qd.residual <= water::TOLERANCE,
        "{at}: the Z-vector's residual is {:e}",
        qd.residual
    );
    let e = qd_b::evaluate_dynamic(p, qd, (0.0, &unit(p.coordinates(), 0)), &[]);
    let mut from = 0;
    for (k, len) in lx::blocks_dynamic(p).into_iter().enumerate() {
        let b = &e.evaluated.gradient[from..from + len];
        from += len;
        let norm = dot(b, b).sqrt();
        let limit = qd.residual + (len as f64).sqrt() * epsilon(qd.contraction);
        println!(
            "{at}: L_x at the point, block {k}: ‖‖ {norm:.3e}, against {limit:.3e} (the residual \
             {:.3e})",
            qd.residual
        );
        assert!(
            norm <= limit,
            "{at}: L_x's block {k} at the point is {norm:e}, past {limit:e}"
        );
    }
}

/// `qd_unequal_b_shares`' `fresh` over [`evaluate_dynamic`]'s rows and
/// L's seven terms: L_x·v against `qd_dynamic_b`'s committed difference and
/// check (a) over the shares, one evaluation a geometry; the two guards'
/// values, b^A's then the shares'.
///
/// [`evaluate_dynamic`]: qd_b::evaluate_dynamic
fn fresh(p: &Point, qd: &Qd, sets: [&Manifest; 2], vs: &[Vec<f64>]) -> [Vec<f64>; 2] {
    let at = key(qd.contraction);
    let (checks, hs) = check_steps(sets, at);
    let (all, of, _) = steps_v(qd.contraction);
    let moves = check_moves(vs, all);
    let (mut worst, mut guards) = (0.0_f64, [Vec::new(), Vec::new()]);
    for (c, &x) in checks.iter().enumerate() {
        for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
            let start = std::time::Instant::now();
            let got = qd_b::evaluate_dynamic(p, qd, (sign * hs[x], &unit(hs.len(), x)), &moves);
            let (w, _) = check_a(&got, vs, (all, of));
            let here = format!("{at}: coordinate {x} at {:+.3e}", sign * hs[x]);
            println!(
                "{here}: check (a)'s worst miss {w:.3} of its bar ({:.1} s)",
                start.elapsed().as_secs_f64()
            );
            worst = worst.max(w);
            let differences = &sets[0].doc["record"]["check_a"][at][c]["at_h"][side];
            let along = meets_the_difference(&here, differences, &got.evaluated.gradient, vs);
            if side == 0 {
                guards[0].extend(along);
                guards[1].extend(held(&got, vs));
            }
        }
    }
    assert!(worst <= 1.0, "{at}: check (a) misses by {worst} of its bar");
    guards
}

/// L_x at the point, check (a) and L_x·v's difference fresh at the check
/// geometries, and both sets' guards (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_shares_are_their_terms_differences_and_hold_the_guard() {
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
        stationary_at_the_point(&p, qd);
        got.push((qd.contraction, fresh(&p, qd, sets, &vs)));
    }
    hold_both(sets, &got);
}

/// The guard holds the committed manifest and fails it on a changed
/// `qd_dynamic_point.json` or `qd_dynamic_b.json`; the committed parts
/// sum to the committed b^A within its bar, and each is ten bars clear in
/// some component.
#[test]
fn the_qd_dynamic_shares_sum_to_b_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    for input in ["qd_dynamic_point.json", "qd_dynamic_b.json"] {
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
        let shares = b_shares::read_parts::<5>(SET, c);
        let b = committed_b(&format!("{B}_{at}.npy"));
        let bar = committed_b(&format!("{B}_{at}_error_bar.npy"));
        assert_eq!(
            b.len(),
            shares.shape[0] * shares.shape[1],
            "{at}: b^A's shape"
        );
        let off = sum_off((&shares.value, &shares.bar), (&b, &bar));
        println!("{at}: the parts' sum misses the committed b^A by {off:.3} of the bars");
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
/// `qd_dynamic_b_shares_<sc|pc>.npy` and its bar, the sums, check (a) at
/// the check geometries, and the manifest into `qd_dynamic_b_shares.json`.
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
    let start = std::time::Instant::now();
    let p = point();
    let n3 = p.coordinates();
    let rows = lx::n_param_dynamic(&p);
    let omega = omega_rows(&p);
    let checks = check_coordinates(n3);
    let vs = directions(&p);
    let b_record = Manifest::read(B).doc["record"].clone();

    let mut files = vec![
        nevpt2_cubic::path("qd_dynamic_point.json"),
        nevpt2_cubic::path(&format!("{B}.json")),
    ];
    let (mut guard, mut record) = (BTreeMap::new(), serde_json::Map::new());
    for qd in &p.qd {
        let at = key(qd.contraction);
        let hs = numbers(&b_record["h"][at]);
        let eps = epsilon(qd.contraction);
        let (all, of, _) = steps_v(qd.contraction);
        let check_moves_v = check_moves(&vs, all);
        let mut value: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; rows * n3]);
        let mut bar: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; rows * n3]);
        let mut b_run = vec![0.0; rows * n3];
        let (mut visible, mut ratios) = ([0_usize; 5], (f64::INFINITY, f64::NEG_INFINITY, 0));
        let (mut same_run, mut worst_a, mut checked, mut values) =
            (0.0_f64, 0.0_f64, Vec::new(), Vec::new());
        for (x, &h) in hs.iter().enumerate() {
            let begun = std::time::Instant::now();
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
                let plus = qd_b::evaluate_dynamic(&p, qd, (s, &e), &moves);
                let minus = qd_b::evaluate_dynamic(&p, qd, (-s, &e), &moves);
                let (pp, pm) = (
                    b_shares::parts_dynamic(&plus.evaluated.shares),
                    b_shares::parts_dynamic(&minus.evaluated.shares),
                );
                let diff = |a: &[f64], b: &[f64]| -> Vec<f64> {
                    a.iter().zip(b).map(|(a, b)| (a - b) / (2.0 * s)).collect()
                };
                d.push([0, 1, 2, 3, 4].map(|q| diff(&pp[q], &pm[q])));
                d_total.push(diff(&plus.evaluated.gradient, &minus.evaluated.gradient));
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
                for q in 0..5 {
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
                let sum: f64 = (0..5).map(|q| value[q][at_i]).sum();
                same_run = same_run.max((sum - b_run[at_i]).abs() / (2.0 * 1.5 * eps / h));
            }
            println!(
                "{at}: coordinate {x} at h {h:.3e}: {:.1} s",
                begun.elapsed().as_secs_f64()
            );
        }
        let committed = committed_b(&format!("{B}_{at}.npy"));
        let committed_bar = committed_b(&format!("{B}_{at}_error_bar.npy"));
        let off = sum_off((&value, &bar), (&committed, &committed_bar));
        let of_omega = omega.start * n3..omega.end * n3;
        let omega_parts: Vec<Value> = (0..5)
            .map(|q| {
                json!({
                    "part": PARTS[q],
                    "max": max_abs(&value[q][of_omega.clone()]),
                    "max_bar": max_abs(&bar[q][of_omega.clone()]),
                })
            })
            .collect();
        println!(
            "{at}: the parts' sum misses the same run's b^A by {same_run:.3} of twice its \
             rounding and the committed b^A by {off:.3} of its bar; visible {visible:?}; ratios \
             {ratios:?}; check (a)'s worst {worst_a:.3} of its bar; the ω rows {omega_parts:?}"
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
            fb_io::npy::write_npy_c(&path, &[5, rows, n3], &of.concat()).unwrap();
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
                "omega_rows": omega_parts,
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
        json!({
            "shape": [5, rows, n3],
            "blocks": lx::blocks_dynamic(&p),
            "omega_rows": [omega.start, omega.end],
            "columns": "3 A + k",
        }),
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
                json!({"contraction": key(c), "step_of": of.map(|d| d.map(|s| all[s]))})
            }),
        }),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}
