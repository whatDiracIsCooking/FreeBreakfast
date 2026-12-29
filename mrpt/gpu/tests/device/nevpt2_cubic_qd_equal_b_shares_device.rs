//! `common::nevpt2_cubic::qd::b_shares` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eqs. bx and zetax, "A QD state", "The bars"): b^A
//! apart by L[W^P]'s parts at the equal-weight QD point, SC and PC, its
//! set `qd_equal_b_shares`, by `qd_unequal_b_shares`' arrays, sums, check
//! (a) and guard (`nevpt2_cubic_qd_unequal_b_shares_device.rs`'s module
//! doc) over `qd_equal_point.json` and `qd_equal_b.json`:
//!
//! - **The ladder and the steps along v are `qd_equal_b`'s**: its steps
//!   along each coordinate (the record's `h`), and each of L's terms' own
//!   step along v (`nevpt2_cubic_qd_equal_b_device`'s `steps_v`: E_cas
//!   2⁻⁹, E_corr 2⁻¹⁵, the rest 2⁻¹¹).
//! - **The θ rows**: every pair is an equal one, so the rows' third block
//!   is the three rotations θ_sr (`qd_equal_b`'s `theta_rows`), and the
//!   pairs' part is Σ ζ_sr ⟨c_s|H|c_r⟩ alone, every Θ weight 2 (w_r − w_s)
//!   zero. Each part's largest θ-row share and bar is recorded.
//!
//! Slow: `the_qd_equal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_equal_b_device::{array, steps_v, theta_rows};
use crate::nevpt2_cubic_qd_unequal_b_device::{
    BAR, KS, RATIO_WINDOW, check_coordinates, check_moves, epsilon, numbers, unit,
};
use crate::nevpt2_cubic_qd_unequal_b_shares_device::{TERM_NAMES, bars, check_a, held, sum_off};
use crate::nevpt2_cubic_qd_unequal_lx_device::{DIRECTIONS, directions, key};
use fb_core::testing::fd::extrapolated;

use common::fd;
use common::nevpt2_cubic::qd::b as qd_b;
use common::nevpt2_cubic::qd::b_shares::{self, PARTS, TERMS};
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point, Qd};
use common::nevpt2_cubic::{self, Manifest};
use fb_core::primitives::max_abs;

/// The set.
const SET: &str = "qd_equal_b_shares";
/// b^A's set, whose ladder this one takes.
const B: &str = "qd_equal_b";

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// Check (a) and the guard's values at R₀ ± h A for each check
/// coordinate, fresh, under `qd`'s contraction at `qd_equal_b`'s steps
/// `hs`: the worst check over its bar, printed, and the guard's values.
fn fresh(p: &Point, qd: &Qd, hs: &[f64], vs: &[Vec<f64>]) -> (f64, Vec<f64>) {
    let n3 = p.coordinates();
    let at = key(qd.contraction);
    let (all, of, _) = steps_v(qd.contraction);
    let moves = check_moves(vs, all);
    let (mut worst, mut guard) = (0.0_f64, Vec::new());
    for x in check_coordinates(n3) {
        for sign in [1.0, -1.0] {
            let start = std::time::Instant::now();
            let got = qd_b::evaluate(p, qd, (sign * hs[x], &unit(n3, x)), &moves);
            let (w, _) = check_a(&got, vs, (all, of));
            println!(
                "{at}: coordinate {x} at {:+.3e}: check (a)'s worst miss {w:.3} of its bar ({:.1} \
                 s)",
                sign * hs[x],
                start.elapsed().as_secs_f64()
            );
            worst = worst.max(w);
            if sign > 0.0 {
                guard.extend(held(&got, vs));
            }
        }
    }
    (worst, guard)
}

/// Check (a) fresh at the check geometries, and the guard (the module's
/// doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_equal_shares_are_their_terms_differences_and_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let manifest = Manifest::read(SET);
    let steps = &manifest.doc["record"]["h"];
    let vs = directions(&p);
    let mut guard = BTreeMap::new();
    for qd in &p.qd {
        let at = key(qd.contraction);
        let (worst, values) = fresh(&p, qd, &numbers(&steps[at]), &vs);
        assert!(worst <= 1.0, "{at}: check (a) misses by {worst} of its bar");
        guard.insert(format!("parts_{at}"), values);
    }
    let all = bars();
    let named: Vec<(&str, f64)> = all.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let moved = manifest.hold(&guard, &named);
    println!("the guard moved {moved:.2e}");
}

/// The guard holds the committed manifest and fails it on a changed
/// `qd_equal_point.json` or `qd_equal_b.json`; the committed parts
/// sum to the committed b^A within its bar, and each is ten bars clear in
/// some component.
#[test]
fn the_qd_equal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    for input in ["qd_equal_point.json", "qd_equal_b.json"] {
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
        let b = array(&format!("{B}_{at}.npy")).1;
        let bar = array(&format!("{B}_{at}_error_bar.npy")).1;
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
/// `qd_equal_b_shares_<sc|pc>.npy` and its bar, the sums, check (a) at
/// the check geometries, and the manifest into `qd_equal_b_shares.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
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
    let theta = theta_rows(&p);
    let b_record = Manifest::read(B).doc["record"].clone();

    let mut files = vec![
        nevpt2_cubic::path("qd_equal_point.json"),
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
        let committed = array(&format!("{B}_{at}.npy")).1;
        let committed_bar = array(&format!("{B}_{at}_error_bar.npy")).1;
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
        let of_theta = theta.start * n3..theta.end * n3;
        let theta_parts: Vec<Value> = (0..4)
            .map(|q| {
                json!({
                    "part": PARTS[q],
                    "max": max_abs(&value[q][of_theta.clone()]),
                    "max_bar": max_abs(&bar[q][of_theta.clone()]),
                })
            })
            .collect();
        println!("{at}: the θ rows' parts {theta_parts:?}");
        guard.insert(format!("parts_{at}"), values);
        record.insert(
            at.to_owned(),
            json!({
                "h": hs,
                "theta_rows": theta_parts,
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
        json!({
            "shape": [4, rows, n3],
            "blocks": lx::blocks(&p),
            "theta_rows": [theta.start, theta.end],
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
                json!({"contraction": key(c), "step_of": of.map(|s| all[s])})
            }),
        }),
    );
    Manifest::write(SET, &files, &guard, Value::Object(record));
}
