//! `common::nevpt2_cubic::qd::b_shares` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eqs. bx and zetax, "A QD
//! state", "Open shells", "The bars"): b^A apart by L[W^P]'s parts at the
//! SA-3 of doublets' QD point, SC alone, its set `qd_doublet_b_shares`, by
//! `qd_equal_b_shares`' arrays, sums, θ rows, check (a) and guard
//! (`nevpt2_cubic_qd_equal_b_shares_device.rs`'s module doc) over
//! `qd_doublet_point.json` and `qd_doublet_b.json`:
//!
//! - **The ladder, the lines and the directions are `qd_doublet_b`'s**:
//!   its steps along each coordinate (the record's `h`), each coordinate's
//!   line its in-plane part (`qd::b::in_plane`), check (a)'s directions with
//!   their rows across the irreps zeroed, and each of L's terms' own step
//!   along v (`steps_v`).
//! - **The rows across the irreps** (`qd::b::cross_irrep`) are zero in
//!   every part, so the parts sum to the committed b^A, whose rows there
//!   are zero too.
//!
//! Slow: `the_qd_doublet_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_equal_b_device::{steps_v, theta_rows};
use crate::nevpt2_cubic_qd_unequal_b_device::{
    BAR, KS, RATIO_WINDOW, check_coordinates, check_moves, dot, epsilon, numbers, unit,
};
use crate::nevpt2_cubic_qd_unequal_b_shares_device::{TERM_NAMES, check_a, held, sum_off};
use crate::nevpt2_cubic_qd_unequal_lx_device::{DIRECTIONS, directions};

use common::fd;
use common::nevpt2_cubic::qd::b::{self as qd_b, cross_irrep, in_plane};
use common::nevpt2_cubic::qd::b_shares::{self, PARTS, TERMS};
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;

/// The set.
const SET: &str = "qd_doublet_b_shares";
/// b^A's set, whose ladder this one takes.
const B: &str = "qd_doublet_b";
/// The guard's bar: the same arithmetic at the same inputs.
const GUARD: [(&str, f64); 1] = [("parts_sc", 1e-9)];

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::doublet();
    println!(
        "the doublets' QD point: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    p
}

/// SC's state, the set's one.
fn sc(p: &Point) -> &Qd {
    let qd = &p.qd[0];
    assert_eq!(qd.contraction, Contraction::Sc, "SC is the point's first");
    qd
}

/// Coordinate `x`'s line: e_x's in-plane part.
fn line(p: &Point, x: usize) -> Vec<f64> {
    in_plane(p, &unit(p.coordinates(), x))
}

/// Check (a)'s unit directions, `qd_unequal_lx`'s with their rows across
/// the irreps zeroed (`qd_doublet_b`'s).
fn kept_directions(p: &Point) -> Vec<Vec<f64>> {
    let cross = cross_irrep(p);
    directions(p)
        .into_iter()
        .map(|mut v| {
            v.iter_mut()
                .zip(&cross)
                .filter(|(_, c)| **c)
                .for_each(|(x, _)| *x = 0.0);
            let norm = dot(&v, &v).sqrt();
            v.into_iter().map(|x| x / norm).collect()
        })
        .collect()
}

/// A committed `[n_param, 3 n_atom]` array of b^A's set.
fn committed_b(file: &str) -> Vec<f64> {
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

/// Check (a) fresh at R₀ ± h A for each check coordinate, at
/// `qd_doublet_b`'s steps `hs` along the in-plane lines, and the guard (the
/// module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_doublet_shares_are_their_terms_differences_and_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let qd = sc(&p);
    let manifest = Manifest::read(SET);
    let hs = numbers(&manifest.doc["record"]["h"]["sc"]);
    let vs = kept_directions(&p);
    let (all, of, _) = steps_v(Contraction::Sc);
    let moves = check_moves(&vs, all);
    let (mut worst, mut values) = (0.0_f64, Vec::new());
    for x in check_coordinates(p.coordinates()) {
        for sign in [1.0, -1.0] {
            let start = std::time::Instant::now();
            let got = qd_b::evaluate(&p, qd, (sign * hs[x], &line(&p, x)), &moves);
            let (w, _) = check_a(&got, &vs, (all, of));
            println!(
                "sc: coordinate {x} at {:+.3e}: check (a)'s worst miss {w:.3} of its bar ({:.1} s)",
                sign * hs[x],
                start.elapsed().as_secs_f64()
            );
            worst = worst.max(w);
            if sign > 0.0 {
                values.extend(held(&got, &vs));
            }
        }
    }
    assert!(worst <= 1.0, "sc: check (a) misses by {worst} of its bar");
    let guard = BTreeMap::from([("parts_sc".to_owned(), values)]);
    let moved = manifest.hold(&guard, &GUARD);
    println!("the guard moved {moved:.2e}");
}

/// The guard holds the committed manifest and fails it on a changed
/// `qd_doublet_point.json` or `qd_doublet_b.json`; the committed parts sum
/// to the committed b^A within its bar, each is ten bars clear in some
/// component, and their rows across the irreps are zero.
#[test]
fn the_qd_doublet_shares_sum_to_b_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    for input in ["qd_doublet_point.json", "qd_doublet_b.json"] {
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
    let shares = b_shares::read(SET, Contraction::Sc);
    let b = committed_b(&format!("{B}_sc.npy"));
    let bar = committed_b(&format!("{B}_sc_error_bar.npy"));
    assert_eq!(
        b.len(),
        shares.shape[0] * shares.shape[1],
        "sc: b^A's shape"
    );
    let off = sum_off(&shares.value, &b, &bar);
    println!("sc: the parts' sum misses the committed b^A by {off:.3} of its bar");
    assert!(
        off <= 1.0,
        "sc: the parts' sum misses b^A by {off} of its bar"
    );
    let n3 = shares.shape[1];
    let zero = numbers(&manifest.doc["record"]["cross_irrep_rows"]);
    for (k, name) in PARTS.iter().enumerate() {
        let visible = (shares.value[k].iter().zip(&shares.bar[k]))
            .filter(|(v, e)| v.abs() > 10.0 * **e)
            .count();
        assert!(visible > 0, "sc: no component of {name} is ten bars clear");
        for &row in &zero {
            let row = row as usize;
            assert!(
                shares.value[k][row * n3..(row + 1) * n3]
                    .iter()
                    .all(|&v| v == 0.0),
                "sc: {name}'s cross-irrep row {row} is zero"
            );
        }
    }
}

/// The generator: SC's parts on b^A's ladder along the in-plane lines into
/// `qd_doublet_b_shares_sc.npy` and its bar, the sums, check (a) at the
/// check geometries, and the manifest into `qd_doublet_b_shares.json`.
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
    let qd = sc(&p);
    let n3 = p.coordinates();
    let rows = lx::n_param(&p);
    let checks = check_coordinates(n3);
    let vs = kept_directions(&p);
    let theta = theta_rows(&p);
    let cross = cross_irrep(&p);
    let b_record = Manifest::read(B).doc["record"].clone();
    let hs = numbers(&b_record["h"]["sc"]);
    let eps = epsilon(Contraction::Sc);
    let (all, of, _) = steps_v(Contraction::Sc);
    let check_moves_v = check_moves(&vs, all);

    let mut value: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; rows * n3]);
    let mut bar: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; rows * n3]);
    let mut b_run = vec![0.0; rows * n3];
    let (mut visible, mut ratios) = ([0_usize; 4], (f64::INFINITY, f64::NEG_INFINITY, 0));
    let (mut same_run, mut worst_a, mut checked, mut values) =
        (0.0_f64, 0.0_f64, Vec::new(), Vec::new());
    for (x, &h) in hs.iter().enumerate() {
        let start = std::time::Instant::now();
        let e = line(&p, x);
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
                        "sc: check (a) at coordinate {x}, {:+.3e}: worst miss {w:.3} of its bar",
                        sign * s
                    );
                    assert!(w <= 1.0, "sc: check (a) at coordinate {x} misses by {w}");
                    worst_a = worst_a.max(w);
                    checked.push(json!({"coordinate": x, "s": sign * s, "rows": rows}));
                }
                values.extend(held(&plus, &vs));
            }
        }
        for i in (0..rows).filter(|&i| !cross[i]) {
            let at_i = i * n3 + x;
            b_run[at_i] = fb_core::testing::fd::extrapolated(d_total[0][i], d_total[1][i]);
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
                            "sc: {} row {i}, coordinate {x}: the ratio is {r:.3} (D {d1:e}, \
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
            "sc: coordinate {x} at h {h:.3e}: {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
    let committed = committed_b(&format!("{B}_sc.npy"));
    let committed_bar = committed_b(&format!("{B}_sc_error_bar.npy"));
    let off = sum_off(&value, &committed, &committed_bar);
    println!(
        "sc: the parts' sum misses the same run's b^A by {same_run:.3} of twice its rounding and \
         the committed b^A by {off:.3} of its bar; visible {visible:?}; ratios {ratios:?}; check \
         (a)'s worst {worst_a:.3} of its bar"
    );
    assert!(
        same_run <= 1.0,
        "sc: the parts miss the run's b^A by {same_run}"
    );
    assert!(off <= 1.0, "sc: the parts miss the committed b^A by {off}");
    for (q, name) in PARTS.iter().enumerate() {
        assert!(
            visible[q] > 0,
            "sc: no component of {name} is ten bars clear"
        );
    }
    let mut files = vec![
        nevpt2_cubic::path("qd_doublet_point.json"),
        nevpt2_cubic::path(&format!("{B}.json")),
    ];
    let stem = b_shares::stem(SET, Contraction::Sc);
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
        nevpt2_cubic::path(&format!("{B}_sc.npy")),
        nevpt2_cubic::path(&format!("{B}_sc_error_bar.npy")),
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
    println!("sc: the θ rows' parts {theta_parts:?}");
    let cross_rows: Vec<usize> = (0..rows).filter(|&i| cross[i]).collect();
    let record = json!({
        "case": p.case.name,
        "contractions": ["sc"],
        "h": {"sc": hs},
        "sc": {
            "theta_rows": theta_parts,
            "visible": visible,
            "ratio": {"range": [ratios.0, ratios.1], "checked": ratios.2},
            "same_run_sum": same_run,
            "committed_sum": off,
            "check_a": {"worst": worst_a, "at": checked},
        },
        "parts": PARTS,
        "part_terms": TERMS
            .iter()
            .map(|t| t.iter().map(|&k| TERM_NAMES[k]).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        "ks": KS,
        "layout": {
            "shape": [4, rows, n3],
            "blocks": lx::blocks(&p),
            "theta_rows": [theta.start, theta.end],
            "columns": "3 A + k, each coordinate's in-plane line",
        },
        "cross_irrep_rows": cross_rows,
        "check_a": {
            "coordinates": checks,
            "directions": DIRECTIONS,
            "kept_irreps": true,
            "bar": BAR,
            "terms": TERM_NAMES,
            "steps": [json!({"contraction": "sc", "step_of": of.map(|s| all[s])})],
        },
    });
    let guard = BTreeMap::from([("parts_sc".to_owned(), values)]);
    Manifest::write(SET, &files, &guard, record);
}
