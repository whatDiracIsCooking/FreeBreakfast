//! `common::nevpt2_cubic::qd::b` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, eq. zetax, "A QD
//! state", "Open shells", "The bars"): b^A = D_A L[W^P]_x at the SA-3 of
//! doublets' QD point, SC alone, its set `qd_doublet_b`, by `qd_equal_b`'s
//! array, steps along v, check (a) and guard
//! (`nevpt2_cubic_qd_equal_b_device.rs`'s module doc), over
//! `qd_doublet_point.json`:
//!
//! - **Every line and direction keeps the point's irreps**: the point is
//!   Cs, so `qd::b::cross_irrep` marks the orbital rows across the irreps,
//!   each root's rows over the other irrep's determinants and the θ row of
//!   the pair of roots of different irreps, which check (a)'s directions
//!   (`qd_unequal_lx`'s, the roots' part at S = ½, then those rows zeroed)
//!   and the array zero; the coordinate lines, the ladder's and check
//!   (a)'s, are their in-plane parts (`qd::b::in_plane`). The array is
//!   b^A's in-plane share in the irreps' rows.
//! - **The steps**: each coordinate's h the largest 2⁻ⁿ, n ≥ 10, whose
//!   reach 4h is under w / 2, w the least √(2 N / N″) over every root's own
//!   SC norms along its line (`qd_unequal_b`'s rule from 2⁻¹⁰, not 2⁻¹³:
//!   at 2⁻¹³ one component's differences cleared 10 ε / h, so the ladder's
//!   ratio checked one), every 4h under 6.25e-3 bohr; along v `qd_equal_b`'s
//!   (`steps_v`), E_corr's 2t under the least w along each v at every ±k
//!   geometry, which the generator holds.
//! - **L_x at the point is the Lagrangian's residual**: every block's norm
//!   at or under the recorded Z-vector residual plus `qd_unequal_lx`'s
//!   rounding; the Z-vector residual at or under `water::TOLERANCE`.
//! - **Check (a)**: L_x·v at each check coordinate's ±h against the
//!   committed sum of L's terms' five-point differences along v there,
//!   within 1e-7 of the largest term's, and in the generator ⟨b^A, v⟩
//!   against the Richardson difference of those along A.
//! - **The ladder's ratio** within 4 ± a fifth for every component above
//!   ten bars whose differences resolve, and **the guard** against a
//!   changed `qd_doublet_point.json`; the record names the θ rows and how
//!   many are ten bars clear.
//!
//! Slow: `the_qd_doublet_b_guard_fails_on_a_changed_point` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_doublet_zc_device::widths;
use crate::nevpt2_cubic_qd_equal_b_device::{steps_v, theta_rows};
use crate::nevpt2_cubic_qd_unequal_b_device::{
    BAR, CHECK, DELTA, KS, Ladder, RATIO_WINDOW, check_a, check_coordinates, check_moves,
    direction_widths, dot, epsilon, numbers, unit,
};
use crate::nevpt2_cubic_qd_unequal_lx_device::{AT_POINT, DIRECTIONS, directions};

use common::fd;
use common::nevpt2_cubic::qd::b::{self as qd_b, cross_irrep, in_plane};
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, Contraction};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;

/// The set.
const SET: &str = "qd_doublet_b";
/// The reach past which the SA-3 nears another minimum, bohr.
const REACH: f64 = 6.25e-3;
/// SC's steps are 2⁻ⁿ from n = 10 down (the module's doc).
const SC_FROM: i32 = 10;
/// The guard's bar on L_x·v: the same arithmetic at the same inputs.
const GUARD: [(&str, f64); 1] = [("directional_sc", 1e-9)];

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

/// SC's step under the least width `w`: the largest 2⁻ⁿ, n ≥ [`SC_FROM`],
/// with 4h under w / 2.
fn sc_step(w: f64) -> f64 {
    let mut n = SC_FROM;
    while 8.0 * 2.0_f64.powi(-n) >= w {
        n += 1;
    }
    2.0_f64.powi(-n)
}

/// Coordinate `x`'s line: e_x's in-plane part.
fn line(p: &Point, x: usize) -> Vec<f64> {
    in_plane(p, &unit(p.coordinates(), x))
}

/// Check (a)'s unit directions, `qd_unequal_lx`'s with their rows across
/// the irreps zeroed.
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

/// A committed array, `[n_param, 3 n_atom]`.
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

/// L_x at the point, L_x·v at check (a)'s ±h geometries against the
/// committed difference of L there, and the guard (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_doublet_lagrangian_gradient_is_the_difference_at_the_check_geometries() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = point();
    let manifest = Manifest::read(SET);
    let record = &manifest.doc["record"];
    let n3 = p.coordinates();
    let checks = check_coordinates(n3);
    assert_eq!(
        checks.iter().map(|&x| x as f64).collect::<Vec<f64>>(),
        numbers(&record["check_a"]["coordinates"]),
        "check (a)'s coordinates are the generator's"
    );
    let vs = kept_directions(&p);
    let qd = sc(&p);
    assert!(
        qd.residual <= water::TOLERANCE,
        "sc: the Z-vector's residual is {:e}",
        qd.residual
    );
    let e = qd_b::evaluate(&p, qd, (0.0, &line(&p, 0)), &[]);
    let mut from = 0;
    for (k, len) in lx::blocks(&p).iter().enumerate() {
        let b = &e.gradient[from..from + len];
        from += len;
        let norm = dot(b, b).sqrt();
        println!(
            "sc: L_x at the point, block {k}: ‖‖ {norm:.3e}, against the residual {:.3e}",
            qd.residual
        );
        assert!(
            norm <= qd.residual + AT_POINT,
            "sc: L_x's block {k} at the point is {norm:e}, past the residual {:e}",
            qd.residual
        );
    }
    let hs = numbers(&record["h"]["sc"]);
    let mut held = Vec::new();
    for (c, &x) in checks.iter().enumerate() {
        let (h, e) = (hs[x], line(&p, x));
        for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
            let gradient = qd_b::evaluate(&p, qd, (sign * h, &e), &[]).gradient;
            for (j, v) in vs.iter().enumerate() {
                let got = dot(&gradient, v);
                if side == 0 {
                    held.push(got);
                }
                let terms = numbers(&record["check_a"]["sc"][c]["at_h"][side][j]);
                let want: f64 = terms.iter().sum();
                let limit = BAR * max_abs(&terms);
                println!(
                    "sc: coordinate {x} at {:+.3e}, direction {}: L_x·v {got:.10e}, the \
                     difference {want:.10e}, off {:.2e} (bar {limit:.2e})",
                    sign * h,
                    DIRECTIONS[j],
                    (got - want).abs()
                );
                assert!(
                    (got - want).abs() <= limit,
                    "sc: coordinate {x} at {:+e}, direction {}: L_x·v misses the difference by \
                     {:e}",
                    sign * h,
                    DIRECTIONS[j],
                    (got - want).abs()
                );
            }
        }
    }
    let guard = BTreeMap::from([("directional_sc".to_owned(), held)]);
    let moved = manifest.hold(&guard, &GUARD);
    println!("the guard moved {moved:.2e}");
}

/// The guard holds the committed manifest, fails it on a changed
/// `qd_doublet_point.json`, and the committed array is visible over its
/// bar, its cross-irrep rows zero.
#[test]
fn the_qd_doublet_b_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    let mut doc = manifest.doc.clone();
    let point = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_doublet_point.json"))
        .expect("qd_doublet_point.json is an input")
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
        "the digest's message names qd_doublet_point.json and the command: {e}"
    );
    let (shape, value) = array(&format!("{SET}_sc.npy"));
    let (bar_shape, bar) = array(&format!("{SET}_sc_error_bar.npy"));
    assert_eq!(shape, bar_shape, "the array and its bar");
    let visible = (value.iter().zip(&bar))
        .filter(|(v, e)| v.abs() > 10.0 * **e)
        .count();
    assert!(visible > 0, "no component is ten bars clear");
    let zero = numbers(&manifest.doc["record"]["cross_irrep_rows"]);
    let n3 = shape[1];
    for &row in &zero {
        let row = row as usize;
        assert!(
            value[row * n3..(row + 1) * n3].iter().all(|&v| v == 0.0),
            "the cross-irrep row {row} is zero"
        );
    }
    let ratio = &manifest.doc["record"]["ratio"]["sc"];
    let worst = numbers(&ratio["range"]);
    assert!(
        RATIO_WINDOW.0 < worst[0] && worst[1] < RATIO_WINDOW.1,
        "the ladder's ratios span {worst:?}"
    );
}

/// The generator: SC's widths and steps, the ladder over every
/// coordinate's in-plane line into `qd_doublet_b_sc.npy` and its bar, check
/// (a) at the check coordinates, and the manifest into `qd_doublet_b.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the widths, the ladder, check (a), then the files, in order"
)]
fn writes_the_difference_references() {
    /// Each of L's terms' five-point difference along each direction, at its
    /// step in `steps`, from the values at `check_moves`.
    fn along_v(values: &[[f64; 7]], (all, steps): (&[f64], [usize; 6])) -> Vec<[f64; 6]> {
        let per = all.len() * FIRST_5.points().len();
        values
            .chunks(per)
            .map(|at| {
                std::array::from_fn(|j| {
                    let step = steps[j];
                    let t = all[step];
                    let at =
                        &at[step * FIRST_5.points().len()..(step + 1) * FIRST_5.points().len()];
                    // The table alone: `Sum` starts from −0.0, `accumulate` from +0.0.
                    (FIRST_5.points().iter().zip(at))
                        .map(|(&(_, w), v)| f64::from(w) * v[j + 1])
                        .sum::<f64>()
                        / (f64::from(FIRST_5.denominator()) * t)
                })
            })
            .collect()
    }

    if !fd::writing() {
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

    let start = std::time::Instant::now();
    let widths = widths(&p);
    println!("SC's widths: {:.1} s", start.elapsed().as_secs_f64());
    let hs: Vec<f64> = widths.iter().map(|&(w, _)| sc_step(w)).collect();
    for (x, ((w, k), h)) in widths.iter().zip(&hs).enumerate() {
        println!("sc: coordinate {x}: w {w:.3e} at perturber {k}, h {h:.3e}");
        assert!(
            KS[2] * h <= REACH,
            "coordinate {x}: 4h reaches past {REACH:e}"
        );
    }

    let mut ladder = Ladder {
        value: vec![0.0; rows * n3],
        bar: vec![0.0; rows * n3],
        ratios: (f64::INFINITY, f64::NEG_INFINITY, 0),
        visible: 0,
    };
    let (all, of, next_of) = steps_v(Contraction::Sc);
    let eps = epsilon(Contraction::Sc);
    let (mut checks_at, mut held, mut v_widths) = (Vec::new(), Vec::new(), Vec::new());
    for (x, &h) in hs.iter().enumerate() {
        let start = std::time::Instant::now();
        let e = line(&p, x);
        let check = checks.contains(&x);
        let moves = if check {
            check_moves(&vs, all)
        } else {
            Vec::new()
        };
        let (mut d, mut g, mut g_next, mut at_h) = (Vec::new(), Vec::new(), Vec::new(), None);
        for k in KS {
            let s = k * h;
            let plus = qd_b::evaluate(&p, qd, (s, &e), &moves);
            let minus = qd_b::evaluate(&p, qd, (-s, &e), &moves);
            d.push(
                (plus.gradient.iter().zip(&minus.gradient))
                    .map(|(a, b)| (a - b) / (2.0 * s))
                    .collect::<Vec<f64>>(),
            );
            if check {
                let mut next = of;
                next[0] = next_of;
                for (into, steps) in [(&mut g, of), (&mut g_next, next)] {
                    let (a, b) = (
                        along_v(&plus.values, (all, steps)),
                        along_v(&minus.values, (all, steps)),
                    );
                    into.push(
                        (a.iter().zip(&b))
                            .map(|(a, b)| -> [f64; 6] {
                                std::array::from_fn(|j| (a[j] - b[j]) / (2.0 * s))
                            })
                            .collect::<Vec<[f64; 6]>>(),
                    );
                    if k == 1.0 && steps == of {
                        at_h = Some(json!([a, b]));
                    }
                }
                if k == 1.0 {
                    held.extend(vs.iter().map(|v| dot(&plus.gradient, v)));
                }
                for sign in [1.0, -1.0] {
                    let w = direction_widths(&p, (sign * s, &e), &vs);
                    let t = all[of[1]];
                    for (j, w) in w.iter().enumerate() {
                        assert!(
                            2.0 * t < *w,
                            "sc: coordinate {x} at {:e}: 2t = {:e} is past the least width \
                             {w:e} along {}",
                            sign * s,
                            2.0 * t,
                            DIRECTIONS[j]
                        );
                    }
                    v_widths.push(json!({"coordinate": x, "s": sign * s, "w": w}));
                }
            }
        }
        let (values, bars) = fb_core::testing::fd::Ladder {
            d: [&d[0][..], &d[1][..], &d[2][..]],
            h,
            derivative: 1,
            sigma: &[eps],
        }
        .richardson();
        // The ratio's window, and its reading only past ten bars, are not fd's.
        for (i, ((&d1, &d2), &d4)) in d[0].iter().zip(&d[1]).zip(&d[2]).enumerate() {
            if cross[i] {
                continue;
            }
            let (r1, bar) = (values[i], bars[i]);
            ladder.value[i * n3 + x] = r1;
            ladder.bar[i * n3 + x] = bar;
            if r1.abs() > 10.0 * bar {
                ladder.visible += 1;
                if (d1 - d2).abs() > 10.0 * eps / h {
                    let r = (d4 - d2) / (d2 - d1);
                    assert!(
                        RATIO_WINDOW.0 < r && r < RATIO_WINDOW.1,
                        "sc: row {i}, coordinate {x}: the ratio is {r:.3} (D {d1:e}, {d2:e}, \
                         {d4:e})"
                    );
                    let o = &mut ladder.ratios;
                    *o = (o.0.min(r), o.1.max(r), o.2 + 1);
                }
            }
        }
        if check {
            let per: Vec<Value> = (0..vs.len())
                .map(|j| {
                    let gj: Vec<[f64; 6]> = g.iter().map(|g| g[j]).collect();
                    let nj: Vec<f64> = g_next.iter().map(|g| g[j][0]).collect();
                    let c = check_a(&ladder, (x, n3), &vs[j], (&gj, &nj));
                    let (lhs, rhs, bar) = (
                        c["lhs"].as_f64().unwrap(),
                        c["rhs"].as_f64().unwrap(),
                        c["bar"].as_f64().unwrap(),
                    );
                    println!(
                        "sc: check (a) at coordinate {x}, direction {}: ⟨b^A, v⟩ {lhs:.10e}, the \
                         difference {rhs:.10e}, off {:.2e} (bar {bar:.2e}; the difference's \
                         spread {:.2e}, E_cas's over its steps {:.2e})",
                        DIRECTIONS[j],
                        (lhs - rhs).abs(),
                        c["rhs_spread"].as_f64().unwrap(),
                        c["e_cas_ladder"].as_f64().unwrap()
                    );
                    assert!(
                        (lhs - rhs).abs() <= bar,
                        "sc: check (a) at coordinate {x}, direction {}: off by {:e}",
                        DIRECTIONS[j],
                        (lhs - rhs).abs()
                    );
                    c
                })
                .collect();
            checks_at.push(json!({"directions": per, "at_h": at_h}));
        }
        println!(
            "sc: coordinate {x} at h {h:.3e}: {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
    assert!(ladder.visible > 0, "sc: no component is ten bars clear");
    let mut files = Vec::new();
    for (file, v) in [
        (format!("{SET}_sc.npy"), &ladder.value),
        (format!("{SET}_sc_error_bar.npy"), &ladder.bar),
    ] {
        let path = nevpt2_cubic::path(&file);
        fb_io::npy::write_npy_c(&path, &[rows, n3], v).unwrap();
        println!("wrote {}", path.display());
        files.push(path);
    }
    let of_theta = theta.start * n3..theta.end * n3;
    let (b_theta, bar_theta) = (
        max_abs(&ladder.value[of_theta.clone()]),
        max_abs(&ladder.bar[of_theta.clone()]),
    );
    let theta_visible = (of_theta)
        .filter(|&i| ladder.value[i].abs() > 10.0 * ladder.bar[i])
        .count();
    println!(
        "sc: max |b| {:.3e}, max bar {:.3e}, {} components ten bars clear, ratios {:?}; the θ \
         rows: max |b_θ| {b_theta:.3e}, max bar {bar_theta:.3e}, {theta_visible} ten bars clear",
        max_abs(&ladder.value),
        max_abs(&ladder.bar),
        ladder.visible,
        ladder.ratios
    );
    let cross_rows: Vec<usize> = (0..rows).filter(|&i| cross[i]).collect();
    let record = json!({
        "case": p.case.name,
        "weights": p.weights,
        "contractions": ["sc"],
        "ks": KS,
        "h": {"sc": hs},
        "epsilon": {"sc": eps},
        "sc_widths": {
            "delta": DELTA,
            "of": "the least √(2 N / N″) over every root's own SC norms along the coordinate's in-plane line, its perturber's index in QdMoved::own_norms' order",
            "w": widths.iter().map(|w| w.0).collect::<Vec<f64>>(),
            "perturber": widths.iter().map(|w| w.1).collect::<Vec<usize>>(),
            "along_v": v_widths,
        },
        "layout": {
            "shape": [rows, n3],
            "blocks": lx::blocks(&p),
            "columns": "3 A + k, each coordinate's in-plane line",
        },
        "cross_irrep_rows": cross_rows,
        "theta_rows": {
            "rows": [theta.start, theta.end],
            "pairs": "r < s in order, (0, 1), (0, 2), (1, 2)",
            "of": "b^A_θ, for ζ^A = −b^A_θsr / (E_r − E_s)",
            "sc": {"max": b_theta, "max_bar": bar_theta, "visible": theta_visible},
        },
        "ratio": {"sc": {"range": [ladder.ratios.0, ladder.ratios.1], "checked": ladder.ratios.2}},
        "ratio_window": [RATIO_WINDOW.0, RATIO_WINDOW.1],
        "visible": {"sc": ladder.visible},
        "check_a": {
            "coordinates": checks,
            "seeds": CHECK,
            "directions": DIRECTIONS,
            "kept_irreps": true,
            "steps": [json!({"contraction": "sc", "step_of": of.map(|s| all[s]), "e_cas_next": all[next_of]})],
            "bar": BAR,
            "terms": ["e_cas", "e_corr", "orbital", "ci", "pairs", "phi"],
            "sc": checks_at,
        },
    });
    let guard = BTreeMap::from([("directional_sc".to_owned(), held)]);
    let mut inputs = p.case.inputs();
    inputs.push(nevpt2_cubic::path("qd_doublet_point.json"));
    inputs.extend(files);
    Manifest::write(SET, &inputs, &guard, record);
}
