//! `common::nevpt2_cubic::qd::b` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx, "A QD state", "Dynamic weights", "The bars"): b^A
//! = D_A L[W^P]_x at the QD point at dynamic weights, SC and PC, its set
//! `qd_dynamic_b`, by `qd_equal_b`'s array, ladder, check (a) and guard
//! (`nevpt2_cubic_qd_equal_b_device.rs`'s module doc), over
//! `qd_dynamic_point.json`.
//!
//! - **The rows** (`lx::n_param_dynamic`): `lx::blocks`' four, every pair
//!   rotating (Θ), then the weights ω, a row a root, of L = Ẽ(x, ω) + z·Σ_r
//!   ω_r g_r + μ·(ω − w(E)) (`lx::evaluate_dynamic`), μ held at the
//!   point's, μ_r = −b_r (`qd::point::Point::mu`), and ω riding along A as
//!   w + s ẇ^A (`qd::b::evaluate_dynamic`). b^A's ω rows, −μ^A by eq. muA,
//!   are kept apart: the record names their offset, their largest element
//!   and bar and how many are ten bars clear.
//! - **The directions v** are `qd_unequal_lx`'s seeds over the dynamic rows,
//!   the roots' part a singlet and ω's summing to 0 ([`directions`]): L's
//!   value takes Z·g_SA's core once, which is Σ_r ω_r g_r only where Σ ω =
//!   1, and ẇ sums to 0, so along such a v the two agree.
//! - **L_x at the point is the Lagrangian's residual**: at R₀ each block's
//!   norm, the ω block's among them, at or under the recorded Z-vector
//!   residual plus √len ε, ε L_x's own rounding a row (`qd_unequal_b`'s
//!   `epsilon`: PC's two plans at the point differ by 2.8e-11 a row, and
//!   its rows' norm there is 1.4e-10 in one run and 1e-11 in the next);
//!   the Z-vector residual at or under `water::TOLERANCE`.
//! - **Check (a)**: `qd_equal_b`'s, over seven terms, the weights' term
//!   μ·(ω − w(E)) the seventh. **The steps along v** ([`steps_v`]) are
//!   each term's own at this point. Under SC E_cas is at 2⁻⁹, next 2⁻¹⁰,
//!   and E_corr at 2⁻¹⁷: along 56074 E_corr's difference stays 4.5e-9 off
//!   its share from 2⁻¹² to 2⁻¹⁵, a feature about 1e-5 wide, far under the
//!   SC widths of 5e-4 and 8e-4 along v, and at 2⁻¹⁷ and 2⁻¹⁸ it is within
//!   5e-10, its rounding; along 56071 it is at 2⁻¹⁵, within 3e-10 there, as
//!   2⁻¹⁷'s rounding, which the difference along A multiplies by 1 / h,
//!   misses check (a)'s bar there (3.3e-6 against 2.9e-6). Under PC E_cas is at 2⁻¹⁰, next 2⁻¹¹, as
//!   `qd_unequal_b`'s: a move of 2 × 2⁻⁹ changes the dropped counts. PC's
//!   E_corr is at 2⁻¹⁵, within 1e-10. Every other term, the weights' term
//!   among them, is at 2⁻¹¹, within 1e-11.
//! - **The steps along A**: SC's are `qd_unequal_b`'s rule over this
//!   point's widths, the widths taken at the point's weights. PC's is
//!   2⁻¹¹, `qd_equal_b`'s, and the dropped counts are the point's at every
//!   displacement up to 4 h = 2⁻⁹.
//!
//! Slow: `the_qd_dynamic_b_guard_fails_on_a_changed_point` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::strings::StringSet;
use fb_core::testing::fd::extrapolated;
use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::{
    BAR, CHECK, DELTA, KS, Ladder, RATIO_WINDOW, bars, check_coordinates, coordinate_widths,
    direction_widths, dot, epsilon, named, numbers, sc_step, unit,
};
use crate::nevpt2_cubic_qd_unequal_lx_device::{DIRECTIONS, key};

use common::fd;
use common::nevpt2_cubic::qd::b as qd_b;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, Contraction};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;

/// The set.
const SET: &str = "qd_dynamic_b";
/// PC's least step, bohr: 2⁻¹¹ (the module's doc).
const H_PC: f64 = 1.0 / 2048.0;
/// L's terms: `QdTerms::all`'s six less L, then the weights' term.
pub(crate) const TERMS: [&str; 7] = [
    "e_cas", "e_corr", "orbital", "ci", "pairs", "phi", "weights",
];

/// A contraction's steps along v, each of L's terms' ([`TERMS`]) among them
/// along each of [`DIRECTIONS`], and E_cas's ladder's next one (the
/// module's doc).
pub(crate) fn steps_v(c: Contraction) -> (&'static [f64], [[usize; 7]; 2], usize) {
    const T9: f64 = 0.001_953_125;
    const T10: f64 = 0.000_976_562_5;
    const T11: f64 = 0.000_488_281_25;
    const T15: f64 = 0.000_030_517_578_125;
    const T17: f64 = 0.000_007_629_394_531_25;
    match c {
        Contraction::Sc => (
            &[T11, T15, T9, T10, T17],
            [[2, 1, 0, 0, 0, 0, 0], [2, 4, 0, 0, 0, 0, 0]],
            3,
        ),
        Contraction::Pc => (
            &[T11, T15, T10],
            [[2, 1, 0, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0, 0]],
            0,
        ),
    }
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The seeded unit directions over the dynamic rows (the module's doc).
pub(crate) fn directions(p: &Point) -> Vec<Vec<f64>> {
    let w = &p.water;
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).unwrap(),
        StringSet::new(w.n_act, w.electrons.1).unwrap(),
    );
    let [count, len, _, _, nr] = lx::blocks_dynamic(p);
    let rows = lx::n_param_dynamic(p);
    DIRECTIONS
        .map(|seed| {
            let mut v = fd::direction(seed, rows);
            let ci = common::singlet(&alpha, &beta, &v[count..count + len]);
            v[count..count + len].copy_from_slice(&ci);
            let mean = v[rows - nr..].iter().sum::<f64>() / nr as f64;
            v[rows - nr..].iter_mut().for_each(|x| *x -= mean);
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.into_iter().map(|x| x / norm).collect()
        })
        .to_vec()
}

/// Check (a)'s moves along each direction: each of `steps`' stencils.
pub(crate) fn check_moves(vs: &[Vec<f64>], steps: &'static [f64]) -> Vec<(Vec<f64>, f64)> {
    vs.iter()
        .flat_map(|v| {
            steps.iter().flat_map(move |t| {
                FIRST_5
                    .points()
                    .iter()
                    .map(move |&(o, _)| (v.clone(), f64::from(o) * t))
            })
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

/// The ω block's rows in `lx::n_param_dynamic`'s order.
fn omega_rows(p: &Point) -> std::ops::Range<usize> {
    let rows = lx::n_param_dynamic(p);
    rows - p.weights.len()..rows
}

/// `qd_unequal_b`'s check (a) over [`TERMS`].
fn check_a(
    ladder: &Ladder,
    (x, n3): (usize, usize),
    v: &[f64],
    (g, g_next): (&[[f64; 7]], &[f64]),
) -> Value {
    let lhs: f64 = (v.iter().enumerate())
        .map(|(i, vi)| vi * ladder.value[i * n3 + x])
        .sum();
    let lhs_bar: f64 = (v.iter().enumerate())
        .map(|(i, vi)| vi.abs() * ladder.bar[i * n3 + x])
        .sum();
    // Each term's R, the bar the sum's spread: not fd's per-element bar.
    let richardson = |a: usize, b: usize| -> [f64; 7] {
        std::array::from_fn(|j| extrapolated(g[a][j], g[b][j]))
    };
    let (r1, r2) = (richardson(0, 1), richardson(1, 2));
    let rhs: f64 = r1.iter().sum();
    let spread = (rhs - r2.iter().sum::<f64>()).abs();
    let e_cas_ladder = (r1[0] - extrapolated(g_next[0], g_next[1])).abs();
    json!({
        "lhs": lhs,
        "lhs_bar": lhs_bar,
        "rhs": rhs,
        "terms": r1,
        "bar": lhs_bar + BAR * max_abs(&r1),
        "rhs_spread": spread,
        "e_cas_ladder": e_cas_ladder,
    })
}

/// L_x at the point, L_x·v at check (a)'s ±h geometries against the
/// committed difference of L there, and the guard (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_lagrangian_gradient_is_the_difference_at_the_check_geometries() {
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
    let vs = directions(&p);
    let mut guard = BTreeMap::new();
    for qd in &p.qd {
        let at = key(qd.contraction);
        assert!(
            qd.residual <= water::TOLERANCE,
            "{at}: the Z-vector's residual is {:e}",
            qd.residual
        );
        let e = qd_b::evaluate_dynamic(&p, qd, (0.0, &unit(n3, 0)), &[]);
        let mut from = 0;
        for (k, &len) in lx::blocks_dynamic(&p).iter().enumerate() {
            let b = &e.evaluated.gradient[from..from + len];
            from += len;
            let norm = dot(b, b).sqrt();
            let limit = qd.residual + (len as f64).sqrt() * epsilon(qd.contraction);
            println!(
                "{at}: L_x at the point, block {k}: ‖‖ {norm:.3e}, against {limit:.3e} (the \
                 residual {:.3e})",
                qd.residual
            );
            assert!(
                norm <= limit,
                "{at}: L_x's block {k} at the point is {norm:e}, past {limit:e}"
            );
        }
        let hs = numbers(&record["h"][at]);
        let mut held = Vec::new();
        for (c, &x) in checks.iter().enumerate() {
            let (h, e) = (hs[x], unit(n3, x));
            for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
                let gradient = qd_b::evaluate_dynamic(&p, qd, (sign * h, &e), &[])
                    .evaluated
                    .gradient;
                for (j, v) in vs.iter().enumerate() {
                    let got = dot(&gradient, v);
                    if side == 0 {
                        held.push(got);
                    }
                    let terms = numbers(&record["check_a"][at][c]["at_h"][side][j]);
                    let want: f64 = terms.iter().sum();
                    let limit = BAR * max_abs(&terms);
                    println!(
                        "{at}: coordinate {x} at {:+.3e}, direction {}: L_x·v {got:.10e}, the \
                         difference {want:.10e}, off {:.2e} (bar {limit:.2e})",
                        sign * h,
                        DIRECTIONS[j],
                        (got - want).abs()
                    );
                    assert!(
                        (got - want).abs() <= limit,
                        "{at}: coordinate {x} at {:+e}, direction {}: L_x·v misses the \
                         difference by {:e}",
                        sign * h,
                        DIRECTIONS[j],
                        (got - want).abs()
                    );
                }
            }
        }
        guard.insert(format!("directional_{at}"), held);
    }
    let all = bars();
    let moved = manifest.hold(&guard, &named(&all));
    println!("the guard moved {moved:.2e}");
}

/// The guard holds the committed manifest, fails it on a changed
/// `qd_dynamic_point.json`, and the committed arrays and their ω rows are
/// visible over their bars.
#[test]
fn the_qd_dynamic_b_guard_fails_on_a_changed_point() {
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
    let omega = numbers(&manifest.doc["record"]["omega_rows"]["rows"]);
    let rows = omega[0] as usize..omega[1] as usize;
    assert_eq!(rows.len(), 3, "an ω row a root");
    for c in CONTRACTIONS {
        let at = key(c);
        let (shape, value) = array(&format!("{SET}_{at}.npy"));
        let (bar_shape, bar) = array(&format!("{SET}_{at}_error_bar.npy"));
        assert_eq!(shape, bar_shape, "{at}: the array and its bar");
        assert_eq!(shape[0], rows.end, "{at}: the ω rows are the array's last");
        let visible = (value.iter().zip(&bar))
            .filter(|(v, e)| v.abs() > 10.0 * **e)
            .count();
        assert!(visible > 0, "{at}: no component is ten bars clear");
        let n3 = shape[1];
        let omega_visible = (rows.start * n3..rows.end * n3)
            .filter(|&i| value[i].abs() > 10.0 * bar[i])
            .count();
        assert!(omega_visible > 0, "{at}: no ω row is ten bars clear");
        let ratio = &manifest.doc["record"]["ratio"][at];
        let worst = numbers(&ratio["range"]);
        assert!(
            RATIO_WINDOW.0 < worst[0] && worst[1] < RATIO_WINDOW.1,
            "{at}: the ladder's ratios span {worst:?}"
        );
    }
}

/// The generator: SC's widths and steps, each contraction's ladder over
/// every coordinate into `qd_dynamic_b_<sc|pc>.npy` and its bar, check (a)
/// at the check coordinates, and the manifest into `qd_dynamic_b.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the widths, the ladder, check (a), then the files, in order"
)]
fn writes_the_difference_references() {
    /// Each of L's terms' five-point difference along each direction, at its
    /// step in `steps`, from the values and the weights' terms at
    /// [`check_moves`].
    fn along_v(e: &lx::EvaluatedDynamic, (all, steps): (&[f64], [[usize; 7]; 2])) -> Vec<[f64; 7]> {
        let per = all.len() * FIRST_5.points().len();
        let value = |k: usize, j: usize| {
            if j < 6 {
                e.evaluated.values[k][j + 1]
            } else {
                e.weights_term[k]
            }
        };
        (0..e.weights_term.len() / per)
            .map(|d| {
                std::array::from_fn(|j| {
                    let step = steps[d][j];
                    let from = d * per + step * FIRST_5.points().len();
                    // The table alone: `Sum` starts from −0.0, `accumulate` from +0.0.
                    (FIRST_5.points().iter().enumerate())
                        .map(|(k, &(_, w))| f64::from(w) * value(from + k, j))
                        .sum::<f64>()
                        / (f64::from(FIRST_5.denominator()) * all[step])
                })
            })
            .collect()
    }

    if !fd::writing() {
        return;
    }
    let p = point();
    let n3 = p.coordinates();
    let rows = lx::n_param_dynamic(&p);
    let checks = check_coordinates(n3);
    let vs = directions(&p);
    let omega = omega_rows(&p);

    let start = std::time::Instant::now();
    let widths = coordinate_widths(&p);
    println!("SC's widths: {:.1} s", start.elapsed().as_secs_f64());
    let sc_h: Vec<f64> = widths.iter().map(|&(w, _)| sc_step(w)).collect();
    for (x, ((w, k), h)) in widths.iter().zip(&sc_h).enumerate() {
        println!("sc: coordinate {x}: w {w:.3e} at perturber {k}, h {h:.3e}");
    }

    let (mut files, mut guard) = (Vec::new(), BTreeMap::new());
    let (mut ratio, mut visible, mut checked, mut steps, mut omega_of) = (
        serde_json::Map::new(),
        serde_json::Map::new(),
        serde_json::Map::new(),
        serde_json::Map::new(),
        serde_json::Map::new(),
    );
    let mut v_widths = Vec::new();
    for qd in &p.qd {
        let at = key(qd.contraction);
        let hs: Vec<f64> = match qd.contraction {
            Contraction::Sc => sc_h.clone(),
            Contraction::Pc => vec![H_PC; n3],
        };
        let mut ladder = Ladder {
            value: vec![0.0; rows * n3],
            bar: vec![0.0; rows * n3],
            ratios: (f64::INFINITY, f64::NEG_INFINITY, 0),
            visible: 0,
        };
        let (mut checks_at, mut held) = (Vec::new(), Vec::new());
        for (x, &h) in hs.iter().enumerate() {
            let start = std::time::Instant::now();
            let e = unit(n3, x);
            let check = checks.contains(&x);
            let (all, of, next_of) = steps_v(qd.contraction);
            let eps = epsilon(qd.contraction);
            let moves = if check {
                check_moves(&vs, all)
            } else {
                Vec::new()
            };
            let (mut d, mut g, mut g_next, mut at_h) = (Vec::new(), Vec::new(), Vec::new(), None);
            for k in KS {
                let s = k * h;
                let plus = qd_b::evaluate_dynamic(&p, qd, (s, &e), &moves);
                let minus = qd_b::evaluate_dynamic(&p, qd, (-s, &e), &moves);
                d.push(
                    (plus
                        .evaluated
                        .gradient
                        .iter()
                        .zip(&minus.evaluated.gradient))
                    .map(|(a, b)| (a - b) / (2.0 * s))
                    .collect::<Vec<f64>>(),
                );
                if check {
                    let mut next = of;
                    next.iter_mut().for_each(|o| o[0] = next_of);
                    for (into, steps) in [(&mut g, of), (&mut g_next, next)] {
                        let (a, b) = (along_v(&plus, (all, steps)), along_v(&minus, (all, steps)));
                        into.push(
                            (a.iter().zip(&b))
                                .map(|(a, b)| -> [f64; 7] {
                                    std::array::from_fn(|j| (a[j] - b[j]) / (2.0 * s))
                                })
                                .collect::<Vec<[f64; 7]>>(),
                        );
                        if k == 1.0 && steps == of {
                            at_h = Some(json!([a, b]));
                        }
                    }
                    if k == 1.0 {
                        held.extend(vs.iter().map(|v| dot(&plus.evaluated.gradient, v)));
                    }
                    if qd.contraction == Contraction::Sc {
                        for sign in [1.0, -1.0] {
                            let w = direction_widths(&p, (sign * s, &e), &vs);
                            for (j, w) in w.iter().enumerate() {
                                let t = all[of[j][1]];
                                assert!(
                                    2.0 * t < *w,
                                    "sc: coordinate {x} at {:e}: 2t = {:e} is past the least \
                                     width {w:e} along {}",
                                    sign * s,
                                    2.0 * t,
                                    DIRECTIONS[j]
                                );
                            }
                            v_widths.push(json!({"coordinate": x, "s": sign * s, "w": w}));
                        }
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
                let (r1, bar) = (values[i], bars[i]);
                ladder.value[i * n3 + x] = r1;
                ladder.bar[i * n3 + x] = bar;
                if r1.abs() > 10.0 * bar {
                    ladder.visible += 1;
                    if (d1 - d2).abs() > 10.0 * eps / h {
                        let r = (d4 - d2) / (d2 - d1);
                        assert!(
                            RATIO_WINDOW.0 < r && r < RATIO_WINDOW.1,
                            "{at}: row {i}, coordinate {x}: the ratio is {r:.3} (D {d1:e}, \
                             {d2:e}, {d4:e})"
                        );
                        let o = &mut ladder.ratios;
                        *o = (o.0.min(r), o.1.max(r), o.2 + 1);
                    }
                }
            }
            if check {
                let per: Vec<Value> = (0..vs.len())
                    .map(|j| {
                        let gj: Vec<[f64; 7]> = g.iter().map(|g| g[j]).collect();
                        let nj: Vec<f64> = g_next.iter().map(|g| g[j][0]).collect();
                        let c = check_a(&ladder, (x, n3), &vs[j], (&gj, &nj));
                        let (lhs, rhs, bar) = (
                            c["lhs"].as_f64().unwrap(),
                            c["rhs"].as_f64().unwrap(),
                            c["bar"].as_f64().unwrap(),
                        );
                        println!(
                            "{at}: check (a) at coordinate {x}, direction {}: ⟨b^A, v⟩ \
                             {lhs:.10e}, the difference {rhs:.10e}, off {:.2e} (bar {bar:.2e}; \
                             the difference's spread {:.2e}, E_cas's over its steps {:.2e})",
                            DIRECTIONS[j],
                            (lhs - rhs).abs(),
                            c["rhs_spread"].as_f64().unwrap(),
                            c["e_cas_ladder"].as_f64().unwrap()
                        );
                        assert!(
                            (lhs - rhs).abs() <= bar,
                            "{at}: check (a) at coordinate {x}, direction {}: off by {:e}",
                            DIRECTIONS[j],
                            (lhs - rhs).abs()
                        );
                        c
                    })
                    .collect();
                checks_at.push(json!({"directions": per, "at_h": at_h}));
            }
            println!(
                "{at}: coordinate {x} at h {h:.3e}: {:.1} s",
                start.elapsed().as_secs_f64()
            );
        }
        assert!(ladder.visible > 0, "{at}: no component is ten bars clear");
        for (file, v) in [
            (format!("{SET}_{at}.npy"), &ladder.value),
            (format!("{SET}_{at}_error_bar.npy"), &ladder.bar),
        ] {
            let path = nevpt2_cubic::path(&file);
            fb_io::npy::write_npy_c(&path, &[rows, n3], v).unwrap();
            println!("wrote {}", path.display());
            files.push(path);
        }
        let of_omega = omega.start * n3..omega.end * n3;
        let (b_omega, bar_omega) = (
            max_abs(&ladder.value[of_omega.clone()]),
            max_abs(&ladder.bar[of_omega.clone()]),
        );
        let omega_visible = (of_omega)
            .filter(|&i| ladder.value[i].abs() > 10.0 * ladder.bar[i])
            .count();
        println!(
            "{at}: max |b| {:.3e}, max bar {:.3e}, {} components ten bars clear, ratios {:?}; \
             the ω rows: max |b_ω| {b_omega:.3e}, max bar {bar_omega:.3e}, {omega_visible} ten \
             bars clear",
            max_abs(&ladder.value),
            max_abs(&ladder.bar),
            ladder.visible,
            ladder.ratios
        );
        assert!(omega_visible > 0, "{at}: no ω row is ten bars clear");
        ratio.insert(
            at.to_owned(),
            json!({"range": [ladder.ratios.0, ladder.ratios.1], "checked": ladder.ratios.2}),
        );
        visible.insert(at.to_owned(), json!(ladder.visible));
        checked.insert(at.to_owned(), json!(checks_at));
        steps.insert(at.to_owned(), json!(hs));
        omega_of.insert(
            at.to_owned(),
            json!({"max": b_omega, "max_bar": bar_omega, "visible": omega_visible}),
        );
        guard.insert(format!("directional_{at}"), held);
    }

    let record = json!({
        "case": p.case.name,
        "weights": p.weights,
        "mu": {"sc": p.mu[0], "pc": p.mu[1]},
        "ks": KS,
        "h": steps,
        "epsilon": {"sc": epsilon(Contraction::Sc), "pc": epsilon(Contraction::Pc)},
        "sc_widths": {
            "delta": DELTA,
            "of": "the least √(2 N / N″) over every root's own SC norms along the coordinate's line at the point's weights, its perturber's index in QdMoved::own_norms' order",
            "w": widths.iter().map(|w| w.0).collect::<Vec<f64>>(),
            "perturber": widths.iter().map(|w| w.1).collect::<Vec<usize>>(),
            "along_v": v_widths,
        },
        "layout": {
            "shape": [rows, n3],
            "blocks": lx::blocks_dynamic(&p),
            "columns": "3 A + k",
        },
        "omega_rows": {
            "rows": [omega.start, omega.end],
            "of": "b^A_ω = −μ^A (eq. muA), L_ω = p_r + a_r + μ_r with μ held at the point's",
            "sc": omega_of["sc"],
            "pc": omega_of["pc"],
        },
        "ratio": ratio,
        "ratio_window": [RATIO_WINDOW.0, RATIO_WINDOW.1],
        "visible": visible,
        "check_a": {
            "coordinates": checks,
            "seeds": CHECK,
            "directions": DIRECTIONS,
            "steps": CONTRACTIONS.map(|c| {
                let (all, of, next) = steps_v(c);
                json!({
                    "contraction": key(c),
                    "step_of": of.map(|along| along.map(|s| all[s])),
                    "e_cas_next": all[next],
                })
            }),
            "bar": BAR,
            "terms": TERMS,
            "sc": checked["sc"],
            "pc": checked["pc"],
        },
    });
    let mut inputs = p.case.inputs();
    inputs.push(nevpt2_cubic::path("qd_dynamic_point.json"));
    inputs.extend(files);
    Manifest::write(SET, &inputs, &guard, record);
}
