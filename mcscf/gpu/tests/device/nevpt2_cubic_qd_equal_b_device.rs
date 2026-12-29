//! `common::nevpt2_cubic::qd::b` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx, eq. zetax, "A QD state", "The bars"): b^A = D_A
//! L[W^P]_x at the equal-weight QD point, SC and PC, its set `qd_equal_b`,
//! by `qd_unequal_b`'s array, steps, check (a) and guard
//! (`nevpt2_cubic_qd_unequal_b_device.rs`'s module doc), over
//! `qd_equal_point.json`.
//!
//! - **The θ rows**: every pair is an equal one, so `lx::blocks`' third
//!   block is the three equal-weight rotations θ_sr, r < s, each row τ_sr =
//!   c_s·g_r − c_r·g_s. b^A's rows there are b^A_θ, kept apart for ζ^A =
//!   −b^A_θsr / (E_r − E_s) (eq. zetax): the record names their offset and
//!   their largest element and bar under each contraction.
//! - **PC's step is 2⁻¹¹**, not `qd_unequal_b`'s 2⁻¹³: at 2⁻¹³ no
//!   component's |D(h) − D(2h)| cleared 10 ε / h (8e-6 at PC's ε), so the
//!   ladder's ratio checked none; at 2⁻¹¹ its floor is a quarter of that
//!   and the differences sixteen times larger, and 118 components' ratios
//!   are checked. SC's steps are `qd_unequal_b`'s rule over this point's
//!   widths, 2⁻¹³ on every coordinate, where three components resolve.
//! - **L_x at the point is the Lagrangian's residual**: at R₀, every
//!   block's norm (κ_nr, the roots, θ, κ_oo) at or under the recorded
//!   Z-vector residual plus `qd_unequal_lx`'s rounding, the θ block ζ's
//!   closed form at the point; the Z-vector residual at or under
//!   `water::TOLERANCE`.
//! - **Check (a), b^A's forward**: L_x·v at each check coordinate's ±h
//!   against the committed sum of L's terms' five-point differences along v
//!   there, within 1e-7 of the largest term's, and in the generator ⟨b^A,
//!   v⟩ against the Richardson difference of those along A. **The steps
//!   along v** ([`steps_v`]) are each term's own, from its ladder at this
//!   point, at the check coordinates' first step: E_cas 2⁻⁹, its next
//!   2⁻¹⁰, where its difference is at its rounding on 114 Eh (within
//!   6e-11 of its share, 1.6e-10 at 2⁻¹¹) and PC's dropped counts hold
//!   over the stencil; E_corr 2⁻¹⁵, where SC's is within 4e-11 (1.4e-9 at
//!   2⁻¹³, past the bar's 1.2e-9, falling as t⁴; PC's within 3e-11 from
//!   2⁻¹⁰ on), its 2t under SC's least width along each v, which the
//!   generator holds; the rest 2⁻¹¹, each within 5e-12. One `steps_v` for
//!   SC and PC, as the shares' ladders agree.
//!
//! Slow: `the_qd_equal_b_guard_fails_on_a_changed_point` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_device::{
    BAR, CHECK, DELTA, KS, Ladder, RATIO_WINDOW, bars, check_a, check_coordinates, check_moves,
    coordinate_widths, direction_widths, dot, epsilon, named, numbers, sc_step, unit,
};
use crate::nevpt2_cubic_qd_unequal_lx_device::{AT_POINT, DIRECTIONS, directions, key};

use common::fd;
use common::nevpt2_cubic::qd::b as qd_b;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, Contraction};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;

/// The set.
const SET: &str = "qd_equal_b";
/// PC's least step, bohr: 2⁻¹¹ (the module's doc).
const H_PC: f64 = 1.0 / 2048.0;

/// A contraction's steps along v, each of L's terms' among them (E_cas,
/// E_corr, Z, z, Θ ζ, z^c) and E_cas's ladder's next one (the module's
/// doc): E_cas 2⁻⁹ (next 2⁻¹⁰), E_corr 2⁻¹⁵ and the rest 2⁻¹¹, under SC
/// and PC alike.
pub(crate) fn steps_v(_: Contraction) -> (&'static [f64], [usize; 6], usize) {
    const T9: f64 = 0.001_953_125;
    const T10: f64 = 0.000_976_562_5;
    const T11: f64 = 0.000_488_281_25;
    const T15: f64 = 0.000_030_517_578_125;
    (&[T11, T15, T9, T10], [2, 1, 0, 0, 0, 0], 3)
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// A committed array, `[n_param, 3 n_atom]`.
pub(crate) fn array(file: &str) -> (Vec<usize>, Vec<f64>) {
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

/// The θ block's rows in `lx::n_param`'s order.
pub(crate) fn theta_rows(p: &Point) -> std::ops::Range<usize> {
    let [count, len, pairs, _] = lx::blocks(p);
    count + len..count + len + pairs
}

/// L_x at the point, L_x·v at check (a)'s ±h geometries against the
/// committed difference of L there, and the guard (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_lagrangian_gradient_is_the_difference_at_the_check_geometries() {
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
        let e = qd_b::evaluate(&p, qd, (0.0, &unit(n3, 0)), &[]);
        let mut from = 0;
        for (k, len) in lx::blocks(&p).iter().enumerate() {
            let b = &e.gradient[from..from + len];
            from += len;
            let norm = dot(b, b).sqrt();
            println!(
                "{at}: L_x at the point, block {k}: ‖‖ {norm:.3e}, against the residual {:.3e}",
                qd.residual
            );
            assert!(
                norm <= qd.residual + AT_POINT,
                "{at}: L_x's block {k} at the point is {norm:e}, past the residual {:e}",
                qd.residual
            );
        }
        let hs = numbers(&record["h"][at]);
        let mut held = Vec::new();
        for (c, &x) in checks.iter().enumerate() {
            let (h, e) = (hs[x], unit(n3, x));
            for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
                let gradient = qd_b::evaluate(&p, qd, (sign * h, &e), &[]).gradient;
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
/// `qd_equal_point.json`, and the committed arrays and their θ rows are
/// visible over their bars.
#[test]
fn the_qd_equal_b_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    let mut doc = manifest.doc.clone();
    let point = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_equal_point.json"))
        .expect("qd_equal_point.json is an input")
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
        "the digest's message names qd_equal_point.json and the command: {e}"
    );
    let theta = numbers(&manifest.doc["record"]["theta_rows"]["rows"]);
    let rows = theta[0] as usize..theta[1] as usize;
    assert_eq!(rows.len(), 3, "a θ row an equal pair");
    for c in CONTRACTIONS {
        let at = key(c);
        let (shape, value) = array(&format!("{SET}_{at}.npy"));
        let (bar_shape, bar) = array(&format!("{SET}_{at}_error_bar.npy"));
        assert_eq!(shape, bar_shape, "{at}: the array and its bar");
        let visible = (value.iter().zip(&bar))
            .filter(|(v, e)| v.abs() > 10.0 * **e)
            .count();
        assert!(visible > 0, "{at}: no component is ten bars clear");
        let n3 = shape[1];
        let theta_visible = (rows.start * n3..rows.end * n3)
            .filter(|&i| value[i].abs() > 10.0 * bar[i])
            .count();
        assert!(theta_visible > 0, "{at}: no θ row is ten bars clear");
        let ratio = &manifest.doc["record"]["ratio"][at];
        let worst = numbers(&ratio["range"]);
        assert!(
            RATIO_WINDOW.0 < worst[0] && worst[1] < RATIO_WINDOW.1,
            "{at}: the ladder's ratios span {worst:?}"
        );
    }
}

/// The generator: SC's widths and steps, each contraction's ladder over
/// every coordinate into `qd_equal_b_<sc|pc>.npy` and its bar, check (a)
/// at the check coordinates, and the manifest into `qd_equal_b.json`.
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
    let n3 = p.coordinates();
    let rows = lx::n_param(&p);
    let checks = check_coordinates(n3);
    let vs = directions(&p);
    let theta = theta_rows(&p);

    let start = std::time::Instant::now();
    let widths = coordinate_widths(&p);
    println!("SC's widths: {:.1} s", start.elapsed().as_secs_f64());
    let sc_h: Vec<f64> = widths.iter().map(|&(w, _)| sc_step(w)).collect();
    for (x, ((w, k), h)) in widths.iter().zip(&sc_h).enumerate() {
        println!("sc: coordinate {x}: w {w:.3e} at perturber {k}, h {h:.3e}");
    }

    let (mut files, mut guard) = (Vec::new(), BTreeMap::new());
    let (mut ratio, mut visible, mut checked, mut steps, mut theta_of) = (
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
                    if qd.contraction == Contraction::Sc {
                        for sign in [1.0, -1.0] {
                            let w = direction_widths(&p, (sign * s, &e), &vs);
                            let t = all[of[1]];
                            for (j, w) in w.iter().enumerate() {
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
                        let gj: Vec<[f64; 6]> = g.iter().map(|g| g[j]).collect();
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
        let of_theta = theta.start * n3..theta.end * n3;
        let (b_theta, bar_theta) = (
            max_abs(&ladder.value[of_theta.clone()]),
            max_abs(&ladder.bar[of_theta.clone()]),
        );
        let theta_visible = (of_theta)
            .filter(|&i| ladder.value[i].abs() > 10.0 * ladder.bar[i])
            .count();
        println!(
            "{at}: max |b| {:.3e}, max bar {:.3e}, {} components ten bars clear, ratios {:?}; \
             the θ rows: max |b_θ| {b_theta:.3e}, max bar {bar_theta:.3e}, {theta_visible} ten \
             bars clear",
            max_abs(&ladder.value),
            max_abs(&ladder.bar),
            ladder.visible,
            ladder.ratios
        );
        assert!(theta_visible > 0, "{at}: no θ row is ten bars clear");
        ratio.insert(
            at.to_owned(),
            json!({"range": [ladder.ratios.0, ladder.ratios.1], "checked": ladder.ratios.2}),
        );
        visible.insert(at.to_owned(), json!(ladder.visible));
        checked.insert(at.to_owned(), json!(checks_at));
        steps.insert(at.to_owned(), json!(hs));
        theta_of.insert(
            at.to_owned(),
            json!({"max": b_theta, "max_bar": bar_theta, "visible": theta_visible}),
        );
        guard.insert(format!("directional_{at}"), held);
    }

    let record = json!({
        "case": p.case.name,
        "weights": p.weights,
        "ks": KS,
        "h": steps,
        "epsilon": {"sc": epsilon(Contraction::Sc), "pc": epsilon(Contraction::Pc)},
        "sc_widths": {
            "delta": DELTA,
            "of": "the least √(2 N / N″) over every root's own SC norms along the coordinate's line, its perturber's index in QdMoved::own_norms' order",
            "w": widths.iter().map(|w| w.0).collect::<Vec<f64>>(),
            "perturber": widths.iter().map(|w| w.1).collect::<Vec<usize>>(),
            "along_v": v_widths,
        },
        "layout": {
            "shape": [rows, n3],
            "blocks": lx::blocks(&p),
            "columns": "3 A + k",
        },
        "theta_rows": {
            "rows": [theta.start, theta.end],
            "pairs": "r < s in order, (0, 1), (0, 2), (1, 2)",
            "of": "b^A_θ, for ζ^A = −b^A_θsr / (E_r − E_s)",
            "sc": theta_of["sc"],
            "pc": theta_of["pc"],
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
                json!({"contraction": key(c), "step_of": of.map(|s| all[s]), "e_cas_next": all[next]})
            }),
            "bar": BAR,
            "terms": ["e_cas", "e_corr", "orbital", "ci", "pairs", "phi"],
            "sc": checked["sc"],
            "pc": checked["pc"],
        },
    });
    let mut inputs = p.case.inputs();
    inputs.push(nevpt2_cubic::path("qd_equal_point.json"));
    inputs.extend(files);
    Manifest::write(SET, &inputs, &guard, record);
}
