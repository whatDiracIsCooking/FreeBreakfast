//! `common::nevpt2_cubic::qd::b` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx, "A QD state", "The bars"): b^A = D_A L[W^P]_x at
//! the unequal-weight QD point, SC and PC, its set `qd_unequal_b`.
//!
//! - **The array** (`qd_unequal_b_<sc|pc>.npy`, `n_param × 3 n_atom` in C
//!   order, rows as `lx::n_param` lays them; beside it
//!   `qd_unequal_b_<sc|pc>_error_bar.npy`): the generator's Richardson
//!   difference R(h) = (4 D(h) − D(2h)) / 3 of `D(k) = (L_x(+k) −
//!   L_x(−k)) / 2k` at k = h, 2h, 4h along each Cartesian coordinate A, the
//!   inputs moved along (A, x^A) (`qd::b::evaluate`), its error bar `|R(h)
//!   − R(2h)|` plus the rounding `1.5 ε / h` at L_x's own rounding ε
//!   ([`epsilon`]); every component above ten times its bar whose
//!   differences resolve (`|D(h) − D(2h)|` past `10 ε / h`) has `(D(4h) −
//!   D(2h)) / (D(2h) − D(h))` within 4 ± a fifth, or nothing is written.
//! - **The steps** (`docs/nevpt2_cubic.md`, "The bars", SC's near-null
//!   perturbers): PC's h is [`H_PC`] on every coordinate; SC's is the
//!   largest 2⁻ⁿ, n ≥ 13, whose reach 4h is under w/2, w the least
//!   √(2 N / N″) over every root's own SC norms along the coordinate's line
//!   (`qd::b::least_width`, N″ the second difference at ±[`DELTA`]). The
//!   record carries each coordinate's w, its perturber and its h.
//! - **Check (a)**, at two seeded coordinates A ([`CHECK`]) and two seeded
//!   unit parameter directions v (`qd_unequal_lx`'s, the roots' part a
//!   singlet): ⟨b^A, v⟩ against the same Richardson difference along (A,
//!   x^A) of the five-point difference of L[W^P] along v at the ±k
//!   geometries, each of L's terms at its own step ([`steps_v`]: E_corr
//!   2⁻¹⁵, `qd_unequal_lx`'s, its 2t under SC's least w along v; E_cas
//!   the largest step its dropped counts allow, its rounding at 114 Eh
//!   being what the difference along A multiplies by 1 / h, its next step
//!   recorded beside it; the rest 2⁻¹¹), within b^A's error bar
//!   Σ_i |v_i| bar_i plus 1e-7 of the largest term's difference
//!   ([`BAR`]). The generator holds it on its own array, under SC with
//!   2t under the least w along each v at every ±k geometry. The slow case
//!   holds fresh L_x·v at each check coordinate's ±h to the committed sum
//!   of L's terms' differences there, within 1e-7 of the largest term's
//!   (b^A being their difference, taken only by the generator).
//! - **The guard** (`qd_unequal_b.json`, `nevpt2_cubic::Manifest`):
//!   `qd_unequal_point.json` and the arrays by SHA-256, and L_x·v at R₀ +
//!   h A for each check coordinate and direction within [`GUARD`]; its fast
//!   case fails it on a changed `qd_unequal_point.json`, the message naming
//!   the command, and holds the arrays above ten bars in some component.
//!
//! Slow: `the_qd_unequal_b_guard_fails_on_a_changed_point` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_lx_device::{DIRECTIONS, directions, key};
use fb_core::testing::fd::extrapolated;

use common::fd;
use common::nevpt2_cubic::qd::b as qd_b;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;

/// The set.
const SET: &str = "qd_unequal_b";
/// PC's least step, bohr: 2⁻¹³, the one-root point's.
const H_PC: f64 = 1.0 / 8192.0;
/// SC's steps are 2⁻ⁿ from n = 13 down.
const SC_FROM: i32 = 13;
/// The ladder's steps, of h.
pub(crate) const KS: [f64; 3] = [1.0, 2.0, 4.0];
/// The half-width of the norms' second difference along a line, bohr:
/// 2⁻¹⁷, a tenth of the least w `docs/measured/nevpt2_cubic.md` records,
/// so N's quadratic in s (`docs/nevpt2_cubic.md`, "The bars") is what it
/// reads.
pub(crate) const DELTA: f64 = 1.0 / 131_072.0;
/// Check (a)'s coordinates' seeds: each the largest component of its
/// seeded direction.
pub(crate) const CHECK: [u64; 2] = [56_090, 56_091];
/// A contraction's steps along v, each of L's terms' among them (E_cas,
/// E_corr, Z, z, Θ ζ, z^c) and E_cas's ladder's next one: E_corr 2⁻¹⁵ and
/// the rest 2⁻¹¹ (`qd_unequal_lx`'s), E_cas under SC 2⁻⁸ (next 2⁻⁹), under
/// PC 2⁻¹⁰ (next 2⁻¹¹), whose dropped counts a move of 2⁻⁸ changes.
pub(crate) fn steps_v(c: Contraction) -> (&'static [f64], [usize; 6], usize) {
    const T11: f64 = 0.000_488_281_25;
    const T15: f64 = 0.000_030_517_578_125;
    match c {
        Contraction::Sc => (
            &[T11, T15, 0.003_906_25, 0.001_953_125],
            [2, 1, 0, 0, 0, 0],
            3,
        ),
        Contraction::Pc => (&[T11, T15, 0.000_976_562_5], [2, 1, 0, 0, 0, 0], 0),
    }
}
/// L_x's own rounding, hartree: under SC `qd_unequal_lx`'s bound on L_x's
/// rows at the point, ε over the Fock builds' sums of about n_mo² terms of
/// order the core's 20 Eh (two plans at one geometry agree within 2e-13);
/// under PC ten times it, the roots' rows carrying PC-QD's adjoint through
/// kept modes down to its floor (two plans agree within 1.6e-11 there).
pub(crate) fn epsilon(c: Contraction) -> f64 {
    match c {
        Contraction::Sc => 1e-11,
        Contraction::Pc => 1e-10,
    }
}
/// Check (a)'s relative part, of the largest term's difference.
pub(crate) const BAR: f64 = 1e-7;
/// The ratio's window, `casscf_cubic_reference.py`'s RATIO_WINDOW.
pub(crate) const RATIO_WINDOW: (f64, f64) = (0.8 * 4.0, 1.2 * 4.0);
/// The guard's bar on L_x·v: the same arithmetic at the same inputs.
const GUARD: f64 = 1e-9;

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// The unit direction of coordinate `x`.
pub(crate) fn unit(n3: usize, x: usize) -> Vec<f64> {
    let mut e = vec![0.0; n3];
    e[x] = 1.0;
    e
}

/// Check (a)'s coordinates, distinct, ascending.
pub(crate) fn check_coordinates(n3: usize) -> [usize; 2] {
    let at = CHECK.map(|seed| {
        let d = fd::direction(seed, n3);
        (0..n3)
            .max_by(|&i, &j| d[i].abs().total_cmp(&d[j].abs()))
            .expect("a coordinate")
    });
    assert_ne!(at[0], at[1], "check (a)'s coordinates are distinct");
    [at[0].min(at[1]), at[0].max(at[1])]
}

/// SC's step under the least width `w`: the largest 2⁻ⁿ, n ≥ 13, with 4h
/// under w / 2.
pub(crate) fn sc_step(w: f64) -> f64 {
    let mut n = SC_FROM;
    while 8.0 * 2.0_f64.powi(-n) >= w {
        n += 1;
    }
    2.0_f64.powi(-n)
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

/// The least SC width along each coordinate's line, and its perturber.
pub(crate) fn coordinate_widths(p: &Point) -> Vec<(f64, usize)> {
    let n3 = p.coordinates();
    let norms_at = |s: f64, e: &[f64]| {
        let (r, at) = qd_b::displaced(p, (s, e));
        qd_b::own_norms(p, &r, &[at])
            .pop()
            .expect("one input's norms")
    };
    let centre = norms_at(0.0, &unit(n3, 0));
    (0..n3)
        .map(|x| {
            let e = unit(n3, x);
            let norms = [norms_at(-DELTA, &e), centre.clone(), norms_at(DELTA, &e)];
            qd_b::least_width(&norms, DELTA)
        })
        .collect()
}

/// The least SC width along each of `vs` at R₀ + `s e`.
pub(crate) fn direction_widths(p: &Point, (s, e): (f64, &[f64]), vs: &[Vec<f64>]) -> Vec<f64> {
    let (r, (c, roots)) = qd_b::displaced(p, (s, e));
    let mut at = vec![(c.clone(), roots.clone())];
    for v in vs {
        for t in [-DELTA, DELTA] {
            at.push(lx::moved_along(p, (&c, &roots), v, t));
        }
    }
    let norms = qd_b::own_norms(p, &r, &at);
    (0..vs.len())
        .map(|k| {
            let three = [
                norms[1 + 2 * k].clone(),
                norms[0].clone(),
                norms[2 + 2 * k].clone(),
            ];
            qd_b::least_width(&three, DELTA).0
        })
        .collect()
}

/// The guard's bars by name.
pub(crate) fn bars() -> Vec<(String, f64)> {
    CONTRACTIONS
        .iter()
        .map(|c| (format!("directional_{}", key(*c)), GUARD))
        .collect()
}

pub(crate) fn named(all: &[(String, f64)]) -> Vec<(&str, f64)> {
    all.iter().map(|(k, v)| (k.as_str(), *v)).collect()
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

/// L_x·v at check (a)'s ±h geometries against the committed difference of
/// L there, and the guard (the module's doc).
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
    let vs = directions(&p);
    let mut guard = BTreeMap::new();
    for qd in &p.qd {
        let at = key(qd.contraction);
        let hs = numbers(&record["h"][at]);
        let mut held = Vec::new();
        for (c, &x) in checks.iter().enumerate() {
            let (h, e) = (hs[x], unit(n3, x));
            for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
                let start = std::time::Instant::now();
                let gradient = qd_b::evaluate(&p, qd, (sign * h, &e), &[]).gradient;
                println!(
                    "{at}: coordinate {x}: L_x at {:+.3e}: {:.1} s",
                    sign * h,
                    start.elapsed().as_secs_f64()
                );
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
/// `qd_unequal_point.json`, and the committed arrays are visible over their
/// bars.
#[test]
fn the_qd_unequal_b_guard_fails_on_a_changed_point() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(SET);
    let mut doc = manifest.doc.clone();
    let point = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with("nevpt2_cubic_point/qd_unequal_point.json"))
        .expect("qd_unequal_point.json is an input")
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
        "the digest's message names qd_unequal_point.json and the command: {e}"
    );
    for c in CONTRACTIONS {
        let at = key(c);
        let (shape, value) = array(&format!("{SET}_{at}.npy"));
        let (bar_shape, bar) = array(&format!("{SET}_{at}_error_bar.npy"));
        assert_eq!(shape, bar_shape, "{at}: the array and its bar");
        let visible = (value.iter().zip(&bar))
            .filter(|(v, e)| v.abs() > 10.0 * **e)
            .count();
        assert!(visible > 0, "{at}: no component is ten bars clear");
        let ratio = &manifest.doc["record"]["ratio"][at];
        let worst = numbers(&ratio["range"]);
        assert!(
            RATIO_WINDOW.0 < worst[0] && worst[1] < RATIO_WINDOW.1,
            "{at}: the ladder's ratios span {worst:?}"
        );
    }
}

/// One contraction's ladder over every coordinate: R(h), its bar, the
/// ratios' range and count, and the components ten bars clear.
pub(crate) struct Ladder {
    pub(crate) value: Vec<f64>,
    pub(crate) bar: Vec<f64>,
    pub(crate) ratios: (f64, f64, usize),
    pub(crate) visible: usize,
}

/// Check (a) at one coordinate and direction: ⟨b^A, v⟩, its bar, and the
/// difference of L's terms along v, R(h) each, with its spread over the
/// ladder in k and E_cas's over its steps along v (`g_next`, E_cas's at
/// its next step).
pub(crate) fn check_a(
    ladder: &Ladder,
    (x, n3): (usize, usize),
    v: &[f64],
    (g, g_next): (&[[f64; 6]], &[f64]),
) -> Value {
    let lhs: f64 = (v.iter().enumerate())
        .map(|(i, vi)| vi * ladder.value[i * n3 + x])
        .sum();
    let lhs_bar: f64 = (v.iter().enumerate())
        .map(|(i, vi)| vi.abs() * ladder.bar[i * n3 + x])
        .sum();
    // Each term's R, the bar the sum's spread: not fd's per-element bar.
    let richardson = |a: usize, b: usize| -> [f64; 6] {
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

/// The generator: SC's widths and steps, each contraction's ladder over
/// every coordinate into `qd_unequal_b_<sc|pc>.npy` and its bar, check (a)
/// at the check coordinates, and the manifest into `qd_unequal_b.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the widths, the ladder, check (a), then the files, in order"
)]
fn writes_the_difference_references() {
    /// Each of L's terms' five-point difference along each direction, at its
    /// step in `steps`, from the values at [`check_moves`].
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

    let start = std::time::Instant::now();
    let widths = coordinate_widths(&p);
    println!("SC's widths: {:.1} s", start.elapsed().as_secs_f64());
    let sc_h: Vec<f64> = widths.iter().map(|&(w, _)| sc_step(w)).collect();
    for (x, ((w, k), h)) in widths.iter().zip(&sc_h).enumerate() {
        println!("sc: coordinate {x}: w {w:.3e} at perturber {k}, h {h:.3e}");
    }

    let (mut files, mut guard) = (Vec::new(), BTreeMap::new());
    let (mut ratio, mut visible, mut checked, mut steps) = (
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
        println!(
            "{at}: max |b| {:.3e}, max bar {:.3e}, {} components ten bars clear, ratios {:?}",
            max_abs(&ladder.value),
            max_abs(&ladder.bar),
            ladder.visible,
            ladder.ratios
        );
        ratio.insert(
            at.to_owned(),
            json!({"range": [ladder.ratios.0, ladder.ratios.1], "checked": ladder.ratios.2}),
        );
        visible.insert(at.to_owned(), json!(ladder.visible));
        checked.insert(at.to_owned(), json!(checks_at));
        steps.insert(at.to_owned(), json!(hs));
        guard.insert(format!("directional_{at}"), held);
    }

    let record = json!({
        "case": p.case.name,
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
    inputs.push(nevpt2_cubic::path("qd_unequal_point.json"));
    inputs.extend(files);
    Manifest::write(SET, &inputs, &guard, record);
}
