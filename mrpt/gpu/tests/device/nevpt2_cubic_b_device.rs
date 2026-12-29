//! `common::nevpt2_cubic::b` (tier 4; `docs/nevpt2_cubic.md`, "The 2n+1
//! form", eq. bx, "The bars"): the NEVPT2 cubic harness's b^A = D_A L_x at
//! one root, SC and PC, at the harness's point.
//!
//! - **L_x is the difference of L** (check (a)): `lagrangian_gradient`'s
//!   L_x at a displaced geometry, the middle step 2h along a seeded unit
//!   direction d of the coordinates, along two seeded unit parameter
//!   directions v (their root's part a singlet), against the committed
//!   five-point central difference of `water::Moved::lagrangian`'s L
//!   along C′ e^{t K_v}, e^{t 𝒦_v} c′ at t = 2⁻¹² (`b.json`'s
//!   `record.check_a`, the generator below), within 1e-7 of the largest of
//!   L's five terms' differences (`docs/nevpt2_hessian.md`, "The bars",
//!   first row). Under PC both sides walk at `water::PC_FLOOR`, the floor
//!   `Moved` holds; the array is at `point::PC_FLOOR`, the same code.
//! - **L_x is zero at the point**, at s = 0 every row within the
//!   Lagrangian's own residual: twice the Z-vector's unreduced residual
//!   on the (κ_nr, c) rows, the root's being twice the solve's coordinates
//!   (the larger of `point.json`'s `residual_<scheme>` and the run's), z^c's
//!   closed form on the κ_oo rows, plus L_x's own rounding ([`EPSILON`]).
//! - **The array** (`b_<sc|pc>.npy`, `n_param × 3 n_atom` in C order,
//!   rows κ_nr, the root, κ_oo as `b::n_param` lays them; beside it
//!   `b_<scheme>_error_bar.npy`): the generator's Richardson difference
//!   R(h) = (4 D(h) − D(2h)) / 3 of `D(k) = (L_x(+k) − L_x(−k)) / 2k` at
//!   k = h, 2h, 4h along each Cartesian coordinate, h = 2⁻¹³ bohr (the
//!   point's: max |κ_oo| is 37 a bohr), its error bar `|R(h) − R(2h)|`
//!   plus the rounding `1.5 ε / h`; every component above ten times its
//!   bar whose differences resolve (|D(h) − D(2h)| past ten times D's
//!   rounding, `ε / h`) has `(D(4h) − D(2h)) / (D(2h) − D(h))` within 4 ±
//!   a fifth, or nothing is written. The fast case holds the committed
//!   arrays above ten times their bars in some component.
//! - **The guard** (`b.json`, `nevpt2_cubic::Manifest`): `point.json` and
//!   the arrays by SHA-256, and check (a)'s L_x·v within 1e-9 (the same
//!   arithmetic at the same inputs; the GPU sums' order is under 1e-12 of
//!   them). Its own case (`the_guard_fails_on_a_changed_point`) fails it on
//!   a changed `point.json`, the message naming the command.
//!
//! Slow: `the_guard_fails_on_a_changed_point` is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_ci::strings::StringSet;
use serde_json::{Value, json};

use crate::common;

use common::fd;
use common::nevpt2_cubic::b::{self, Evaluated};
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{self as water, Contraction};
use fb_core::primitives::max_abs;

/// The set's files' prefix: the water's set is `b`, its point's `point`.
const PREFIX: &str = "";
/// The ladder's least step, bohr: 2⁻¹³.
const H: f64 = 1.0 / 8192.0;
/// The ladder's steps, of h.
const STEPS: [f64; 3] = [1.0, 2.0, 4.0];
/// Check (a)'s coordinate direction's seed and its parameter directions'.
const COORDINATE: u64 = 52_100;
const DIRECTIONS: [u64; 2] = [52_101, 52_102];
/// Check (a)'s stencil along v: five points at 2⁻¹², whose truncation, t⁴,
/// is within the bar here and not at 2⁻¹¹ along the root.
const CHECK_A: Stencil = Stencil::Five(1.0 / 4096.0);
/// L_x·v against the difference, of the largest term's.
const BAR: f64 = 1e-7;
/// L_x's own rounding, hartree: its five-point stencils at max |s K(Z)| =
/// 0.1 round F's terms of up to 40 hartree at 1.5 ε_mach max |Z| / 0.1,
/// 1.4e-12 at max |Z| 1.6; E_corr's and Φ's adjoints are sums of terms
/// under a hartree.
const EPSILON: f64 = 5e-12;
/// The ratio's window, `casscf_cubic_reference.py`'s RATIO_WINDOW.
const RATIO_WINDOW: (f64, f64) = (0.8 * 4.0, 1.2 * 4.0);
/// The guard's bars by name.
const BARS: [(&str, f64); 2] = [("directional_pc", 1e-9), ("directional_sc", 1e-9)];
const SCHEMES: [(Contraction, &str); 2] = [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")];

/// The two points, timed.
fn points() -> (&'static Point, &'static Point) {
    let start = std::time::Instant::now();
    let sc = Point::build(Contraction::Sc);
    println!("the SC point: {:.1} s", start.elapsed().as_secs_f64());
    let start = std::time::Instant::now();
    let pc = Point::build(Contraction::Pc);
    println!("the PC point: {:.1} s", start.elapsed().as_secs_f64());
    (sc, pc)
}

/// Check (a)'s parameter directions: seeded, the root's part at its own
/// spin (`common::singlet`), under SC the cross-irrep rows zeroed
/// (`b::cross_irrep`), unit.
fn directions(p: &Point) -> Vec<Vec<f64>> {
    let cross = b::cross_irrep(p);
    let w = &p.water;
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).unwrap(),
        StringSet::new(w.n_act, w.electrons.1).unwrap(),
    );
    let count = b::n_param(p) - p.root.len() - b::inactive_pairs(w.n_mo, (w.n_core, w.n_act)).len();
    let dim = p.root.len();
    DIRECTIONS
        .map(|seed| {
            let mut v = fd::direction(seed, b::n_param(p));
            let ci = common::singlet(&alpha, &beta, &v[count..count + dim]);
            v[count..count + dim].copy_from_slice(&ci);
            if p.contraction == Contraction::Sc {
                for (x, &c) in v.iter_mut().zip(&cross) {
                    if c {
                        *x = 0.0;
                    }
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.into_iter().map(|x| x / norm).collect()
        })
        .to_vec()
}

/// The water's coordinate line at `p`: `e` itself.
pub(crate) fn whole(_: &Point, e: &[f64]) -> Vec<f64> {
    e.to_vec()
}

/// L_x at R₀ + `s along(p, d)` of each of `points`, each its own plan
/// (`b::evaluate`), PC's walk at `floor`.
pub(crate) fn each(
    points: &[&Point],
    (s, d): (f64, &[f64]),
    floor: f64,
    along: &dyn Fn(&Point, &[f64]) -> Vec<f64>,
) -> Vec<Evaluated> {
    (points.iter())
        .flat_map(|p| b::evaluate(&[p], (s, &along(p, d)), floor, &[]))
        .collect()
}

/// Check (a)'s central difference of L along v, at its step t.
#[derive(Clone, Copy)]
pub(crate) enum Stencil {
    /// At ±t and ±2t.
    Five(f64),
    /// At ±t, ±2t and ±3t, and again at 2t: a 63rd of the two's difference
    /// estimates its truncation, t⁶, and with ε_mach max |L's terms| / t,
    /// its rounding, it is within the bar along every direction.
    Seven(f64),
}

impl Stencil {
    /// The moves along v, of t, and t.
    fn offsets(self) -> (&'static [f64], f64) {
        match self {
            Stencil::Five(t) => (&[-2.0, -1.0, 1.0, 2.0], t),
            Stencil::Seven(t) => (&[-6.0, -4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 6.0], t),
        }
    }
}

/// Check (a)'s local moves along each direction.
fn moves(vs: &[Vec<f64>], stencil: Stencil) -> Vec<(Vec<f64>, f64)> {
    let (offsets, t) = stencil.offsets();
    vs.iter()
        .flat_map(|v| offsets.iter().map(move |o| (v.clone(), o * t)))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// L_x·v along each scheme's directions, as the guard holds it.
fn guard(at: &[Evaluated], vs: &[Vec<Vec<f64>>]) -> BTreeMap<String, Vec<f64>> {
    SCHEMES
        .iter()
        .zip(at.iter().zip(vs))
        .map(|((_, key), (e, vs))| {
            let along = vs.iter().map(|v| dot(&e.gradient, v)).collect();
            (format!("directional_{key}"), along)
        })
        .collect()
}

/// A committed array, `[n_param, 3 n_atom]`.
fn array(set: &str, file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = nevpt2_cubic::path(file);
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(set)
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    (shape, v)
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// Check (a), L_x zero at the point, and the guard (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gradient_is_the_difference_and_zero_at_the_point() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc) = points();
    the_gradient_is_the_difference_and_zero_at(PREFIX, (sc, pc), H, &whole);
}

/// The slow case over the set `<prefix>b` at a case's two points and its
/// ladder's least step `h`, check (a)'s geometry at 2h along `along(p, d)`.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_gradient_is_the_difference_and_zero_at(
    prefix: &str,
    (sc, pc): (&Point, &Point),
    h: f64,
    along: &dyn Fn(&Point, &[f64]) -> Vec<f64>,
) {
    let manifest = Manifest::read(&format!("{prefix}b"));
    let n3 = sc.coordinates();
    let d = fd::direction(COORDINATE, n3);
    let vs = [directions(sc), directions(pc)];

    let start = std::time::Instant::now();
    let zero = b::evaluate(&[sc, pc], (0.0, &d), point::PC_FLOOR, &[]);
    println!("L_x at the point: {:.1} s", start.elapsed().as_secs_f64());
    let recorded = &Manifest::read(&format!("{prefix}point")).doc["guard"];
    for (((_, key), p), e) in SCHEMES.iter().zip([sc, pc]).zip(&zero) {
        let w = &p.water;
        let oo = b::inactive_pairs(w.n_mo, (w.n_core, w.n_act)).len();
        let (cas, rest) = e.gradient.split_at(e.gradient.len() - oo);
        let residual = numbers(&recorded[format!("residual_{key}")])[0];
        let norm = cas.iter().map(|x| x * x).sum::<f64>().sqrt();
        let cross = b::cross_irrep(p);
        let across = (cas.iter().zip(&cross))
            .filter(|(_, c)| **c)
            .map(|(x, _)| x * x)
            .sum::<f64>()
            .sqrt();
        let count = cas.len() - p.root.len();
        let [orbital, root] =
            [&cas[..count], &cas[count..]].map(|v| v.iter().map(|x| x * x).sum::<f64>().sqrt());
        println!(
            "{key}: at s = 0 ‖L_x‖ over (κ_nr, c) {norm:.2e} (the Z-vector's {residual:.2e}, this \
             run's {:.2e}; κ_nr's {orbital:.2e}, the root's {root:.2e}, across the irreps \
             {across:.2e}), max |κ_oo rows| {:.2e}, max |L_x| {:.2e}",
            p.multipliers.report.residual,
            max_abs(rest),
            max_abs(&e.gradient)
        );
        // The root's rows are twice the solve's (E_cas's Hessian's units,
        // `responses`' A_cas), so the residual bounds them doubled; this
        // run's multipliers are L's, the recorded residual another run's.
        let residual = residual.max(p.multipliers.report.residual);
        assert!(
            norm <= 2.0 * residual + EPSILON * (cas.len() as f64).sqrt(),
            "{key}: L_x over (κ_nr, c) is {norm:e} at the point"
        );
        assert!(
            max_abs(rest) <= EPSILON,
            "{key}: L_x's κ_oo rows reach {:e} at the point",
            max_abs(rest)
        );
    }

    let start = std::time::Instant::now();
    let at = each(&[sc, pc], (2.0 * h, &d), water::PC_FLOOR, along);
    println!("L_x at 2h: {:.1} s", start.elapsed().as_secs_f64());
    let check = &manifest.doc["record"]["check_a"]["difference"];
    for ((_, key), (e, vs)) in SCHEMES.iter().zip(at.iter().zip(&vs)) {
        for (k, v) in vs.iter().enumerate() {
            let want = numbers(&check[key][k]);
            let bar = BAR * max_abs(&want[1..]);
            let got = dot(&e.gradient, v);
            println!(
                "{key}: direction {}: L_x·v {got:.10e}, the difference {:.10e}, off {:.2e} (bar \
                 {bar:.2e}); terms {:?}; L's own terms {:?}",
                DIRECTIONS[k],
                want[0],
                (got - want[0]).abs(),
                &want[1..],
                e.terms
            );
            assert!(
                (got - want[0]).abs() <= bar,
                "{key}: L_x·v along {} misses the difference by {:e}",
                DIRECTIONS[k],
                (got - want[0]).abs()
            );
        }
    }
    let moved = manifest.hold(&guard(&at, &vs), &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The guard holds the committed manifest, fails it on a changed
/// `point.json`, and the committed arrays are visible over their bars.
#[test]
fn the_guard_fails_on_a_changed_point() {
    the_guard_fails_on_a_changed_point_of(PREFIX);
}

/// The fast case over the set `<prefix>b`.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_guard_fails_on_a_changed_point_of(prefix: &str) {
    let set = format!("{prefix}b");
    let manifest = Manifest::read(&set);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(&set);
    let mut doc = manifest.doc.clone();
    let point = (doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{prefix}point.json")))
        .expect("point.json is an input")
        .clone();
    doc["inputs"][&point] = json!("0".repeat(64));
    let e = Manifest {
        set: set.clone(),
        doc,
    }
    .stale()
    .unwrap_err();
    assert!(
        e.contains(&command) && e.contains(&point),
        "the digest's message names point.json and the command: {e}"
    );

    for (_, key) in SCHEMES {
        let (shape, value) = array(&set, &format!("{prefix}b_{key}.npy"));
        let (bar_shape, bar) = array(&set, &format!("{prefix}b_{key}_error_bar.npy"));
        assert_eq!(shape, bar_shape, "{key}: the array and its bar");
        let visible = value
            .iter()
            .zip(&bar)
            .filter(|(v, e)| v.abs() > 10.0 * **e)
            .count();
        assert!(visible > 0, "{key}: no component is ten bars clear");
        let ratio = &manifest.doc["record"]["ratio"][key];
        let worst = numbers(&ratio["range"]);
        assert!(
            RATIO_WINDOW.0 < worst[0] && worst[1] < RATIO_WINDOW.1,
            "{key}: the ladder's ratios span {worst:?}"
        );
    }
}

/// The ladder of one scheme over every coordinate: R(h), its bar, and the
/// ratios' range and count.
struct Ladder {
    value: Vec<f64>,
    bar: Vec<f64>,
    ratios: (f64, f64, usize),
    visible: usize,
}

/// The generator: the ladder along every coordinate into `b_<scheme>.npy`
/// and its bar, check (a)'s difference and the manifest into `b.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (sc, pc) = points();
    generator::writes_the_difference_references(PREFIX, (sc, pc), (H, CHECK_A), &whole);
}

/// The generator cases' shared body, so the stencil stays in a generator.
pub(crate) mod generator {
    use fb_core::stencil::FIRST_5;

    use super::{
        BAR, COORDINATE, DIRECTIONS, EPSILON, Evaluated, Ladder, Manifest, Point, RATIO_WINDOW,
        SCHEMES, STEPS, Stencil, b, directions, each, fd, guard, json, max_abs, moves,
        nevpt2_cubic, point, water,
    };

    /// The generator over the set `<prefix>b` at a case's two points, each
    /// coordinate's line along `along(p, e_A)`: the ladder into
    /// `<prefix>b_<scheme>.npy` and its bar, check (a)'s difference and the
    /// manifest into `<prefix>b.json`.
    ///
    /// # Panics
    /// If a check fails or a file cannot be written.
    #[allow(
        clippy::too_many_lines,
        reason = "the ladder, check (a), then the files, in order"
    )]
    pub(crate) fn writes_the_difference_references(
        prefix: &str,
        (sc, pc): (&Point, &Point),
        (h, stencil): (f64, Stencil),
        along: &dyn Fn(&Point, &[f64]) -> Vec<f64>,
    ) {
        /// `D(k)` for k in [`STEPS`], each scheme's, `[scheme][k][row]`, along
        /// coordinate `x`.
        fn differences_along(
            (sc, pc): (&Point, &Point),
            (x, h): (usize, f64),
            along: &dyn Fn(&Point, &[f64]) -> Vec<f64>,
        ) -> Vec<Vec<Vec<f64>>> {
            let n3 = sc.coordinates();
            let mut e = vec![0.0; n3];
            e[x] = 1.0;
            let mut out = vec![Vec::new(); SCHEMES.len()];
            for k in STEPS {
                let s = k * h;
                let plus = each(&[sc, pc], (s, &e), point::PC_FLOOR, along);
                let minus = each(&[sc, pc], (-s, &e), point::PC_FLOOR, along);
                for (o, (p, m)) in out.iter_mut().zip(plus.iter().zip(&minus)) {
                    o.push(
                        (p.gradient.iter().zip(&m.gradient))
                            .map(|(p, m)| (p - m) / (2.0 * s))
                            .collect(),
                    );
                }
            }
            out
        }
        /// The difference of each of L's terms along each direction, and
        /// under [`Stencil::Seven`] L's at 2t.
        fn differences(e: &Evaluated, stencil: Stencil) -> Vec<([f64; 6], f64)> {
            let (offsets, t) = stencil.offsets();
            e.values
                .chunks(offsets.len())
                .map(|at| match stencil {
                    Stencil::Five(_) => {
                        let d = FIRST_5.accumulate(t, |k| {
                            &at[match k {
                                -2 => 0,
                                -1 => 1,
                                1 => 2,
                                _ => 3,
                            }][..6]
                        });
                        (d.try_into().expect("six terms"), f64::NAN)
                    }
                    // Paired antisymmetric sums, not `FIRST_7`'s term order.
                    Stencil::Seven(_) => {
                        let seven = |k: usize, m: f64| {
                            let value = |o: f64| {
                                let i = offsets.iter().position(|&x| x == o * m);
                                at[i.expect("a move of the stencil")][k]
                            };
                            (value(3.0) - value(-3.0) - 9.0 * (value(2.0) - value(-2.0))
                                + 45.0 * (value(1.0) - value(-1.0)))
                                / (60.0 * m * t)
                        };
                        (std::array::from_fn(|k| seven(k, 1.0)), seven(0, 2.0))
                    }
                })
                .collect()
        }

        let n3 = sc.coordinates();
        let rows = b::n_param(sc);
        let mut ladders: Vec<Ladder> = (0..SCHEMES.len())
            .map(|_| Ladder {
                value: vec![0.0; rows * n3],
                bar: vec![0.0; rows * n3],
                ratios: (f64::INFINITY, f64::NEG_INFINITY, 0),
                visible: 0,
            })
            .collect();
        let kept = [
            b::cross_irrep(sc).iter().map(|c| !c).collect(),
            vec![true; rows],
        ];
        for x in 0..n3 {
            let start = std::time::Instant::now();
            let d = differences_along((sc, pc), (x, h), along);
            for (((ladder, d), (_, key)), kept) in
                ladders.iter_mut().zip(&d).zip(SCHEMES).zip(&kept)
            {
                let (values, bars) = fb_core::testing::fd::Ladder {
                    d: [&d[0][..], &d[1][..], &d[2][..]],
                    h,
                    derivative: 1,
                    sigma: &[EPSILON],
                }
                .richardson();
                // The ratio's window, and its reading only past ten bars, are not fd's.
                for (i, ((&d1, &d2), &d4)) in d[0].iter().zip(&d[1]).zip(&d[2]).enumerate() {
                    if !kept[i] {
                        continue;
                    }
                    let (r1, bar) = (values[i], bars[i]);
                    ladder.value[i * n3 + x] = r1;
                    ladder.bar[i * n3 + x] = bar;
                    if r1.abs() > 10.0 * bar {
                        ladder.visible += 1;
                        if (d1 - d2).abs() > 10.0 * EPSILON / h {
                            let ratio = (d4 - d2) / (d2 - d1);
                            assert!(
                                RATIO_WINDOW.0 < ratio && ratio < RATIO_WINDOW.1,
                                "{key}: row {i}, coordinate {x}: the ratio is {ratio:.3} \
                                 (D {d1:e}, {d2:e}, {d4:e})"
                            );
                            let r = &mut ladder.ratios;
                            *r = (r.0.min(ratio), r.1.max(ratio), r.2 + 1);
                        }
                    }
                }
            }
            println!("coordinate {x}: {:.1} s", start.elapsed().as_secs_f64());
        }

        let d = fd::direction(COORDINATE, n3);
        let vs = [directions(sc), directions(pc)];
        let at: Vec<Evaluated> = [sc, pc]
            .into_iter()
            .zip(&vs)
            .flat_map(|(p, vs)| {
                b::evaluate(
                    &[p],
                    (2.0 * h, &along(p, &d)),
                    water::PC_FLOOR,
                    &moves(vs, stencil),
                )
            })
            .collect();
        let (mut check, mut errors) = (serde_json::Map::new(), serde_json::Map::new());
        for ((_, key), e) in SCHEMES.iter().zip(&at) {
            let got = differences(e, stencil);
            if let Stencil::Seven(t) = stencil {
                let rounding = f64::EPSILON * max_abs(&e.terms) / t;
                let truncation: Vec<f64> = got
                    .iter()
                    .map(|(d, at_2t)| (d[0] - at_2t).abs() / 63.0)
                    .collect();
                for ((d, _), (truncation, seed)) in
                    got.iter().zip(truncation.iter().zip(DIRECTIONS))
                {
                    let bar = BAR * max_abs(&d[1..]);
                    println!(
                        "{key}: direction {seed}: truncation {truncation:.2e} and rounding \
                         {rounding:.2e} against the bar {bar:.2e}"
                    );
                    assert!(
                        truncation + rounding <= bar,
                        "{key}: along {seed} the stencil's truncation {truncation:e} and \
                         rounding {rounding:e} pass the bar {bar:e}"
                    );
                }
                errors.insert(
                    (*key).to_owned(),
                    json!({"truncation": truncation, "rounding": rounding}),
                );
            }
            let got: Vec<[f64; 6]> = got.into_iter().map(|(d, _)| d).collect();
            check.insert((*key).to_owned(), json!(got));
        }

        let mut files = vec![nevpt2_cubic::path(&format!("{prefix}point.json"))];
        let mut ratio = serde_json::Map::new();
        let mut visible = serde_json::Map::new();
        for (ladder, (_, key)) in ladders.iter().zip(SCHEMES) {
            assert!(ladder.visible > 0, "{key}: no component is ten bars clear");
            for (file, v) in [
                (format!("{prefix}b_{key}.npy"), &ladder.value),
                (format!("{prefix}b_{key}_error_bar.npy"), &ladder.bar),
            ] {
                let at = nevpt2_cubic::path(&file);
                fb_io::npy::write_npy_c(&at, &[rows, n3], v).unwrap();
                println!("wrote {}", at.display());
                files.push(at);
            }
            println!(
                "{key}: max |b| {:.3e}, max bar {:.3e}, {} components ten bars clear, ratios {:?}",
                max_abs(&ladder.value),
                max_abs(&ladder.bar),
                ladder.visible,
                ladder.ratios
            );
            ratio.insert(
                key.to_owned(),
                json!({"range": [ladder.ratios.0, ladder.ratios.1], "checked": ladder.ratios.2}),
            );
            visible.insert(key.to_owned(), json!(ladder.visible));
        }
        let w = &sc.water;
        let count = rows - sc.root.len() - b::inactive_pairs(w.n_mo, (w.n_core, w.n_act)).len();
        let mut record = json!({
            "h": h,
            "steps": STEPS,
            "epsilon": EPSILON,
            "pc_floor": point::PC_FLOOR,
            "layout": {
                "shape": [rows, n3],
                "rows": {"kappa_nr": count, "root": sc.root.len(), "kappa_oo": b::inactive_pairs(w.n_mo, (w.n_core, w.n_act))},
                "columns": "3 A + k",
                "sc_cross_irrep_rows_zero": kept[0].iter().filter(|k| !**k).count(),
            },
            "ratio": ratio,
            "ratio_window": [RATIO_WINDOW.0, RATIO_WINDOW.1],
            "visible": visible,
            "check_a": {
                "coordinate": COORDINATE,
                "s": 2.0 * h,
                "directions": DIRECTIONS,
                "t": stencil.offsets().1,
                "pc_floor": water::PC_FLOOR,
                "terms": ["l", "e_cas", "e_corr", "orbital", "ci", "phi"],
                "difference": check,
            },
        });
        if let Stencil::Seven(_) = stencil {
            let check_a = &mut record["check_a"];
            check_a["stencil"] = json!(7);
            check_a["bar"] = json!(BAR);
            check_a["errors"] = json!(errors);
        }
        Manifest::write(&format!("{prefix}b"), &files, &guard(&at, &vs), record);
    }
}
