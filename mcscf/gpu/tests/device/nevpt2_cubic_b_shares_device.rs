//! `common::nevpt2_cubic::b_shares` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx, "The bars"): the NEVPT2 cubic harness's b^A apart
//! by L's parts, b_n, b_cas and b_z, at one root, SC and PC, at the
//! harness's point.
//!
//! - **The arrays** (`b_shares_<sc|pc>.npy`, `3 × n_param × 3 n_atom` in C
//!   order, the parts in `b_shares::PARTS`' order, the rows as
//!   `b::n_param` lays them; beside it `b_shares_<scheme>_error_bar.npy`):
//!   the generator's Richardson difference of each part of L_x
//!   (`b::Evaluated::parts`) on b^A's ladder, over the same evaluations
//!   as the total's, its bar b^A's form (`|R(h) − R(2h)|` plus `1.5 ε /
//!   h`, ε = [`EPSILON`], L_x's rounding). Every component above ten
//!   times its bar whose differences resolve has its ratio within 4 ± a
//!   fifth, b_n and b_z are ten bars clear in some component, or nothing
//!   is written. Under SC the in-irrep rows alone (`b::cross_irrep`).
//! - **The sum**: in the generator, b_n + b_cas + b_z is the same run's
//!   b^A, the stencil being linear over the same evaluations, within the
//!   rounding of either side, [`SUM`], component by component; and it is the
//!   committed b^A (`b_<scheme>.npy`, written by another process) within
//!   b^A's committed bar, there and in the fast case.
//! - **Check (a)**: b_cas, E_cas's part's difference along (A, x^A), is
//!   the tangent the CP-CASSCF's solve forms, G^A + 𝒜 x^A, that is its
//!   residual: on the (κ_nr, c) rows within b_cas's bar plus twice the
//!   column's unreduced residual (`Lambda::residuals`, the solve's rows
//!   being the energy's over 2), recorded in `record.residuals`, and
//!   within its bar on the κ_oo rows, where G is zero at any orbitals.
//! - **The guard** (`b_shares.json`, `nevpt2_cubic::Manifest`):
//!   `point.json`, `b.json`, b^A's arrays and the shares' by SHA-256, and
//!   each part of L_x at 2h along a seeded coordinate direction, dotted
//!   with a seeded parameter direction (SC's cross-irrep rows zeroed),
//!   within 1e-9. The fast case fails it on a changed `point.json` and
//!   on a changed `b.json`, the message naming the command.
//!
//! Slow: `the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input` is
//! its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common;

use crate::nevpt2_cubic_b_device::{each, whole};

use common::fd;
use common::nevpt2_cubic::b::{self, Evaluated};
use common::nevpt2_cubic::b_shares::{self, PARTS, SET};
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;
use fb_core::primitives::max_abs;

/// The set's files' prefix: the water's set is `b_shares`, its point's
/// `point`.
const PREFIX: &str = "";
/// The ladder's least step, bohr: b^A's, 2⁻¹³.
const H: f64 = 1.0 / 8192.0;
/// The ladder's steps, of h.
const STEPS: [f64; 3] = [1.0, 2.0, 4.0];
/// L_x's own rounding, hartree: b^A's, its parts' each under it.
const EPSILON: f64 = 5e-12;
/// The ratio's window, `casscf_cubic_reference.py`'s RATIO_WINDOW.
const RATIO_WINDOW: (f64, f64) = (0.8 * 4.0, 1.2 * 4.0);
/// The shares' sum against the same run's b^A at the ladder's step `h`:
/// each side's L_x rounds at ε (the root's 2 H c′, of 2 |E_cas| before Q,
/// among it), 1.5 ε / h through R(h), b^A's own rounding term, on either
/// side.
fn sum_bar(h: f64) -> f64 {
    2.0 * 1.5 * EPSILON / h
}
/// The guard's coordinate direction's seed and its parameter direction's.
const COORDINATE: u64 = 53_470;
const DIRECTION: u64 = 53_471;
/// The guard's bar: the same arithmetic at the same inputs.
const GUARD: f64 = 1e-9;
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

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The guard's parameter direction at `p`: seeded, under SC the
/// cross-irrep rows zeroed.
fn direction(p: &Point) -> Vec<f64> {
    let mut v = fd::direction(DIRECTION, b::n_param(p));
    if p.contraction == Contraction::Sc {
        for (x, c) in v.iter_mut().zip(b::cross_irrep(p)) {
            if c {
                *x = 0.0;
            }
        }
    }
    v
}

/// Each part of L_x dotted with each scheme's direction, as the guard
/// holds it.
fn guard(at: &[Evaluated], vs: &[Vec<f64>]) -> BTreeMap<String, Vec<f64>> {
    SCHEMES
        .iter()
        .zip(at.iter().zip(vs))
        .map(|((_, key), (e, v))| {
            let along = (e.parts.iter())
                .map(|part| part.iter().zip(v).map(|(a, b)| a * b).sum())
                .collect();
            (format!("parts_{key}"), along)
        })
        .collect()
}

/// A committed b^A, `<prefix>b_<key>.npy`, C order.
fn committed_b(prefix: &str, key: &str) -> Vec<f64> {
    let at = nevpt2_cubic::path(&format!("{prefix}b_{key}.npy"));
    let shape = fb_io::npy::read_npy_shape(&at).unwrap();
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap();
    v
}

/// The largest |Σ parts − b| over b's bar, where it has one.
fn sum_off(parts: &[Vec<f64>; 3], b: &[f64], bar: &[f64]) -> f64 {
    (0..b.len())
        .filter(|&i| bar[i] > 0.0)
        .map(|i| (parts[0][i] + parts[1][i] + parts[2][i] - b[i]).abs() / bar[i])
        .fold(0.0_f64, f64::max)
}

/// Check (a) over b_cas and its bar (`n_param × n3`): the worst ratio of
/// |b_cas| to its allowance, bar plus twice the column's residual on the
/// (κ_nr, c) rows, the bar alone on the κ_oo rows from `oo`.
fn check_a(cas: &[f64], bar: &[f64], (n3, oo): (usize, usize), residuals: &[f64]) -> f64 {
    (0..cas.len())
        .map(|at| {
            let (row, x) = (at / n3, at % n3);
            let allowance = match row < oo {
                true => bar[at] + 2.0 * residuals[x],
                false => bar[at],
            };
            cas[at].abs() / allowance
        })
        .fold(0.0_f64, f64::max)
}

/// The sum, check (a), the ladder's record and the guard's failing on a
/// changed `point.json` and `b.json` (the module's doc), over the
/// committed files.
#[test]
fn the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input() {
    the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input_of(PREFIX);
}

/// The fast case's checks over the set `<prefix>b_shares`, whose inputs
/// are `<prefix>point.json` and `<prefix>b.json`.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input_of(prefix: &str) {
    let set = format!("{prefix}{SET}");
    let manifest = Manifest::read(&set);
    manifest.stale().unwrap();
    let command = nevpt2_cubic::command(&set);
    for name in [format!("{prefix}point.json"), format!("{prefix}b.json")] {
        let mut doc = manifest.doc.clone();
        let input = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{name}")))
            .unwrap_or_else(|| panic!("{name} is an input"))
            .clone();
        doc["inputs"][&input] = json!("0".repeat(64));
        let e = Manifest {
            set: set.clone(),
            doc,
        }
        .stale()
        .unwrap_err();
        assert!(
            e.contains(&command) && e.contains(&input),
            "the digest's message names {name} and the command: {e}"
        );
    }

    let record = &manifest.doc["record"];
    let oo_from = record["kappa_oo_from"].as_u64().unwrap() as usize;
    for (contraction, key) in SCHEMES {
        let shares = b_shares::read(prefix, contraction);
        let [rows, n3] = shares.shape;
        let b = committed_b(prefix, key);
        assert_eq!(b.len(), rows * n3, "{key}: the shares' and b^A's shapes");
        let bar = committed_b(prefix, &format!("{key}_error_bar"));
        let off = sum_off(&shares.value, &b, &bar);
        println!("{key}: |b_n + b_cas + b_z − b| reaches {off:.2e} of b^A's bar");
        assert!(
            off <= 1.0,
            "{key}: the shares miss b^A by {off:e} of its bar"
        );

        let residuals = numbers(&record["residuals"][key]);
        let worst = check_a(&shares.value[1], &shares.bar[1], (n3, oo_from), &residuals);
        println!("{key}: check (a), |b_cas| reaches {worst:.2e} of its allowance");
        assert!(worst <= 1.0, "{key}: b_cas is {worst:e} of its allowance");

        for (k, part) in PARTS.iter().enumerate() {
            if record["ratio"][key][part]["checked"].as_u64().unwrap() > 0 {
                let range = numbers(&record["ratio"][key][part]["range"]);
                assert!(
                    RATIO_WINDOW.0 < range[0] && range[1] < RATIO_WINDOW.1,
                    "{key}: b_{part}'s ratios span {range:?}"
                );
            }
            let visible = (shares.value[k].iter().zip(&shares.bar[k]))
                .filter(|(v, e)| v.abs() > 10.0 * **e)
                .count();
            if *part != "cas" {
                assert!(
                    visible > 0,
                    "{key}: no component of b_{part} is ten bars clear"
                );
            }
        }
    }
}

/// The parts sum to L_x at 2h along the guard's direction within either
/// side's rounding, 2 ε, and the guard holds (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_parts_sum_to_the_gradient_and_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc) = points();
    the_parts_sum_to_the_gradient_and_hold_the_guard_at(PREFIX, (sc, pc), H, &whole);
}

/// The slow case's checks over the set `<prefix>b_shares` at a case's two
/// points, its guard's line `along(p, d)` at 2h.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_parts_sum_to_the_gradient_and_hold_the_guard_at(
    prefix: &str,
    (sc, pc): (&Point, &Point),
    h: f64,
    along: &dyn Fn(&Point, &[f64]) -> Vec<f64>,
) {
    let manifest = Manifest::read(&format!("{prefix}{SET}"));
    let d = fd::direction(COORDINATE, sc.coordinates());
    let at = each(&[sc, pc], (2.0 * h, &d), point::PC_FLOOR, along);
    for ((_, key), e) in SCHEMES.iter().zip(&at) {
        let off = (0..e.gradient.len())
            .map(|i| (e.parts[0][i] + e.parts[1][i] + e.parts[2][i] - e.gradient[i]).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "{key}: the parts miss L_x by {off:.2e} (bar {:.0e})",
            2.0 * EPSILON
        );
        assert!(off <= 2.0 * EPSILON, "{key}: the parts miss L_x by {off:e}");
    }
    let vs = [direction(sc), direction(pc)];
    let bars: Vec<(&str, f64)> = vec![("parts_pc", GUARD), ("parts_sc", GUARD)];
    let moved = manifest.hold(&guard(&at, &vs), &bars);
    println!("the guard moved {moved:.2e}");
}

/// One scheme's ladder over every coordinate: each part's R(h) and bar,
/// the total's R(h), and each part's ratios' range and count and its
/// visible components.
struct Ladder {
    value: [Vec<f64>; 3],
    bar: [Vec<f64>; 3],
    total: Vec<f64>,
    ratios: [(f64, f64, usize); 3],
    visible: [usize; 3],
}

/// The generator: each part's ladder along every coordinate into
/// `b_shares_<scheme>.npy` and its bar, the sum and check (a), and the
/// manifest into `b_shares.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the ladder, the checks and the record"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (sc, pc) = points();
    generator::writes_the_difference_references(PREFIX, (sc, pc), H, &whole);
}

/// The generator cases' shared body, so the stencil stays in a generator.
pub(crate) mod generator {
    use fb_core::testing::fd::extrapolated;

    use super::{
        COORDINATE, DIRECTION, EPSILON, Evaluated, Ladder, Manifest, PARTS, Point, RATIO_WINDOW,
        SCHEMES, SET, STEPS, b, b_shares, check_a, committed_b, direction, each, fd, guard, json,
        max_abs, nevpt2_cubic, point, sum_bar, sum_off,
    };

    /// The generator over the set `<prefix>b_shares` at a case's two
    /// points, b^A's ladder step `h` and coordinate lines `along(p, e_A)`:
    /// each part's ladder into `<prefix>b_shares_<scheme>.npy` and its bar,
    /// the sum and check (a), and the manifest into `<prefix>b_shares.json`.
    ///
    /// # Panics
    /// If a check fails or a file cannot be written.
    #[allow(
        clippy::too_many_lines,
        reason = "the ladder, the checks and the record"
    )]
    pub(crate) fn writes_the_difference_references(
        prefix: &str,
        (sc, pc): (&Point, &Point),
        h: f64,
        along: &dyn Fn(&Point, &[f64]) -> Vec<f64>,
    ) {
        /// `D(k)` for k in [`STEPS`] of L_x then its parts, `[scheme][what][k][row]`,
        /// along coordinate `x`.
        fn differences_along(
            (sc, pc): (&Point, &Point),
            (x, h): (usize, f64),
            along: &dyn Fn(&Point, &[f64]) -> Vec<f64>,
        ) -> Vec<Vec<Vec<Vec<f64>>>> {
            let n3 = sc.coordinates();
            let mut e = vec![0.0; n3];
            e[x] = 1.0;
            let mut out = vec![vec![Vec::new(); 4]; SCHEMES.len()];
            fn all(e: &Evaluated) -> Vec<&Vec<f64>> {
                let mut v = vec![&e.gradient];
                v.extend(&e.parts);
                v
            }
            for k in STEPS {
                let s = k * h;
                let plus = each(&[sc, pc], (s, &e), point::PC_FLOOR, along);
                let minus = each(&[sc, pc], (-s, &e), point::PC_FLOOR, along);
                for (o, (p, m)) in out.iter_mut().zip(plus.iter().zip(&minus)) {
                    for (o, (p, m)) in o.iter_mut().zip(all(p).into_iter().zip(all(m))) {
                        o.push(
                            (p.iter().zip(m))
                                .map(|(p, m)| (p - m) / (2.0 * s))
                                .collect(),
                        );
                    }
                }
            }
            out
        }

        let n3 = sc.coordinates();
        let rows = b::n_param(sc);
        let w = &sc.water;
        let oo_from = rows - b::inactive_pairs(w.n_mo, (w.n_core, w.n_act)).len();
        let zeros = || [(); 3].map(|()| vec![0.0; rows * n3]);
        let mut ladders: Vec<Ladder> = (0..SCHEMES.len())
            .map(|_| Ladder {
                value: zeros(),
                bar: zeros(),
                total: vec![0.0; rows * n3],
                ratios: [(f64::INFINITY, f64::NEG_INFINITY, 0); 3],
                visible: [0; 3],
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
                for i in (0..rows).filter(|&i| kept[i]) {
                    ladder.total[i * n3 + x] = extrapolated(d[0][0][i], d[0][1][i]);
                    for (k, part) in PARTS.iter().enumerate() {
                        let (d1, d2, d4) = (d[k + 1][0][i], d[k + 1][1][i], d[k + 1][2][i]);
                        let (r, bars) = fb_core::testing::fd::Ladder {
                            d: [&[d1], &[d2], &[d4]],
                            h,
                            derivative: 1,
                            sigma: &[EPSILON],
                        }
                        .richardson();
                        let (r1, bar) = (r[0], bars[0]);
                        ladder.value[k][i * n3 + x] = r1;
                        ladder.bar[k][i * n3 + x] = bar;
                        if r1.abs() > 10.0 * bar {
                            ladder.visible[k] += 1;
                            if (d1 - d2).abs() > 10.0 * EPSILON / h {
                                let ratio = (d4 - d2) / (d2 - d1);
                                assert!(
                                    RATIO_WINDOW.0 < ratio && ratio < RATIO_WINDOW.1,
                                    "{key}: b_{part}, row {i}, coordinate {x}: the ratio is \
                                 {ratio:.3} (D {d1:e}, {d2:e}, {d4:e})"
                                );
                                let r = &mut ladder.ratios[k];
                                *r = (r.0.min(ratio), r.1.max(ratio), r.2 + 1);
                            }
                        }
                    }
                }
            }
            println!("coordinate {x}: {:.1} s", start.elapsed().as_secs_f64());
        }

        let mut files = ["point.json", "b.json", "b_sc.npy", "b_pc.npy"]
            .map(|file| nevpt2_cubic::path(&format!("{prefix}{file}")))
            .to_vec();
        let (mut ratio, mut visible, mut residuals, mut sums) = (
            serde_json::Map::new(),
            serde_json::Map::new(),
            serde_json::Map::new(),
            serde_json::Map::new(),
        );
        let sum = sum_bar(h);
        for ((ladder, (_, key)), p) in ladders.iter().zip(SCHEMES).zip([sc, pc]) {
            let (b, b_bar) = (
                committed_b(prefix, key),
                committed_b(prefix, &format!("{key}_error_bar")),
            );
            let to_total = (0..b.len())
                .map(|i| {
                    let sum = ladder.value[0][i] + ladder.value[1][i] + ladder.value[2][i];
                    (sum - ladder.total[i]).abs()
                })
                .fold(0.0_f64, f64::max);
            let to_b = sum_off(&ladder.value, &b, &b_bar);
            println!(
                "{key}: max |b| {:.3e}; the shares' sum is {to_total:.2e} from this run's b^A (bar \
             {sum:.2e}) and {to_b:.2e} of b^A's committed bar from the committed b^A",
                max_abs(&b)
            );
            assert!(
                to_total <= sum,
                "{key}: the shares miss this run's b^A by {to_total:e}"
            );
            assert!(
                to_b <= 1.0,
                "{key}: the shares miss the committed b^A by {to_b:e} of its bar"
            );
            let r = &p.responses.residuals;
            let worst = check_a(&ladder.value[1], &ladder.bar[1], (n3, oo_from), r);
            println!(
                "{key}: check (a), |b_cas| reaches {worst:.2e} of its allowance (max |b_cas| {:.2e}, \
             max residual {:.2e})",
                max_abs(&ladder.value[1]),
                max_abs(r)
            );
            assert!(worst <= 1.0, "{key}: b_cas is {worst:e} of its allowance");
            for (k, part) in PARTS.iter().enumerate() {
                println!(
                    "{key}: b_{part}: max {:.3e}, max bar {:.3e}, {} components ten bars clear, \
                 ratios {:?}",
                    max_abs(&ladder.value[k]),
                    max_abs(&ladder.bar[k]),
                    ladder.visible[k],
                    ladder.ratios[k]
                );
                if *part != "cas" {
                    assert!(
                        ladder.visible[k] > 0,
                        "{key}: no component of b_{part} is ten bars clear"
                    );
                }
            }
            let stem = b_shares::stem(prefix, SCHEMES.iter().find(|s| s.1 == key).unwrap().0);
            for (file, v) in [
                (format!("{stem}.npy"), ladder.value.concat()),
                (format!("{stem}_error_bar.npy"), ladder.bar.concat()),
            ] {
                let at = nevpt2_cubic::path(&file);
                fb_io::npy::write_npy_c(&at, &[PARTS.len(), rows, n3], &v).unwrap();
                println!("wrote {}", at.display());
                files.push(at);
            }
            ratio.insert(
                key.to_owned(),
                (PARTS.iter().zip(&ladder.ratios))
                    .map(|(part, r)| {
                        let doc = json!({"range": [r.0, r.1], "checked": r.2});
                        ((*part).to_owned(), doc)
                    })
                    .collect(),
            );
            visible.insert(key.to_owned(), json!(ladder.visible));
            residuals.insert(key.to_owned(), json!(r));
            sums.insert(
                key.to_owned(),
                json!({"to_this_runs_b": to_total, "bar": sum, "to_committed_b_of_its_bar": to_b}),
            );
        }

        let d = fd::direction(COORDINATE, n3);
        let at = each(&[sc, pc], (2.0 * h, &d), point::PC_FLOOR, along);
        let vs = [direction(sc), direction(pc)];
        let record = json!({
            "h": h,
            "steps": STEPS,
            "epsilon": EPSILON,
            "pc_floor": point::PC_FLOOR,
            "parts": PARTS,
            "shape": [PARTS.len(), rows, n3],
            "kappa_oo_from": oo_from,
            "sc_cross_irrep_rows_zero": kept[0].iter().filter(|k| !**k).count(),
            "ratio": ratio,
            "ratio_window": [RATIO_WINDOW.0, RATIO_WINDOW.1],
            "visible": visible,
            "residuals": residuals,
            "sum": sums,
            "guard": {"coordinate": COORDINATE, "direction": DIRECTION, "s": 2.0 * h},
        });
        Manifest::write(&format!("{prefix}{SET}"), &files, &guard(&at, &vs), record);
    }
}
