//! `common::nevpt2_cubic::qd::couplings` (tier 4; `docs/nevpt2_cubic.md`,
//! "A QD state", eqs. qd3 and hab, "The bars"): the NEVPT2 cubic
//! harness's couplings at the unequal-weight QD point, SC and PC, its set
//! `qd_unequal_couplings` over `qd_unequal_point.json`. The equal-weight
//! point's set (`nevpt2_cubic_qd_equal_couplings_device`) is this file's
//! code at the other point, and the doublet's
//! (`nevpt2_cubic_qd_doublet_couplings_device`) the same over an [`Over`]:
//! its contractions, directions, guard bars and the reach no corner
//! passes; both points here are [`FULL`].
//!
//! - **The arrays** (the generator below): along the straight set's
//!   directions a, b and c (`nevpt2_cubic_straight_device`'s `SEEDS`, full
//!   directions: the skew H₂CO is C₁) and `couplings::PAIRS`' pairs (a,
//!   a), (a, b) and (b, c), at the rungs h, 2h and 4h: D_uv of
//!   M's row P, M = Rᵀ H_eff R at R₀'s R, into
//!   `<set>_second_<sc|pc>.npy` (`[3 rungs][3 pairs][n]`, C order, its
//!   element Q ≠ P h^AB_PQ's ladder), and the first difference of every
//!   element of M along each pair's second direction, into
//!   `<set>_first_<sc|pc>.npy` (`[3 rungs][3 pairs][n][n]`, M_QQ′ at Q′
//!   n + Q), every pair's h^A_QQ′. One H_eff a geometry serves every Q and
//!   both contractions: 31 geometries, R₀ among them, at 0.4 s each.
//! - **The steps** ([`FROM`]): each contraction's and each order's the
//!   largest 2⁻ⁿ at which every root is matched to R₀'s, PC's dropped
//!   counts are the point's at every geometry and the order's ladder
//!   settles (below), its rounding σ / h^p
//!   falling with h; the record's `h_first` and `h_second`.
//! - **The bars** (`couplings::richardson`): R(h) = (4 D(h) − D(2h)) / 3,
//!   its bar |R(h) − R(2h)| plus R(h)'s rounding at σ, one evaluation's
//!   rounding bound on each element M_QQ′: [`UNIT`] of H_eff's largest
//!   element (114 Eh; the point's L, rounded to about 1e-14 of it) plus
//!   the SA solve's stop, ‖(Z, z)‖ of W^QQ′'s Lagrangian at R₀ times the
//!   largest ‖g_SA‖ the re-solves stopped at (E[W]'s first-order error at
//!   an unconverged orbital set is −Z · g_SA), the record's `sigma_first`
//!   and `sigma_second`.
//! - **The ladder** (the fast case, on the committed arrays): each
//!   element's ratio within 4 ± a fifth wherever its spread is past ten
//!   times its rounding; each h^AB_PQ's bar printed against 1e-7
//!   hartree/bohr² (`docs/nevpt2_cubic.md`, "The bars", h^AB_PQ's row),
//!   the record's `over` naming each past it.
//! - **Check (a)** (the slow case): each pair's analytic numerator at R₀
//!   (`couplings::numerators`: h_QQ′ off the diagonal by the coupling's
//!   pass, state Q's QD-NEVPT2 gradient on it) along a, b and c against
//!   the committed first differences, within the difference's bar plus
//!   [`CHECK_A`]; state P's against the point's own gradient too.
//! - **The guard** (`<set>.json`, `nevpt2_cubic::Manifest`): the inputs'
//!   SHA-256s, `qd_unequal_point.json` among them, and the roots'
//!   energies and each contraction's H_eff at R₀ within 1e-9 Eh, which the
//!   slow case recomputes; the fast case fails it on a changed energy and
//!   a changed point digest.
//!
//! Slow: `the_qd_unequal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;
use crate::common::nevpt2_cubic::straight::SEEDS;
use crate::nevpt2_cubic_straight_device::name;

use common::fd;
use common::nevpt2_cubic::qd::couplings::{
    self, Couplings, Geometry, Numerator, PAIRS, Richardson,
};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point, Qd};
use common::nevpt2_cubic::skeleton::RUNGS;
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::Contraction;

/// The set's files' prefix: the set is `qd_unequal_couplings`, its
/// point's `qd_unequal_point`.
const PREFIX: &str = "qd_unequal_";
/// The steps are 2⁻ⁿ, n from [`FROM`]`.0` to `.1`: each contraction's
/// and each order's the largest at which the roots are matched, PC's
/// dropped counts are the point's at every geometry and the ladder
/// settles (the module's doc).
pub(crate) const FROM: (i32, i32) = (6, 15);
/// One evaluation's rounding of M, of H_eff's largest element.
pub(crate) const UNIT: f64 = 1e-14;
/// Check (a)'s allowance past the difference's bar, Eh/bohr.
pub(crate) const CHECK_A: f64 = 1e-8;
/// h^AB_PQ's bar the consumers hold, hartree/bohr².
pub(crate) const SECOND: f64 = 1e-7;
/// The guard's bars by name.
const BARS: [(&str, f64); 3] = [("energies", 1e-9), ("h_eff_pc", 1e-9), ("h_eff_sc", 1e-9)];

/// The directions a, b and c: each seed's unit direction.
pub(crate) fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| fd::direction(seed, p.coordinates()))
}

/// What a point's set runs over: its contractions, in [`CONTRACTIONS`]'
/// order, its directions a, b and c, the guard's bars by name and the
/// reach no corner may pass, bohr.
pub(crate) struct Over {
    pub contractions: &'static [Contraction],
    pub directions: fn(&Point) -> [Vec<f64>; 3],
    pub bars: &'static [(&'static str, f64)],
    pub reach: f64,
}

/// The unequal and equal points' [`Over`]: both contractions, the seeds'
/// full directions, no reach.
pub(crate) const FULL: Over = Over {
    contractions: &CONTRACTIONS,
    directions,
    bars: &BARS,
    reach: f64::INFINITY,
};

/// `c`'s index in [`CONTRACTIONS`], `Geometry::h_eff`'s order.
fn index(c: Contraction) -> usize {
    CONTRACTIONS
        .iter()
        .position(|&x| x == c)
        .expect("a contraction")
}

/// `c`'s state at `p`.
fn state(p: &Point, c: Contraction) -> &Qd {
    (p.qd.iter())
        .find(|qd| qd.contraction == c)
        .expect("the contraction's state")
}

/// The guard's values at R₀ under `over`'s contractions.
fn guard(g: &Geometry, over: &Over) -> BTreeMap<String, Vec<f64>> {
    let mut out: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    out.insert("energies".to_owned(), g.energies.clone());
    for &c in over.contractions {
        out.insert(format!("h_eff_{}", name(c)), g.h_eff[index(c)].clone());
    }
    out
}

/// One contraction's ladders, their steps and each element's σ (the
/// first differences', `n²`, then the second's, `n`) and state P.
pub(crate) struct Set {
    pub couplings: Couplings,
    pub h: (f64, f64),
    pub sigma: (Vec<f64>, Vec<f64>),
    pub state: usize,
}

impl Set {
    /// R(h) and the bars of the first differences, then of the second.
    fn richardson(&self) -> std::result::Result<[Richardson; 2], String> {
        Ok([
            couplings::richardson(&self.couplings.first, (self.h.0, 1), &self.sigma.0)
                .map_err(|e| format!("h^A's {e}"))?,
            couplings::richardson(&self.couplings.second, (self.h.1, 2), &self.sigma.1)
                .map_err(|e| format!("h^AB's {e}"))?,
        ])
    }
}

/// The set's committed ladders under each of `over`'s contractions.
fn committed(set: &str, manifest: &Manifest, over: &Over) -> Vec<Set> {
    (over.contractions.iter())
        .map(|&c| {
            let read = |order: &str| -> [Vec<f64>; 3] {
                let at = nevpt2_cubic::path(&format!("{set}_{order}_{}.npy", name(c)));
                let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| {
                    panic!(
                        "{}: {e}; write it with `{}`",
                        at.display(),
                        nevpt2_cubic::command(set)
                    )
                });
                let mut all = vec![0.0; shape.iter().product()];
                fb_io::npy::read_npy_c_into(&at, &shape, &mut all).unwrap();
                let per = all.len() / RUNGS.len();
                std::array::from_fn(|k| all[k * per..(k + 1) * per].to_vec())
            };
            let record = &manifest.doc["record"][name(c)];
            let floats = |key: &str| -> Vec<f64> {
                (record[key].as_array().expect("an array").iter())
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            };
            Set {
                couplings: Couplings {
                    second: read("second"),
                    first: read("first"),
                },
                h: (
                    record["h_first"].as_f64().expect("the first's step"),
                    record["h_second"].as_f64().expect("the second's step"),
                ),
                sigma: (floats("sigma_first"), floats("sigma_second")),
                state: record["state"].as_u64().expect("state P") as usize,
            }
        })
        .collect()
}

/// The fast case's checks on `prefix`'s set (the module's doc).
pub(crate) fn the_ladders_hold_and_the_guard_fails_on_a_changed_point(prefix: &str) {
    the_ladders_hold_and_the_guard_fails_on_a_changed_point_over(prefix, &FULL);
}

/// [`the_ladders_hold_and_the_guard_fails_on_a_changed_point`] over `over`.
pub(crate) fn the_ladders_hold_and_the_guard_fails_on_a_changed_point_over(
    prefix: &str,
    over: &Over,
) {
    let set = format!("{prefix}couplings");
    let manifest = Manifest::read(&set);
    manifest.stale().unwrap();
    for (&c, one) in over
        .contractions
        .iter()
        .zip(committed(&set, &manifest, over))
    {
        let [first, second] = one
            .richardson()
            .unwrap_or_else(|e| panic!("{}: {e}", name(c)));
        let n = second.value.len() / PAIRS.len();
        println!(
            "{}: h {:e} and {:e}; h^AB_PQ's ladders: {} resolved, worst ratio {:.3}; h^A's: {} \
             resolved, worst {:.3}",
            name(c),
            one.h.1,
            one.h.0,
            second.resolved,
            second.worst,
            first.resolved,
            first.worst
        );
        for (k, pair) in PAIRS.iter().enumerate() {
            for q in (0..n).filter(|&q| q != one.state) {
                let at = k * n + q;
                println!(
                    "  {}: pair {pair:?}, Q {q}: h^AB_PQ {:+.6e}, bar {:.2e}{}",
                    name(c),
                    second.value[at],
                    second.bar[at],
                    if second.bar[at] < SECOND {
                        ""
                    } else {
                        ", past 1e-7"
                    }
                );
            }
        }
        let largest = first.bar.iter().fold(0.0_f64, |l, b| l.max(*b));
        println!("  {}: h^A's largest bar {largest:.2e}", name(c));
    }

    let recorded: BTreeMap<String, Vec<f64>> = (manifest.doc["guard"].as_object().unwrap().iter())
        .map(|(k, v)| {
            let v = (v.as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect();
            (k.clone(), v)
        })
        .collect();
    assert_eq!(manifest.moved(&recorded, over.bars), Ok(0.0));
    let command = nevpt2_cubic::command(&set);
    let mut changed = recorded.clone();
    changed.get_mut("energies").unwrap()[0] += 2e-9;
    let e = manifest.moved(&changed, over.bars).unwrap_err();
    assert!(
        e.contains(&command),
        "the energy's message names the command: {e}"
    );
    let point = (manifest.doc["inputs"].as_object().unwrap().keys())
        .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{prefix}point.json")))
        .expect("point.json is an input")
        .clone();
    let mut doc = manifest.doc.clone();
    doc["inputs"][&point] = json!("0".repeat(64));
    let e = Manifest { set, doc }.stale().unwrap_err();
    assert!(
        e.contains(&command) && e.contains(&point),
        "the digest's message names point.json and the command: {e}"
    );
}

/// Check (a) at `p` against each contraction's [`Set`]: each line's miss
/// and its bar, and whether every one holds.
fn check_a(
    p: &Point,
    numerators: &[Numerator],
    sets: &[Set],
    over: &Over,
) -> (Vec<serde_json::Value>, bool) {
    let dirs = (over.directions)(p);
    let mut lines = Vec::new();
    let mut holds = true;
    for (one, &c) in sets.iter().zip(over.contractions) {
        let qd = state(p, c);
        let [first, _] = one
            .richardson()
            .unwrap_or_else(|e| panic!("{}: {e}", name(c)));
        let n = qd.eigenvalues.len();
        for (k, pair) in PAIRS.iter().enumerate() {
            let d = &dirs[pair.1];
            let along = |v: &[f64]| d.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
            for num in numerators.iter().filter(|x| x.contraction == c) {
                let (q, qq) = num.states;
                let at = k * n * n + q + n * qq;
                let (want, bar) = (first.value[at], first.bar[at] + CHECK_A);
                let mut got = vec![along(&num.value)];
                if q == qd.state && qq == qd.state {
                    got.push(along(&qd.gradient));
                }
                for got in got {
                    let miss = (got - want).abs();
                    println!(
                        "{}: along {}, ({q}, {qq}): d·h {got:+.9e}, the difference {want:+.9e}, \
                         miss {miss:.2e} of {bar:.2e}",
                        name(c),
                        pair.1
                    );
                    holds &= miss <= bar;
                    lines.push(json!({"contraction": name(c), "direction": pair.1, "states": [q, qq], "miss": miss, "bar": bar}));
                }
            }
        }
    }
    (lines, holds)
}

/// Each element's σ under `c` (the module's "The bars"): M's first
/// differences' `n²`, then row P's `n`.
fn sigmas(
    c: Contraction,
    qd: &Qd,
    numerators: &[Numerator],
    geometries: &[Geometry],
) -> (Vec<f64>, Vec<f64>) {
    let k = index(c);
    let largest = (geometries.iter())
        .flat_map(|g| g.h_eff[k].iter())
        .fold(0.0_f64, |l, x| l.max(x.abs()));
    let stop = geometries
        .iter()
        .fold(0.0_f64, |l, g| l.max(g.gradient_norm));
    let n = qd.eigenvalues.len();
    let z = |q: usize, qq: usize| {
        (numerators.iter())
            .find(|x| x.contraction == c && x.states == (q.min(qq), q.max(qq)))
            .expect("every pair's numerator")
            .z_norm
    };
    let sigma = |q: usize, qq: usize| UNIT * largest + z(q, qq) * stop;
    (
        (0..n * n).map(|at| sigma(at % n, at / n)).collect(),
        (0..n).map(|q| sigma(qd.state, q)).collect(),
    )
}

/// The generator at `prefix`'s point `p` (the module's doc).
pub(crate) fn generate(prefix: &str, p: &Point) {
    generate_over(prefix, p, &FULL);
}

/// [`generate`] over `over`: a step whose corners pass its reach is
/// skipped.
#[expect(
    clippy::too_many_lines,
    reason = "the generator's refusals and steps, then its files and the manifest that records them"
)]
pub(crate) fn generate_over(prefix: &str, p: &Point, over: &Over) {
    let set = format!("{prefix}couplings");
    let dirs = (over.directions)(p);
    let start = std::time::Instant::now();
    let (g0, numerators) = couplings::numerators(p);
    println!(
        "R₀ and the numerators: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    for num in &numerators {
        println!(
            "{}: {:?}: ‖(Z, z)‖ {:.3e}, residual {:.1e}",
            name(num.contraction),
            num.states,
            num.z_norm,
            num.residual
        );
    }
    for &c in over.contractions {
        let (h, qd) = (&g0.h_eff[index(c)], state(p, c));
        let off = (h.iter().zip(&qd.h_eff)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!("{}: H_eff at R₀ off the point's by {off:.2e}", name(c));
        assert!(off <= 1e-9, "{}: H_eff at R₀ is not the point's", name(c));
    }
    let pc = over.contractions.contains(&Contraction::Pc);
    assert!(
        !pc || g0.holds(p),
        "PC's dropped counts at R₀ are not the point's"
    );
    // Each contraction's first differences, then its second, at their
    // steps: the ladder, the step, each element's σ and the re-solves'
    // largest ‖g_SA‖.
    type Chosen = Option<([Vec<f64>; 3], f64, Vec<f64>, f64)>;
    let mut chosen: Vec<[Chosen; 2]> = over
        .contractions
        .iter()
        .map(|_| Default::default())
        .collect();
    let mut reach = 0.0;
    for n in FROM.0..=FROM.1 {
        let h = 2.0_f64.powi(-n);
        let start = std::time::Instant::now();
        let all = couplings::corners(&dirs, h);
        let far = (all.iter())
            .map(|r| r.iter().map(|x| x * x).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);
        if far > over.reach {
            println!(
                "h 2^-{n}: a corner reaches {far:.3e}, past {:e}",
                over.reach
            );
            continue;
        }
        reach = f64::max(reach, far);
        let mut geometries = vec![g0.clone()];
        geometries.extend(all[1..].iter().map(|r| couplings::at(p, r)));
        let stop = geometries
            .iter()
            .fold(0.0_f64, |l, g| l.max(g.gradient_norm));
        let held = geometries.iter().all(|g| g.holds(p));
        let matched = geometries.iter().all(Geometry::matched);
        println!(
            "h 2^-{n}: {} geometries in {:.1} s, the largest ‖g_SA‖ {stop:.1e}, the roots \
             matched {matched}, PC's counts held {held}",
            all.len(),
            start.elapsed().as_secs_f64()
        );
        if !matched {
            continue;
        }
        for (k, &c) in over.contractions.iter().enumerate() {
            let qd = state(p, c);
            if c == Contraction::Pc && !held {
                continue;
            }
            let ms: Vec<Vec<f64>> = geometries.iter().map(|g| g.projected(qd)).collect();
            let ladder = Couplings::from(&dirs, h, &ms, qd.state);
            let sigma = sigmas(c, qd, &numerators, &geometries);
            let orders = [(ladder.first, sigma.0, 1), (ladder.second, sigma.1, 2)];
            for (order, (d, sigma, power)) in orders.into_iter().enumerate() {
                if chosen[k][order].is_some() {
                    continue;
                }
                match couplings::richardson(&d, (h, power), &sigma) {
                    Ok(_) => chosen[k][order] = Some((d, h, sigma, stop)),
                    Err(e) => println!("  {}: order {power}: {e}", name(c)),
                }
            }
        }
        if chosen.iter().flatten().all(Option::is_some) {
            break;
        }
    }
    let chosen: Vec<(Set, [f64; 2])> = (chosen.into_iter().zip(over.contractions))
        .map(|(orders, &c)| {
            let qd = state(p, c);
            let [first, second] = orders.map(|x| {
                x.unwrap_or_else(|| {
                    panic!(
                        "no step down to 2^-{} holds PC's counts and settles the ladder",
                        FROM.1
                    )
                })
            });
            let one = Set {
                couplings: Couplings {
                    first: first.0,
                    second: second.0,
                },
                h: (first.1, second.1),
                sigma: (first.2, second.2),
                state: qd.state,
            };
            (one, [first.3, second.3])
        })
        .collect();
    let mut files = vec![nevpt2_cubic::path(&format!("{prefix}point.json"))];
    let mut record = serde_json::Map::new();
    for (&c, (one, stop)) in over.contractions.iter().zip(&chosen) {
        let qd = state(p, c);
        let [_, second] = one.richardson().expect("settled");
        let n = qd.eigenvalues.len();
        let over: Vec<_> = (0..second.bar.len())
            .filter(|&at| at % n != qd.state && second.bar[at] >= SECOND)
            .map(|at| json!({"pair": PAIRS[at / n], "q": at % n, "bar": second.bar[at]}))
            .collect();
        for (order, d, shape) in [
            (
                "second",
                &one.couplings.second,
                vec![RUNGS.len(), PAIRS.len(), n],
            ),
            (
                "first",
                &one.couplings.first,
                vec![RUNGS.len(), PAIRS.len(), n, n],
            ),
        ] {
            let at = nevpt2_cubic::path(&format!("{set}_{order}_{}.npy", name(c)));
            let flat: Vec<f64> = d.iter().flatten().copied().collect();
            fb_io::npy::write_npy_c(&at, &shape, &flat).unwrap();
            println!("wrote {}", at.display());
            files.push(at);
        }
        record.insert(
            name(c).to_owned(),
            json!({"state": qd.state, "h_first": one.h.0, "h_second": one.h.1, "sigma_first": one.sigma.0, "sigma_second": one.sigma.1, "largest_gradient_norm": stop, "over": over}),
        );
    }
    let sets: Vec<Set> = chosen.into_iter().map(|(one, _)| one).collect();
    let (lines, holds) = check_a(p, &numerators, &sets, over);
    assert!(holds, "check (a) misses: {lines:?}");
    record.insert("seeds".to_owned(), json!(SEEDS));
    if over.reach.is_finite() {
        record.insert(
            "reach".to_owned(),
            json!({"bar": over.reach, "largest": reach}),
        );
    }
    record.insert("pairs".to_owned(), json!(PAIRS));
    record.insert("rungs".to_owned(), json!(RUNGS));
    record.insert("unit".to_owned(), json!(UNIT));
    record.insert("tol_grad".to_owned(), json!(couplings::TOL_GRAD));
    record.insert("check_a".to_owned(), json!(lines));
    record.insert(
        "layout".to_owned(),
        json!({"second": "[rung][pair][Q]: D_uv of M's row P, M = Rᵀ H_eff R", "first": "[rung][pair][Q′][Q]: the first difference of M along the pair's second direction"}),
    );
    Manifest::write(
        &set,
        &files,
        &guard(&g0, over),
        serde_json::Value::Object(record),
    );
}

/// The slow case at `prefix`'s point `p` (the module's doc).
pub(crate) fn the_couplings_are_the_numerators(prefix: &str, p: &Point) {
    the_couplings_are_the_numerators_over(prefix, p, &FULL);
}

/// [`the_couplings_are_the_numerators`] over `over`.
pub(crate) fn the_couplings_are_the_numerators_over(prefix: &str, p: &Point, over: &Over) {
    let set = format!("{prefix}couplings");
    let manifest = Manifest::read(&set);
    let start = std::time::Instant::now();
    let (g0, numerators) = couplings::numerators(p);
    println!(
        "R₀ and the numerators: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    for n in &numerators {
        println!(
            "{}: {:?}: ‖(Z, z)‖ {:.3e}, residual {:.1e}",
            name(n.contraction),
            n.states,
            n.z_norm,
            n.residual
        );
    }
    let moved = manifest.hold(&guard(&g0, over), over.bars);
    println!("the guard moved {moved:.2e}");
    let (lines, holds) = check_a(p, &numerators, &committed(&set, &manifest, over), over);
    assert!(holds, "check (a) misses: {lines:?}");
}

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

#[test]
fn the_qd_unequal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_ladders_hold_and_the_guard_fails_on_a_changed_point(PREFIX);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_unequal_couplings_are_the_numerators() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_couplings_are_the_numerators(PREFIX, &point());
}

/// The generator: the ladders into `qd_unequal_couplings_<second|first>_<sc|pc>.npy`
/// and the manifest into `qd_unequal_couplings.json`, refused off the
/// ratio or check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    generate(PREFIX, &point());
}
