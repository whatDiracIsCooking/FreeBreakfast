//! `common::nevpt2_cubic::qd::total` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "Open shells", "The residuals",
//! "The divisions", "The bars"): the harness's check (a) at the SA-3 of
//! doublets' QD point, state P's E_P^abv = term (i) + eq. qd3's eigenvalue
//! terms along the directional reference's v against aᵀ R(v) b, SC alone,
//! its set `qd_doublet_total`, by `qd_equal_total`'s array, couplings,
//! bars, check (a), ladder and guard
//! (`nevpt2_cubic_qd_equal_total_device.rs`'s module doc), over
//! `qd_doublet_point.json`, `qd_doublet_responses.json`,
//! `qd_doublet_zc.json`, `qd_doublet_couplings.json` and
//! `directional.json`'s `qd_doublet_sc`:
//!
//! - **In the plane**: a, b and c the seeds' in-plane parts
//!   (`qd::b::in_plane`), v the reference's direction's, the reference's
//!   own R(v) being along that part.
//! - **The steps**: every corner within 6.25e-3 bohr, the SA-3's reach.
//!   L's parts at the largest 2⁻ⁿ, n ≥ 10, whose corners R₀ ± 4h u, u = x
//!   ± y ± v, are within it, E^corr at the lesser of that and
//!   `qd_unequal_b`'s width rule (`qd_doublet_third`'s); the multiplier
//!   term's D_xy g at the largest 2⁻ⁿ, n ≥ 9, whose corners R₀ ± 4h (x ±
//!   y) over every pair taken are (`qd_doublet_multiplier`'s); the
//!   couplings along v at `qd::total::settled`'s step from
//!   `qd_doublet_couplings`' down, each corner held within the reach.
//!
//! Slow: `the_committed_qd_doublet_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::{BTreeMap, HashMap};

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_multiplier_device::Along;
use crate::nevpt2_cubic_qd_unequal_b_device::DELTA;
use common::fd;
use common::nevpt2_cubic::multiplier::{RUNGS, Second};
use common::nevpt2_cubic::qd::b::{self as qd_b, in_plane};
use common::nevpt2_cubic::qd::multiplier as qd_multiplier;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::third::{Corners, TERMS};
use common::nevpt2_cubic::qd::{couplings, responses, total};
use common::nevpt2_cubic::skeleton::RESOLVED;
use common::nevpt2_cubic::straight::{PAIRS, SEEDS};
use common::nevpt2_cubic::total::{Reference, reference_path};
use common::nevpt2_cubic::{self, Manifest, read_in};
use common::nevpt2_water::Contraction;

/// The set.
const SET: &str = "qd_doublet_total";
/// The reference's case prefix and the point's files'.
const PREFIX: &str = "qd_doublet_";
/// The one contraction.
const TAG: &str = "sc";
/// The reach past which the SA-3 nears another minimum, bohr.
const REACH: f64 = 6.25e-3;
/// L's parts' steps are 2⁻ⁿ from n = 10 down, the multiplier term's from
/// n = 9 (the module's "The steps").
const FROM: (i32, i32) = (10, 9);
/// The ladder's ratio, 4 within a fifth.
const RATIO: (f64, f64) = (4.0, 0.8);
/// The guard's bar on L at the point, hartree: two Lagrangian solves'
/// multipliers move about 1e-10.
const GUARD: f64 = 1e-8;
/// A gap's error in the pair bound, hartree: `qd_doublet_couplings`'
/// guard on the energies at R₀.
const GAP_ERROR: f64 = 1e-9;
/// A visible term: past ten times the check's bar.
const VISIBLE: f64 = 10.0;
/// A row's columns.
const COLUMNS: [&str; 10] = [
    "value",
    "error",
    "third",
    "third_error",
    "multiplier",
    "multiplier_error",
    "eigenvalue",
    "pair_bound",
    "reference",
    "reference_error",
];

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

/// The directions a, b and c: each seed's in-plane part.
fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| in_plane(p, &fd::direction(seed, p.coordinates())))
}

/// The largest |u| over `lines`.
fn farthest(lines: &[Vec<f64>]) -> f64 {
    (lines.iter())
        .map(|u| u.iter().map(|x| x * x).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// The largest 2⁻ⁿ, n ≥ `from`, whose 4h u stays within [`REACH`] over
/// `lines` and under `w` / 8 (the module's "The steps").
fn step(from: i32, lines: &[Vec<f64>], w: f64) -> f64 {
    let far = farthest(lines);
    let mut n = from;
    while 4.0 * far * 2.0_f64.powi(-n) > REACH || 8.0 * 2.0_f64.powi(-n) >= w {
        n += 1;
    }
    2.0_f64.powi(-n)
}

/// The lines x ± y ± v a triple's corners lie on.
fn corner_lines(dirs: [&[f64]; 3]) -> Vec<Vec<f64>> {
    [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
        .map(|(sb, sc)| {
            (0..dirs[0].len())
                .map(|i| dirs[0][i] + sb * dirs[1][i] + sc * dirs[2][i])
                .collect()
        })
        .to_vec()
}

/// The lines x ± y over `pairs`.
fn pair_lines(pairs: &[(&[f64], &[f64])]) -> Vec<Vec<f64>> {
    (pairs.iter())
        .flat_map(|(x, y)| [1.0, -1.0].map(|s| x.iter().zip(*y).map(|(x, y)| x + s * y).collect()))
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// λ^d = Σ_C d_C λ^C and its bar Σ_C |d_C| bar^C over the committed
/// columns of `tag` (`qd_equal_multiplier`'s: (Z, {z_r})^C, ζ^C and
/// z^c,C, each `[2][3 n_atom][rows]`, value then bar).
fn along(p: &Point, tag: &str, d: &[f64]) -> Along {
    let zx = read_in(SET, &format!("{PREFIX}responses_zx_{tag}.npy")).1;
    let zetax = read_in(SET, &format!("{PREFIX}responses_zetax_{tag}.npy")).1;
    let zcx = read_in(SET, &format!("{PREFIX}zcx_{tag}.npy")).1;
    let [count, len, rotating] = responses::cas_rows(p);
    assert_eq!(rotating, 0, "no pair rotates at equal weights");
    let pairs = p.qd[0].zeta.len();
    let (n3, m2) = (p.coordinates(), p.h_mo.len());
    let combine = |from: &[f64], rows: usize, half: usize, abs: bool| {
        let mut out = vec![0.0; rows];
        for (x, w) in d.iter().enumerate() {
            let w = if abs { w.abs() } else { *w };
            let at = half * n3 * rows + x * rows;
            out.iter_mut()
                .zip(&from[at..at + rows])
                .for_each(|(o, v)| *o += w * v);
        }
        out
    };
    let cas = count + len;
    let mut z_c = combine(&zx, cas, 0, false).split_off(count);
    z_c.extend(combine(&zetax, pairs, 0, false));
    let mut z_c_bar = combine(&zx, cas, 1, true).split_off(count);
    z_c_bar.extend(combine(&zetax, pairs, 1, true));
    Along {
        z_o: combine(&zx, cas, 0, false)[..count].to_vec(),
        z_c,
        zc: combine(&zcx, m2, 0, false),
        bar: [
            combine(&zx, cas, 1, true)[..count].to_vec(),
            z_c_bar,
            combine(&zcx, m2, 1, true),
        ],
    }
}

/// The least SC width over the lines a ± b ± v the triple's corners lie
/// on, each in its own parameter (`qd_equal_third`'s).
fn least_width(p: &Point, dirs: [&[f64]; 3]) -> f64 {
    let mut lines: Vec<Vec<f64>> = Vec::new();
    for (sb, sc) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let u: Vec<f64> = (0..dirs[0].len())
            .map(|i| dirs[0][i] + sb * dirs[1][i] + sc * dirs[2][i])
            .collect();
        let minus: Vec<f64> = u.iter().map(|x| -x).collect();
        if !lines.iter().any(|l| *l == u || *l == minus) {
            lines.push(u);
        }
    }
    let norms_at = |s: f64, u: &[f64]| {
        let (r, at) = qd_b::displaced(p, (s, u));
        qd_b::own_norms(p, &r, &[at])
            .pop()
            .expect("one input's norms")
    };
    let centre = norms_at(0.0, &lines[0]);
    (lines.iter())
        .map(|u| {
            let norms = [norms_at(-DELTA, u), centre.clone(), norms_at(DELTA, u)];
            qd_b::least_width(&norms, DELTA).0
        })
        .fold(f64::INFINITY, f64::min)
}

/// `qd_doublet_couplings`' committed R(h) and bars under `tag`: the first
/// couplings along a, b and c (`[3][n²]`, M_QQ′ at Q′ n + Q) and h^ab_PQ
/// and h^bc_PQ (`[2][n]`), with its steps, σ and state P.
struct Committed {
    first: [(Vec<f64>, Vec<f64>); 3],
    second: [(Vec<f64>, Vec<f64>); 2],
    h: (f64, f64),
    sigma: (Vec<f64>, Vec<f64>),
    state: usize,
}

fn committed(tag: &str) -> Committed {
    let set = format!("{PREFIX}couplings");
    let record = &Manifest::read(&set).doc["record"][tag];
    let ladder = |order: &str| -> [Vec<f64>; 3] {
        let (_, all) = read_in(SET, &format!("{set}_{order}_{tag}.npy"));
        let per = all.len() / RUNGS.len();
        std::array::from_fn(|k| all[k * per..(k + 1) * per].to_vec())
    };
    let h = (
        record["h_first"].as_f64().expect("the first's step"),
        record["h_second"].as_f64().expect("the second's step"),
    );
    let sigma = (
        floats(&record["sigma_first"]),
        floats(&record["sigma_second"]),
    );
    let first = couplings::richardson(&ladder("first"), (h.0, 1), &sigma.0).expect("settled");
    let second = couplings::richardson(&ladder("second"), (h.1, 2), &sigma.1).expect("settled");
    let (nn, n) = (sigma.0.len(), sigma.1.len());
    let cut = |r: &couplings::Richardson, k: usize, len: usize| {
        (
            r.value[k * len..(k + 1) * len].to_vec(),
            r.bar[k * len..(k + 1) * len].to_vec(),
        )
    };
    Committed {
        first: [0, 1, 2].map(|k| cut(&first, k, nn)),
        second: [1, 2].map(|k| cut(&second, k, n)),
        h,
        sigma,
        state: record["state"].as_u64().expect("state P") as usize,
    }
}

/// Check (a) on a committed row: the miss, the bar, and the misses
/// without the multiplier term and without eq. qd3's terms.
fn check_a(row: &[f64], extra: f64) -> (f64, f64, f64, f64) {
    let bar = 2.0 * (row[1] + row[9]) + row[7] + extra;
    let off = |x: f64| (x - row[8]).abs();
    (off(row[0]), bar, off(row[0] - row[4]), off(row[0] - row[6]))
}

/// The committed row meets the reference, each term is visible or named,
/// and the guard fails on a changed input.
#[test]
fn the_committed_qd_doublet_total_meets_the_reference_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    for (c, tag) in [(Contraction::Sc, TAG)] {
        let (shape, v) = read_in(SET, &format!("{SET}_{tag}.npy"));
        assert_eq!(shape, [PAIRS.len(), COLUMNS.len()], "{tag}'s shape");
        let reference = Reference::read_case(PREFIX, c);
        let at = &record[tag];
        let dirs: Vec<Vec<f64>> = (at["directions"].as_array().unwrap().iter())
            .map(floats)
            .collect();
        let off = (floats(&at["v"]).iter().zip(&reference.direction))
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        // A unit vector's digits through two JSON round trips: a rounding.
        assert!(
            off <= 1e-15,
            "{tag}: the record's v is off the reference's by {off:e}"
        );
        let extra = at["extra"].as_f64().unwrap();
        for (k, ((i, j), row)) in PAIRS.iter().zip(v.chunks(COLUMNS.len())).enumerate() {
            let (want, bar) = reference.contract(&dirs[*i], &dirs[*j]);
            assert!(
                (want - row[8]).abs() <= 1e-12 * want.abs().max(1.0)
                    && (bar - row[9]).abs() <= 1e-12 * bar,
                "{tag} ({i}, {j}): the committed aᵀ R(v) b {} is not the reference's {want}",
                row[8]
            );
            let (miss, allowed, without_m, without_e) = check_a(row, extra);
            println!(
                "{tag} ({i}, {j}): E_P^abv {:+.8e} ± {:.1e} against {want:+.8e} ± {bar:.1e}: \
                 off {miss:.1e}, allowed {allowed:.1e}; without the multiplier term off \
                 {without_m:.1e}, without eq. qd3 off {without_e:.1e}",
                row[0], row[1]
            );
            assert!(
                miss <= allowed,
                "{tag} ({i}, {j}): E_P^abv misses the reference by {miss:e}, past {allowed:e}"
            );
            let named = at["rows"][k]["invisible"].as_array().unwrap();
            for (term, without) in [("multiplier", without_m), ("eigenvalue", without_e)] {
                assert!(
                    named.contains(&json!(term)) || without > VISIBLE * allowed,
                    "{tag} ({i}, {j}): without the {term} term the sum misses by {without:e}, \
                     within ten bars of {allowed:e}, and the record does not name it"
                );
            }
        }
    }
    let command = nevpt2_cubic::command(SET);
    for input in [
        "qd_doublet_point.json",
        "qd_doublet_couplings.json",
        "directional.json",
    ] {
        let mut doc = manifest.doc.clone();
        let key = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("/{input}")))
            .unwrap_or_else(|| panic!("{input} is an input"))
            .clone();
        doc["inputs"][&key] = json!("0".repeat(64));
        let e = Manifest {
            set: SET.to_owned(),
            doc,
        }
        .stale()
        .unwrap_err();
        assert!(
            e.contains(&command) && e.contains(&key),
            "the digest's message names {input} and the command: {e}"
        );
    }
}

/// L at the point under SC, the guard's values.
fn guarded(p: &Point) -> BTreeMap<String, Vec<f64>> {
    BTreeMap::from([(TAG.to_owned(), vec![sc(p).terms[0]])])
}

/// The guard: the point rebuilt and L at it against the recorded one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_doublet_total_guard_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let moved = Manifest::read(SET).hold(&guarded(&point()), &[("sc", GUARD)]);
    println!("the guard moved {moved:.2e}");
}

/// One contraction's couplings over three directions (u, v, w) at its
/// steps, each R(h) with its bar: the firsts along u, v and w (`n²`),
/// then h^uv_PQ and h^vw_PQ (`n`).
struct AlongV {
    first: [(Vec<f64>, Vec<f64>); 3],
    second: [(Vec<f64>, Vec<f64>); 2],
    h: (f64, f64),
}

/// The couplings over `dirs` (u, v, w), the pairs (u, u), (u, v) and (v,
/// w), at `qd`'s state and `committed`'s σ, each order at
/// `qd::total::settled`'s step from the largest at or under `committed`'s
/// whose corners are within the reach down (the module's "The couplings
/// along v").
fn along_v(
    p: &Point,
    qd: &Qd,
    dirs: &[Vec<f64>; 3],
    from: &Committed,
    (r0, seen): (
        &couplings::Geometry,
        &mut HashMap<Vec<u64>, couplings::Geometry>,
    ),
) -> AlongV {
    let within = |mut h: f64| {
        while farthest(&couplings::corners(dirs, h)) > REACH {
            h /= 2.0;
        }
        h
    };
    let (h_first, first) = total::settled(
        p,
        qd,
        dirs,
        (within(from.h.0), 1),
        &from.sigma.0,
        (r0, &mut *seen),
    )
    .unwrap_or_else(|e| panic!("h^v's ladder settles at no step: {e}"));
    let (h_second, second) = total::settled(
        p,
        qd,
        dirs,
        (within(from.h.1), 2),
        &from.sigma.1,
        (r0, seen),
    )
    .unwrap_or_else(|e| panic!("h^av's ladder settles at no step: {e}"));
    let (nn, n) = (from.sigma.0.len(), from.sigma.1.len());
    let cut = |r: &couplings::Richardson, k: usize, len: usize| {
        (
            r.value[k * len..(k + 1) * len].to_vec(),
            r.bar[k * len..(k + 1) * len].to_vec(),
        )
    };
    AlongV {
        first: [0, 1, 2].map(|k| cut(&first, k, nn)),
        second: [1, 2].map(|k| cut(&second, k, n)),
        h: (h_first, h_second),
    }
}

/// One triple (x, y, v)'s row (`qd_unequal_total`'s "The array") and its record.
struct Row {
    row: [f64; 10],
    record: Value,
}

/// The triple `(x, y)` with v at `qd`: term (i) from its seconds D_xy g,
/// D_yv g, D_xv g and λ^v, λ^x, λ^y, plus eq. qd3's terms `eigenvalue`
/// at the pair bound `bound`, against the reference.
#[allow(
    clippy::too_many_arguments,
    reason = "a row's parts, each its own input"
)]
fn row(
    p: &Point,
    (qd, tag): (&Qd, &str),
    (x, y, v): (&[f64], &[f64], &[f64]),
    seconds: [&Second; 3],
    (eigenvalue, bound): (f64, f64),
    reference: &Reference,
    extra: f64,
) -> Row {
    let lines = corner_lines([x, y, v]);
    let h_cas = step(FROM.0, &lines, f64::INFINITY);
    let h_corr = step(FROM.0, &lines, least_width(p, [x, y, v]));
    let start = std::time::Instant::now();
    let (mut cas, mut corr) = (Corners::default(), Corners::default());
    let term = total::term_i(p, qd, (x, y, v), (h_cas, h_corr), (&mut cas, &mut corr));
    println!(
        "{tag}: L's parts at 2^{} and E^corr at 2^{}: {} + {} corners, {:.1} s",
        h_cas.log2(),
        h_corr.log2(),
        cas.len(),
        corr.len(),
        start.elapsed().as_secs_f64()
    );
    let mut ladders = Vec::new();
    for (t, name) in TERMS.iter().enumerate().skip(1) {
        let ladder = term.part(t);
        let [d1, d2, d4] = ladder.d.clone().map(|d| d[0]);
        let resolved = (d1 - d2).abs() > RESOLVED * 1.125 * ladder.sigma / ladder.h.powi(3);
        let ratio = (d2 - d4) / (d1 - d2);
        let (r, e) = ladder.richardson();
        println!(
            "{tag}: {name}: R {:+.6e} ± {:.1e}, ratio {ratio:.2} (resolved {resolved})",
            r[0], e[0]
        );
        assert!(
            !resolved || (ratio - RATIO.0).abs() <= RATIO.1,
            "{tag}: {name}'s ladder's ratio is {ratio}"
        );
        ladders.push(json!({"term": name, "h": ladder.h, "d": [d1, d2, d4],
            "sigma": ladder.sigma, "ratio": ratio, "resolved": resolved}));
    }
    let (l, l_error) = term.richardson();
    let lambdas = [v, x, y].map(|d| along(p, tag, d));
    let (values, bars) = (
        lambdas.each_ref().map(Along::value),
        lambdas.each_ref().map(Along::bar),
    );
    let multiplier = total::multiplier(seconds, [0, 1, 2].map(|k| (&values[k], &bars[k])));
    let (mult, mult_error) = multiplier.richardson(2);
    let own = mult_error - multiplier.propagated.iter().sum::<f64>();
    let (ratio, resolved) = multiplier.ratio(2);
    assert!(
        !resolved || (ratio - RATIO.0).abs() <= RATIO.1,
        "{tag}: the multiplier term's ladder's ratio is {ratio}"
    );
    let (want, want_error) = reference.contract(x, y);
    let row = [
        l + mult + eigenvalue,
        l_error + mult_error,
        l,
        l_error,
        mult,
        mult_error,
        eigenvalue,
        bound,
        want,
        want_error,
    ];
    let (miss, allowed, without_m, without_e) = check_a(&row, extra);
    let own_allowed = 2.0 * (l_error + own + want_error) + bound + extra;
    println!(
        "{tag}: E_P^abv {:+.10e} ± {:.1e} (L {l:+.6e} ± {l_error:.1e}, Σ λ·D g {mult:+.6e} ± \
         {mult_error:.1e}, its difference's own {own:.1e}, eq. qd3 {eigenvalue:+.6e}, pair bound \
         {bound:.1e}); aᵀ R(v) b {want:+.10e} ± {want_error:.1e}; off {miss:.2e}, allowed \
         {allowed:.2e}, at the multiplier difference's own bar {own_allowed:.2e}; without the \
         multiplier term off {without_m:.2e} ({:.1} bars), without eq. qd3 {without_e:.2e} \
         ({:.1} bars)",
        row[0],
        row[1],
        without_m / allowed,
        without_e / allowed
    );
    assert!(
        miss <= allowed,
        "{tag}: E_P^abv misses the reference by {miss:e}, past {allowed:e}"
    );
    let invisible: Vec<&str> = [("multiplier", without_m), ("eigenvalue", without_e)]
        .iter()
        .filter(|(_, w)| *w <= VISIBLE * allowed)
        .map(|(t, _)| *t)
        .collect();
    Row {
        row,
        record: json!({
            "h_cas": h_cas,
            "h_e_corr": h_corr,
            "ladders": ladders,
            "multiplier_ratio": [ratio, resolved],
            "multiplier_own_error": own,
            "off": miss,
            "allowed": allowed,
            "own_allowed": own_allowed,
            "without_multiplier": without_m,
            "without_eigenvalue": without_e,
            "visibility": row[0].abs() / row[1],
            "invisible": invisible,
        }),
    }
}

/// The largest of `bars`' elements, element `skip` of each left out.
fn largest(bars: &[&Vec<f64>], skip: Option<usize>) -> f64 {
    (bars.iter().flat_map(|b| b.iter().enumerate()))
        .filter(|(q, _)| Some(*q) != skip)
        .fold(0.0_f64, |l, (_, x)| l.max(*x))
}

/// The largest |x − y| over x's and y's summed bars.
fn agreement((x, xb): &(Vec<f64>, Vec<f64>), (y, yb): &(Vec<f64>, Vec<f64>)) -> f64 {
    (0..x.len()).fold(0.0_f64, |l, e| l.max((x[e] - y[e]).abs() / (xb[e] + yb[e])))
}

/// The generator: the rows and the couplings along v under each
/// contraction, refused off a ratio or off check (a), and the manifest.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(clippy::too_many_lines, reason = "the set's parts, then its record")]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let begun = std::time::Instant::now();
    let p = point();
    let [a, b, c] = directions(&p);
    assert_eq!(PAIRS, [(0, 1), (1, 2)], "the pairs are (a, b) and (b, c)");
    let mut files: Vec<_> = ["point.json", "responses.json", "zc.json", "couplings.json"]
        .map(|f| nevpt2_cubic::path(&format!("{PREFIX}{f}")))
        .to_vec();
    files.push(reference_path("directional.json"));
    let inverse_norm =
        Manifest::read(&format!("{PREFIX}responses")).doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let full = Reference::read_case(PREFIX, Contraction::Sc).direction;
    let v = in_plane(&p, &full);
    let out_of_plane = (full.iter().zip(&v)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    println!("v's part out of the plane: {out_of_plane:.2e}");
    let start = std::time::Instant::now();
    // D_xy g, D_yv g, D_xv g of each triple (x, y, v).
    let pairs: [[(&[f64], &[f64]); 3]; 2] = [
        [(&a, &b), (&b, &v), (&a, &v)],
        [(&b, &c), (&c, &v), (&b, &v)],
    ];
    let all: Vec<(&[f64], &[f64])> = pairs.iter().flatten().copied().collect();
    let h_multiplier = step(FROM.1, &pair_lines(&all), f64::INFINITY);
    println!(
        "the multiplier term's step {h_multiplier:e}, its farthest corner {:.3e} bohr",
        RUNGS[2] * h_multiplier * farthest(&pair_lines(&all))
    );
    let seconds: [[Second; 3]; 2] =
        pairs.map(|t| t.map(|(x, y)| qd_multiplier::second(&p, (x, y), h_multiplier)));
    println!("the seconds of g: {:.1} s", start.elapsed().as_secs_f64());
    let start = std::time::Instant::now();
    let r0 = couplings::at(&p, &vec![0.0; p.coordinates()]);
    let mut seen = HashMap::new();
    let sets = [
        [a.clone(), v.clone(), b.clone()],
        [c.clone(), v.clone(), b.clone()],
    ];
    let mut record = serde_json::Map::new();
    for (contraction, tag, qd) in [(Contraction::Sc, TAG, sc(&p))] {
        let reference = Reference::read_case(PREFIX, contraction);
        for f in [
            format!("{PREFIX}responses_zx_{tag}.npy"),
            format!("{PREFIX}responses_zetax_{tag}.npy"),
            format!("{PREFIX}zcx_{tag}.npy"),
            format!("{PREFIX}couplings_first_{tag}.npy"),
            format!("{PREFIX}couplings_second_{tag}.npy"),
        ] {
            files.push(nevpt2_cubic::path(&f));
        }
        files.push(reference_path(&format!("directional_{PREFIX}{tag}.npy")));
        // The couplings: this set's over (a, v, b) and (c, v, b), the
        // committed ones beside.
        let from = committed(tag);
        assert_eq!(from.state, qd.state, "{tag}: one state P");
        let [one, two] = sets
            .each_ref()
            .map(|d| along_v(&p, qd, d, &from, (&r0, &mut seen)));
        println!(
            "{tag}: the couplings, {} geometries so far: {:.1} s",
            seen.len() + 1,
            start.elapsed().as_secs_f64()
        );
        let agree = [
            agreement(&one.first[0], &from.first[0]),
            agreement(&one.first[2], &from.first[1]),
            agreement(&two.first[0], &from.first[2]),
            agreement(&two.first[1], &one.first[1]),
            agreement(&two.second[1], &one.second[1]),
        ]
        .into_iter()
        .fold(0.0_f64, f64::max);
        println!("{tag}: the couplings computed twice agree within {agree:.2} of both bars");
        assert!(
            agree <= 1.0,
            "{tag}: the couplings computed twice disagree by {agree} bars"
        );
        // Eq. qd3 over (a, b, c, v).
        let first = [
            &from.first[0],
            &from.first[1],
            &from.first[2],
            &one.first[1],
        ];
        let second = [
            ((0, 1), &from.second[0]),
            ((1, 2), &from.second[1]),
            ((0, 3), &one.second[0]),
            ((3, 1), &one.second[1]),
            ((2, 3), &two.second[0]),
        ];
        let eig = total::eigenvalue(
            qd,
            &first.map(|f| f.0.as_slice()),
            &second.map(|(k, s)| (k, s.0.as_slice())),
        )
        .expect("eq. qd3");
        let m = qd.eigenvalues.len();
        let dh = largest(&first.map(|f| &f.1), None);
        let dh_ab = largest(&second.map(|(_, s)| &s.1), Some(qd.state));
        let bound = total::pair_bound(m, (eig.phi, eig.chi), (dh, dh_ab, GAP_ERROR));
        let s = total::residual_estimate(&p, qd, inverse_norm, reference.max_hessian);
        // No kept span under SC.
        let (epsilon, eta) = (0.0, 0.0);
        let extra = s + epsilon + eta;
        println!(
            "{tag}: eq. qd3 at φ {:.2e}, χ {:.2e}, δh {dh:.1e}, δh^AB {dh_ab:.1e}: the pair \
             bound {bound:.1e}; S {s:.1e}, ε / kept {epsilon:.1e}, η {eta:.1e}",
            eig.phi, eig.chi
        );
        // (x, y, v) over (a, b, c, v): (x 4 + y) 4 + 3.
        let rows: Vec<Row> = [((&a, &b), 7), ((&b, &c), 27)]
            .into_iter()
            .zip(&seconds)
            .map(|(((x, y), at), sec)| {
                row(
                    &p,
                    (qd, tag),
                    (x, y, &v),
                    [&sec[0], &sec[1], &sec[2]],
                    (eig.terms[at], bound),
                    &reference,
                    extra,
                )
            })
            .collect();
        let at = nevpt2_cubic::path(&format!("{SET}_{tag}.npy"));
        let flat: Vec<f64> = rows.iter().flat_map(|r| r.row).collect();
        fb_io::npy::write_npy_c(&at, &[PAIRS.len(), COLUMNS.len()], &flat).unwrap();
        println!("wrote {}", at.display());
        files.push(at);
        let parts = [
            &one.first[1],
            &one.second[0],
            &one.second[1],
            &two.second[0],
        ];
        let mut own: Vec<f64> = parts.iter().flat_map(|x| x.0.iter().copied()).collect();
        own.extend(parts.iter().flat_map(|x| x.1.iter().copied()));
        let at = nevpt2_cubic::path(&format!("{SET}_couplings_{tag}.npy"));
        fb_io::npy::write_npy_c(&at, &[2, m * m + 3 * m], &own).unwrap();
        println!("wrote {}", at.display());
        files.push(at);
        record.insert(
            tag.to_owned(),
            json!({
                "state": qd.state,
                "directions": [&a, &b, &c],
                "v": full,
                "v_in_plane": v,
                "v_out_of_plane": out_of_plane,
                "reach": REACH,
                "h": {"multiplier": h_multiplier,
                    "first": from.h.0, "second": from.h.1,
                    "first_v": [one.h.0, two.h.0], "second_v": [one.h.1, two.h.1]},
                "phi": eig.phi,
                "chi": eig.chi,
                "dh": dh,
                "dh_ab": dh_ab,
                "gap_error": GAP_ERROR,
                "couplings_agree": agree,
                "s": s,
                "inverse_norm": inverse_norm,
                "max_hessian": reference.max_hessian,
                "epsilon_kept": epsilon,
                "eta": eta,
                "extra": extra,
                "rows": rows.iter().map(|r| r.record.clone()).collect::<Vec<Value>>(),
            }),
        );
    }
    record.insert(
        "layout".to_owned(),
        json!({
            "rows": "PAIRS over the straight set's directions, then v",
            "columns": COLUMNS,
            "pairs": PAIRS,
            "couplings": "[2][n² + 3n]: h^v at Q′ n + Q, then h^av_PQ, h^vb_PQ and h^cv_PQ over Q; values, then bars",
            "rungs": RUNGS,
        }),
    );
    Manifest::write(SET, &files, &guarded(&p), Value::Object(record));
    println!("the generator: {:.1} s", begun.elapsed().as_secs_f64());
}
