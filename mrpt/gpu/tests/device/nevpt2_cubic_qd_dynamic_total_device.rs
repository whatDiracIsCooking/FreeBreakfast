//! `common::nevpt2_cubic::qd::total` (tier 4; `docs/nevpt2_cubic.md`, "A
//! QD state", "Dynamic weights", "The residuals", "The divisions", "The
//! bars"): the NEVPT2 cubic harness's check (a) at the QD point at dynamic
//! weights, state P's E_P^abv = term (i) + eq. qd3's eigenvalue terms
//! along the directional reference's v against aᵀ R(v) b, SC and PC, its
//! set `qd_dynamic_total`, by `qd_unequal_total`'s array, steps, couplings,
//! bars, check (a), ladder and guard
//! (`nevpt2_cubic_qd_unequal_total_device.rs`'s module doc), over
//! `qd_dynamic_point.json`, `qd_dynamic_responses.json`,
//! `qd_dynamic_zc.json`, `qd_dynamic_couplings.json` and
//! `directional.json`'s `qd_dynamic_<sc|pc>`.
//!
//! - **The weights move**: L's parts are `qd::third::TERMS_DYNAMIC`'s
//!   (`qd::total::term_i_dynamic`), the weights' term μ·(ω − w(E)) with ω
//!   riding the path among them at the coarser step
//!   (`qd_dynamic_third`'s); the multiplier term's rows read each
//!   corner's ω and carry the weights' constraint ω − w(E), under μ^d =
//!   Σ_C d_C μ^C from `qd_dynamic_responses_mu_<sc|pc>.npy`, its bar Σ_C
//!   |d_C| times each column's (`qd_dynamic_multiplier`'s).
//! - **S** at `qd_dynamic_responses.json`'s ‖J⁻ᵀ‖, the operator its
//!   solve takes, J = A_SA + G W′ Gᵀ.
//! - **The couplings along v**: each order at the largest 2⁻ⁿ from
//!   `qd_dynamic_couplings`' step down where its ladder settles
//!   (`qd::total::settled`), the record's `first_v` and `second_v`, as
//!   `qd_equal_total` takes them.
//!
//! - **The row (e, e, v)** ([`append_row`], the generator's last part;
//!   [`appends_the_row`] alone), the array's third: e the unit Cartesian
//!   of coordinate 2, where eq. dw3's W‴ term (`qd::total::weight_third`)
//!   is past ten times the bar of a cubic whose own error is none, twice
//!   R(v)'s error and the row's pair bound, plus the record's `extra`
//!   ([`energies_bar`]); on the first two rows it is within one. Its
//!   couplings are `qd_dynamic_couplings`' row, its pair bound theirs over
//!   (e, v), its steps the other rows' rules, and h^v there and in
//!   `qd_dynamic_total_couplings_<sc|pc>.npy` agree within both bars. The
//!   generator refuses it with the term within ten bars; the fast case
//!   takes the term and the bar again from the committed row, the record's
//!   μ held to the point's mix.
//!
//! Slow: `the_committed_qd_dynamic_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::{BTreeMap, HashMap};

use serde_json::{Value, json};

use crate::common;
use crate::nevpt2_cubic_multiplier_device::SCHEMES;
use crate::nevpt2_cubic_qd_dynamic_couplings_device::{committed_row, unit};
use crate::nevpt2_cubic_qd_unequal_b_device::{DELTA, sc_step};
use common::fd;
use common::nevpt2_cubic::multiplier::Along;
use common::nevpt2_cubic::multiplier::{RUNGS, Second};
use common::nevpt2_cubic::qd::b as qd_b;
use common::nevpt2_cubic::qd::multiplier as qd_multiplier;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::qd::third::{Corners, TERMS_DYNAMIC as TERMS};
use common::nevpt2_cubic::qd::{couplings, responses, total};
use common::nevpt2_cubic::skeleton::RESOLVED;
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::{Reference, reference_path};
use common::nevpt2_cubic::{self, Manifest, read_in};
use common::nevpt2_water::Contraction;
use fb_mcscf::dynamic_weights::DynamicWeights;

/// The set.
const SET: &str = "qd_dynamic_total";
/// The reference's case prefix and the point's files'.
const PREFIX: &str = "qd_dynamic_";
/// PC's step on E^corr, bohr: 2⁻¹¹, `qd_dynamic_third`'s.
const H_PC: f64 = 1.0 / 2048.0;
/// The step of L's parts no perturber's norm enters, bohr: 2⁻⁹,
/// `qd_dynamic_third`'s.
const H_CAS: f64 = 1.0 / 512.0;
/// The multiplier term's step, bohr: 2⁻⁹, `qd_dynamic_multiplier`'s.
const H_MULTIPLIER: f64 = 1.0 / 512.0;
/// The rows' pairs over the record's directions a, b, c and e: [`PAIRS`],
/// then (e, e).
pub(crate) const ROWS: [(usize, usize); 3] = [PAIRS[0], PAIRS[1], (3, 3)];
/// μ against the point's mix, −W′ᵀμ = v − ρ on each root: both of the
/// Lagrangian's solve, whose multipliers move about 1e-10.
const MIX: f64 = 1e-8;
/// The ladder's ratio, 4 within a fifth.
const RATIO: (f64, f64) = (4.0, 0.8);
/// The guard's bar on L at the point, hartree: two Lagrangian solves'
/// multipliers move about 1e-10.
const GUARD: f64 = 1e-8;
/// A gap's error in the pair bound, hartree: `qd_dynamic_couplings`'
/// guard on the energies at R₀.
const GAP_ERROR: f64 = 1e-9;
/// The kept span's one rounding, as the one-root total's ε.
const EPSILON: f64 = f64::EPSILON;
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
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

fn floats(v: &Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// λ^d = Σ_C d_C λ^C and its bar Σ_C |d_C| bar^C over the committed
/// columns of `tag` (`qd_dynamic_multiplier`'s: (Z, {z_r}, Θ)^C, μ^C and
/// z^c,C, value then bar).
fn along(p: &Point, tag: &str, d: &[f64]) -> Along {
    let zx = read_in(SET, &format!("{PREFIX}responses_zx_{tag}.npy")).1;
    let mu = read_in(SET, &format!("{PREFIX}responses_mu_{tag}.npy")).1;
    let zcx = read_in(SET, &format!("{PREFIX}zcx_{tag}.npy")).1;
    let [count, len, rotating] = responses::cas_rows(p);
    let pairs = p.weights.len();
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
    let cas = count + len + rotating;
    let mut z_c = combine(&zx, cas, 0, false).split_off(count);
    z_c.extend(combine(&mu, pairs, 0, false));
    let mut z_c_bar = combine(&zx, cas, 1, true).split_off(count);
    z_c_bar.extend(combine(&mu, pairs, 1, true));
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
/// on, each in its own parameter (`qd_dynamic_third`'s).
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

/// `qd_dynamic_couplings`' committed R(h) and bars under `tag`: the first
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

/// The reference's kept-span terms under PC (`qd_unequal_total`'s "Check (a)"):
/// ε / kept of R(v)'s largest element and η max_N |R_NP| Σ_M |R_MP| /
/// kept_N of it, zero under SC.
fn kept(c: Contraction, reference: &Reference) -> (f64, f64) {
    if c == Contraction::Sc {
        return (0.0, 0.0);
    }
    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(reference_path("directional.json")).expect("directional.json"),
    )
    .unwrap();
    let case = &doc["cases"][format!("{PREFIX}pc")];
    let eta = case["kept_repeatability"].as_f64().expect("the η term")
        / case["parts_max"].as_f64().expect("the parts' largest");
    let least = reference.least_kept.expect("PC's kept span");
    (
        EPSILON / least * reference.largest(),
        eta * reference.largest(),
    )
}

/// Check (a) on a committed row: the miss, the bar, and the misses
/// without the multiplier term and without eq. qd3's terms.
fn check_a(row: &[f64], extra: f64) -> (f64, f64, f64, f64) {
    let bar = 2.0 * (row[1] + row[9]) + row[7] + extra;
    let off = |x: f64| (x - row[8]).abs();
    (off(row[0]), bar, off(row[0] - row[4]), off(row[0] - row[6]))
}

/// The bar of a cubic along a committed row whose own error is none:
/// twice R(v)'s error and the pair bound, plus `extra`.
pub(crate) fn energies_bar(row: &[f64], extra: f64) -> f64 {
    2.0 * (row[9] + row[7]) + extra
}

/// The point's committed scalars: the weights' function, the roots'
/// energies, each root's dE_s/dR_A (`A R + s`), and each of [`SCHEMES`]'
/// q + u, the mix less ρ.
struct Scalars {
    weights: DynamicWeights,
    energies: Vec<f64>,
    total: Vec<f64>,
    moved: [Vec<f64>; 2],
}

fn scalars() -> Scalars {
    let doc = Manifest::read(&format!("{PREFIX}point")).doc;
    let record = &doc["record"];
    let moved = [0, 1].map(|k| {
        let one = &record["states"][k];
        assert_eq!(one["contraction"], SCHEMES[k].1, "the states in order");
        let mix = floats(&one["mix"]);
        let (n, state) = (mix.len(), one["state"].as_u64().unwrap() as usize);
        let r = floats(&one["eigenvectors"]);
        (mix.iter().zip(&r[state * n..]))
            .map(|(v, r)| v - r * r)
            .collect()
    });
    Scalars {
        weights: DynamicWeights::new(record["beta"].as_f64().unwrap()).unwrap(),
        energies: floats(&doc["guard"]["energies"]),
        total: floats(&record["total"]),
        moved,
    }
}

/// The committed row meets the reference, each term is visible or named,
/// and the guard fails on a changed input.
#[test]
fn the_committed_qd_dynamic_total_meets_the_reference_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    manifest.stale().unwrap();
    let record = &manifest.doc["record"];
    let point = scalars();
    for (scheme, (c, tag)) in SCHEMES.into_iter().enumerate() {
        let (shape, rows) = read_in(SET, &format!("{SET}_{tag}.npy"));
        assert_eq!(shape, [ROWS.len(), COLUMNS.len()], "{tag}'s shape");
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
        for (k, ((i, j), row)) in ROWS.iter().zip(rows.chunks(COLUMNS.len())).enumerate() {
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
        // The W‴ term, visible on the row (e, e, v).
        let mu = floats(&at["mu"]);
        let jacobian = point.weights.jacobian(&point.energies);
        for (s, moved) in point.moved[scheme].iter().enumerate() {
            let n = mu.len();
            let got = -(0..n).map(|r| jacobian[r + n * s] * mu[r]).sum::<f64>();
            assert!(
                (got - moved).abs() <= MIX,
                "{tag}: −W′ᵀμ on root {s} is {got}, the point's q + u {moved}"
            );
        }
        let v = floats(&at["v"]);
        for ((i, j), row) in ROWS.iter().zip(rows.chunks(COLUMNS.len())) {
            let term = total::weight_third(
                point.weights,
                (&point.energies, &mu, &point.total),
                [&dirs[*i], &dirs[*j], &v],
            );
            let bar = energies_bar(row, extra);
            println!(
                "{tag} ({i}, {j}): the W‴ term {term:+.3e}, {:.2} times the bar {bar:.2e}",
                term.abs() / bar
            );
            assert!(
                (*i, *j) != ROWS[2] || term.abs() > VISIBLE * bar,
                "{tag} ({i}, {j}): the W‴ term {term:e} is within ten times the bar {bar:e}"
            );
        }
    }
    let command = nevpt2_cubic::command(SET);
    for input in [
        "qd_dynamic_point.json",
        "qd_dynamic_couplings.json",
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

/// L at the point under each contraction, the guard's values.
fn guarded(p: &Point) -> BTreeMap<String, Vec<f64>> {
    (SCHEMES.iter().zip(&p.qd))
        .map(|((_, tag), qd)| ((*tag).to_owned(), vec![qd.terms[0]]))
        .collect()
}

/// The guard: the point rebuilt and L at it against the recorded one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_total_guard_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let moved = Manifest::read(SET).hold(&guarded(&point()), &[("sc", GUARD), ("pc", GUARD)]);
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
/// `qd::total::settled`'s step from `committed`'s down (the module's "The
/// couplings along v").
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
    let (h_first, first) =
        total::settled(p, qd, dirs, (from.h.0, 1), &from.sigma.0, (r0, &mut *seen))
            .unwrap_or_else(|e| panic!("h^v's ladder settles at no step: {e}"));
    let (h_second, second) = total::settled(p, qd, dirs, (from.h.1, 2), &from.sigma.1, (r0, seen))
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
    let h_corr = match qd.contraction {
        Contraction::Sc => sc_step(least_width(p, [x, y, v])),
        Contraction::Pc => H_PC,
    };
    let start = std::time::Instant::now();
    let (mut cas, mut corr) = (Corners::<8>::default(), Corners::<8>::default());
    let term = total::term_i_dynamic(p, qd, (x, y, v), (H_CAS, h_corr), (&mut cas, &mut corr));
    println!(
        "{tag}: L's parts at 2^{} and E^corr at 2^{}: {} + {} corners, {:.1} s",
        H_CAS.log2(),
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

/// The row (e, e, v) (the module's doc) after the committed two under each
/// contraction, refused off a ratio, off check (a) or with the W‴ term
/// within ten bars, and the manifest again with it.
fn append_row(p: &Point) {
    let manifest = Manifest::read(SET);
    // Every input but the couplings' manifest, whose own row is newer than
    // the committed two rows; its arrays they were taken from are inputs.
    let mut before = manifest.doc.clone();
    (before["inputs"].as_object_mut().expect("inputs"))
        .retain(|k, _| !k.ends_with("/qd_dynamic_couplings.json"));
    let before = Manifest {
        set: SET.to_owned(),
        doc: before,
    };
    before.hold(&guarded(p), &[("sc", GUARD), ("pc", GUARD)]);
    let root = nevpt2_cubic::root();
    let mut files: Vec<_> = (manifest.doc["inputs"].as_object().expect("inputs").keys())
        .map(|k| root.join(k))
        .collect();
    let mut record = manifest.doc["record"].clone();
    let couplings = Manifest::read(&format!("{PREFIX}couplings"));
    let e = unit(p.coordinates());
    let start = std::time::Instant::now();
    let v = floats(&record["sc"]["v"]);
    let [ee, ev] = [&e, &v].map(|y| qd_multiplier::second(p, (&e, y), H_MULTIPLIER));
    println!("the seconds of g: {:.1} s", start.elapsed().as_secs_f64());
    for (k, (c, tag)) in SCHEMES.into_iter().enumerate() {
        let qd = &p.qd[k];
        assert_eq!(qd.contraction, c, "the point's contractions in order");
        let reference = Reference::read_case(PREFIX, c);
        for order in ["first", "second"] {
            files.push(nevpt2_cubic::path(&format!(
                "{PREFIX}couplings_row_{order}_{tag}.npy"
            )));
        }
        let m = qd.eigenvalues.len();
        let (first, second) = committed_row(&couplings, c);
        let cut = |r: &couplings::Richardson, k: usize, len: usize| {
            (
                r.value[k * len..(k + 1) * len].to_vec(),
                r.bar[k * len..(k + 1) * len].to_vec(),
            )
        };
        let first = [0, 1].map(|k| cut(&first, k, m * m));
        let second = [0, 1].map(|k| cut(&second, k, m));
        let own = read_in(SET, &format!("{SET}_couplings_{tag}.npy")).1;
        let (values, bars) = own.split_at(own.len() / 2);
        let agree = agreement(
            &first[1],
            &(values[..m * m].to_vec(), bars[..m * m].to_vec()),
        );
        println!("{tag}: h^v computed twice agrees within {agree:.2} of both bars");
        assert!(
            agree <= 1.0,
            "{tag}: h^v computed twice disagrees by {agree} bars"
        );
        // Eq. qd3 over (e, v): (x, y, z) at (x 2 + y) 2 + z.
        let eig = total::eigenvalue(
            qd,
            &first.each_ref().map(|f| f.0.as_slice()),
            &[((0, 0), &second[0].0[..]), ((0, 1), &second[1].0[..])],
        )
        .expect("eq. qd3");
        let dh = largest(&first.each_ref().map(|f| &f.1), None);
        let dh_ab = largest(&second.each_ref().map(|s| &s.1), Some(qd.state));
        let bound = total::pair_bound(m, (eig.phi, eig.chi), (dh, dh_ab, GAP_ERROR));
        println!(
            "{tag}: eq. qd3 at φ {:.2e}, χ {:.2e}, δh {dh:.1e}, δh^AB {dh_ab:.1e}: the pair \
             bound {bound:.1e}",
            eig.phi, eig.chi
        );
        let extra = record[tag]["extra"].as_f64().expect("S and the kept span");
        let Row {
            row,
            record: mut entry,
        } = row(
            p,
            (qd, tag),
            (&e, &e, &v),
            [&ee, &ev, &ev],
            (eig.terms[1], bound),
            &reference,
            extra,
        );
        let term = total::weight_third(
            p.dynamic.expect("dynamic weights"),
            (&p.energies, &p.mu[k], &p.responses.total),
            [&e, &e, &v],
        );
        let bar = energies_bar(&row, extra);
        println!(
            "{tag}: the W‴ term {term:+.3e}, {:.1} times the bar {bar:.2e}; {:.1} s",
            term.abs() / bar,
            start.elapsed().as_secs_f64()
        );
        assert!(
            term.abs() > VISIBLE * bar,
            "{tag}: the W‴ term {term:e} is within ten times the bar {bar:e}"
        );
        for (key, value) in [
            ("phi", eig.phi),
            ("chi", eig.chi),
            ("dh", dh),
            ("dh_ab", dh_ab),
            ("couplings_agree", agree),
            ("weight_third", term),
            ("weight_third_bar", bar),
        ] {
            entry[key] = json!(value);
        }
        let file = format!("{SET}_{tag}.npy");
        let mut rows = read_in(SET, &file).1;
        rows.truncate(PAIRS.len() * COLUMNS.len());
        rows.extend(row);
        let at = nevpt2_cubic::path(&file);
        fb_io::npy::write_npy_c(&at, &[ROWS.len(), COLUMNS.len()], &rows).unwrap();
        println!("wrote {}", at.display());
        let of = &mut record[tag];
        of["mu"] = json!(p.mu[k]);
        for (list, from, value) in [("directions", 3, json!(e)), ("rows", PAIRS.len(), entry)] {
            let list = of[list].as_array_mut().expect("a list");
            list.truncate(from);
            list.push(value);
        }
    }
    record["layout"]["rows"] =
        json!("pairs over the straight set's directions a, b and c and e, then v");
    record["layout"]["pairs"] = json!(ROWS);
    Manifest::write(SET, &files, &guarded(p), record);
}

/// The row (e, e, v) alone, after the committed two, which stay.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn appends_the_row() {
    if !fd::writing() {
        return;
    }
    append_row(&point());
}

/// The generator: the rows and the couplings along v under each
/// contraction, refused off a ratio or off check (a), and the manifest,
/// then [`append_row`].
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
        Manifest::read(&format!("{PREFIX}responses")).doc["record"]["operator"]["j_inverse_norm"]
            .as_f64()
            .expect("‖J⁻ᵀ‖");
    let v = Reference::read_case(PREFIX, Contraction::Sc).direction;
    let start = std::time::Instant::now();
    // D_xy g, D_yv g, D_xv g of each triple (x, y, v).
    let seconds: [[Second; 3]; 2] = [
        [(&a, &b), (&b, &v), (&a, &v)],
        [(&b, &c), (&c, &v), (&b, &v)],
    ]
    .map(|t| t.map(|(x, y)| qd_multiplier::second(&p, (x, y), H_MULTIPLIER)));
    println!("the seconds of g: {:.1} s", start.elapsed().as_secs_f64());
    let start = std::time::Instant::now();
    let r0 = couplings::at(&p, &vec![0.0; p.coordinates()]);
    let mut seen = HashMap::new();
    let sets = [
        [a.clone(), v.clone(), b.clone()],
        [c.clone(), v.clone(), b.clone()],
    ];
    let mut record = serde_json::Map::new();
    for ((contraction, tag), qd) in SCHEMES.into_iter().zip(&p.qd) {
        assert_eq!(
            qd.contraction, contraction,
            "the point's contractions in order"
        );
        let reference = Reference::read_case(PREFIX, contraction);
        assert_eq!(reference.direction, v, "{tag}: one v under both");
        for f in [
            format!("{PREFIX}responses_zx_{tag}.npy"),
            format!("{PREFIX}responses_mu_{tag}.npy"),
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
        let (epsilon, eta) = kept(contraction, &reference);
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
                "v": v,
                "h": {"cas": H_CAS, "multiplier": H_MULTIPLIER,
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
    append_row(&p);
    println!("the generator: {:.1} s", begun.elapsed().as_secs_f64());
}
