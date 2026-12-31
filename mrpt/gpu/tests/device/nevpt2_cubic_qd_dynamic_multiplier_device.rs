//! `common::nevpt2_cubic::qd::multiplier` (tier 4; `docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. cubic's second sum, "A QD state", "Dynamic
//! weights", "The bars"): the NEVPT2 cubic harness's multiplier term
//! Σ_(AB|C) λ^C·D_AB g at the QD point at dynamic weights, SC and PC, its
//! set `qd_dynamic_multiplier`, by `qd_unequal_multiplier`'s array, step,
//! rows at the point, ladder, path check and guard
//! (`nevpt2_cubic_qd_unequal_multiplier_device.rs`'s module doc), over
//! `qd_dynamic_point.json`, `qd_dynamic_responses.json` and
//! `qd_dynamic_zc.json`:
//!
//! - **g at the dynamic weights** (`qd::multiplier::constraints_at`):
//!   every row at the corner's ω, and the weights' constraint ω − w(E)
//!   after the pairs' rows, so the g_cas share carries Σ μ^C·D_AB (ω −
//!   w(E)) = −Σ μ^C (W′ D_AB E + W″ D_A E D_B E), ω being linear along the
//!   path. λ^d's μ^d is `qd_dynamic_responses_mu_<sc|pc>.npy`'s, its bar
//!   with it; the record keeps each triple's weights' part apart
//!   (`weights_part`).
//!
//! Slow: `the_committed_qd_dynamic_terms_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;

use common::fd;
use common::nevpt2_cubic::multiplier::{Along, RUNGS, Second, pairs};
use common::nevpt2_cubic::qd::multiplier::{self as qd_multiplier, BARS, as_multipliers};
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::responses;
use common::nevpt2_cubic::qd::second::fails_on_a_changed_share;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::straight::{SEEDS, TRIPLES};
use common::nevpt2_cubic::{self, Manifest, read_in};
use common::nevpt2_water::Multipliers;
use serde_json::json;

use crate::common;
use crate::nevpt2_cubic_multiplier_device::{COLUMNS, SCHEMES, row, settled};
use crate::nevpt2_cubic_qd_unequal_multiplier_device::{
    H, stationary, tag, the_rows_are_the_terms, triples,
};

/// The set.
const SET: &str = "qd_dynamic_multiplier";

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

/// λ^d = Σ_C d_C λ^C and its bar Σ_C |d_C| bar^C over the committed
/// columns of `tag`: (Z, {z_r}, Θ)^C, then μ^C after them, and z^c,C.
fn along(p: &Point, tag: &str, d: &[f64]) -> Along {
    let zx = read_in(SET, &format!("qd_dynamic_responses_zx_{tag}.npy")).1;
    let mu = read_in(SET, &format!("qd_dynamic_responses_mu_{tag}.npy")).1;
    let zcx = read_in(SET, &format!("qd_dynamic_zcx_{tag}.npy")).1;
    let [count, len, pairs] = responses::cas_rows(p);
    let (n3, m2, nr) = (p.coordinates(), p.h_mo.len(), p.weights.len());
    let combine = |from: &[f64], rows: usize, block: usize, abs: bool| {
        let mut out = vec![0.0; rows];
        for (x, w) in d.iter().enumerate() {
            let w = if abs { w.abs() } else { *w };
            let at = block * n3 * rows + x * rows;
            out.iter_mut()
                .zip(&from[at..at + rows])
                .for_each(|(o, v)| *o += w * v);
        }
        out
    };
    let cas = count + len + pairs;
    let (zx_value, zx_bar) = (combine(&zx, cas, 0, false), combine(&zx, cas, 1, true));
    let mut z_c = zx_value[count..].to_vec();
    z_c.extend(combine(&mu, nr, 0, false));
    let mut z_c_bar = zx_bar[count..].to_vec();
    z_c_bar.extend(combine(&mu, nr, 1, true));
    Along {
        z_o: zx_value[..count].to_vec(),
        z_c,
        zc: combine(&zcx, m2, 0, false),
        bar: [
            zx_bar[..count].to_vec(),
            z_c_bar,
            combine(&zcx, m2, 1, true),
        ],
    }
}

/// Each triple's Σ_(AB|C) μ^C·D_AB (ω − w(E)), the weights' part of the
/// g_cas share.
fn weights_part(seconds: &HashMap<(usize, usize), Second>, along: &[Along], nr: usize) -> Vec<f64> {
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    let only = |l: &Along| -> [Vec<f64>; 3] {
        let mut z_c = vec![0.0; l.z_c.len()];
        let from = z_c.len() - nr;
        z_c[from..].copy_from_slice(&l.z_c[from..]);
        [vec![0.0; l.z_o.len()], z_c, vec![0.0; l.zc.len()]]
    };
    (TRIPLES.iter())
        .map(|&[i, j, k]| {
            [(i, j, k), (j, k, i), (i, k, j)]
                .iter()
                .map(|&(a, b, c)| {
                    let l = only(&along[c]);
                    second(a, b).term(&as_multipliers(&l), None).richardson(0).0
                })
                .sum()
        })
        .collect()
}

/// The committed arrays: their shapes and every row's term past ten times
/// the difference's own bar; the guard against a changed block of g
/// (`qd::second::fails_on_a_changed_share`) and a changed input.
#[test]
fn the_committed_qd_dynamic_terms_hold_and_the_guard_fails_on_a_changed_input() {
    let manifest = Manifest::read(SET);
    fails_on_a_changed_share(&manifest, &BARS);
    for (_, tag) in SCHEMES {
        let (shape, v) = read_in(SET, &format!("{SET}_{tag}.npy"));
        assert_eq!(shape, [TRIPLES.len(), COLUMNS.len()], "{tag}'s shape");
        let resolved = (v.chunks(COLUMNS.len()))
            .map(|r| r[0].abs() / r[2])
            .fold(f64::INFINITY, f64::min);
        assert!(
            resolved > 10.0,
            "{tag}: a triple's term is within ten of its difference's own bar"
        );
    }
    let command = nevpt2_cubic::command(SET);
    for input in ["qd_dynamic_point.json", "qd_dynamic_responses.json"] {
        let mut doc = manifest.doc.clone();
        let key = (doc["inputs"].as_object().unwrap().keys())
            .find(|k| k.ends_with(&format!("nevpt2_cubic_point/{input}")))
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

/// The guard: the point rebuilt and g's blocks at R₀ and at the corner
/// (`qd::multiplier::guard`) against the recorded ones.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_dynamic_terms_hold_their_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let manifest = Manifest::read(SET);
    let mut p = point();
    let dirs = directions(&p);
    let start = std::time::Instant::now();
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], H);
    println!(
        "g at the guard's points: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let moved = manifest.hold(&guard, &BARS);
    println!("the guard moved {moved:.2e}");
}

/// The guard alone, over the committed arrays
/// (`qd::multiplier::write_guard`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_guard() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let mut p = point();
    let dirs = directions(&p);
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], H);
    qd_multiplier::write_guard(SET, &guard);
}

/// The generator: D_ab g once, each contraction's triples, refused off the
/// ratio or the path, into `qd_dynamic_multiplier_<sc|pc>.npy`, and the
/// manifest into `qd_dynamic_multiplier.json`.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(clippy::too_many_lines, reason = "the checks, then the files")]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let start = std::time::Instant::now();
    let mut p = point();
    let dirs = directions(&p);
    let begun = std::time::Instant::now();
    let at = qd_multiplier::constraints_at(&p, &[vec![0.0; p.coordinates()]]);
    println!("g at the point: {:.1} s", begun.elapsed().as_secs_f64());
    for qd in &p.qd {
        the_rows_are_the_terms(&p, qd, &at[0]);
    }
    let mut seconds = HashMap::new();
    for (i, j) in pairs() {
        let begun = std::time::Instant::now();
        seconds.insert((i, j), qd_multiplier::second(&p, (&dirs[i], &dirs[j]), H));
        println!(
            "D_ab g along ({i}, {j}): {:.1} s",
            begun.elapsed().as_secs_f64()
        );
    }
    let firsts: Vec<_> = dirs
        .iter()
        .map(|d| qd_multiplier::first(&p, d, H))
        .collect();
    let mut files: Vec<_> = ([
        "qd_dynamic_point.json",
        "qd_dynamic_responses.json",
        "qd_dynamic_zc.json",
    ]
    .iter())
    .map(|f| nevpt2_cubic::path(f))
    .collect();
    let mut record = serde_json::Map::new();
    for qd in &p.qd {
        let t = tag(qd.contraction);
        for file in [
            format!("qd_dynamic_responses_zx_{t}.npy"),
            format!("qd_dynamic_responses_mu_{t}.npy"),
            format!("qd_dynamic_zcx_{t}.npy"),
        ] {
            files.push(nevpt2_cubic::path(&file));
        }
        let along: Vec<Along> = dirs.iter().map(|d| along(&p, t, d)).collect();
        let terms = triples(&seconds, &along);
        let weights = weights_part(&seconds, &along, p.weights.len());
        let (mut all, mut seen) = (Vec::new(), Vec::new());
        for ((triple, term), part) in TRIPLES.iter().zip(&terms).zip(&weights) {
            let r = row(term);
            println!(
                "{t} {triple:?}: Σ λ·D g {:.10e} ± {:.1e}, the difference's {:.1e} (g_cas {:.6e} ± \
                 {:.1e}, its weights' part {part:.6e}, f {:.6e} ± {:.1e}), ratio {:.3}, \
                 visibility {:.1}, ladder {:?}",
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                r[0].abs() / r[1],
                &r[8..]
            );
            assert!(
                settled(term),
                "{t} {triple:?}: the ladder's ratio is {}",
                r[7]
            );
            seen.push([r[0].abs() / r[1], r[0].abs() / r[2]]);
            all.extend(r);
        }
        let file = nevpt2_cubic::path(&format!("{SET}_{t}.npy"));
        fb_io::npy::write_npy_c(&file, &[TRIPLES.len(), COLUMNS.len()], &all).unwrap();
        println!("wrote {}", file.display());
        files.push(file);
        let scale = (all.chunks(COLUMNS.len())).fold(0.0_f64, |l, r| l.max(r[0].abs()));
        let own = qd_multiplier::own(&p, qd);
        let path: Vec<f64> = (firsts.iter().zip(&along).enumerate())
            .map(|(a, (g, l))| {
                let value: Multipliers<'_> = l.value();
                stationary(g, (&as_multipliers(&own), &value), scale, (t, a))
            })
            .collect();
        record.insert(
            t.to_owned(),
            json!({"h": H, "visibility": seen, "path_over_bar": path, "weights_part": weights}),
        );
    }
    record.insert(
        "layout".to_owned(),
        json!({
            "rows": "the straight set's triples",
            "columns": COLUMNS,
            "seeds": SEEDS,
            "triples": TRIPLES,
            "rungs": RUNGS,
            "guard": qd_multiplier::GUARD,
        }),
    );
    let guard = qd_multiplier::guard(&mut p, [&dirs[0], &dirs[1]], H);
    Manifest::write(SET, &files, &guard, serde_json::Value::Object(record));
    println!("the generator: {:.1} s", start.elapsed().as_secs_f64());
}
