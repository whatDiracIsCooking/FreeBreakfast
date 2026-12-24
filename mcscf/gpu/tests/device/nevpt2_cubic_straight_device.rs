//! `common::nevpt2_cubic::straight` (tier 4; `docs/nevpt2_cubic.md`, "The
//! correlation energy's third derivative", "The bars"): N‴ along straight
//! input lines at the harness's point, SC and PC.
//!
//! - **The array** (`nevpt2_cubic_point/straight_<sc|pc>.npy`, the
//!   generator below): along the unit directions a, b, c the triples
//!   (a, a, a), (a, a, b) and (a, b, c), each row R, its error bar, the
//!   ratio and D(h), D(2h), D(4h) (`straight::Third`). PC's directions are
//!   the seeds' (`fd::direction`); SC's are those in the molecule's plane:
//!   the skew water is Cs, and a direction with an a′–a″ part reaches
//!   perturbers empty by symmetry, where SC's E_corr is not
//!   differentiable. That SC's lines have no ḣ across h_MO's blocks (the
//!   point's irreps) is asserted, within 1e-10 of the largest.
//! - **The steps**: h = 2⁻¹³ bohr under PC, 2⁻¹⁴ under SC, whose
//!   ladders along (a, a, a) and (a, a, b) are still off h² at 2⁻¹³
//!   (ratios 48 and 6.8); at 2⁻¹⁴ the rounding bound σ_E / h³ is 8.7e-3.
//! - **Check (a)**: each row's R against the five-point first difference
//!   along t_c of the Hessian product's ⟨t_a, H t_b⟩
//!   (`straight::pairing_difference`, at the same step), within twice the
//!   row's error bar plus 1e-7 of the set's largest |R|
//!   (`docs/nevpt2_hessian.md`, "The bars", first row).
//! - **The ladder**: each row's ratio within 4 ± a fifth, unless its spread
//!   |D(h) − D(2h)| is under D(h)'s rounding bound, where the ladder cannot
//!   show its order and the bar is the rounding's; |R| over the error bar
//!   printed, the visibility.
//! - **The guard** (`straight.json`, `nevpt2_cubic::Manifest`): the
//!   inputs' SHA-256s, `point.json` among them, and the points' E_corr
//!   under SC and PC within 1e-9 Eh. Its own case
//!   (`the_guard_fails_on_a_changed_point`) holds the committed manifest
//!   and fails it on a changed `point.json` digest or energy.
//!
//! Slow: `the_guard_fails_on_a_changed_point` is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use serde_json::json;

use crate::common;

use common::fd;
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::straight::{self, Third};
use common::nevpt2_cubic::{self, Manifest};
use common::water::Contraction;

/// The set's files' prefix: the water's set is `straight`, its point's
/// `point`.
const PREFIX: &str = "";
/// The ladder's first step, bohr, SC's and PC's (the module's doc).
const H: (f64, f64) = (1.0 / 16384.0, 1.0 / 8192.0);
/// The directions' seeds, a, b and c.
pub(crate) const SEEDS: [u64; 3] = [52_270, 52_271, 52_272];
/// The triples, as indices into [`SEEDS`].
pub(crate) const TRIPLES: [[usize; 3]; 3] = [[0, 0, 0], [0, 0, 1], [0, 1, 2]];
/// The product's share of the bar, of the set's largest |R|.
pub(crate) const PRODUCT: f64 = 1e-7;
/// SC's lines across h_MO's blocks, of their largest |ḣ|: the
/// tangents' own 1e-10 solve.
const SYMMETRIC: f64 = 1e-10;
/// The ladder's ratio, 4 within a fifth.
const RATIO: (f64, f64) = (4.0, 0.8);
/// A row's columns.
pub(crate) const COLUMNS: [&str; 6] = ["value", "error", "ratio", "d_h", "d_2h", "d_4h"];
/// The guard's bars by name.
const BARS: [(&str, f64); 2] = [("e_corr_pc", 1e-9), ("e_corr_sc", 1e-9)];

pub(crate) fn name(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The directions a, b and c at `p`: each seed's unit direction, under SC
/// in the molecule's plane (each atom's move less its share along the
/// normal, then normalized), so it keeps the point's Cs symmetry and no
/// line has an a′–a″ part.
pub(crate) fn directions(p: &Point) -> [Vec<f64>; 3] {
    let at: Vec<[f64; 3]> = (p.water.molecule.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let (u, v) = (
        [0, 1, 2].map(|k| at[1][k] - at[0][k]),
        [0, 1, 2].map(|k| at[2][k] - at[0][k]),
    );
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
    let n = n.map(|x| x / norm);
    SEEDS.map(|seed| {
        let mut d = fd::direction(seed, p.coordinates());
        if p.contraction == Contraction::Sc {
            for atom in d.chunks_mut(3) {
                let along: f64 = atom.iter().zip(&n).map(|(x, y)| x * y).sum();
                atom.iter_mut().zip(&n).for_each(|(x, y)| *x -= along * y);
            }
            let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            d.iter_mut().for_each(|x| *x /= norm);
        }
        d
    })
}

/// The largest |ḣ_pq| of the lines along `dirs` over the pairs h_MO
/// couples by no chain of elements above 1e-10 (its blocks, the point's
/// irreps), of the largest |ḣ|: zero where the lines keep the symmetry.
fn across_blocks(p: &Point, dirs: &[Vec<f64>; 3]) -> f64 {
    let m = p.water.n_mo;
    let mut block: Vec<usize> = (0..m).collect();
    fn root(b: &mut [usize], x: usize) -> usize {
        let mut x = x;
        while b[x] != x {
            x = b[x];
        }
        x
    }
    for i in 0..m {
        for j in 0..m {
            if p.h_mo[i * m + j].abs() > 1e-10 {
                let (a, b) = (root(&mut block, i), root(&mut block, j));
                block[a] = b;
            }
        }
    }
    let lines = straight::Lines::new(p, (&dirs[0], &dirs[1], &dirs[2]));
    let (mut across, mut largest) = (0.0_f64, 0.0_f64);
    for l in &lines.lines {
        for i in 0..m {
            for j in 0..m {
                let x = l.h[i * m + j].abs();
                largest = largest.max(x);
                if root(&mut block, i) != root(&mut block, j) {
                    across = across.max(x);
                }
            }
        }
    }
    let blocks = (0..m).filter(|&i| root(&mut block, i) == i).count();
    println!(
        "{blocks} blocks of h_MO; the lines' largest |ḣ| across them {across:.1e} of {largest:.1e}"
    );
    across / largest
}

fn guard(sc: &Point, pc: &Point) -> BTreeMap<String, Vec<f64>> {
    [
        ("e_corr_sc", sc.multipliers.report.energies.total),
        ("e_corr_pc", pc.multipliers.report.energies.total),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), vec![v]))
    .collect()
}

/// The committed rows of `c`'s array in the set `<prefix>straight`.
pub(crate) fn rows(prefix: &str, c: Contraction) -> Vec<Third> {
    let at = nevpt2_cubic::path(&format!("{prefix}straight_{}.npy", name(c)));
    let again = |e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{}: {e}; write it with `{}`",
            at.display(),
            nevpt2_cubic::command(&format!("{prefix}straight"))
        )
    };
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
    assert_eq!(
        shape,
        [TRIPLES.len(), COLUMNS.len()],
        "{}'s shape",
        at.display()
    );
    let mut v = vec![0.0; TRIPLES.len() * COLUMNS.len()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
    v.chunks(COLUMNS.len())
        .map(|r| Third {
            value: r[0],
            error: r[1],
            ratio: r[2],
            ladder: [r[3], r[4], r[5]],
        })
        .collect()
}

/// The two points, timed.
fn points() -> (Point, Point) {
    let start = std::time::Instant::now();
    let sc = Point::build(Contraction::Sc);
    let pc = Point::build(Contraction::Pc);
    println!("the points: {:.1} s", start.elapsed().as_secs_f64());
    (sc, pc)
}

/// The ladder's first step under `c` of `h`, SC's and PC's.
fn step(c: Contraction, h: (f64, f64)) -> f64 {
    match c {
        Contraction::Sc => h.0,
        Contraction::Pc => h.1,
    }
}

/// Whether the row's ladder settles at 4 within a fifth, or its spread is
/// under D(h)'s rounding bound, where the ladder cannot show its order
/// (the module's doc).
pub(crate) fn settled(t: &Third, h: f64) -> bool {
    (t.ratio - RATIO.0).abs() <= RATIO.1
        || (t.ladder[0] - t.ladder[1]).abs() <= straight::SIGMA_E / h.powi(3)
}

/// Every check over the two points (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn straight_thirds_are_the_difference_of_the_hessian_product() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc) = points();
    the_thirds_are_the_difference_at(PREFIX, (&sc, &pc), H);
}

/// The slow case's checks over the set `<prefix>straight` at a case's two
/// points, the ladder's first steps `h` (the module's doc).
///
/// # Panics
/// If a check fails.
pub(crate) fn the_thirds_are_the_difference_at(
    prefix: &str,
    (sc, pc): (&Point, &Point),
    h: (f64, f64),
) {
    let manifest = Manifest::read(&format!("{prefix}straight"));
    let moved = manifest.hold(&guard(sc, pc), &BARS);
    println!("the guard moved {moved:.2e}");
    for p in [sc, pc] {
        let dirs = directions(p);
        if p.contraction == Contraction::Sc {
            let across = across_blocks(p, &dirs);
            assert!(
                across <= SYMMETRIC,
                "SC's lines break the symmetry: {across:e}"
            );
        }
        let thirds = rows(prefix, p.contraction);
        let scale = thirds.iter().fold(0.0_f64, |l, t| l.max(t.value.abs()));
        for (triple, t) in TRIPLES.iter().zip(&thirds) {
            let [a, b, c] = triple.map(|k| &dirs[k][..]);
            let start = std::time::Instant::now();
            let product = straight::pairing_difference(p, (a, b, c), step(p.contraction, h));
            let bar = 2.0 * t.error + PRODUCT * scale;
            println!(
                "{} {triple:?}: N‴ {:.10e} ± {:.1e} (ratio {:.3}, visibility {:.1}), the product's \
                 difference {:.10e}, off {:.1e} against {:.1e} ({:.1} s)",
                name(p.contraction),
                t.value,
                t.error,
                t.ratio,
                t.value.abs() / t.error,
                product,
                (product - t.value).abs(),
                bar,
                start.elapsed().as_secs_f64()
            );
            assert!(
                settled(t, step(p.contraction, h)),
                "{} {triple:?}: the ladder's ratio is {}",
                name(p.contraction),
                t.ratio
            );
            assert!(
                (product - t.value).abs() <= bar,
                "{} {triple:?}: the product's difference {product:e} misses N‴ {:e} by {:e}, \
                 past {bar:e}",
                name(p.contraction),
                t.value,
                (product - t.value).abs()
            );
        }
    }
}

/// The guard holds the committed manifest and fails it on a changed
/// `point.json` or energy.
#[test]
fn the_guard_fails_on_a_changed_point() {
    the_guard_fails_on_a_changed_point_of(PREFIX);
}

/// The guard case's checks over the set `<prefix>straight`, whose point is
/// `<prefix>point.json`.
///
/// # Panics
/// If a check fails.
pub(crate) fn the_guard_fails_on_a_changed_point_of(prefix: &str) {
    let set = format!("{prefix}straight");
    let manifest = Manifest::read(&set);
    manifest.stale().unwrap();
    let recorded: BTreeMap<String, Vec<f64>> = (manifest.doc["guard"].as_object().unwrap().iter())
        .map(|(k, v)| {
            let v = v
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            (k.clone(), v)
        })
        .collect();
    assert_eq!(manifest.moved(&recorded, &BARS), Ok(0.0));
    let command = nevpt2_cubic::command(&set);

    let mut changed = recorded.clone();
    changed.get_mut("e_corr_sc").unwrap()[0] += 2e-9;
    let e = manifest.moved(&changed, &BARS).unwrap_err();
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

/// The generator: each contraction's triples into `straight_<sc|pc>.npy`
/// and the manifest into `straight.json`, refused off the ratio.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (sc, pc) = points();
    generator::writes_the_difference_references(PREFIX, (&sc, &pc), H);
}

/// The generator cases' shared body.
pub(crate) mod generator {
    use super::{
        COLUMNS, Contraction, Manifest, Point, SEEDS, SYMMETRIC, TRIPLES, across_blocks,
        directions, guard, json, name, nevpt2_cubic, settled, step, straight,
    };

    /// The generator over the set `<prefix>straight` at a case's two
    /// points, the ladder's first steps `h`: each contraction's triples into
    /// `<prefix>straight_<sc|pc>.npy` and the manifest into
    /// `<prefix>straight.json`, refused off the ratio.
    ///
    /// # Panics
    /// If a check fails or a file cannot be written.
    pub(crate) fn writes_the_difference_references(
        prefix: &str,
        (sc, pc): (&Point, &Point),
        h: (f64, f64),
    ) {
        let mut files = vec![nevpt2_cubic::path(&format!("{prefix}point.json"))];
        for p in [sc, pc] {
            let dirs = directions(p);
            if p.contraction == Contraction::Sc {
                let across = across_blocks(p, &dirs);
                assert!(
                    across <= SYMMETRIC,
                    "SC's lines break the symmetry: {across:e}"
                );
            }
            let mut all = Vec::new();
            for triple in TRIPLES {
                let [a, b, c] = triple.map(|k| &dirs[k][..]);
                let start = std::time::Instant::now();
                let t = straight::straight_third(p, (a, b, c), step(p.contraction, h));
                println!(
                    "{} {triple:?}: {t:?}, visibility {:.1} ({:.1} s)",
                    name(p.contraction),
                    t.value.abs() / t.error,
                    start.elapsed().as_secs_f64()
                );
                assert!(
                    settled(&t, step(p.contraction, h)),
                    "{} {triple:?}: the ladder's ratio is {}",
                    name(p.contraction),
                    t.ratio
                );
                all.extend([
                    t.value,
                    t.error,
                    t.ratio,
                    t.ladder[0],
                    t.ladder[1],
                    t.ladder[2],
                ]);
            }
            let at = nevpt2_cubic::path(&format!("{prefix}straight_{}.npy", name(p.contraction)));
            fb_io::npy::write_npy_c(&at, &[TRIPLES.len(), COLUMNS.len()], &all).unwrap();
            println!("wrote {}", at.display());
            files.push(at);
        }
        let record = json!({
            "h": {"sc": h.0, "pc": h.1},
            "rungs": straight::RUNGS,
            "sigma_e": straight::SIGMA_E,
            "seeds": SEEDS,
            "triples": TRIPLES,
            "columns": COLUMNS,
            "files": [format!("{prefix}straight_sc.npy"), format!("{prefix}straight_pc.npy")],
        });
        Manifest::write(&format!("{prefix}straight"), &files, &guard(sc, pc), record);
    }
}
