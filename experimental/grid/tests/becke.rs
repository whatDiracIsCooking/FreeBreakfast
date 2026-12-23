//! `fb_grid::becke` against PySCF's own partition under both schemes
//! (`tests/data/becke.json` and `ssf.json`'s `becke`, `tests/data/README.md`),
//! and its sum rule and range at random points.

use std::path::PathBuf;

use fb_grid::becke::{Becke, Scheme, cell, treutler_adjust};
use fb_grid::radial::MAX_Z;
use fb_grid::ssf::SCREEN;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn rows3(array: &fb_io::npy::NpyArray) -> Vec<[f64; 3]> {
    let n = array.shape[0];
    (0..n)
        .map(|i| [array.data[i], array.data[n + i], array.data[2 * n + i]])
        .collect()
}

/// Every case's weights against PySCF's at the case's points, to 1e-12
/// absolute: both are the same few dozen flops on values in [0, 1], so they
/// differ by rounding alone, some 1e-15. SSF's pair factor is a degree-7
/// polynomial in place of Becke's three nested cubics, the same few dozen
/// flops, so the bar is the same.
fn matches_golden(cases: &Value, scheme: Scheme) {
    for case in cases.as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let z: Vec<u32> = case["z"]
            .as_array()
            .expect("charges")
            .iter()
            .map(|v| v.as_u64().expect("a charge") as u32)
            .collect();
        let nuclei: Vec<[f64; 3]> = case["coords_bohr"]
            .as_array()
            .expect("coordinates")
            .iter()
            .map(|r| {
                let r = r.as_array().expect("a position");
                [0, 1, 2].map(|k| r[k].as_f64().expect("a coordinate"))
            })
            .collect();
        let file = |key: &str| data(case[key].as_str().expect("a file name"));
        let points = fb_io::npy::read_npy(&file("points_file")).expect("points read");
        let golden = fb_io::npy::read_npy(&file("weights_file")).expect("weights read");
        let points = rows3(&points);
        let (n, natm) = (points.len(), z.len());
        let weights = Becke::new(&z, &nuclei, scheme)
            .expect("H to Kr")
            .weights(&points);
        let mut worst = 0.0f64;
        for i in 0..n {
            for a in 0..natm {
                worst = worst.max((weights[i * natm + a] - golden.data[i + a * n]).abs());
            }
        }
        assert!(worst <= 1e-12, "{scheme:?} {name}: worst |Δw| = {worst:e}");
    }
}

fn header(file: &str) -> Value {
    let text = std::fs::read_to_string(data(file)).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

/// The original scheme against `becke.json`'s cases.
#[test]
fn matches_pyscf_golden() {
    matches_golden(&header("becke.json")["cases"], Scheme::OriginalBecke);
}

/// SSF against `ssf.json`'s `becke` cases, the same three at the same
/// points.
#[test]
fn ssf_matches_pyscf_golden() {
    matches_golden(
        &header("ssf.json")["becke"]["cases"],
        Scheme::Ssf { screen: SCREEN },
    );
}

/// At a seeded random 4-atom geometry and seeded random points, under
/// either scheme, the weights sum to 1 over the atoms to 1e-14 (the
/// division by Σ P rounds each of four weights by an ulp) and each lies in
/// [0, 1].
#[test]
fn sum_to_one_and_in_range() {
    let mut rng = XorShiftRng::seed_from_u64(5282);
    let z: Vec<u32> = (0..4).map(|_| rng.random_range(1..=MAX_Z)).collect();
    let nuclei: Vec<[f64; 3]> = loop {
        let nuclei: Vec<[f64; 3]> = (0..4)
            .map(|_| [0; 3].map(|_| rng.random_range(-2.0..2.0)))
            .collect();
        let apart = (0..4).all(|a| {
            (0..a).all(|b| {
                let d: f64 = (0..3).map(|k| (nuclei[a][k] - nuclei[b][k]).powi(2)).sum();
                d.sqrt() > 1.0
            })
        });
        if apart {
            break nuclei;
        }
    };
    let points: Vec<[f64; 3]> = (0..2000)
        .map(|_| [0; 3].map(|_| rng.random_range(-5.0..5.0)))
        .collect();
    for scheme in [Scheme::OriginalBecke, Scheme::Ssf { screen: SCREEN }] {
        let weights = Becke::new(&z, &nuclei, scheme)
            .expect("H to Kr")
            .weights(&points);
        for (i, row) in weights.chunks(4).enumerate() {
            let sum: f64 = row.iter().sum();
            assert!(
                (sum - 1.0).abs() <= 1e-14,
                "{scheme:?} point {i}: Σ w = {sum}"
            );
            assert!(
                row.iter().all(|w| (0.0..=1.0).contains(w)),
                "{scheme:?} point {i}: {row:?}"
            );
        }
    }
}

/// `s(ν) + s(−ν) = 1`, `s(±1) = 0 or 1`, and `a_AB` is antisymmetric and
/// clamped to [−½, ½]: what lets PySCF update both atoms of a pair from one
/// cell evaluation.
#[test]
fn cell_and_adjust_symmetries() {
    for &x in &[-1.0, -0.7, -0.2, 0.0, 0.3, 0.9, 1.0] {
        assert!((cell(x) + cell(-x) - 1.0).abs() <= 1e-15, "{x}");
    }
    assert_eq!(cell(1.0), 0.0);
    assert_eq!(cell(-1.0), 1.0);
    for za in 1..=MAX_Z {
        for zb in 1..=MAX_Z {
            let a = treutler_adjust(za, zb).expect("in the table");
            assert_eq!(a, -treutler_adjust(zb, za).expect("in the table"));
            assert!(a.abs() <= 0.5);
        }
    }
    assert!(treutler_adjust(1, MAX_Z + 1).is_err());
}
