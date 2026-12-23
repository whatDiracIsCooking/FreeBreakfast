//! `fb_grid::molecule` against PySCF's goldens (`tests/data/README.md`):
//! the whole grid of water and formaldehyde at level 3 against `molecular`,
//! point for point, and the molecular SAD density integrated on it at
//! levels 1, 3 and 5 against the electron count, with PySCF's own error from
//! `errors`, under the original Becke scheme; and under SSF, the weights at
//! levels 1, 3 and 5 against `ssf`'s `molecular`, with the electron count
//! against its PySCF error.

use std::path::{Path, PathBuf};

use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_grid::becke::Scheme;
use fb_grid::density::MolecularDensity;
use fb_grid::molecule::MolecularGrid;
use fb_grid::ssf::SCREEN;
use fb_stamps::SadStampLookup;
use serde_json::Value;

const BAKED: Option<SadStampLookup> = Some(fb_io::sad::builtin_sad_density);

/// A point is its stamp point plus its nucleus, one rounding on top of the
/// stamp's (itself within 1e-12 relative of PySCF's, `tests/atomic.rs`); a
/// weight is the stamp weight times `P_A / Σ_B P_B`, the cell products a
/// few dozen roundings of order-one quantities, in PySCF's order. 1e-12
/// leaves three orders of headroom and no room for a point out of order or
/// a weight with the wrong parent, each off by O(1).
const BAR: f64 = 1e-12;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn header(file: &str) -> Value {
    let text = std::fs::read_to_string(data(file)).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

fn count(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

/// A case's charges and nuclei (bohr), from its header.
fn molecule(case: &Value) -> (Vec<u32>, Vec<[f64; 3]>) {
    let charges = case["z"]
        .as_array()
        .expect("z")
        .iter()
        .map(|z| z.as_u64().expect("a charge") as u32)
        .collect();
    let nuclei = case["coords_bohr"]
        .as_array()
        .expect("coords")
        .iter()
        .map(|c| {
            let c = |i: usize| c[i].as_f64().expect("a coordinate");
            [c(0), c(1), c(2)]
        })
        .collect();
    (charges, nuclei)
}

fn atoms(charges: &[u32], nuclei: &[[f64; 3]]) -> Vec<Atom> {
    charges
        .iter()
        .zip(nuclei)
        .map(|(&charge, &[x, y, z])| Atom {
            position: Double3 { x, y, z },
            element: Element::from_z(charge as u8).expect("an element"),
        })
        .collect()
}

#[test]
fn the_grid_matches_pyscfs_point_for_point() {
    let molecular = header("molecular.json");
    for case in molecular["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let grid = MolecularGrid::new(
            &charges,
            &nuclei,
            count(&case["level"]),
            Scheme::OriginalBecke,
        )
        .expect("the grid");

        let counts: Vec<usize> = grid.ranges.iter().map(|r| r.len()).collect();
        let offsets: Vec<usize> = grid.ranges.iter().map(|r| r.start).collect();
        let want = |key: &str| -> Vec<usize> {
            case[key].as_array().expect(key).iter().map(count).collect()
        };
        assert_eq!(counts, want("atom_counts"), "{name}: atom counts");
        assert_eq!(offsets, want("atom_offsets"), "{name}: atom offsets");

        let array = fb_io::npy::read_npy(Path::new(&data(case["file"].as_str().expect("a file"))))
            .expect("the golden reads");
        let rows = array.shape[0];
        assert_eq!(grid.points.len(), rows, "{name}: point count");
        let at = |i: usize, c: usize| array.data[i + rows * c];
        let largest = (0..rows).map(|i| at(i, 3).abs()).fold(0.0, f64::max);
        for i in 0..rows {
            for c in 0..3 {
                let error = (grid.points[i][c] - at(i, c)).abs();
                assert!(
                    error <= BAR,
                    "{name} point {i} axis {c}: {:e} against {:e}",
                    grid.points[i][c],
                    at(i, c)
                );
            }
            let error = (grid.weights[i] - at(i, 3)).abs() / largest;
            assert!(
                error <= BAR,
                "{name} weight {i}: {:e} against {:e}, {error:e} of the largest",
                grid.weights[i],
                at(i, 3)
            );
        }

        // One stamp per element: water's two H share theirs, and each
        // point is its nucleus plus its stamp point.
        for (a, range) in grid.ranges.iter().enumerate() {
            let stamp = grid.stamp(a);
            assert_eq!(stamp.z, charges[a]);
            assert_eq!(stamp.points.len(), range.len());
            for b in 0..a {
                if charges[b] == charges[a] {
                    assert!(
                        std::ptr::eq(grid.stamp(b), stamp),
                        "{name}: one stamp per element"
                    );
                }
            }
        }
    }
}

#[test]
fn the_sad_density_integrates_to_the_electron_count() {
    let basis = fb_io::basis::resolve_basis("cc-pVDZ")
        .expect("cc-pVDZ is compiled in")
        .primitive_normalized();
    let errors = header("errors.json");
    for case in errors["molecules"].as_array().expect("molecules") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let total: f64 = charges.iter().map(|&z| f64::from(z)).sum();
        assert_eq!(case["electrons"].as_f64(), Some(total), "{name}: neutral");
        let rho =
            MolecularDensity::new(&basis, &atoms(&charges, &nuclei), BAKED).expect("the density");
        for row in case["levels"].as_array().expect("levels") {
            let level = count(&row["level"]);
            let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::OriginalBecke)
                .expect("the grid");
            assert_eq!(
                grid.points.len(),
                count(&row["n_points"]),
                "{name} level {level}"
            );
            let n: f64 = rho
                .evaluate(&grid.points)
                .iter()
                .zip(&grid.weights)
                .map(|(d, w)| d * w)
                .sum();
            check_count(name, level, n, total, row);
        }
    }
}

/// The integral `n` of a molecule of `total` electrons against PySCF's error
/// in `row`. The same rule on the same density has PySCF's discretisation
/// error, up to the rounding of a sum over at most 1.4e5 positive terms
/// (1e-10 relative is three orders above it).
fn check_count(name: &str, level: usize, n: f64, total: f64, row: &Value) {
    let pyscf = row["error"].as_f64().expect("an error");
    let bar = (2.0 * pyscf.abs()).max(1e-10 * total);
    let error = (n - total).abs();
    assert!(
        error <= bar,
        "{name} level {level}: N = {n:.15}, off {error:e} against a bar of {bar:e}"
    );
}

/// Under SSF, each of `ssf`'s `molecular` grids: its atoms' counts and
/// offsets, its weights against PySCF's to [`BAR`] of the largest (the
/// stamp weight times `P_A / Σ_B P_B`, SSF's pair factor the same few dozen
/// flops as Becke's), and the SAD density's integral on it against the
/// electron count by [`check_count`]'s bar. One test, so each grid is built
/// once for both.
#[test]
fn ssf_weights_and_electron_count_match_pyscfs() {
    let basis = fb_io::basis::resolve_basis("cc-pVDZ")
        .expect("cc-pVDZ is compiled in")
        .primitive_normalized();
    let ssf = header("ssf.json");
    for case in ssf["molecular"]["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let level = count(&case["level"]);
        let (charges, nuclei) = molecule(case);
        let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf { screen: SCREEN })
            .expect("the grid");
        assert_eq!(grid.scheme, Scheme::Ssf { screen: SCREEN });

        let counts: Vec<usize> = grid.ranges.iter().map(|r| r.len()).collect();
        let offsets: Vec<usize> = grid.ranges.iter().map(|r| r.start).collect();
        let want = |key: &str| -> Vec<usize> {
            case[key].as_array().expect(key).iter().map(count).collect()
        };
        assert_eq!(
            counts,
            want("atom_counts"),
            "{name} level {level}: atom counts"
        );
        assert_eq!(
            offsets,
            want("atom_offsets"),
            "{name} level {level}: atom offsets"
        );

        let golden = fb_io::npy::read_npy(Path::new(&data(case["file"].as_str().expect("a file"))))
            .expect("the golden reads");
        assert_eq!(
            grid.weights.len(),
            golden.data.len(),
            "{name} level {level}"
        );
        let largest = golden.data.iter().map(|w| w.abs()).fold(0.0, f64::max);
        for (i, (w, g)) in grid.weights.iter().zip(&golden.data).enumerate() {
            let error = (w - g).abs() / largest;
            assert!(
                error <= BAR,
                "{name} level {level} weight {i}: {w:e} against {g:e}, {error:e} of the largest"
            );
        }

        let total: f64 = charges.iter().map(|&z| f64::from(z)).sum();
        assert_eq!(case["electrons"].as_f64(), Some(total), "{name}: neutral");
        let rho =
            MolecularDensity::new(&basis, &atoms(&charges, &nuclei), BAKED).expect("the density");
        let n: f64 = rho
            .evaluate(&grid.points)
            .iter()
            .zip(&grid.weights)
            .map(|(d, w)| d * w)
            .sum();
        check_count(name, level, n, total, case);
    }
}

#[test]
fn the_grid_does_not_depend_on_the_thread_count() {
    let molecular = header("molecular.json");
    let case = &molecular["cases"][1];
    let (charges, nuclei) = molecule(case);
    let build = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool")
            .install(|| {
                MolecularGrid::new(&charges, &nuclei, 1, Scheme::OriginalBecke).expect("the grid")
            })
    };
    let one = build(1);
    let three = build(3);
    assert_eq!(one.points, three.points);
    assert_eq!(one.weights, three.weights);
}
