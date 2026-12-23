//! `fb_grid::atomic` against PySCF's goldens (`tests/data/README.md`): the
//! shell table against `atomic_shells`, the points and weights against
//! `atomic_points`.

use std::path::{Path, PathBuf};

use fb_grid::atomic::{AtomicGrid, Pruning};
use fb_grid::radial::{self, MAX_Z};
use serde_json::Value;

/// A radius and its `4π r² dr` are the radial rule's closed formula (a few
/// 1e-16 relative apart from PySCF's, each libm's last-place rounding) and
/// one product more; a point is that radius times a Lebedev direction and a
/// weight that radial weight times a Lebedev weight, each one more rounding.
/// 1e-12 leaves three orders of headroom, and no room for a wrong zone, a
/// wrong rule or a point out of order, each off by O(1).
const RELATIVE: f64 = 1e-12;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn header(file: &str) -> Value {
    let text = std::fs::read_to_string(data(file)).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

fn table(h: &Value) -> fb_io::npy::NpyArray {
    let name = h["file"].as_str().expect("a file name");
    fb_io::npy::read_npy(Path::new(&data(name))).expect("the golden reads")
}

fn count(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

fn charge(case: &Value) -> u32 {
    case["z"].as_u64().expect("a charge") as u32
}

fn cases(h: &Value) -> &Vec<Value> {
    h["cases"].as_array().expect("cases")
}

/// Column `column` of a case's rows; `read_npy` stores the first axis
/// fastest.
fn column(array: &fb_io::npy::NpyArray, column: usize, offset: usize, n: usize) -> &[f64] {
    let start = column * array.shape[0] + offset;
    &array.data[start..start + n]
}

fn assert_relative(ours: f64, pyscf: f64, what: &str) {
    let error = (ours - pyscf).abs() / pyscf.abs();
    assert!(
        error <= RELATIVE,
        "{what}: {ours:e} against {pyscf:e}, {error:e} relative"
    );
}

/// Every element H to Kr at levels 0, 3 and 9: the radii and radial weights
/// to 1e-12 relative, the pruned Lebedev counts and the grid's size exactly.
/// The counts' largest is the level's unpruned `n_ang` but for H and He at
/// level 0, whose 50-point rule `nwchem_prune` widens to 74 on its middle
/// shells.
#[test]
fn shells_equal_the_atomic_shells_golden() {
    let h = header("atomic_shells.json");
    let array = table(&h);
    let mut seen = Vec::new();
    for case in cases(&h) {
        let (z, level) = (charge(case), count(&case["level"]));
        let (n_rad, offset) = (count(&case["n_rad"]), count(&case["offset"]));
        let grid = AtomicGrid::new(z, level).expect("Z and level are in the tables");
        assert_eq!(grid.shells.len(), n_rad, "{case}");
        let (r, w, n) = (
            column(&array, 0, offset, n_rad),
            column(&array, 1, offset, n_rad),
            column(&array, 2, offset, n_rad),
        );
        for (i, shell) in grid.shells.iter().enumerate() {
            assert_relative(shell.radius, r[i], &format!("r[{i}] of {case}"));
            assert_relative(shell.radial_weight, w[i], &format!("weight {i} of {case}"));
            assert_eq!(shell.n_lebedev as f64, n[i], "count {i} of {case}");
        }
        assert_eq!(grid.points.len(), count(&case["n_points"]), "{case}");
        assert_eq!(grid.weights.len(), grid.points.len(), "{case}");
        let largest = grid.shells.iter().map(|s| s.n_lebedev).max();
        let n_ang = count(&case["n_ang"]);
        let widened = z <= 2 && level == 0;
        assert_eq!(largest, Some(if widened { 74 } else { n_ang }), "{case}");
        seen.push((z, level));
    }
    let every: Vec<(u32, usize)> = (1..=MAX_Z)
        .flat_map(|z| [0, 3, 9].map(|l| (z, l)))
        .collect();
    assert_eq!(seen, every, "the golden holds H to Kr at levels 0, 3 and 9");
}

/// H, C and O at level 3 and Fe at level 1, point for point in
/// `gen_atomic_grids`' order: each coordinate to 1e-12 of its shell's
/// radius (the point's distance from the nucleus), each weight to 1e-12
/// relative.
#[test]
fn points_equal_the_atomic_points_golden() {
    let h = header("atomic_points.json");
    let array = table(&h);
    for case in cases(&h) {
        let (z, level) = (charge(case), count(&case["level"]));
        let (n, offset) = (count(&case["n_points"]), count(&case["offset"]));
        let grid = AtomicGrid::new(z, level).expect("Z and level are in the tables");
        assert_eq!(grid.points.len(), n, "{case}");
        let xyz: Vec<&[f64]> = (0..3).map(|c| column(&array, c, offset, n)).collect();
        let w = column(&array, 3, offset, n);
        for (i, (point, &weight)) in grid.points.iter().zip(&grid.weights).enumerate() {
            let pyscf = [xyz[0][i], xyz[1][i], xyz[2][i]];
            let radius = pyscf.iter().map(|c| c * c).sum::<f64>().sqrt();
            for c in 0..3 {
                let error = (point[c] - pyscf[c]).abs() / radius;
                assert!(
                    error <= RELATIVE,
                    "point {i}[{c}] of {case}: {:e} against {:e}, {error:e} of r",
                    point[c],
                    pyscf[c]
                );
            }
            assert_relative(weight, w[i], &format!("weight {i} of {case}"));
        }
    }
}

/// Unpruned, every shell takes the level's count, and the grid is the
/// shells times it.
#[test]
fn unpruned_takes_the_full_count_on_every_shell() {
    for (z, level) in [(1, 0), (8, 3), (26, 9)] {
        let (n_rad, n_ang) = radial::level_counts(z, level).expect("in the tables");
        let grid = AtomicGrid::with_pruning(z, level, Pruning::None).expect("in the tables");
        assert!(grid.shells.iter().all(|s| s.n_lebedev == n_ang), "Z = {z}");
        assert_eq!(grid.points.len(), n_rad * n_ang, "Z = {z}");
        assert_eq!(grid.weights.len(), n_rad * n_ang, "Z = {z}");
    }
}

#[test]
fn past_the_tables_is_an_error() {
    for z in [0, MAX_Z + 1] {
        assert!(AtomicGrid::new(z, 3).is_err(), "Z = {z}");
    }
    assert!(AtomicGrid::new(1, 10).is_err());
}
