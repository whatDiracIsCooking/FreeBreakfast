//! `fb_grid::radial` against PySCF's goldens (`tests/data/README.md`):
//! the rule against `radial`, the level table and the Bragg radii against
//! `atomic_shells`.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use fb_grid::radial::{self, MAX_Z};
use serde_json::Value;

/// The rule is a closed formula of `cos`, `sin`, `ln` and a power,
/// evaluated in PySCF's order: what separates the two is each libm's
/// last-place rounding, a few 1e-16 relative per point, so 1e-12 relative
/// leaves three orders of headroom and no room for a wrong formula or ξ.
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

fn assert_close(ours: f64, pyscf: f64, what: &str) {
    let error = (ours - pyscf).abs() / pyscf.abs();
    assert!(
        error <= RELATIVE,
        "{what}: {ours:e} against {pyscf:e}, {error:e} relative"
    );
}

/// Column `column` of a case's rows; `read_npy` stores the first axis
/// fastest.
fn column(array: &fb_io::npy::NpyArray, column: usize, offset: usize, n: usize) -> &[f64] {
    let start = column * array.shape[0] + offset;
    &array.data[start..start + n]
}

#[test]
fn rule_equals_the_radial_golden() {
    let h = header("radial.json");
    let array = table(&h);
    for case in cases(&h) {
        let (z, n, offset) = (charge(case), count(&case["n_rad"]), count(&case["offset"]));
        assert_eq!(
            radial::TREUTLER_XI[z as usize - 1],
            case["xi"].as_f64().expect("ξ"),
            "{case}"
        );
        let (r, dr) = radial::treutler_ahlrichs(n, z).expect("Z is in the tables");
        assert_eq!((r.len(), dr.len()), (n, n), "{case}");
        let (r_pyscf, dr_pyscf) = (column(&array, 0, offset, n), column(&array, 1, offset, n));
        for i in 0..n {
            assert_close(r[i], r_pyscf[i], &format!("r[{i}] of {case}"));
            assert_close(dr[i], dr_pyscf[i], &format!("dr[{i}] of {case}"));
        }
    }
}

/// Each `atomic_shells` case is one element at one level: its header's
/// `n_rad` (the shells, which `tests/goldens.rs` checks tile the rows) and
/// `n_ang` (the level's unpruned Lebedev count, which `tests/goldens.rs`
/// checks is the largest shell's but for H and He at level 0, whose
/// 50-point rule `nwchem_prune` widens to 74 on its middle shells) are the
/// level table's; the shells are the rule's, `4π r² dr` their weight; the
/// Bragg radius is the table's to the bit.
#[test]
fn level_table_and_bragg_radii_equal_the_atomic_shells_golden() {
    let h = header("atomic_shells.json");
    let array = table(&h);
    let mut seen = Vec::new();
    for case in cases(&h) {
        let (z, level) = (charge(case), count(&case["level"]));
        let (n_rad, n_ang) = radial::level_counts(z, level).expect("Z and level are in the tables");
        assert_eq!(
            (n_rad, n_ang),
            (count(&case["n_rad"]), count(&case["n_ang"])),
            "{case}"
        );
        assert_eq!(
            radial::bragg_radius(z).expect("Z is in the table"),
            case["bragg_radius_bohr"].as_f64().expect("a radius"),
            "{case}"
        );
        let offset = count(&case["offset"]);
        let (r, dr) = radial::treutler_ahlrichs(n_rad, z).expect("Z is in the tables");
        let (r_pyscf, w_pyscf) = (
            column(&array, 0, offset, n_rad),
            column(&array, 1, offset, n_rad),
        );
        for i in 0..n_rad {
            assert_close(r[i], r_pyscf[i], &format!("r[{i}] of {case}"));
            assert_close(
                4.0 * PI * r[i] * r[i] * dr[i],
                w_pyscf[i],
                &format!("weight {i} of {case}"),
            );
        }
        seen.push((z, level));
    }
    let every: Vec<(u32, usize)> = (1..=MAX_Z)
        .flat_map(|z| [0, 3, 9].map(|l| (z, l)))
        .collect();
    assert_eq!(seen, every, "the golden holds H to Kr at levels 0, 3 and 9");
}

#[test]
fn past_the_tables_is_an_error() {
    for z in [0, MAX_Z + 1] {
        assert!(radial::bragg_radius(z).is_err(), "Z = {z}");
        assert!(radial::treutler_ahlrichs(10, z).is_err(), "Z = {z}");
        assert!(radial::level_counts(z, 3).is_err(), "Z = {z}");
    }
    assert!(radial::level_counts(1, 10).is_err());
}
