//! The atomic grid stamp against a charge the tree knows exactly: element
//! Z's SAD density integrates to `trace(D S) = Z`, so `Σ_g w_g ρ_Z(|s_g|)`
//! over [`AtomicGrid`]'s points is Z up to the grid's own discretisation
//! error. That error is PySCF's on the same density and the same rule
//! (`errors.json`), which tests the radial rule, the Lebedev rules and the
//! pruning together, for every element H to Kr at levels 1, 3 and 5.

use std::path::PathBuf;

use fb_grid::atomic::AtomicGrid;
use fb_grid::density::AtomicDensity;
use fb_stamps::SadStampLookup;
use rayon::prelude::*;
use serde_json::Value;

const BAKED: Option<SadStampLookup> = Some(fb_io::sad::builtin_sad_density);

/// The elements the test covers, H to Kr.
const ELEMENTS: std::ops::RangeInclusive<i32> = 1..=36;

/// The bar's factor on PySCF's error. PySCF's number is the same rule on
/// the same density (the generator evaluates the tree's stamp over its
/// unrenormalised contractions, `tests/data/README.md`), so the two share
/// their discretisation error and differ by the points' and the density's
/// rounding alone, far below the error wherever it is not rounding itself:
/// 2 is a margin, not a fit.
const ERROR_FACTOR: f64 = 2.0;

/// The floor of the bar, relative to Z: where PySCF's error is rounding
/// itself (level 5 is within 1e-14), the sum is at most 4e4 positive terms
/// of density values each rounded to about 1e-13 relative, so its error is
/// below 1e-13 · Z with orders to spare against this floor.
const FLOOR: f64 = 1e-10;

fn errors() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/errors.json");
    let text = std::fs::read_to_string(path).expect("errors.json reads");
    serde_json::from_str(&text).expect("errors.json is JSON")
}

/// `Σ_g w_g ρ(|s_g|)` over `grid`.
fn integral(rho: &AtomicDensity, grid: &AtomicGrid) -> f64 {
    let r: Vec<f64> = grid
        .points
        .iter()
        .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
        .collect();
    rho.evaluate(&r)
        .iter()
        .zip(&grid.weights)
        .map(|(d, w)| d * w)
        .sum()
}

#[test]
fn each_density_integrates_to_its_charge_on_its_grid() {
    let golden = errors();
    let missing: Vec<i64> = golden["missing"]
        .as_array()
        .expect("missing")
        .iter()
        .map(|z| z.as_i64().expect("a charge"))
        .collect();
    // K, which the tree's cc-pVDZ does not carry.
    assert_eq!(missing, [19]);
    let levels: Vec<u64> = golden["levels"]
        .as_array()
        .expect("levels")
        .iter()
        .map(|l| l.as_u64().expect("a level"))
        .collect();
    assert_eq!(levels, [1, 3, 5]);
    let atoms = golden["atoms"].as_array().expect("atoms");

    let basis = fb_io::basis::resolve_basis("cc-pVDZ")
        .expect("cc-pVDZ is compiled in")
        .primitive_normalized();
    let carried: Vec<i32> = ELEMENTS
        .filter(|&z| !missing.contains(&i64::from(z)))
        .collect();
    let failures: Vec<String> = carried
        .par_iter()
        .flat_map_iter(|&z| {
            let row = atoms
                .iter()
                .find(|a| a["z"].as_i64() == Some(i64::from(z)))
                .unwrap_or_else(|| panic!("Z={z} is in errors.json"));
            let rho = AtomicDensity::new(&basis, z, BAKED).expect("the density");
            let rows = row["levels"].as_array().expect("levels").clone();
            levels
                .iter()
                .map(move |&level| {
                    let pyscf = rows
                        .iter()
                        .find(|l| l["level"].as_u64() == Some(level))
                        .expect("the level is in errors.json");
                    let grid = AtomicGrid::new(z as u32, level as usize).expect("the grid");
                    assert_eq!(
                        grid.points.len() as u64,
                        pyscf["n_points"].as_u64().expect("n_points"),
                        "Z={z} level {level}: PySCF's point count"
                    );
                    let error = integral(&rho, &grid) - f64::from(z);
                    let theirs = pyscf["error"].as_f64().expect("an error");
                    let bar = (ERROR_FACTOR * theirs.abs()).max(FLOOR * f64::from(z));
                    (error.abs() > bar).then(|| {
                        format!(
                            "Z={z} level {level}: N - Z = {error:.3e}, PySCF {theirs:.3e}, \
                             bar {bar:.3e}"
                        )
                    })
                })
                .collect::<Vec<_>>()
        })
        .flatten()
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
