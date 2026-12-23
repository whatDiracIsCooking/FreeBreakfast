//! `fb_grid::density` against its two invariants: each element's density
//! integrates to Z (`trace(D S) = Z`, which holds only if the evaluator's
//! radial functions are the ones the tree's overlap is of), and the atomic
//! and molecular densities on PySCF's grids give the integrals
//! `tools/grid/reference.py` wrote for the same densities (`errors.json`).

use std::path::{Path, PathBuf};

use fb_basis::BasisStamp;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::ErrorKind;
use fb_core::types::Double3;
use fb_grid::density::{AtomicDensity, MolecularDensity};
use fb_stamps::SadStampLookup;
use serde_json::Value;

const BAKED: Option<SadStampLookup> = Some(fb_io::sad::builtin_sad_density);

fn cc_pvdz() -> BasisStamp {
    fb_io::basis::resolve_basis("cc-pVDZ")
        .expect("cc-pVDZ is compiled in")
        .primitive_normalized()
}

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn header(file: &str) -> Value {
    let text = std::fs::read_to_string(data(file)).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

/// Rows of a (rows, 4) golden as points and weights, read_npy's data being
/// first axis fastest.
fn points_and_weights(file: &str, offset: usize, count: usize) -> (Vec<[f64; 3]>, Vec<f64>) {
    let array = fb_io::npy::read_npy(Path::new(&data(file))).expect("the golden reads");
    let rows = array.shape[0];
    let at = |i: usize, c: usize| array.data[i + rows * c];
    let points = (offset..offset + count)
        .map(|i| [at(i, 0), at(i, 1), at(i, 2)])
        .collect();
    let weights = (offset..offset + count).map(|i| at(i, 3)).collect();
    (points, weights)
}

fn usize_of(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

/// `errors.json`'s integral at `level` in a row's `levels`.
fn integral_at(row: &Value, level: u64) -> f64 {
    row["levels"]
        .as_array()
        .expect("levels")
        .iter()
        .find(|l| l["level"].as_u64() == Some(level))
        .expect("the level is in errors.json")["integral"]
        .as_f64()
        .expect("an integral")
}

/// `∫_0^∞ ρ 4π r² dr` by the trapezoid in `u = ln r`, step `h`, over
/// `r ∈ [1e-8, 40]` bohr. The integrand `4π r³ ρ(e^u)` is analytic in the
/// strip `|Im u| < π/4` (there `Re r² > 0`, so every Gaussian stays bounded)
/// and decays doubly exponentially at both ends, so the trapezoid's error is
/// `O(e^{−2π (π/4) / h})`: below 1e-21 at `h = 0.1`. The ends cut off less
/// than `ρ(0) (4π/3) 1e-24` below (Fe's `ρ(0)` is about 1e4) and
/// `e^{−2 α_min 40²}` above (H's most diffuse α is 0.122).
fn charge(rho: &AtomicDensity, h: f64) -> f64 {
    let (lo, hi) = (1e-8_f64.ln(), 40.0_f64.ln());
    let n = ((hi - lo) / h).ceil() as usize;
    let step = (hi - lo) / n as f64;
    let r: Vec<f64> = (0..=n).map(|i| (lo + step * i as f64).exp()).collect();
    let values = rho.evaluate(&r);
    let f = |i: usize| 4.0 * std::f64::consts::PI * r[i].powi(3) * values[i];
    step * ((1..n).map(f).sum::<f64>() + 0.5 * (f(0) + f(n)))
}

#[test]
fn each_density_integrates_to_its_nuclear_charge() {
    let basis = cc_pvdz();
    for z in [1, 6, 8, 26] {
        let rho = AtomicDensity::new(&basis, z, BAKED).expect("the density");
        assert_eq!(rho.z(), z);
        let fine = charge(&rho, 0.05);
        let coarse = charge(&rho, 0.1);
        // The rule's convergence, shown on the case: halving h moves it
        // below the bar by orders of magnitude.
        assert!(
            (fine - coarse).abs() < 1e-13 * f64::from(z),
            "Z={z}: h=0.1 gives {coarse:.17}, h=0.05 {fine:.17}"
        );
        let error = (fine - f64::from(z)).abs() / f64::from(z);
        assert!(
            error < 1e-10,
            "Z={z}: ∫ρ = {fine:.17}, relative {error:.2e}"
        );
    }
}

/// The bar on an integral against the generator's, relative to the charge:
/// both sum the same weights against the same density, evaluated in a
/// different order. Each point's density is a sum of at most a few hundred
/// products of positive exponentials and stamp entries of order 1, so its
/// rounding is about 1e-13 relative at worst, and a positively weighted sum
/// of such values is off by no more than that.
const GOLDEN_BAR: f64 = 1e-12;

#[test]
fn atomic_densities_match_the_generators_integrals() {
    let basis = cc_pvdz();
    let points = header("atomic_points.json");
    let errors = header("errors.json");
    for case in points["cases"].as_array().expect("cases") {
        let z = case["z"].as_i64().expect("z") as i32;
        let level = case["level"].as_u64().expect("level");
        let (xyz, w) = points_and_weights(
            "atomic_points.npy",
            usize_of(&case["offset"]),
            usize_of(&case["n_points"]),
        );
        let rho = AtomicDensity::new(&basis, z, BAKED).expect("the density");
        let r: Vec<f64> = xyz
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .collect();
        let got: f64 = rho.evaluate(&r).iter().zip(&w).map(|(d, w)| d * w).sum();
        let row = errors["atoms"]
            .as_array()
            .expect("atoms")
            .iter()
            .find(|a| a["z"].as_i64() == Some(i64::from(z)))
            .expect("the element is in errors.json");
        let want = integral_at(row, level);
        let error = (got - want).abs() / f64::from(z);
        assert!(
            error < GOLDEN_BAR,
            "Z={z} level {level}: {got:.17} against {want:.17}"
        );
    }
}

#[test]
fn molecular_densities_match_the_generators_integrals() {
    let basis = cc_pvdz();
    let molecular = header("molecular.json");
    let errors = header("errors.json");
    for case in molecular["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let level = case["level"].as_u64().expect("level");
        let zs = case["z"].as_array().expect("z");
        let coords = case["coords_bohr"].as_array().expect("coords");
        let atoms: Vec<Atom> = zs
            .iter()
            .zip(coords)
            .map(|(z, c)| {
                let c = |i: usize| c[i].as_f64().expect("a coordinate");
                Atom {
                    position: Double3 {
                        x: c(0),
                        y: c(1),
                        z: c(2),
                    },
                    element: Element::from_z(z.as_u64().expect("z") as u8).expect("an element"),
                }
            })
            .collect();
        let shape = case["shape"].as_array().expect("shape");
        let (xyz, w) = points_and_weights(
            case["file"].as_str().expect("a file"),
            0,
            usize_of(&shape[0]),
        );
        let rho = MolecularDensity::new(&basis, &atoms, BAKED).expect("the density");
        let got: f64 = rho.evaluate(&xyz).iter().zip(&w).map(|(d, w)| d * w).sum();
        let row = errors["molecules"]
            .as_array()
            .expect("molecules")
            .iter()
            .find(|m| m["name"].as_str() == Some(name))
            .expect("the molecule is in errors.json");
        let want = integral_at(row, level);
        let electrons = row["electrons"].as_f64().expect("electrons");
        let error = (got - want).abs() / electrons;
        assert!(
            error < GOLDEN_BAR,
            "{name} level {level}: {got:.17} against {want:.17}"
        );
    }
}

#[test]
fn an_element_the_basis_does_not_carry_is_an_error() {
    // K (Z = 19) is not in the tree's cc-pVDZ (errors.json's `missing`).
    let error = AtomicDensity::new(&cc_pvdz(), 19, BAKED).expect_err("no shells for K");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let potassium = Atom {
        position: Double3::default(),
        element: Element::K,
    };
    let error = MolecularDensity::new(&cc_pvdz(), &[potassium], BAKED).expect_err("no K");
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
}
