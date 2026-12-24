//! The whole DLPNO-MP2 Hessian and the harmonic frequencies (#6118).
//!
//! - **Gate 1**: `hessian` at zero thresholds, where DLPNO-MP2 is canonical,
//!   against the canonical DF-MP2 correlation Hessian of
//!   `reference/hessian.py`, every element, on h2o and h2o_dimer:
//!   [`HESSIAN_BAR`], 1e-7 hartree/bohr², the golden's Richardson error; the
//!   solves at 1e-10 leave some 1e-9.
//! - At the default thresholds h2o_dimer's columns are symmetric to the same
//!   bar before they are symmetrized. Every solve of a direction stops at
//!   1e-10, and no difference enters.
//! - `frequencies` of h2o with that Hessian against PySCF's of the canonical
//!   one, [`BAR`].
//! - `frequencies` with the canonical correlation Hessian of
//!   `reference/hessian.py` against `reference/frequencies.py`'s, PySCF's
//!   DF-RHF Hessian and its own harmonic analysis over the same correlation
//!   matrix: [`BAR`], 1e-2 cm⁻¹ on h2o, and on h2o_dimer, where three are
//!   imaginary. An error δ of the Hessian moves a mode of wavenumber ω by
//!   about `δ s² / (2 m ω)`, `s` = 219474.6 cm⁻¹ and m an H's 1837 electron
//!   masses, the lightest. δ is the DF-RHF Hessians' residual, which their
//!   asymmetry shows, PySCF's the larger: 8.6e-9 hartree/bohr² on h2o,
//!   1e-4 cm⁻¹ of its lowest, 1632; and 4.2e-8 on the dimer, 9e-3 of its
//!   lowest, 59. Neither geometry is a minimum, so both sides must project
//!   the same rotations.
//! - `harmonic` on a diatomic, whose one wavenumber is `√(k/μ)` in closed
//!   form, whatever H holds across the bond.

use std::f64::consts::FRAC_1_SQRT_2;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::types::Double3;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_hessian::harness::{canonical_hessian, load, reference_dir};
use fb_dlpno_mp2_hessian::hessian::{Hessian, frequencies, harmonic, hessian};
use serde_json::Value;

/// cm⁻¹.
const BAR: f64 = 1e-2;
/// Hartree/bohr².
const HESSIAN_BAR: f64 = 1e-7;

fn max_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let error = |(g, w): (&f64, &f64)| (g - w).abs();
    got.iter().zip(want).map(error).fold(0.0, f64::max)
}

/// The numbers under `key` of the golden `frequencies/<name>.json`.
fn golden(name: &str, key: &str) -> Vec<f64> {
    let path = reference_dir().join(format!("frequencies/{name}.json"));
    let file: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let values = file[key].as_array().unwrap();
    values.iter().map(|x| x.as_f64().unwrap()).collect()
}

/// Gate 1 on `name`; the Hessian.
fn canonical(name: &str) -> Hessian {
    let got = hessian(&load(name).unwrap(), &Thresholds::zero()).unwrap();
    let want = canonical_hessian(name).unwrap().hessian;
    let error = max_error(&got.matrix, &want);
    println!(
        "{name}, zero thresholds: {error:.1e} of {:.1e}, bar {HESSIAN_BAR:.0e}; asymmetry {:.1e}",
        want.iter().fold(0.0_f64, |m, x| m.max(x.abs())),
        got.asymmetry
    );
    assert!(error <= HESSIAN_BAR, "{name}: {error:e}");
    got
}

#[test]
fn water_at_zero_thresholds_is_canonical() {
    let got = canonical("h2o");
    let molecule = load("h2o").unwrap();
    let reference = molecule.computed().unwrap();
    let got = frequencies(&molecule, &reference, &got.matrix).unwrap();
    let error = max_error(&got, &golden("h2o", "total"));
    println!("h2o's frequencies: {error:.1e} cm⁻¹, bar {BAR:.0e}: {got:.2?}");
    assert!(error <= BAR, "{error:e}");
}

#[test]
fn water_dimer_at_zero_thresholds_is_canonical() {
    canonical("h2o_dimer");
}

#[test]
fn water_dimer_at_the_defaults_is_symmetric() {
    let molecule = load("h2o_dimer").unwrap();
    let got = hessian(&molecule, &Thresholds::default()).unwrap();
    let n = 3 * molecule.molecule.natoms() as usize;
    let transposed: Vec<f64> = (0..n * n)
        .map(|x| got.columns[x / n + n * (x % n)])
        .collect();
    let asymmetry = max_error(&got.columns, &transposed);
    println!("h2o_dimer, defaults: asymmetry {asymmetry:.1e}, bar {HESSIAN_BAR:.0e}");
    assert!(asymmetry <= HESSIAN_BAR, "{asymmetry:e}");
    assert!(
        (got.asymmetry - asymmetry).abs() <= 1e-15,
        "{:e}",
        got.asymmetry
    );
}

fn check(name: &str) {
    let molecule = load(name).unwrap();
    assert_eq!(golden(name, "masses"), molecule.molecule.masses());

    let reference = molecule.computed().unwrap();
    let correlation = canonical_hessian(name).unwrap().hessian;
    for (what, added) in [
        ("rhf", vec![0.0; correlation.len()]),
        ("total", correlation),
    ] {
        let (got, want) = (
            frequencies(&molecule, &reference, &added).unwrap(),
            golden(name, what),
        );
        assert_eq!(got.len(), 3 * molecule.molecule.natoms() as usize - 6);
        let largest = max_error(&got, &want);
        println!("{name}, {what}: {largest:.1e} cm⁻¹, bar {BAR:.0e}: {got:.2?}");
        assert!(largest <= BAR, "{name}, {what}: {largest:e}");
    }
}

#[test]
fn water_against_pyscf() {
    check("h2o");
}

#[test]
fn water_dimer_against_pyscf() {
    check("h2o_dimer");
}

/// `H = [[A, −A], [−A, A]]` with `A = k u uᵀ + c (1 − u uᵀ)`, u the bond: a
/// spring k along it, and across it the c a stretched bond's tension leaves,
/// on the rotations alone.
#[test]
fn a_diatomic_is_its_spring() {
    let u = [FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2];
    let at = |t: f64| Double3 {
        x: 0.3 + t * u[0],
        y: -0.2 + t * u[1],
        z: 0.7 + t * u[2],
    };
    let atom = |element, t| Atom {
        position: at(t),
        element,
    };
    let molecule = Molecule::new(vec![atom(Element::O, 0.0), atom(Element::H, 1.8)], -1, 1);
    let masses = molecule.masses();
    let reduced = masses[0] * masses[1] / (masses[0] + masses[1]) * ELECTRON_MASSES_PER_DALTON;
    for (k, c) in [(0.5, 0.0), (0.5, 0.03), (-0.5, 0.03), (0.01, -0.4)] {
        let hessian: Vec<f64> = (0..36)
            .map(|xy| {
                let (x, y) = (xy % 6, xy / 6);
                let along = u[x % 3] * u[y % 3];
                let across = f64::from(u8::from(x % 3 == y % 3)) - along;
                let sign = if x / 3 == y / 3 { 1.0 } else { -1.0 };
                sign * (k * along + c * across)
            })
            .collect();
        let got = harmonic(&molecule, &hessian).unwrap();
        let want = (k.abs() / reduced).sqrt().copysign(k) * WAVENUMBERS_PER_HARTREE;
        println!("k {k}, c {c}: {got:?}, {want}");
        assert_eq!(got.len(), 1, "a linear molecule keeps 3N − 5");
        // Rounding of the largest element, over the mode's own.
        assert!((got[0] / want - 1.0).abs() <= 1e-12, "k {k}, c {c}");
    }
}
