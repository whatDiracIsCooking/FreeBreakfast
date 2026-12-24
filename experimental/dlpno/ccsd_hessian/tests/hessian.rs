//! The whole DLPNO-CCSD Hessian and the harmonic frequencies (#6598).
//!
//! - **Gate 1**: `hessian_of` at zero thresholds, where DLPNO-CCSD is
//!   canonical, against the canonical DF-CCSD correlation Hessian of
//!   `reference/hessian.py`, every element, on h2o and h2o_dimer:
//!   [`HESSIAN_BAR`], the golden's own error; and `frequencies` with it
//!   against PySCF's, [`BAR`].
//! - At the default thresholds h2o_dimer's columns are symmetric to
//!   [`ASYMMETRY`] before they are symmetrized. No difference enters.

use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_hessian::goldens::{canonical_frequencies, canonical_hessian};
use fb_dlpno_ccsd_hessian::harness::load;
use fb_dlpno_ccsd_hessian::hessian::{frequencies, hessian_of};

/// Hartree/bohr².
const HESSIAN_BAR: f64 = 1e-7;
/// cm⁻¹: [`HESSIAN_BAR`] through the mass weighting. An error δ moves a mode
/// of wavenumber ω by about `δ s² / (2 m ω)`, s = 219474.6 cm⁻¹ and m an H's
/// 1837 electron masses: 0.02 at 59 cm⁻¹, the lowest DF-RHF mode of the two,
/// for one element.
const BAR: f64 = 0.1;
/// Hartree/bohr².
const ASYMMETRY: f64 = 1e-8;

fn max_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let error = |(g, w): (&f64, &f64)| (g - w).abs();
    got.iter().zip(want).map(error).fold(0.0, f64::max)
}

fn canonical(name: &str) {
    let molecule = load(name).unwrap();
    let got = hessian_of(&molecule, &CcsdThresholds::zero()).unwrap();
    let want = canonical_hessian(name).unwrap().hessian;
    let error = max_error(&got.matrix, &want);
    println!(
        "{name}, zero thresholds: {error:.1e} of {:.1e}, bar {HESSIAN_BAR:.0e}; asymmetry {:.1e}",
        max_error(&want, &vec![0.0; want.len()]),
        got.asymmetry
    );

    let reference = molecule.computed().unwrap();
    let modes = frequencies(&molecule, &reference, &got.matrix).unwrap();
    let golden = canonical_frequencies(name).unwrap();
    let shift = max_error(&modes, &golden.total);
    println!("{name}'s frequencies: {shift:.1e} cm⁻¹, bar {BAR:.0e}: {modes:.2?}");
    assert!(error <= HESSIAN_BAR, "{name}: {error:e}");
    assert!(shift <= BAR, "{name}: {shift:e} cm⁻¹");
}

#[test]
fn water_at_zero_thresholds_is_canonical() {
    canonical("h2o");
}

#[test]
fn water_dimer_at_zero_thresholds_is_canonical() {
    canonical("h2o_dimer");
}

#[test]
fn water_dimer_at_the_defaults_is_symmetric() {
    let molecule = load("h2o_dimer").unwrap();
    let got = hessian_of(&molecule, &CcsdThresholds::default()).unwrap();
    let n = 3 * molecule.molecule.natoms() as usize;
    let transposed: Vec<f64> = (0..n * n)
        .map(|x| got.columns[x / n + n * (x % n)])
        .collect();
    let asymmetry = max_error(&got.columns, &transposed);
    println!("h2o_dimer, defaults: asymmetry {asymmetry:.1e}, bar {ASYMMETRY:.0e}");
    assert!(asymmetry <= ASYMMETRY, "{asymmetry:e}");
    assert!(
        (got.asymmetry - asymmetry).abs() <= 1e-15,
        "{:e}",
        got.asymmetry
    );
    // What is returned is the columns' mean with their transpose.
    let mean: Vec<f64> = (got.columns.iter().zip(&transposed))
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    assert!(max_error(&got.matrix, &mean) <= 1e-15);
}
