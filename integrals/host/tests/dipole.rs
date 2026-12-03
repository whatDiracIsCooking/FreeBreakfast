//! The dipole integrals about the origin and their nuclear derivative,
//! against PySCF (`data/mu_dipole/reference.py`, libcint's `int1e_r` and
//! `int1e_irp`, its derivative checked there against a central difference
//! of `int1e_r`): water in cc-pVDZ and CO in cc-pVTZ, its f shells on both
//! atoms reaching every class through (ff). The bar is [`BAR`] of the
//! reference's largest element, 1e-12, as the other integrals': the same
//! Gaussian sums in both codes, rounding apart. The derivative is taken at
//! the reference's matrix `M_mn = 1 / (m + n + 1)`, no symmetry to hide a
//! term. Then the atoms' sum, `Σ_A G[3 A + k, c] = δ_kc Σ M S` (moving
//! every atom is moving the origin back), within 1e-12 of `max |G|`, and
//! the thread count changing no bit of either.

mod common;

use common::{BAR, basis, data, same_bits_on_one_and_eight_threads};
use fb_core::primitives::lower_index;
use fb_integrals_host::mu_dipole::dipole_into;
use fb_integrals_host::mu_dipole_gradient::dipole_gradient;
use fb_integrals_host::s_overlap::overlap;

/// The reference's matrix, `1 / (m + n + 1)`, `n × n`.
fn recipe(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| 1.0 / ((i % n + i / n) as f64 + 1.0))
        .collect()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `xyz` in `basis_name` against the reference files `<stem>_dipole.npy`
/// and `<stem>_dipole_gradient.npy`.
fn check(xyz: &str, basis_name: &str, stem: &str) {
    let basis = basis(xyz, basis_name);
    let n = basis.nao_sphe() as usize;
    let natom = basis.natoms() as usize;

    let mut mu = vec![0.0; 3 * n * n];
    dipole_into(&basis, [0.0; 3], &mut mu);
    let want = fb_io::npy::read_npy(&data("mu_dipole", &format!("{stem}_dipole.npy"))).unwrap();
    assert_eq!(want.shape, [n, n, 3], "{stem}: the function count");
    let scale = max_abs(&want.data);
    let worst = mu
        .iter()
        .zip(&want.data)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("{stem} dipole: max |ref| {scale:.4}, max |got - ref| {worst:.1e}");
    assert!(worst <= BAR * scale, "{stem} dipole: {worst:e}");

    let m = recipe(n);
    let g = dipole_gradient(&basis, [0.0; 3], &m);
    let want =
        fb_io::npy::read_npy(&data("mu_dipole", &format!("{stem}_dipole_gradient.npy"))).unwrap();
    assert_eq!(want.shape, [3, 3 * natom], "{stem}: 3 n_atom × 3");
    let scale = max_abs(&want.data);
    let worst = g
        .iter()
        .zip(&want.data)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));

    // Σ M S over the packed triangle, the off-diagonal twice.
    let s = overlap(&basis);
    let mut trace = 0.0;
    for p in 0..n {
        for q in 0..n {
            trace += m[p + n * q] * s[lower_index(p.max(q), p.min(q))];
        }
    }
    let mut drift = 0.0_f64;
    for k in 0..3 {
        for c in 0..3 {
            let sum: f64 = (0..natom).map(|a| g[(3 * a + k) * 3 + c]).sum();
            let want = if k == c { trace } else { 0.0 };
            drift = drift.max((sum - want).abs());
        }
    }
    println!(
        "{stem} gradient: max |ref| {scale:.4}, max |got - ref| {worst:.1e}, sum rule {drift:.1e}"
    );
    assert!(worst <= BAR * scale, "{stem} gradient: {worst:e}");
    assert!(drift <= 1e-12 * scale, "{stem} sum rule: {drift:e}");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): water's dipole integrals in cc-pVDZ against PySCF"
)]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o.xyz", "cc-pvdz", "h2o_cc-pvdz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): CO's dipole integrals in cc-pVTZ against PySCF"
)]
fn co_in_cc_pvtz_matches_pyscf() {
    check("co.xyz", "cc-pvtz", "co_cc-pvtz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): the dipole integrals on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = basis("co.xyz", "cc-pvtz");
    let n = basis.nao_sphe() as usize;
    assert!(same_bits_on_one_and_eight_threads(|| {
        let mut mu = vec![0.0; 3 * n * n];
        dipole_into(&basis, [0.3, -0.2, 0.1], &mut mu);
        mu
    }));
    let m = recipe(n);
    assert!(same_bits_on_one_and_eight_threads(|| dipole_gradient(
        &basis,
        [0.3, -0.2, 0.1],
        &m
    )));
}
