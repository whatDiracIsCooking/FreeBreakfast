//! The host overlap, by both routes, against PySCF's `int1e_ovlp`, on its
//! fixtures and references
//! (`integrals/host/tests/data/s_overlap/`, whose
//! `reference.py` pins the basis digits, the CODATA 2018 bohr and the
//! unrenormalized contractions): water in STO-3G and cc-pVDZ, and CO in
//! cc-pVTZ, f on both atoms and the bond off every axis. The packed lower
//! triangle is compared with the reference's, at the bar,
//! `1e-12 max |S_ref|`.

use crate::common;

use common::{basis, compare, data, same_bits_on_one_and_eight_threads};
use fb_integrals_host::s_overlap::{overlap, overlap_via_cartesian};

/// One fixture: S's lower triangle computed by each route and compared.
fn check(stem: &str, xyz: &str, basis_name: &str) {
    let basis = basis(xyz, basis_name);
    let n = basis.nao_sphe() as usize;
    let reference = data("s_overlap", &format!("{stem}.npy"));
    for (route, got) in [
        ("spherical", overlap(&basis)),
        ("via cartesian", overlap_via_cartesian(&basis)),
    ] {
        compare(&format!("{stem}, S {route}"), &got, &reference, n);
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): water's S in STO-3G against PySCF"
)]
fn water_in_sto_3g_matches_pyscf() {
    check("h2o_sto-3g", "h2o.xyz", "sto-3g");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): water's S in cc-pVDZ against PySCF"
)]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_cc-pvdz", "h2o.xyz", "cc-pvdz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): CO's S in cc-pVTZ against PySCF"
)]
fn carbon_monoxide_in_cc_pvtz_matches_pyscf() {
    check("co_cc-pvtz", "co.xyz", "cc-pvtz");
}

/// The triangle carries the same bits on one thread as on eight: a shell
/// pair's block depends on nothing another task computes.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): S on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = basis("co.xyz", "cc-pvtz");
    assert!(same_bits_on_one_and_eight_threads(|| overlap(&basis)));
}
