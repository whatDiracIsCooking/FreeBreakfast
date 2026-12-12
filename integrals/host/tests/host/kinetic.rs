//! The host kinetic energy, by both routes, against PySCF's `int1e_kin`, on
//! its fixtures and references
//! (`integrals/host/tests/data/t_kinetic/`, whose `reference.py`
//! pins the basis digits, the CODATA 2018 bohr and the unrenormalized
//! contractions): water in STO-3G and cc-pVDZ, and CO in cc-pVTZ, f on both
//! atoms and the bond off every axis. The packed lower triangle is compared
//! with the reference's, at the bar, `1e-12 max |T_ref|`.

use crate::common;

use common::{basis, compare, data, same_bits_on_one_and_eight_threads};
use fb_integrals_host::t_kinetic::{kinetic, kinetic_via_cartesian};

/// One fixture: T's lower triangle computed by each route, each compared
/// with PySCF.
fn check(stem: &str, xyz: &str, basis_name: &str) {
    let basis = basis(xyz, basis_name);
    let n = basis.nao_sphe() as usize;
    let reference = data("t_kinetic", &format!("{stem}.npy"));
    let direct = kinetic(&basis);
    compare(&format!("{stem}, T spherical"), &direct, &reference, n);
    let via = kinetic_via_cartesian(&basis);
    compare(&format!("{stem}, T via cartesian"), &via, &reference, n);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): water's T in STO-3G against PySCF"
)]
fn water_in_sto_3g_matches_pyscf() {
    check("h2o_sto-3g", "h2o.xyz", "sto-3g");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): water's T in cc-pVDZ against PySCF"
)]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_cc-pvdz", "h2o.xyz", "cc-pvdz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): CO's T in cc-pVTZ against PySCF"
)]
fn carbon_monoxide_in_cc_pvtz_matches_pyscf() {
    check("co_cc-pvtz", "co.xyz", "cc-pvtz");
}

/// The triangle carries the same bits on one thread as on eight: a shell
/// pair's block depends on nothing another task computes.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): T on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = basis("co.xyz", "cc-pvtz");
    assert!(same_bits_on_one_and_eight_threads(|| kinetic(&basis)));
}
