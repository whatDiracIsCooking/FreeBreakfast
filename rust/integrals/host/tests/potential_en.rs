//! The host nuclear attraction, by both routes, against PySCF's
//! `int1e_nuc`, on its fixtures and references
//! (`rust/integrals/host/tests/data/v_potential_en/`, whose section of the README
//! says what they pin): water in STO-3G and cc-pVDZ, and CO in cc-pVTZ, f
//! on both atoms and the bond off every axis. The packed lower triangle is
//! compared with the reference's, at the bar, `1e-12 max |V_ref|`.

mod common;

use common::{basis, compare, data, molecule};
use fb_integrals_host::v_potential_en::{
    PointCharge, point_charges, potential_en, potential_en_via_cartesian,
};

/// `basis_name` placed on `xyz`, primitive-normalized as the pipeline does,
/// and the molecule's nuclei.
fn setup(xyz: &str, basis_name: &str) -> (fb_basis::BasisSet, Vec<PointCharge>) {
    (basis(xyz, basis_name), point_charges(&molecule(xyz)))
}

/// One fixture: V's lower triangle computed by each route and compared.
fn check(stem: &str, xyz: &str, basis_name: &str) {
    let (basis, charges) = setup(xyz, basis_name);
    let n = basis.nao_sphe() as usize;
    let reference = data("v_potential_en", &format!("{stem}.npy"));
    for (route, got) in [
        ("one table", potential_en(&basis, &charges)),
        (
            "via cartesian",
            potential_en_via_cartesian(&basis, &charges),
        ),
    ] {
        compare(&format!("{stem}, V {route}"), &got, &reference, n);
    }
}

#[test]
fn water_in_sto_3g_matches_pyscf() {
    check("h2o_sto-3g", "h2o.xyz", "sto-3g");
}

#[test]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_cc-pvdz", "h2o.xyz", "cc-pvdz");
}

#[test]
fn carbon_monoxide_in_cc_pvtz_matches_pyscf() {
    check("co_cc-pvtz", "co.xyz", "cc-pvtz");
}

/// The triangle carries the same bits on one thread as on eight: a shell
/// pair's block depends on nothing another task computes.
#[test]
fn the_thread_count_does_not_change_a_bit() {
    let (basis, charges) = setup("co.xyz", "cc-pvtz");
    let on = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a thread pool")
            .install(|| potential_en(&basis, &charges))
    };
    let (one, many) = (on(1), on(8));
    assert!(
        one.iter()
            .zip(&many)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}
