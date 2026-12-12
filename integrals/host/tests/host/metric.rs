//! The host metric, by both routes, against PySCF's `int2c2e`, on its
//! fixtures and references
//! (`integrals/host/tests/data/df_metric/`, whose section of the README
//! says what they pin): water in cc-pVDZ-JKFIT, aux through f, and iron
//! beside water in def2-universal-JKFIT, aux through i with contracted
//! shells. The packed lower triangle is compared with the reference's, at
//! the bar, `1e-12 max |M_ref|`.

use crate::common;

use common::{aux_basis, compare, data, same_bits_on_one_and_eight_threads};
use fb_integrals_host::df_metric::{metric, metric_via_cartesian};

/// One fixture: M's lower triangle computed by each route and compared,
/// after checking the momentum the aux basis reaches.
fn check(stem: &str, xyz: &str, aux_name: &str, l_max: i32) {
    let aux = aux_basis(xyz, aux_name);
    let reached = aux
        .shells()
        .iter()
        .map(fb_basis::Shell::angular_momentum)
        .max();
    assert_eq!(
        reached,
        Some(l_max),
        "{stem}: the momentum the case reaches"
    );
    let n = aux.nao_sphe() as usize;
    let reference = data("df_metric", &format!("{stem}.npy"));
    for (route, got) in [
        ("spherical", metric(&aux)),
        ("via cartesian", metric_via_cartesian(&aux)),
    ] {
        compare(
            &format!("{stem}, M {route}, l <= {l_max}"),
            &got,
            &reference,
            n,
        );
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): water's metric in cc-pVDZ-JKFIT against PySCF"
)]
fn water_in_cc_pvdz_jkfit_matches_pyscf() {
    check("h2o_cc-pvdz-jkfit", "h2o.xyz", "cc-pvdz-jkfit", 3);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): Fe and water's metric in def2-universal-JKFIT against PySCF"
)]
fn iron_and_water_in_def2_universal_jkfit_matches_pyscf() {
    check(
        "feh2o_def2-universal-jkfit",
        "feh2o.xyz",
        "def2-universal-jkfit",
        6,
    );
}

/// The triangle carries the same bits on one thread as on eight: a shell
/// pair's block depends on nothing another task computes.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): the metric on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let aux = aux_basis("feh2o.xyz", "def2-universal-jkfit");
    assert!(same_bits_on_one_and_eight_threads(|| metric(&aux)));
}
