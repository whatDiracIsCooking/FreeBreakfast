//! The combined pass against `fb-integrals-host`'s three, which are held
//! to PySCF: S and T to `1e-13 max |.|` (another route to the same
//! integrals), V bit for bit (the same arithmetic).

use std::path::PathBuf;

use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::potential_en;
use fb_one_electron_combined::{one_electron, point_charges};

/// The bar on S and T, relative to the matrix's largest element.
const BAR: f64 = 1e-13;

/// One molecule of `rust/tests/data/` in one basis.
fn check(xyz: &str, basis_name: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../rust/tests/data")
        .join(xyz);
    let molecule = fb_io_xyz::read_xyz(&path, 0, 1).expect("the XYZ file reads");
    let basis = fb_io_basis::resolve_basis(basis_name)
        .expect("a carried basis")
        .primitive_normalized()
        .place(&molecule)
        .expect("the basis covers the molecule");
    let charges = point_charges(&molecule);
    let [s, t, v] = one_electron(&basis, &charges);
    for (name, got, want) in [("S", &s, overlap(&basis)), ("T", &t, kinetic(&basis))] {
        let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!("{xyz}, {basis_name}, {name}: {:e} of max", worst / scale);
        assert!(worst <= BAR * scale, "{xyz}, {basis_name}: {name} is off");
    }
    let want = potential_en(&basis, &charges);
    assert!(
        v.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
        "{xyz}, {basis_name}: V is not the host's bit for bit"
    );
}

#[test]
fn water_sto_3g() {
    check("h2o.xyz", "sto-3g");
}

#[test]
fn water_cc_pvdz() {
    check("h2o.xyz", "cc-pvdz");
}

#[test]
fn co_cc_pvtz() {
    check("co.xyz", "cc-pvtz");
}

#[test]
fn gly5_cc_pvdz() {
    check("gly5.xyz", "cc-pvdz");
}
