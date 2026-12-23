//! The reference harness end to end (#5447, #5635): S, T and V of every
//! case of `molecules.json`, each set's molecules (`names_in`) in it
//! contracted and uncontracted, from `fb-integrals-host` against PySCF's
//! `int1e_ovlp`, `int1e_kin` and `int1e_nuc` carried to the tree by
//! `reference/common.py` (`reference/molecules.py` writes them). Agreement
//! proves the AO order and normalization map every later module's
//! reference goes through: cc-pVDZ's eight molecules (#5447), and HBr, HI
//! and I in x2c-SVPall (#5635), whose I s exponents reach 2.0e6.
//!
//! The bar is 1e-10 of each matrix's largest element: the rounding of the
//! Hermite recursions at the sets' tightest exponents, times the
//! contraction norms.

use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName, Contraction};
use fb_relativistic::{pvp, pvp_gradient};

const BAR: f64 = 1e-10;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

#[test]
fn one_electron_matrices_match_pyscf() {
    for set in BasisName::ALL {
        let mut worst = (0.0_f64, String::new());
        for name in molecules::names_in(set).unwrap() {
            let test = molecules::load(&name).unwrap();
            for contraction in Contraction::ALL {
                let basis = test.basis_in(set, contraction).unwrap();
                let n = basis.nao_sphe() as usize;
                let charges = point_charges(&test.molecule);
                for (label, packed) in [
                    ("s", overlap(&basis)),
                    ("t", kinetic(&basis)),
                    ("v", potential_en(&basis, &charges)),
                ] {
                    let file = format!("harness/{}_{label}", test.case(set, contraction));
                    let want = molecules::read_reference(&file).unwrap();
                    assert_eq!(want.shape, [n, n], "{file}");
                    let error = relative_error(&unpack_lower(n, &packed), &want.data);
                    println!("{file:48} n {n:3}  {error:.2e}");
                    assert!(error <= BAR, "{file}: {error:e} of the largest element");
                    if error > worst.0 {
                        worst = (error, file);
                    }
                }
            }
        }
        println!("{}: largest {:.2e} ({})", set.label(), worst.0, worst.1);
    }
}

#[test]
fn basis_in_cc_pvdz_is_basis() {
    let test = molecules::load("hbr").unwrap();
    for contraction in Contraction::ALL {
        let a = test.basis(contraction).unwrap();
        let b = test.basis_in(BasisName::CcPvdz, contraction).unwrap();
        assert_eq!(a.nao_sphe(), b.nao_sphe());
        assert_eq!(overlap(&a), overlap(&b));
        assert_eq!(
            test.case(BasisName::CcPvdz, contraction),
            format!("hbr_{}", contraction.label())
        );
    }
    assert_eq!(
        test.case(BasisName::X2cSvpAll, Contraction::Uncontracted),
        "hbr_x2c-svpall_uncontracted"
    );
    // cc-pVDZ stops at Kr: I is placed in x2c-SVPall only.
    assert!(
        molecules::load("hi")
            .unwrap()
            .basis(Contraction::Contracted)
            .is_err()
    );
}

/// The heavy set's highest l on I (d) is within what `pvp` and
/// `pvp_gradient` were checked to, so every later module may place I in
/// it; 6th-row elements, with f shells, stay out of the round.
#[test]
fn x2c_svpall_on_iodine_is_within_the_pvp_momenta() {
    let test = molecules::load("i").unwrap();
    for contraction in Contraction::ALL {
        let basis = test.basis_in(BasisName::X2cSvpAll, contraction).unwrap();
        let l_max = basis
            .shells()
            .iter()
            .map(|s| s.angular_momentum() as usize)
            .max()
            .unwrap();
        println!("I {}: l_max {l_max}", contraction.label());
        assert_eq!(l_max, 2, "x2c-SVPall's I reaches d");
        assert!(
            l_max <= pvp::MAX_MOMENTUM,
            "pvp::MAX_MOMENTUM {}",
            pvp::MAX_MOMENTUM
        );
        assert!(
            l_max <= pvp_gradient::MAX_MOMENTUM,
            "pvp_gradient::MAX_MOMENTUM {}",
            pvp_gradient::MAX_MOMENTUM
        );
    }
}

#[test]
fn constants_carry_pyscf_light_speed() {
    let c = molecules::light_speed().unwrap();
    assert!((c - 137.036).abs() < 1e-3, "c = {c}");
}

#[test]
fn the_table_is_the_milestone_set() {
    let names = molecules::names().unwrap();
    let expected = [
        "water",
        "h2s",
        "hbr",
        "formaldehyde",
        "thioformaldehyde",
        "o",
        "s",
        "br",
        "hi",
        "i",
    ];
    assert_eq!(names, expected);
    assert_eq!(
        molecules::names_in(BasisName::CcPvdz).unwrap(),
        expected[..8]
    );
    assert_eq!(
        molecules::names_in(BasisName::X2cSvpAll).unwrap(),
        ["hbr", "hi", "i"]
    );
    for (atom, multiplicity) in [("br", 2), ("i", 2)] {
        let atom = molecules::load(atom).unwrap();
        assert_eq!(
            (atom.molecule.natoms(), atom.molecule.multiplicity()),
            (1, multiplicity)
        );
    }
    let hi = molecules::load("hi").unwrap();
    assert_eq!((hi.molecule.natoms(), hi.molecule.multiplicity()), (2, 1));
}
