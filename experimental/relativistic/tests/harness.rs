//! The reference harness end to end (#5447): S, T and V of every molecule
//! of `molecules.json` from `fb-integrals-host`, in cc-pVDZ contracted and
//! uncontracted, against PySCF's `int1e_ovlp`, `int1e_kin` and `int1e_nuc`
//! carried to the tree by `reference/common.py` (`reference/molecules.py`
//! writes them). Agreement proves the AO order and normalization map every
//! later module's reference goes through.
//!
//! The bar is 1e-10 of each matrix's largest element: the rounding of the
//! Hermite recursions at the uncontracted sets' tightest exponents.

use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, Contraction};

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
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        for contraction in Contraction::ALL {
            let basis = test.basis(contraction).unwrap();
            let n = basis.nao_sphe() as usize;
            let charges = point_charges(&test.molecule);
            for (label, packed) in [
                ("s", overlap(&basis)),
                ("t", kinetic(&basis)),
                ("v", potential_en(&basis, &charges)),
            ] {
                let file = format!("harness/{}_{}_{label}", test.name, contraction.label());
                let want = molecules::read_reference(&file).unwrap();
                assert_eq!(want.shape, [n, n], "{file}");
                let error = relative_error(&unpack_lower(n, &packed), &want.data);
                println!("{file:40} n {n:3}  {error:.2e}");
                assert!(error <= BAR, "{file}: {error:e} of the largest element");
                if error > worst.0 {
                    worst = (error, file);
                }
            }
        }
    }
    println!("largest: {:.2e} ({})", worst.0, worst.1);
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
    ];
    assert_eq!(names, expected);
    let br = molecules::load("br").unwrap();
    assert_eq!((br.molecule.natoms(), br.molecule.multiplicity()), (1, 2));
}
