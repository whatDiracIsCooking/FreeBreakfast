//! The reference harness end to end (#5657): S, T and V of every molecule
//! of `molecules.json` from `fb-integrals-host` in cc-pVDZ, against PySCF's
//! `int1e_ovlp`, `int1e_kin` and `int1e_nuc`, and the metric `(P|Q)` in
//! cc-pVDZ-JKFIT against `int2c2e`, each carried to the tree by
//! `reference/common.py` (`reference/harness.py` writes them). Agreement
//! proves the AO order and normalization map every later module's
//! reference goes through, on the orbital set and on the fitting set.
//!
//! The bar is 1e-12 of each matrix's largest element, the bar
//! `fb-integrals-host`'s own tests hold: rounding of closed-form
//! recurrences.

use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::molecules;
use fb_integrals_host::df_metric::metric;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};

const BAR: f64 = 1e-12;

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
fn one_electron_matrices_and_the_metric_match_pyscf() {
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let aux = test.aux().unwrap();
        let n = basis.nao_sphe() as usize;
        let naux = aux.nao_sphe() as usize;
        let charges = point_charges(&test.molecule);
        for (label, size, packed) in [
            ("s", n, overlap(&basis)),
            ("t", n, kinetic(&basis)),
            ("v", n, potential_en(&basis, &charges)),
            ("metric", naux, metric(&aux)),
        ] {
            let file = format!("harness/{}_{label}", test.name);
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [size, size], "{file}");
            let error = relative_error(&unpack_lower(size, &packed), &want.data);
            println!("{file:28} n {size:4}  {error:.2e}");
            assert!(error <= BAR, "{file}: {error:e} of the largest element");
            if error > worst.0 {
                worst = (error, file);
            }
        }
    }
    println!("largest: {:.2e} ({})", worst.0, worst.1);
}

#[test]
fn the_table_is_the_milestone_set() {
    let names = molecules::names().unwrap();
    assert_eq!(names, ["water", "formaldehyde", "h2s"]);
    for test in molecules::all().unwrap() {
        assert_eq!(test.basis_name, "cc-pVDZ");
        assert_eq!(test.aux_name, "cc-pVDZ-JKFIT");
        assert_eq!(test.molecule.multiplicity(), 1, "{}", test.name);
    }
    let open: Vec<(String, i32)> = molecules::open_shell()
        .unwrap()
        .into_iter()
        .map(|test| (test.name, test.molecule.multiplicity()))
        .collect();
    assert_eq!(
        open,
        [("methylene".to_owned(), 3), ("hydroxyl".to_owned(), 2)]
    );
    let water = molecules::load("water").unwrap();
    let sizes = (
        water.molecule.natoms(),
        water.basis().unwrap().nao_sphe(),
        water.aux().unwrap().nao_sphe(),
    );
    assert_eq!(sizes, (3, 24, 116));
    assert!(molecules::load("hbr").is_err());
}
