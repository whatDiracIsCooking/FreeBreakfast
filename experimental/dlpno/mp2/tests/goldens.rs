//! The goldens end to end (#5522): every molecule of `molecules.json` loads,
//! each array's shape is its header's, the host overlap from
//! `fb-integrals-host` equals the golden S (which proves `common.py`'s AO
//! order and normalization map, every later golden's route), and the
//! orbitals are S-orthonormal.
//!
//! The bars: S at 1e-12 absolute (rounding: both are the same integrals,
//! the elements at most 1); `Cᵀ S C = 1` at 1e-10 (C carries the SCF's
//! stopping error, S its rounding, and n up to 202 terms of each sum).

use fb_dlpno_mp2::linalg::{matmul, unpack_lower};
use fb_dlpno_mp2::molecules;
use fb_integrals_host::s_overlap::overlap;

const S_BAR: f64 = 1e-12;
const ORTHONORMAL_BAR: f64 = 1e-10;

fn max_abs_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn the_table_is_the_milestone_set() {
    let names = molecules::names().unwrap();
    let expected = [
        "h2o",
        "h2o_dimer",
        "h2o_dimer_30",
        "h2o_dimer_60",
        "butane",
        "octane",
    ];
    assert_eq!(names, expected);
    let octane = molecules::load("octane").unwrap();
    assert_eq!(octane.molecule.natoms(), 26);
    assert_eq!(
        (octane.basis_name.as_str(), octane.aux_basis_name.as_str()),
        ("cc-pVDZ", "cc-pVDZ-JKFIT")
    );
}

#[test]
fn every_golden_has_its_headers_shapes() {
    for test in molecules::all().unwrap() {
        let header = molecules::read_json(&format!("molecules/{}/golden.json", test.name)).unwrap();
        for key in ["s", "c", "mo_energy"] {
            let want: Vec<usize> = header["shapes"][key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
                .collect();
            let got = molecules::read_reference(&format!("molecules/{}/{key}", test.name)).unwrap();
            assert_eq!(got.shape, want, "{}/{key}", test.name);
        }
        let golden = test.golden().unwrap();
        let basis = test.basis().unwrap();
        let aux = test.aux_basis().unwrap();
        assert_eq!(golden.nao, basis.nao_sphe() as usize, "{}", test.name);
        assert_eq!(golden.naux, aux.nao_sphe() as usize, "{}", test.name);
        assert_eq!(
            golden.nmo, golden.nao,
            "{}: cc-pVDZ is not linearly dependent",
            test.name
        );
        let electrons = usize::try_from(test.molecule.electron_count()).unwrap();
        assert_eq!(2 * golden.n_occupied, electrons, "{}", test.name);
        assert!(
            golden.mo_energy.windows(2).all(|w| w[0] <= w[1]),
            "{}",
            test.name
        );
        let e_corr = golden.e_corr_df_mp2.unwrap();
        assert!(e_corr < 0.0, "{}", test.name);
        println!(
            "{:13} nao {:3} naux {:4} occ {:2} frozen {} E(RHF) {:.10} E_corr {:.10}",
            test.name,
            golden.nao,
            golden.naux,
            golden.n_occupied,
            golden.n_frozen,
            golden.e_rhf,
            e_corr
        );
    }
}

#[test]
fn host_overlap_is_the_golden_s() {
    for test in molecules::all().unwrap() {
        let golden = test.golden().unwrap();
        let n = golden.nao;
        let s = unpack_lower(n, &overlap(&test.basis().unwrap()));
        let error = max_abs_difference(&s, &golden.s);
        println!("{:13} n {n:3}  max |S - S_golden| {error:.2e}", test.name);
        assert!(error <= S_BAR, "{}: {error:e}", test.name);
    }
}

#[test]
fn orbitals_are_orthonormal_in_s() {
    for test in molecules::all().unwrap() {
        let golden = test.golden().unwrap();
        let (n, m) = (golden.nao, golden.nmo);
        let sc = matmul(&golden.s, (n, n), false, &golden.c, (n, m), false);
        let ctsc = matmul(&golden.c, (n, m), true, &sc, (n, m), false);
        let identity: Vec<f64> = (0..m * m)
            .map(|k| if k % (m + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let error = max_abs_difference(&ctsc, &identity);
        println!("{:13} n {m:3}  max |CᵀSC - 1| {error:.2e}", test.name);
        assert!(error <= ORTHONORMAL_BAR, "{}: {error:e}", test.name);
    }
}

#[test]
fn the_orbital_blocks_partition_c() {
    let golden = molecules::load("butane").unwrap().golden().unwrap();
    let n = golden.nao;
    assert_eq!(golden.n_frozen, 4);
    assert_eq!(golden.occupied().len(), n * golden.n_occupied);
    assert_eq!(golden.valence().len(), n * golden.n_valence());
    assert_eq!(golden.virtuals().len(), n * golden.n_virtual());
    assert_eq!(golden.valence()[0], golden.c[n * golden.n_frozen]);
    assert_eq!(golden.valence_energies().len(), golden.n_valence());
    assert_eq!(
        golden.virtual_energies()[0],
        golden.mo_energy[golden.n_occupied]
    );
}
