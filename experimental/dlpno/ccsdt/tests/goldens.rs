//! The DF-CCSDT goldens (#6234): every one's shapes against its header and
//! the molecule's SCF golden, its CCSD energy against `fb_dlpno_ccsd`'s
//! golden where there is one, propane's own SCF golden, and `h2o`'s
//! amplitudes: the energy they give and T3's symmetries.
//!
//! The energy ties the conventions together (the orbitals' order and signs,
//! the amplitudes' index order, the fitted integrals). The triples enter it
//! only through T1 and T2, so it is the CCSD expression, ccsd's oracle's,
//! over integrals built here from `eri3` and the metric: PySCF's energy to
//! **1e-9 Eh**, its solver's own stop being 1e-10.

use fb_dlpno_ccsd::dense::{self, Integrals};
use fb_dlpno_ccsdt::goldens::{self, n_triples, triple_index};

const ENERGY_BAR: f64 = 1e-9;

const OVERLAP_BAR: f64 = 1e-12;

/// T3's identities, exact in the solver: rounding of its last update.
const SYMMETRY_BAR: f64 = 1e-10;

#[test]
fn every_golden_matches_its_header_the_scf_golden_and_ccsds() {
    let mut with_amplitudes = Vec::new();
    for name in goldens::NAMES {
        let scf = goldens::molecule(name).unwrap().golden().unwrap();
        // `load` checks each array's shape against the header's.
        let golden = goldens::load(name).unwrap();
        assert_eq!(golden.n_valence, scf.n_valence(), "{name}");
        assert_eq!(golden.n_virtual, scf.n_virtual(), "{name}");
        assert_eq!(golden.naux, scf.naux, "{name}");
        if name == "propane" {
            // No golden of ccsd's: CCSD binds more than its own DF-MP2.
            assert!(golden.e_corr_ccsd < scf.e_corr_df_mp2.unwrap(), "{name}");
        } else {
            let ccsd = fb_dlpno_ccsd::goldens::load(name).unwrap();
            let error = (golden.e_corr_ccsd - ccsd.e_corr).abs();
            println!("{name}: E(CCSD) |Δ| {error:.2e}, bar {ENERGY_BAR:.0e}");
            assert!(error < ENERGY_BAR, "{name}: CCSD off by {error:e}");
        }
        // The triples bind, and (T) has most of them.
        let triples = golden.e_corr - golden.e_corr_ccsd;
        assert!(triples < 0.0 && golden.e_t < 0.0, "{name}");
        assert!((triples / golden.e_t - 1.0).abs() < 0.1, "{name}");
        if golden.amplitudes.is_some() {
            with_amplitudes.push(name);
        }
    }
    assert_eq!(with_amplitudes, ["h2o"]);
}

/// Propane's files are of one molecule: the overlap over `molecules.json`'s
/// geometry is the SCF golden's (`fb_dlpno_mp2`'s bar for its own).
#[test]
fn propane_is_this_crates_own() {
    let molecule = goldens::molecule("propane").unwrap();
    assert_eq!(molecule.dir, goldens::reference_dir());
    let scf = molecule.golden().unwrap();
    assert_eq!((scf.n_valence(), scf.n_virtual()), (10, 69));
    let packed = fb_integrals_host::s_overlap::overlap(&molecule.basis().unwrap());
    let s = fb_dlpno_mp2::linalg::unpack_lower(scf.nao, &packed);
    let error = s
        .iter()
        .zip(&scf.s)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    println!("propane: S max |Δ| {error:.2e}, bar {OVERLAP_BAR:.0e}");
    assert!(error < OVERLAP_BAR, "{error:e}");
}

#[test]
fn water_singles_and_doubles_give_the_energy() {
    let molecule = goldens::molecule("h2o").unwrap();
    let scf = molecule.golden().unwrap();
    let golden = goldens::load("h2o").unwrap();
    let (o, v) = (golden.n_valence, golden.n_virtual);
    let amplitudes = golden.amplitudes.unwrap();
    let diagonal = |e: &[f64]| -> Vec<f64> {
        let n = e.len();
        (0..n * n)
            .map(|at| if at % n == at / n { e[at / n] } else { 0.0 })
            .collect()
    };
    let integrals = Integrals::new(
        &molecule,
        scf.valence(),
        scf.virtuals(),
        &diagonal(scf.valence_energies()),
        &diagonal(scf.virtual_energies()),
    )
    .unwrap();
    let t = dense::Amplitudes::from_golden(o, v, &amplitudes.t1, &amplitudes.t2);
    let error = (dense::energy(&integrals, &t) - golden.e_corr).abs();
    println!("E(CCSDT) |Δ| {error:.2e}, bar {ENERGY_BAR:.0e}");
    assert!(error < ENERGY_BAR, "|Δ| {error:e}");
}

#[test]
fn water_triples_have_their_symmetries() {
    let golden = goldens::load("h2o").unwrap();
    let (o, v) = (golden.n_valence, golden.n_virtual);
    let t3 = golden.amplitudes.unwrap().t3;
    let n = n_triples(o);
    let (mut largest, mut symmetric, mut equal) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..o {
        for j in i..o {
            for k in j..o {
                let ijk = triple_index(o, [i, j, k]);
                let t = |a: usize, b: usize, c: usize| t3[ijk + n * (a + v * (b + v * c))];
                for c in 0..v {
                    for b in 0..v {
                        for a in 0..v {
                            let x = t(a, b, c);
                            largest = largest.max(x.abs());
                            let sum =
                                x + t(b, c, a) + t(c, a, b) + t(b, a, c) + t(a, c, b) + t(c, b, a);
                            symmetric = symmetric.max(sum.abs());
                            // Equal occupied orbitals swap with their virtuals.
                            if i == j {
                                equal = equal.max((x - t(b, a, c)).abs());
                            }
                            if j == k {
                                equal = equal.max((x - t(a, c, b)).abs());
                            }
                        }
                    }
                }
            }
        }
    }
    println!("largest {largest:.2e}, symmetric part {symmetric:.2e}, equal {equal:.2e}");
    assert!(largest > 1e-4, "not a zero array: {largest:e}");
    assert!(symmetric < SYMMETRY_BAR, "{symmetric:e}");
    assert!(equal < SYMMETRY_BAR, "{equal:e}");
}

#[test]
fn the_triples_are_numbered_with_k_fastest() {
    let o = 5;
    let mut next = 0;
    for i in 0..o {
        for j in i..o {
            for k in j..o {
                assert_eq!(triple_index(o, [i, j, k]), next);
                next += 1;
            }
        }
    }
    assert_eq!(next, n_triples(o));
}
