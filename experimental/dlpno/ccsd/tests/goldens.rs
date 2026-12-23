//! The DF-CCSD goldens (#5731): every one's shapes against its header and
//! `fb_dlpno_mp2`'s SCF golden, the DF-MP2 energies of the two generators
//! against each other, and the energy expression at the stored amplitudes.
//!
//! The last is the one that ties the three conventions together (the
//! orbitals' order and signs, the amplitudes' index order, the fitted
//! integrals): `E = Σ_ijab (t_ij^ab + t_i^a t_j^b) (2 (ia|jb) − (ib|ja))`
//! over integrals built here from `eri3` and the metric gives PySCF's
//! energy to **1e-9 Eh**: its solver stops at 1e-10 in the energy, and the
//! energy is linear in the amplitudes, whose residual (below 4e-9 at the
//! largest) enters through a contraction with integrals of at most 0.1.

use fb_dlpno_ccsd::goldens;
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::linalg::{cholesky_solve, matmul, unpack_lower};
use fb_dlpno_mp2::molecules::{self, TestMolecule};

const ENERGY_BAR: f64 = 1e-9;

/// Two DF-MP2 programs over the same C, ε and fitting set.
const MP2_BAR: f64 = 1e-9;

#[test]
fn every_golden_matches_its_header_and_the_scf_golden() {
    let mut with_amplitudes = Vec::new();
    for molecule in molecules::all().unwrap() {
        let scf = molecule.golden().unwrap();
        // `load` checks each array's shape against the header's.
        let golden = goldens::load(&molecule.name).unwrap();
        assert_eq!(golden.n_valence, scf.n_valence(), "{}", molecule.name);
        assert_eq!(golden.n_virtual, scf.n_virtual(), "{}", molecule.name);
        assert_eq!(golden.naux, scf.naux, "{}", molecule.name);
        let error = (golden.e_corr_mp2 - scf.e_corr_df_mp2.unwrap()).abs();
        assert!(error < MP2_BAR, "{}: MP2 off by {error:e}", molecule.name);
        // CCSD binds more than MP2 for every one of these.
        assert!(golden.e_corr < golden.e_corr_mp2, "{}", molecule.name);
        if golden.amplitudes.is_some() {
            with_amplitudes.push(molecule.name);
        }
    }
    assert_eq!(with_amplitudes, ["h2o", "h2o_dimer"]);
}

/// `(ia|jb)` at `[ia, jb]`, `ia = i + n_occ a`, over the valence and virtual
/// canonical orbitals, fitted with the whole set.
fn ovov(molecule: &TestMolecule) -> Vec<f64> {
    let golden = molecule.golden().unwrap();
    let aux = molecule.aux_basis().unwrap();
    let eri = Eri3::new(&molecule.basis().unwrap(), &aux).dense();
    let (nao, naux) = (golden.nao, golden.naux);
    let (o, v) = (golden.n_valence(), golden.n_virtual());
    // (ia|K), one K at a time.
    let mut ov = Vec::with_capacity(o * v * naux);
    for block in eri.chunks_exact(nao * nao) {
        let half = matmul(golden.valence(), (nao, o), true, block, (nao, nao), false);
        ov.extend(matmul(
            &half,
            (o, nao),
            false,
            golden.virtuals(),
            (nao, v),
            false,
        ));
    }
    let metric = unpack_lower(naux, &fb_integrals_host::df_metric::metric(&aux));
    let ov_t: Vec<f64> = (0..o * v)
        .flat_map(|ia| (0..naux).map(move |k| (ia, k)))
        .map(|(ia, k)| ov[ia + o * v * k])
        .collect();
    let x = cholesky_solve(&metric, naux, &ov_t, o * v).unwrap();
    matmul(&ov, (o * v, naux), false, &x, (naux, o * v), false)
}

fn the_amplitudes_give_the_energy(name: &str) {
    let molecule = molecules::load(name).unwrap();
    let golden = goldens::load(name).unwrap();
    let amplitudes = golden.amplitudes.unwrap();
    let g = ovov(&molecule);
    let (o, v) = (golden.n_valence, golden.n_virtual);
    let (t1, t2) = (&amplitudes.t1, &amplitudes.t2);
    let (mut energy, mut asymmetry) = (0.0, 0.0_f64);
    for b in 0..v {
        for a in 0..v {
            for j in 0..o {
                for i in 0..o {
                    let t = t2[i + o * (j + o * (a + v * b))];
                    asymmetry = asymmetry.max((t - t2[j + o * (i + o * (b + v * a))]).abs());
                    let direct = g[i + o * a + o * v * (j + o * b)];
                    let exchange = g[i + o * b + o * v * (j + o * a)];
                    energy += (t + t1[i + o * a] * t1[j + o * b]) * (2.0 * direct - exchange);
                }
            }
        }
    }
    let error = (energy - golden.e_corr).abs();
    println!("{name}: E {energy:.12}, |Δ| {error:.2e}, bar {ENERGY_BAR:.0e}");
    assert!(error < ENERGY_BAR, "{name}: |Δ| {error:e}");
    assert!(
        asymmetry < 1e-14,
        "{name}: t2 pair symmetry {asymmetry:e}, stored to rounding"
    );
}

#[test]
fn water_amplitudes_give_the_energy() {
    the_amplitudes_give_the_energy("h2o");
}

#[test]
fn water_dimer_amplitudes_give_the_energy() {
    the_amplitudes_give_the_energy("h2o_dimer");
}
