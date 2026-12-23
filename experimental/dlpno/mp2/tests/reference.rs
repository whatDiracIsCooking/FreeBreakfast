//! The SCF the pipeline starts from (#5789): `TestMolecule::computed`,
//! `fb-host-scf`'s DF-RHF, against the committed PySCF goldens on every
//! molecule of the table.
//!
//! **The bars** are `fb_host_scf::rhf`'s, at converged points: the energy
//! 1e-8 hartree, second order in either side's stopping residual, and the
//! density 1e-6 of its largest element, first order in it. The orbital
//! energies, first order too, are held to the density's bar (hartree). C
//! itself is not compared: the separated dimers' orbitals are degenerate
//! to the monomers' interaction, so only what an occupied or a degenerate
//! rotation leaves alone is.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{self, Golden};

const ENERGY_BAR: f64 = 1e-8;
const DENSITY_BAR: f64 = 1e-6;

/// `D = 2 C_occ C_occᵀ`.
fn density(g: &Golden) -> Vec<f64> {
    let shape = (g.nao, g.n_occupied);
    let mut d = matmul(g.occupied(), shape, false, g.occupied(), shape, true);
    d.iter_mut().for_each(|x| *x *= 2.0);
    d
}

fn max_abs_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn the_computed_reference_is_the_golden() {
    for test in molecules::all().unwrap() {
        let golden = test.golden().unwrap();
        let start = std::time::Instant::now();
        let computed = test.computed().unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let counts = |g: &Golden| (g.nao, g.nmo, g.naux, g.n_frozen, g.n_occupied);
        assert_eq!(counts(&computed), counts(&golden), "{}", test.name);
        let want = density(&golden);
        let largest = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let energy = (computed.e_rhf - golden.e_rhf).abs();
        let nuclear = (computed.e_nuc - golden.e_nuc).abs();
        let d = max_abs_difference(&density(&computed), &want) / largest;
        let eps = max_abs_difference(&computed.mo_energy, &golden.mo_energy);
        println!(
            "{:13} E(RHF) {:.10}  ΔE {energy:.1e}  ΔE_nuc {nuclear:.1e}  D {d:.1e}  \
             ε {eps:.1e}  {seconds:.2} s",
            test.name, computed.e_rhf
        );
        assert!(energy <= ENERGY_BAR, "{}: E {energy:e}", test.name);
        assert!(d <= DENSITY_BAR, "{}: D {d:e}", test.name);
        assert!(eps <= DENSITY_BAR, "{}: ε {eps:e}", test.name);
        assert_eq!(computed.e_corr_df_mp2, None, "{}", test.name);
    }
}
