//! The SCF the tests take from `experimental/host_scf` (#5787).

use fb_host_scf::rhf::{Options, Scf};
use fb_relativistic::molecules::{Contraction, TestMolecule};

/// The fitting set. Not cc-pVDZ-JKFIT: it has no g shell, and misses the
/// exchange of Br's 3d shell by 0.67 hartree (#5792).
const AUX_BASIS: &str = "def2-universal-JKFIT";

/// The closed-shell DF-RHF of `test` in its contracted basis over the core
/// Hamiltonian `core` (`nao × nao`), at `fb-host-scf`'s defaults.
pub fn rhf(test: &TestMolecule, core: &[f64]) -> Scf {
    let basis = test.basis(Contraction::Contracted).unwrap();
    let aux = fb_io::basis::resolve_aux_basis(AUX_BASIS)
        .unwrap()
        .primitive_normalized()
        .place(&test.molecule)
        .unwrap();
    fb_host_scf::rhf::rhf(
        &test.molecule,
        &basis,
        &aux,
        core,
        None,
        &Options::default(),
    )
    .unwrap()
}
