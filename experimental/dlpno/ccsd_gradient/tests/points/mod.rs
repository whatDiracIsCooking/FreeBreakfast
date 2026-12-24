//! The points every converged check of the milestone runs at (#6199): a
//! molecule, its frozen choices, and the forward pass there.
//!
//! - [`Point::dimer`]: h2o_dimer at the defaults, 27 strong pairs, 9 weak;
//! - [`Point::dimer_classes`]: h2o_dimer at `t_cut_pairs` = 1e-3 with the
//!   cutoffs tied to it, 20 strong, 7 weak, 9 dropped;
//! - [`Point::butane`]: butane at the defaults, 82 strong, 9 weak;
//! - [`Point::new`]: any other molecule and thresholds.
//!
//! The orbitals are an SCF's converged to [`SCF_TOLERANCE`]
//! ([`Evaluation`]), at the reference and at a displaced geometry alike: a
//! difference of the frozen energy is over its step, so the 1e-9 the
//! pipeline's own SCF stops at is not enough.

#![allow(dead_code)] // Each test file uses its own part.

use fb_basis::molecule::atom::Atom;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_core::types::Double3;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::frozen::{
    Frozen, OrbitalStage, PairStage, SOLVER, frozen_energy, orbital_stage, pair_stage,
};
use fb_dlpno_mp2::linalg::unpack_lower;
use fb_dlpno_mp2::molecules::{self, Golden, TestMolecule};
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs, ao_fock};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;

/// The largest element of the SCF's residual.
pub const SCF_TOLERANCE: f64 = 1e-12;

/// The frozen energy's arguments at one geometry.
pub struct Evaluation {
    pub integrals: Integrals,
    /// The SCF: C, ε and S.
    pub scf: Golden,
    /// `S C ε Cᵀ S`.
    pub f_ao: Vec<f64>,
}

impl Evaluation {
    /// `molecule`'s own SCF and integrals, the dipoles about `frozen`'s
    /// origin.
    pub fn new(frozen: &Frozen, molecule: &TestMolecule) -> Evaluation {
        let scf = scf(molecule, frozen.mp2.reference.n_frozen);
        Evaluation {
            integrals: Integrals::new(
                molecule.basis().unwrap(),
                molecule.aux_basis().unwrap(),
                frozen.mp2.origin,
            ),
            f_ao: ao_fock(&scf),
            scf,
        }
    }

    pub fn orbitals(&self) -> OrbitalInputs<'_> {
        OrbitalInputs {
            c_core: &self.scf.c[..self.scf.nao * self.scf.n_frozen],
            c_val: self.scf.valence(),
            f_ao: &self.f_ao,
        }
    }
}

/// A reference point: the forward pass up to the pair stage's inputs.
pub struct Point {
    pub molecule: TestMolecule,
    pub thresholds: CcsdThresholds,
    pub frozen: Frozen,
    pub at: Evaluation,
    pub stage: OrbitalStage,
}

impl Point {
    pub fn new(name: &str, thresholds: CcsdThresholds) -> Point {
        let molecule = molecules::load(name).unwrap();
        let frozen = Frozen::capture(&molecule, &thresholds).unwrap();
        let at = Evaluation::new(&frozen, &molecule);
        let stage = orbital_stage(&frozen, &at.integrals, &at.orbitals()).unwrap();
        Point {
            molecule,
            thresholds,
            frozen,
            at,
            stage,
        }
    }

    pub fn dimer() -> Point {
        Point::new("h2o_dimer", CcsdThresholds::default())
    }

    pub fn dimer_classes() -> Point {
        Point::new("h2o_dimer", CcsdThresholds::with_pairs(1e-3))
    }

    pub fn butane() -> Point {
        Point::new("butane", CcsdThresholds::default())
    }

    /// The pair stage at the point, its amplitudes to [`SOLVER`]: 10 s on
    /// butane.
    pub fn pairs(&self) -> PairStage {
        pair_stage(
            &self.frozen,
            &self.stage.mp2.inputs,
            &self.stage.like,
            &SOLVER,
        )
        .unwrap()
    }

    /// The molecule moved by `step` times `direction`, x, y, z of each atom
    /// in turn, bohr.
    pub fn moved(&self, direction: &[f64], step: f64) -> TestMolecule {
        let from = &self.molecule.molecule;
        assert_eq!(direction.len(), 3 * from.atoms().len());
        let atoms = from
            .atoms()
            .iter()
            .zip(direction.chunks_exact(3))
            .map(|(atom, d)| {
                let r = atom.position;
                Atom {
                    position: Double3 {
                        x: r.x + step * d[0],
                        y: r.y + step * d[1],
                        z: r.z + step * d[2],
                    },
                    ..*atom
                }
            })
            .collect();
        TestMolecule {
            molecule: Molecule::new(atoms, from.charge(), from.multiplicity()),
            ..self.molecule.clone()
        }
    }

    /// The frozen energy at the displaced geometry's own SCF, hartree.
    pub fn energy_at(&self, molecule: &TestMolecule) -> f64 {
        let at = Evaluation::new(&self.frozen, molecule);
        frozen_energy(&self.frozen, &at.integrals, &at.orbitals(), &SOLVER).unwrap()
    }
}

/// `TestMolecule::computed`'s DF-RHF, to [`SCF_TOLERANCE`]. The signs are as
/// they come: the frozen energy does not read them.
pub fn scf(molecule: &TestMolecule, n_frozen: usize) -> Golden {
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    let core = core_hamiltonian(&basis, &molecule.molecule);
    let options = Options {
        tolerance: SCF_TOLERANCE,
        ..Options::default()
    };
    let scf = rhf(&molecule.molecule, &basis, &aux, &core, None, &options).unwrap();
    let nao = basis.nao_sphe() as usize;
    Golden {
        nao,
        nmo: scf.nmo(),
        naux: aux.nao_sphe() as usize,
        n_frozen,
        n_occupied: scf.occupied,
        e_rhf: scf.energy,
        e_nuc: nuclear_repulsion_energy(&molecule.molecule),
        e_corr_df_mp2: None,
        s: unpack_lower(nao, &overlap(&basis)),
        c: scf.c,
        mo_energy: scf.orbital_energies,
    }
}
