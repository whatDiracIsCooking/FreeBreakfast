//! The geometry's own term (#5764) at the goldens: `explicit_gradient` along
//! seeded unit directions in the 3N coordinates, against four-point
//! differences of the frozen energy at displaced geometries with
//! `(C_core, C_val, F_ao)` held.
//!
//! The bar is [`BAR`], and the residual is at [`TOLERANCE`]. At fixed C a
//! displacement leaves C non-orthonormal, which contaminates the 1s PAOs
//! (`notes/frozen.md`, "Differencing it"), so that step is [`HELD_STEP`].
//! The same bar is met a second way at a step a thousand times longer,
//! [`FOLLOWED_STEP`]: C follows the atoms as `C (Cᵀ S(x) C)^{-1/2}`, and
//! its derivative, `dC = −½ C Cᵀ dS C`, joins through `C̄`.
//!
//! The atoms' sum is zero, [`SUM_RULE_BAR`]: the dipoles alone do not move
//! with the molecule, and the Boys condition does not see their origin.

use fb_basis::molecule::Molecule;
use fb_dlpno_mp2::linalg::{inverse_sqrt, matmul};
use fb_dlpno_mp2::molecules::{self, TestMolecule};
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::explicit::explicit_gradient;
use fb_dlpno_mp2_gradient::frozen::{Frozen, Integrals, OrbitalInputs, ao_fock, frozen_energy};
use fb_dlpno_mp2_gradient::orbitals::{FrozenAdjoint, frozen_adjoint};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Hartree per bohr.
const BAR: f64 = 1e-7;
/// Bohr, along a unit direction in the 3N coordinates.
const HELD_STEP: f64 = 1e-6;
const FOLLOWED_STEP: f64 = 1e-3;
const SUM_RULE_BAR: f64 = 1e-9;
/// The residual's largest element, hartree.
const TOLERANCE: f64 = 1e-13;
const DIRECTIONS: usize = 2;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// A molecule's frozen choices, and its golden's orbitals and AO Fock
/// matrix, which stay where the reference has them.
struct Case {
    molecule: TestMolecule,
    frozen: Frozen,
    n_core: usize,
    c_occ: Vec<f64>,
    f_ao: Vec<f64>,
}

impl Case {
    fn new(name: &str, thresholds: &Thresholds) -> Case {
        let molecule = molecules::load(name).unwrap();
        let golden = molecule.golden().unwrap();
        Case {
            frozen: Frozen::capture(&molecule, thresholds).unwrap(),
            n_core: golden.nao * golden.n_frozen,
            c_occ: golden.occupied().to_vec(),
            f_ao: ao_fock(&golden),
            molecule,
        }
    }

    /// The integrals with the atoms moved by `t v`.
    fn integrals(&self, v: &[f64], t: f64) -> Integrals {
        let at = &self.molecule.molecule;
        let mut atoms = at.atoms().to_vec();
        for (atom, v) in atoms.iter_mut().zip(v.as_chunks::<3>().0) {
            atom.position.x += t * v[0];
            atom.position.y += t * v[1];
            atom.position.z += t * v[2];
        }
        let moved = TestMolecule {
            molecule: Molecule::new(atoms, at.charge(), at.multiplicity()),
            ..self.molecule.clone()
        };
        let (basis, aux) = (moved.basis().unwrap(), moved.aux_basis().unwrap());
        Integrals::new(basis, aux, self.frozen.origin)
    }

    fn orbitals<'a>(&'a self, c_occ: &'a [f64]) -> OrbitalInputs<'a> {
        let (c_core, c_val) = c_occ.split_at(self.n_core);
        OrbitalInputs {
            c_core,
            c_val,
            f_ao: &self.f_ao,
        }
    }

    /// The frozen energy with the atoms moved by `t v`: C held, or, when it
    /// `follows`, `C (Cᵀ S(x) C)^{-1/2}`.
    fn energy(&self, v: &[f64], t: f64, follows: bool) -> f64 {
        let integrals = self.integrals(v, t);
        let nao = self.frozen.nao();
        let n = self.c_occ.len() / nao;
        let c = if follows {
            let sc = matmul(
                &integrals.overlap,
                (nao, nao),
                false,
                &self.c_occ,
                (nao, n),
                false,
            );
            let gram = matmul(&self.c_occ, (nao, n), true, &sc, (nao, n), false);
            let root = inverse_sqrt(&gram, n).unwrap();
            matmul(&self.c_occ, (nao, n), false, &root, (n, n), false)
        } else {
            self.c_occ.clone()
        };
        frozen_energy(&self.frozen, &integrals, &self.orbitals(&c), TOLERANCE).unwrap()
    }

    /// `(4 D(h) − D(2h)) / 3`, D the energy's central difference along `v`.
    fn difference(&self, v: &[f64], h: f64, follows: bool) -> f64 {
        let central =
            |h: f64| (self.energy(v, h, follows) - self.energy(v, -h, follows)) / (2.0 * h);
        (4.0 * central(h) - central(2.0 * h)) / 3.0
    }

    /// `⟨C̄, dC⟩` per coordinate for `dC = −½ C Cᵀ dS C`: `⟨W, dS⟩`,
    /// `W = −½ C (C̄ᵀ C) Cᵀ`.
    fn followed(&self, at: &Integrals, adjoint: &FrozenAdjoint) -> Vec<f64> {
        let (nao, c) = (self.frozen.nao(), &self.c_occ);
        let n = c.len() / nao;
        let c_bar = [adjoint.c_core.as_slice(), &adjoint.c_val].concat();
        let a = matmul(&c_bar, (nao, n), true, c, (nao, n), false);
        let ca = matmul(c, (nao, n), false, &a, (n, n), false);
        let mut w = matmul(&ca, (nao, n), false, c, (nao, n), true);
        w.iter_mut().for_each(|x| *x *= -0.5);
        overlap_gradient(&at.basis, &w)
    }
}

fn explicit_is_the_difference(name: &str, thresholds: &Thresholds) {
    let case = Case::new(name, thresholds);
    let coordinates = 3 * case.molecule.molecule.natoms() as usize;
    let at = case.integrals(&vec![0.0; coordinates], 0.0);
    let orbitals = case.orbitals(&case.c_occ);
    let pass = frozen_adjoint(
        &case.frozen,
        &at,
        &orbitals,
        TOLERANCE,
        PnoResponse::Relaxed,
    )
    .unwrap();
    let explicit = explicit_gradient(&at, case.frozen.origin, &pass.adjoint);
    let total = explicit.total();
    let followed = case.followed(&at, &pass.adjoint);

    let mut rng = XorShiftRng::seed_from_u64(5764);
    let mut worst = [0.0_f64; 2];
    for _ in 0..DIRECTIONS {
        let v = unit(
            (0..coordinates)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect(),
        );
        let held = case.difference(&v, HELD_STEP, false) - dot(&total, &v);
        let follows =
            case.difference(&v, FOLLOWED_STEP, true) - dot(&total, &v) - dot(&followed, &v);
        worst = [worst[0].max(held.abs()), worst[1].max(follows.abs())];
    }
    let sum_rule = (0..3).fold(0.0_f64, |m, k| {
        m.max(total.iter().skip(k).step_by(3).sum::<f64>().abs())
    });
    let norms = explicit
        .terms()
        .map(|(what, term)| format!("{what} {:.2e}", dot(term, term).sqrt()));
    println!(
        "{name}: C held {:.1e}, C following {:.1e}, sum rule {sum_rule:.1e} Eh/bohr; norms: {}",
        worst[0],
        worst[1],
        norms.join(", ")
    );
    assert!(worst[0] <= BAR, "{name}, C held: {:e}", worst[0]);
    assert!(worst[1] <= BAR, "{name}, C following: {:e}", worst[1]);
    assert!(sum_rule <= SUM_RULE_BAR, "{name}: {sum_rule:e}");
}

#[test]
fn h2o_at_zero_thresholds() {
    explicit_is_the_difference("h2o", &Thresholds::zero());
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    explicit_is_the_difference("h2o_dimer", &Thresholds::zero());
}

#[test]
fn h2o_at_the_defaults() {
    explicit_is_the_difference("h2o", &Thresholds::default());
}

#[test]
fn h2o_dimer_at_the_defaults() {
    explicit_is_the_difference("h2o_dimer", &Thresholds::default());
}

#[test]
fn butane_at_the_defaults() {
    explicit_is_the_difference("butane", &Thresholds::default());
}
