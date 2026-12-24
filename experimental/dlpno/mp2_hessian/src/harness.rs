//! The canonical Hessian goldens, and the converged points and stencils
//! every later check takes (#6093).
//!
//! - [`canonical_hessian`]: the Rust half of `reference/hessian.py`, the
//!   nuclear Hessian of PySCF's canonical frozen-core DF-MP2 correlation
//!   energy, what the DLPNO Hessian is at zero thresholds.
//! - [`direction`], [`moved`], [`stencil`]: a seeded direction, a molecule
//!   along it, and the four-point derivative along it of anything a
//!   molecule gives; [`difference`] is the same of four values at hand.
//! - [`Point`]: the converged SCF of any geometry with the integrals and
//!   the stages of one [`Frozen`], forwards and backwards, each a function
//!   smooth along a stencil and run only when asked for.
//! - [`gradient_difference`]: the derivative of
//!   [`frozen_gradient`] along a direction, the milestone's reference for
//!   `H v` at any threshold.
//!
//! `notes/harness.md` is the account.

use std::path::{Path, PathBuf};

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_dlpno_mp2::linalg::{inverse_sqrt, matmul};
use fb_dlpno_mp2_gradient::frozen::{
    self, Frozen, Integrals, OrbitalInputs, OrbitalStage, PairInputs, PairStage, ao_fock,
};
use fb_dlpno_mp2_gradient::gradient::{RESIDUAL_TOLERANCE, frozen_gradient};
use fb_dlpno_mp2_gradient::harness::central_difference;
use fb_dlpno_mp2_gradient::orbitals::{FrozenAdjoint, orbitals_adjoint};
use fb_dlpno_mp2_gradient::pairs::{PairsAdjoint, PnoResponse, pairs_adjoint};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

pub use fb_dlpno_mp2::molecules::{Golden, TestMolecule, load};
pub use fb_dlpno_mp2_gradient::harness::OFFSETS;

/// The stencil's step, bohr. The differenced Hessian of h2o_dimer at the
/// default thresholds is symmetric to 3.6e-7 hartree/bohr² at 5e-3, 8.6e-9
/// at 2e-3 and 5.4e-10 at 1e-3; butane's asymmetry grows below it.
pub const STEP: f64 = 1e-3;

/// One molecule's canonical correlation Hessian, hartree/bohr².
#[derive(Clone, Debug)]
pub struct CanonicalHessian {
    /// The Richardson difference's two steps, bohr.
    pub steps: [f64; 2],
    /// `max |H − Hᵀ|`: the matrix is as differenced, not symmetrized.
    pub asymmetry: f64,
    /// The largest element of either index summed over the atoms.
    pub sum_rule: f64,
    /// `∂²E_corr/∂x∂y` at `x + 3N y`, y the differenced coordinate.
    pub hessian: Vec<f64>,
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// The canonical correlation Hessian of `name` (h2o or h2o_dimer).
///
/// # Errors
///
/// The file cannot be read or parsed, lacks a field, or is not `3N × 3N`.
pub fn canonical_hessian(name: &str) -> Result<CanonicalHessian> {
    let path = reference_dir().join("hessian").join(format!("{name}.json"));
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let file: Value =
        serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))?;
    let bad = |what: &str| Error::config(format!("hessian/{name}.json: {what}"));
    let numbers = |value: &Value| -> Option<Vec<f64>> {
        value.as_array()?.iter().map(Value::as_f64).collect()
    };
    let rows: Vec<Vec<f64>> = file["hessian"]
        .as_array()
        .and_then(|rows| rows.iter().map(numbers).collect())
        .ok_or_else(|| bad("no hessian"))?;
    let n = 3 * load(name)?.molecule.natoms() as usize;
    if rows.len() != n || rows.iter().any(|row| row.len() != n) {
        return Err(bad("hessian is not 3N × 3N"));
    }
    let number = |key: &str| file[key].as_f64().ok_or_else(|| bad(key));
    Ok(CanonicalHessian {
        steps: numbers(&file["steps"])
            .and_then(|steps| steps.try_into().ok())
            .ok_or_else(|| bad("steps are not two"))?,
        asymmetry: number("asymmetry")?,
        sum_rule: number("sum_rule")?,
        hessian: (0..n * n).map(|at| rows[at % n][at / n]).collect(),
    })
}

/// A seeded unit vector in `molecule`'s `3N` coordinates, at `3 A + k`.
#[must_use]
pub fn direction(molecule: &TestMolecule, seed: u64) -> Vec<f64> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut v: Vec<f64> = (0..3 * molecule.molecule.natoms())
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// `molecule` at `x + h v`, h in bohr. Its name says so, so that no golden
/// of the unmoved geometry is read for it.
#[must_use]
#[debug_requires(eq!(v.len(), 3 * molecule.molecule.natoms() as usize), "v is 3N numbers")]
pub fn moved(molecule: &TestMolecule, v: &[f64], h: f64) -> TestMolecule {
    let at = &molecule.molecule;
    let atoms = at
        .atoms()
        .iter()
        .zip(v.as_chunks::<3>().0)
        .map(|(atom, v)| Atom {
            position: Double3 {
                x: atom.position.x + h * v[0],
                y: atom.position.y + h * v[1],
                z: atom.position.z + h * v[2],
            },
            element: atom.element,
        })
        .collect();
    TestMolecule {
        name: format!("{} moved by {h}", molecule.name),
        molecule: Molecule::new(atoms, at.charge(), at.multiplicity()),
        ..molecule.clone()
    }
}

/// The derivative at 0, element by element, from the values at [`OFFSETS`]
/// `× h`: [`central_difference`]'s, in error by `h⁴/30` of the fifth
/// derivative.
#[must_use]
#[debug_requires(
    values.iter().all(|f| f.len() == values[0].len()),
    "the four values have one length"
)]
pub fn difference(values: &[Vec<f64>; 4], h: f64) -> Vec<f64> {
    (0..values[0].len())
        .map(|at| central_difference(values.each_ref().map(|f| f[at]), h))
        .collect()
}

/// The derivative along `v` of `f` at `molecule`: [`difference`] of `f` at
/// the four [`moved`] geometries, one after another.
///
/// # Errors
///
/// `f`'s.
pub fn stencil(
    molecule: &TestMolecule,
    v: &[f64],
    h: f64,
    f: impl Fn(&TestMolecule) -> Result<Vec<f64>>,
) -> Result<Vec<f64>> {
    let at = |offset: i32| f(&moved(molecule, v, f64::from(offset) * h));
    let [a, b, c, d] = OFFSETS;
    Ok(difference(&[at(a)?, at(b)?, at(c)?, at(d)?], h))
}

/// One geometry at one set of frozen choices, its SCF converged: what every
/// check that relies on stationarity is taken at.
///
/// **Smooth along a stencil.** The core and the valence orbitals are the
/// SCF's, each block turned within itself onto the frozen reference's
/// ([`Point::c_core`]), so nothing here jumps with an SCF's order, signs or
/// near-degenerate mixes, and every stage's result may be differenced
/// element by element: the LMOs keep the reference's order, signs and
/// maximum by `frozen::orbital_stage`'s start. The exceptions are the bases
/// *within* a pair's spaces, eigenvectors chosen anew at each point: compare
/// there only what the frame drops out of (`../README.md`, "The frames").
#[derive(Clone, Debug)]
pub struct Point<'a> {
    /// The choices held, captured at the reference geometry.
    pub frozen: &'a Frozen,
    /// The molecule at this geometry.
    pub molecule: TestMolecule,
    /// Its converged DF-RHF, canonical orbitals.
    pub scf: Golden,
    /// The core orbitals, `nao × n_core`: with C the SCF's, `C A (AᵀA)^{-½}`,
    /// `A = Cᵀ S C_ref`. Along a direction this is the frame of the orbitals'
    /// tangent, `U^v = −½ Cᵀ S^v C` within the block.
    pub c_core: Vec<f64>,
    /// The valence orbitals, `nao × n`, likewise.
    pub c_val: Vec<f64>,
    /// The AO Fock matrix.
    pub f_ao: Vec<f64>,
    /// The integrals, the dipoles about the frozen origin.
    pub integrals: Integrals,
}

impl<'a> Point<'a> {
    /// The point at `molecule`'s geometry, its SCF run here
    /// ([`TestMolecule::computed`]).
    ///
    /// # Errors
    ///
    /// The SCF's, a set that is not carried, or a block of orbitals that has
    /// lost a direction of the reference's.
    pub fn new(molecule: &TestMolecule, frozen: &'a Frozen) -> Result<Point<'a>> {
        Point::at(molecule, frozen, molecule.computed()?)
    }

    /// The point `frozen` was captured at, `molecule` the one it was
    /// captured from: the capture's own SCF, none run.
    ///
    /// # Errors
    ///
    /// As [`Point::new`], but the SCF's.
    pub fn reference(molecule: &TestMolecule, frozen: &'a Frozen) -> Result<Point<'a>> {
        Point::at(molecule, frozen, frozen.reference.clone())
    }

    /// The point at `molecule`'s geometry with `scf`, converged there.
    #[debug_requires(eq!(scf.c.len(), frozen.reference.c.len()), "scf is over the frozen AOs")]
    fn at(molecule: &TestMolecule, frozen: &'a Frozen, scf: Golden) -> Result<Point<'a>> {
        let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, frozen.origin);
        let core = frozen.nao() * scf.n_frozen;
        let (reference_core, reference_val) = frozen.reference.occupied().split_at(core);
        let (c_core, c_val) = scf.occupied().split_at(core);
        let carry = |c: &[f64], onto: &[f64]| carried(&integrals.overlap, frozen.nao(), c, onto);
        Ok(Point {
            frozen,
            molecule: molecule.clone(),
            c_core: carry(c_core, reference_core)?,
            c_val: carry(c_val, reference_val)?,
            f_ao: ao_fock(&scf),
            scf,
            integrals,
        })
    }

    /// The orbital stage's arguments beside the integrals.
    #[must_use]
    pub fn orbitals(&self) -> OrbitalInputs<'_> {
        OrbitalInputs {
            c_core: &self.c_core,
            c_val: &self.c_val,
            f_ao: &self.f_ao,
        }
    }

    /// `frozen::orbital_stage` here.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn orbital_stage(&self) -> Result<OrbitalStage> {
        frozen::orbital_stage(self.frozen, &self.integrals, &self.orbitals())
    }

    /// `frozen::pair_stage` of `inputs`, this point's or perturbed ones, the
    /// residual at [`RESIDUAL_TOLERANCE`], 1e-13.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn pair_stage(&self, inputs: &PairInputs) -> Result<PairStage> {
        frozen::pair_stage(self.frozen, inputs, RESIDUAL_TOLERANCE)
    }

    /// The pair stage backwards: `pairs::pairs_adjoint` of `stage`, which is
    /// [`Point::pair_stage`]'s of `inputs`, the PNO response on.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn pairs_adjoint(&self, inputs: &PairInputs, stage: &PairStage) -> Result<PairsAdjoint> {
        pairs_adjoint(self.frozen, inputs, stage, PnoResponse::Relaxed)
    }

    /// The orbital stage backwards: `orbitals::orbitals_adjoint` of `stage`,
    /// [`Point::orbital_stage`]'s, from the adjoints of its result,
    /// [`Point::pairs_adjoint`]'s or any others.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn orbitals_adjoint(
        &self,
        stage: &OrbitalStage,
        pairs: PairsAdjoint,
    ) -> Result<FrozenAdjoint> {
        orbitals_adjoint(
            self.frozen,
            &self.integrals,
            &self.orbitals(),
            stage,
            pairs.fit,
            pairs.paos,
            &pairs.fock,
        )
    }
}

/// The orthonormal basis of `c`'s span nearest to `onto`, `nao × n` both:
/// `C A (AᵀA)^{-½}`, `A = Cᵀ S C_onto`.
fn carried(overlap: &[f64], nao: usize, c: &[f64], onto: &[f64]) -> Result<Vec<f64>> {
    let n = c.len() / nao;
    let s_onto = matmul(overlap, (nao, nao), false, onto, (nao, n), false);
    let a = matmul(c, (nao, n), true, &s_onto, (nao, n), false);
    let gram = matmul(&a, (n, n), true, &a, (n, n), false);
    let u = matmul(&a, (n, n), false, &inverse_sqrt(&gram, n)?, (n, n), false);
    Ok(matmul(c, (nao, n), false, &u, (n, n), false))
}

/// `H v` by difference: the derivative along `v` of the frozen energy's
/// analytic gradient, `3N` numbers in hartree/bohr², at `point`'s choices
/// and each displaced geometry's own converged SCF.
///
/// # Errors
///
/// An SCF's, or [`frozen_gradient`]'s.
pub fn gradient_difference(point: &Point<'_>, v: &[f64], h: f64) -> Result<Vec<f64>> {
    stencil(&point.molecule, v, h, |molecule| {
        let scf = molecule.computed()?;
        Ok(frozen_gradient(molecule, point.frozen, &scf, PnoResponse::Relaxed)?.total)
    })
}
