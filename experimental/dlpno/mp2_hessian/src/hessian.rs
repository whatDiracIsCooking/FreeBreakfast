//! The whole Hessian and the harmonic frequencies (#6118).
//!
//! - [`hessian`]: the DLPNO-MP2 correlation Hessian of a molecule at its
//!   thresholds, `3N` directions of [`hessian_vector`]; [`Hessian::at`] the
//!   same of a reference at hand.
//! - [`frequencies`]: the wavenumbers of a molecule's total Hessian, the
//!   DF-RHF one of `fb_host_scf::rhf_hessian` plus a correlation energy's.
//! - [`harmonic`]: those of any Cartesian Hessian, the translations and the
//!   rotations projected out.
//!
//! `notes/hessian.md` is the account.

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::Frozen;
use fb_dlpno_mp2_gradient::gradient::{Z_TOLERANCE, scf};
use fb_host_scf::cphf;
use fb_host_scf::rhf_hessian::rhf_hessian;

use crate::hessian_vector::{HessianReference, hessian_vector};
use crate::pno::{add, dot, symmetrized};

/// The share of the second moment `Σ m_A |r_A|²` at or below which a
/// rotation's remainder, after the earlier rigid motions, is the one about
/// a linear molecule's axis and is dropped (`fb_recipes::harmonic`'s).
const LINEAR: f64 = 1e-8;

/// A nuclear Hessian built a column, one direction, at a time: `∂²E/∂x∂y`
/// at `x + 3N y`, y the direction's coordinate, hartree/bohr².
#[derive(Clone, Debug)]
pub struct Hessian {
    /// `H e_y` a column, as they came.
    pub columns: Vec<f64>,
    /// `(H + Hᵀ) / 2` of the columns: the Hessian.
    pub matrix: Vec<f64>,
    /// `max |H − Hᵀ|` of the columns. The form is not symmetric term by
    /// term, so this is a check on all of them.
    pub asymmetry: f64,
}

impl Hessian {
    /// The Hessian whose `n` columns are these.
    #[debug_requires(eq!(columns.len(), n * n), "columns is n × n")]
    pub(crate) fn new(columns: Vec<f64>, n: usize) -> Hessian {
        let matrix = symmetrized(&columns, n);
        let half = columns
            .iter()
            .zip(&matrix)
            .fold(0.0_f64, |m, (h, s)| m.max((h - s).abs()));
        Hessian {
            columns,
            matrix,
            asymmetry: 2.0 * half,
        }
    }

    /// The Hessian of the frozen `E_iterated + ΔE_PNO` at `reference`'s
    /// geometry and choices: [`hessian_vector`] along each coordinate, one
    /// after another, each on the whole pool.
    ///
    /// # Errors
    ///
    /// As [`hessian_vector`].
    pub fn at(reference: &HessianReference<'_>) -> Result<Hessian> {
        let n = reference.coordinates();
        let mut columns = Vec::with_capacity(n * n);
        let mut v = vec![0.0; n];
        for y in 0..n {
            v[y] = 1.0;
            columns.extend(hessian_vector(reference, &v)?.total);
            v[y] = 0.0;
        }
        Ok(Hessian::new(columns, n))
    }
}

/// The Hessian of `molecule`'s DLPNO-MP2 correlation energy at `thresholds`,
/// `ΔE_DIP` left out: [`Hessian::at`] the choices `Frozen::capture` makes
/// here and its own SCF.
///
/// # Errors
///
/// As `Frozen::capture`, [`HessianReference::new`] and [`hessian_vector`].
pub fn hessian(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<Hessian> {
    let frozen = Frozen::capture(molecule, thresholds)?;
    Hessian::at(&HessianReference::new(
        molecule,
        &frozen,
        &frozen.reference,
    )?)
}

/// The harmonic wavenumbers of `molecule`, cm⁻¹, ascending, an imaginary one
/// negative: [`harmonic`] of the DF-RHF Hessian at the converged `reference`
/// plus `correlation`, a correlation energy's, `3N × 3N` in hartree/bohr².
///
/// # Errors
///
/// `rhf_hessian`'s: the SCF is not a minimum, or a coordinate's
/// coupled-perturbed equations did not converge. A set that is not carried,
/// or [`harmonic`]'s.
#[debug_requires(
    eq!(correlation.len(), (3 * molecule.molecule.natoms() as usize).pow(2)),
    "correlation is 3N × 3N"
)]
pub fn frequencies(
    molecule: &TestMolecule,
    reference: &Golden,
    correlation: &[f64],
) -> Result<Vec<f64>> {
    let mut total = rhf_hessian(
        &molecule.molecule,
        &molecule.basis()?,
        &molecule.aux_basis()?,
        &scf(molecule, reference)?,
        None,
        &cphf::Options {
            tolerance: Z_TOLERANCE,
            ..cphf::Options::default()
        },
    )?
    .total;
    add(&mut total, 1.0, correlation);
    harmonic(&molecule.molecule, &total)
}

/// The harmonic wavenumbers of the `3N × 3N` Cartesian `hessian`,
/// hartree/bohr², at `molecule`'s geometry and [`Molecule::masses`]: in
/// cm⁻¹, ascending, an imaginary one negative. The symmetric part of
/// `hessian` is taken.
///
/// They are the eigenvalues of `Bᵀ M^(−½) H M^(−½) B`, B an orthonormal
/// basis of what is left of the mass-weighted coordinates once the
/// translations and the infinitesimal rotations about the centre of mass
/// are taken out: `3N − 6` of them, `3N − 5` for a linear molecule, none for
/// an atom. Away from a stationary point H does not vanish on the
/// rotations, and what it holds there is dropped with them.
///
/// # Errors
///
/// An eigendecomposition does not converge.
#[debug_requires(
    eq!(hessian.len(), (3 * molecule.natoms() as usize).pow(2)),
    "hessian is 3N × 3N"
)]
#[debug_requires(
    molecule.masses().iter().all(|&m| m > 0.0),
    "every atom has a mass, none a ghost"
)]
pub fn harmonic(molecule: &Molecule, hessian: &[f64]) -> Result<Vec<f64>> {
    let n = 3 * molecule.natoms() as usize;
    let masses = molecule.masses();
    let root = |x: usize| masses[x / 3].sqrt();
    let mut weighted = symmetrized(hessian, n);
    for (at, h) in weighted.iter_mut().enumerate() {
        *h /= root(at % n) * root(at / n);
    }

    // Q Qᵀ has eigenvalue 0 on the complement, first, and 1 on Q's span.
    let rigid = rigid_basis(molecule);
    let k = rigid.len() / n.max(1);
    let (_, vectors) = eigh(&matmul(&rigid, (n, k), false, &rigid, (n, k), true), n)?;
    let m = n - k;
    let b = &vectors[..n * m];
    let hb = matmul(&weighted, (n, n), false, b, (n, m), false);
    let (values, _) = eigh(&matmul(b, (n, m), true, &hb, (n, m), false), m)?;
    Ok(values
        .iter()
        .map(|value| {
            let omega = (value.abs() / ELECTRON_MASSES_PER_DALTON).sqrt();
            (omega * WAVENUMBERS_PER_HARTREE).copysign(*value)
        })
        .collect())
}

/// An orthonormal basis of the rigid motions in mass-weighted coordinates,
/// `3N` numbers a column: the three translations `√m_A e_k`, then each
/// rotation `√m_A (e_k × r_A)` about the centre of mass whose remainder
/// after the earlier columns is above [`LINEAR`] of the second moment.
fn rigid_basis(molecule: &Molecule) -> Vec<f64> {
    let masses = molecule.masses();
    let positions: Vec<[f64; 3]> = molecule
        .positions()
        .iter()
        .map(|p| [p.x, p.y, p.z])
        .collect();
    let total: f64 = masses.iter().sum();
    let centre = [0, 1, 2].map(|k| {
        let moment: f64 = masses.iter().zip(&positions).map(|(m, p)| m * p[k]).sum();
        moment / total
    });
    let motion = |of: &dyn Fn([f64; 3]) -> [f64; 3]| -> Vec<f64> {
        masses
            .iter()
            .zip(&positions)
            .flat_map(|(m, p)| {
                of([0, 1, 2].map(|k| p[k] - centre[k])).map(|displacement| m.sqrt() * displacement)
            })
            .collect()
    };
    let moment = dot(&motion(&|r| r), &motion(&|r| r));
    let motions = [
        motion(&|_| [1.0, 0.0, 0.0]),
        motion(&|_| [0.0, 1.0, 0.0]),
        motion(&|_| [0.0, 0.0, 1.0]),
        motion(&|r| [0.0, -r[2], r[1]]),
        motion(&|r| [r[2], 0.0, -r[0]]),
        motion(&|r| [-r[1], r[0], 0.0]),
    ];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for (index, mut column) in motions.into_iter().enumerate() {
        // Twice, for orthogonality.
        for _ in 0..2 {
            for kept in &basis {
                let along = dot(kept, &column);
                add(&mut column, -along, kept);
            }
        }
        let norm2 = dot(&column, &column);
        if index >= 3 && norm2 <= LINEAR * moment {
            continue;
        }
        column.iter_mut().for_each(|x| *x /= norm2.sqrt());
        basis.push(column);
    }
    basis.concat()
}
