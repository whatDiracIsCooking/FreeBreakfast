//! Relaxed geometries and harmonic frequencies in solvent (#6404): Newton
//! steps with [`total_hessian`], and the wavenumbers of a Hessian with the
//! rigid motions projected out or left in.
//!
//! The Lebedev directions stay in the laboratory, so a solvated energy
//! depends a little on the molecule's orientation. [`relax`] leaves the
//! orientation alone: it projects the rigid motions out of the gradient and
//! the step, and its end keeps the energy's torque, [`torque`]. There the
//! three rotations of [`frequencies`] without the projection are no zeros,
//! and the README's `stationary` has what they are.
//!
//! **The kept set is each iterate's own**, not the first's. A surface point
//! comes or goes where its weight times its switching function is 1e-16, so
//! the energy and the gradient are continuous across it to rounding, and the
//! step just goes on; [`Relaxed::steps`] says how many points each had.
//!
//! [`total_hessian`]: crate::total_hessian

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_host_scf::cphf;
use fb_host_scf::linalg::eigh;
use fb_host_scf::rhf::{self, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_host_scf::rhf_hessian::rhf_hessian;
use fb_integrals_host::df_hessian::symmetrize;

use crate::cds::cross;
use crate::energy::{Pcm, dot};
use crate::matrices::Method;
use crate::scf::{solvated_gradient, solvated_rhf};
use crate::surface::Options;
use crate::total_hessian;

/// The largest component of the projected gradient at a relaxed point,
/// hartree/bohr. A hundredth of what a geometry needs: a rotation's
/// curvature is of the order of the gradient left, and 1e-7 of it is 1 cm⁻¹
/// on a hydrogen.
const CONVERGED: f64 = 1e-9;

/// The orbital response's residual: at `cphf`'s own 1e-8 it makes 0.2 cm⁻¹ of
/// a rotation of water in vacuum that should have none.
const RESPONSE: f64 = 1e-10;

/// The Newton steps at most.
const STEPS: usize = 20;

/// The largest component of one step, bohr.
const LONGEST: f64 = 0.2;

/// The share of the second moment under which a rotation's remainder is
/// dropped, a linear molecule's about its axis: `fb_recipes::harmonic`'s.
const LINEAR: f64 = 1e-8;

/// The solvent of a [`Model`]: [`Pcm::new`]'s arguments.
#[derive(Clone, Debug)]
pub struct Cavity {
    /// The method.
    pub method: Method,
    /// The dielectric constant.
    pub epsilon: f64,
    /// The surface.
    pub options: Options,
}

/// A closed-shell DF-RHF at any geometry: the sets by name, and the solvent,
/// none for the vacuum.
#[derive(Clone, Debug)]
pub struct Model {
    /// The orbital set, as `fb_io::basis::resolve_basis` takes it.
    pub basis: String,
    /// The fitting set, as `fb_io::basis::resolve_aux_basis` takes it.
    pub aux: String,
    /// The solvent.
    pub cavity: Option<Cavity>,
}

/// A [`Model`] at one geometry.
#[derive(Clone, Debug)]
pub struct Evaluation {
    /// The total energy, hartree.
    pub energy: f64,
    /// Its nuclear gradient, hartree/bohr.
    pub gradient: Vec<f64>,
    /// Its nuclear Hessian, hartree/bohr², symmetrized.
    pub hessian: Vec<f64>,
    /// The surface's points, 0 in vacuum.
    pub points: usize,
}

impl Model {
    /// The energy and its first two derivatives at `molecule`, a fresh SCF's.
    ///
    /// # Errors
    ///
    /// A set or an element that is not carried, and the SCF's, the
    /// gradient's and the Hessian's.
    pub fn evaluate(&self, molecule: &Molecule) -> Result<Evaluation> {
        let basis = fb_io::basis::resolve_basis(&self.basis)?;
        let basis: BasisSet = basis.primitive_normalized().place(molecule)?;
        let aux = fb_io::basis::resolve_aux_basis(&self.aux)?;
        let aux: BasisSet = aux.primitive_normalized().place(molecule)?;
        let core = core_hamiltonian(&basis, molecule);
        let options = rhf::Options {
            tolerance: 1e-10,
            ..rhf::Options::default()
        };
        let response = cphf::Options {
            tolerance: RESPONSE,
            ..cphf::Options::default()
        };
        let (energy, gradient, hessian, points) = if let Some(cavity) = &self.cavity {
            let (method, epsilon) = (cavity.method, cavity.epsilon);
            let pcm = Pcm::new(molecule, &basis, method, epsilon, &cavity.options)?;
            let scf = solvated_rhf(molecule, &basis, &aux, &core, &pcm, &options)?;
            (
                scf.scf.energy,
                solvated_gradient(molecule, &basis, &aux, &pcm, &scf)?,
                total_hessian::hessian(molecule, &basis, &aux, &pcm, &scf, &response)?,
                pcm.surface.len(),
            )
        } else {
            let scf = rhf(molecule, &basis, &aux, &core, None, &options)?;
            (
                scf.energy,
                rhf_gradient(molecule, &basis, &aux, &scf, None),
                rhf_hessian(molecule, &basis, &aux, &scf, None, &response)?,
                0,
            )
        };
        let mut hessian = hessian.total;
        symmetrize(&mut hessian, gradient.total.len());
        Ok(Evaluation {
            energy,
            gradient: gradient.total,
            hessian,
            points,
        })
    }
}

/// One iterate of [`relax`].
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// The largest component of the projected gradient, hartree/bohr.
    pub gradient: f64,
    /// The surface's points.
    pub points: usize,
}

/// A relaxed geometry.
#[derive(Clone, Debug)]
pub struct Relaxed {
    /// The molecule there, its orientation the start's.
    pub molecule: Molecule,
    /// The model there.
    pub evaluation: Evaluation,
    /// The iterates, the last the relaxed one.
    pub steps: Vec<Step>,
}

/// The minimum of `model`'s energy by `molecule`: Newton steps with the full
/// Hessian at each, the rigid motions projected out of the gradient and the
/// step, until no component of that gradient is over 1e-9 hartree/bohr. A
/// step goes down along a direction of negative curvature, and is scaled to
/// 0.2 bohr a component.
///
/// # Errors
///
/// [`Model::evaluate`]'s, or no convergence in 20 steps.
pub fn relax(molecule: &Molecule, model: &Model) -> Result<Relaxed> {
    let mut molecule = molecule.clone();
    let mut steps = Vec::new();
    while steps.len() <= STEPS {
        let evaluation = model.evaluate(&molecule)?;
        let gradient = projected_gradient(&molecule, &evaluation.gradient);
        let largest = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        steps.push(Step {
            gradient: largest,
            points: evaluation.points,
        });
        if largest <= CONVERGED {
            return Ok(Relaxed {
                molecule,
                evaluation,
                steps,
            });
        }
        let step = newton(&molecule, &gradient, &evaluation.hessian)?;
        molecule = moved(&molecule, &step);
    }
    Err(Error::max_iterations_exceeded(format!(
        "no relaxed geometry in {STEPS} Newton steps: the projected gradient is {:e}",
        steps[STEPS].gradient
    )))
}

/// `gradient` without its components along `molecule`'s rigid motions, which
/// a relaxed geometry's is zero in, hartree/bohr.
#[debug_requires(eq!(gradient.len(), 3 * molecule.atoms().len()), "a gradient of the molecule")]
#[must_use]
pub fn projected_gradient(molecule: &Molecule, gradient: &[f64]) -> Vec<f64> {
    let mut out = gradient.to_vec();
    for motion in rigid(&positions(molecule), &vec![1.0; molecule.atoms().len()]) {
        remove(&mut out, &motion);
    }
    out
}

/// `Σ_A (R_A − R̄) × ∂E/∂R_A` about the atoms' centroid, hartree: the slope
/// of the energy in a turn about each axis, zero where the energy does not
/// depend on the orientation.
#[debug_requires(eq!(gradient.len(), 3 * molecule.atoms().len()), "a gradient of the molecule")]
#[must_use]
pub fn torque(molecule: &Molecule, gradient: &[f64]) -> [f64; 3] {
    let positions = positions(molecule);
    let middle = center(&positions, &vec![1.0; positions.len()]);
    let mut out = [0.0; 3];
    for (r, g) in positions.iter().zip(gradient.as_chunks::<3>().0) {
        let turn = cross([0, 1, 2].map(|k| r[k] - middle[k]), *g);
        out = [0, 1, 2].map(|k| out[k] + turn[k]);
    }
    out
}

/// A normal mode of [`frequencies`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    /// Its wavenumber, cm⁻¹, an imaginary one negative.
    pub wavenumber: f64,
    /// The share of it that is a translation of the molecule, 0 to 1.
    pub translation: f64,
    /// The share that is a rotation about the centre of mass.
    pub rotation: f64,
}

/// The harmonic modes of `hessian`, hartree/bohr², at `molecule`, whose atoms
/// have `masses` daltons, by ascending wavenumber. With `project` the rigid
/// motions are projected out and left off the list, `3 natoms − 6` modes,
/// one more for a linear molecule; without it, all `3 natoms`.
///
/// # Errors
///
/// The eigensolve's.
#[debug_requires(eq!(masses.len(), molecule.atoms().len()), "a mass for each atom")]
#[debug_requires(eq!(hessian.len(), 9 * masses.len() * masses.len()), "the molecule's Hessian")]
#[debug_requires(masses.iter().all(|m| *m > 0.0), "the masses are positive")]
pub fn frequencies(
    molecule: &Molecule,
    hessian: &[f64],
    masses: &[f64],
    project: bool,
) -> Result<Vec<Mode>> {
    let size = 3 * masses.len();
    let mut weighted = hessian.to_vec();
    for (i, h) in weighted.iter_mut().enumerate() {
        *h /= (masses[i / size / 3] * masses[i % size / 3]).sqrt();
    }
    let motions = rigid(&positions(molecule), masses);
    if project {
        project_out(&mut weighted, &motions);
    }
    let (values, vectors) = eigh(&weighted, size)?;
    let share = |v: &[f64], motions: &[Vec<f64>]| -> f64 {
        motions.iter().map(|q| dot(q, v).powi(2)).sum()
    };
    let modes = values.iter().zip(vectors.chunks_exact(size));
    let mut modes: Vec<Mode> = modes
        .map(|(value, v)| Mode {
            wavenumber: value.signum()
                * (value.abs() / ELECTRON_MASSES_PER_DALTON).sqrt()
                * WAVENUMBERS_PER_HARTREE,
            translation: share(v, &motions[..3]),
            rotation: share(v, &motions[3..]),
        })
        .collect();
    if project {
        // By rank, not by a bar: a mode of no curvature mixes with them.
        let rigid = |mode: &Mode| mode.translation + mode.rotation;
        modes.sort_by(|a, b| rigid(b).total_cmp(&rigid(a)));
        modes.drain(..motions.len());
        modes.sort_by(|a, b| a.wavenumber.total_cmp(&b.wavenumber));
    }
    Ok(modes)
}

/// `−Σ v (v · g)/|λ|` over the eigenvectors of the projected Hessian that
/// are no rigid motion, scaled down to [`LONGEST`].
fn newton(molecule: &Molecule, gradient: &[f64], hessian: &[f64]) -> Result<Vec<f64>> {
    let size = gradient.len();
    let motions = rigid(&positions(molecule), &vec![1.0; size / 3]);
    let mut hessian = hessian.to_vec();
    project_out(&mut hessian, &motions);
    let (values, vectors) = eigh(&hessian, size)?;
    let mut step = vec![0.0; size];
    for (value, v) in values.iter().zip(vectors.chunks_exact(size)) {
        if motions.iter().map(|q| dot(q, v).powi(2)).sum::<f64>() < 0.5 {
            let along = -dot(v, gradient) / value.abs();
            step.iter_mut().zip(v).for_each(|(s, v)| *s += along * v);
        }
    }
    let largest = step.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
    if largest > LONGEST {
        step.iter_mut().for_each(|s| *s *= LONGEST / largest);
    }
    Ok(step)
}

/// The rigid motions of atoms of `masses` at `positions`, orthonormal in the
/// coordinates `√m r`: three translations, then the rotations about the
/// centre of mass, two for a linear molecule.
fn rigid(positions: &[[f64; 3]], masses: &[f64]) -> Vec<Vec<f64>> {
    let middle = center(positions, masses);
    let arms: Vec<[f64; 3]> = positions
        .iter()
        .map(|r| [0, 1, 2].map(|k| r[k] - middle[k]))
        .collect();
    let axis = |k: usize| [0, 1, 2].map(|l| f64::from(u8::from(k == l)));
    let motion = |of: &dyn Fn(&[f64; 3]) -> [f64; 3]| -> Vec<f64> {
        let atoms = arms.iter().zip(masses);
        atoms
            .flat_map(|(r, m)| of(r).map(|x| m.sqrt() * x))
            .collect()
    };
    let second: f64 = arms.iter().zip(masses).map(|(r, m)| m * dot(r, r)).sum();
    let mut out: Vec<Vec<f64>> = Vec::new();
    for k in 0..6 {
        let mut v = if k < 3 {
            motion(&|_| axis(k))
        } else {
            motion(&|r| cross(axis(k - 3), *r))
        };
        // Twice, for orthogonality to rounding.
        for q in out.iter().chain(&out) {
            remove(&mut v, q);
        }
        let square = dot(&v, &v);
        if k < 3 || square > LINEAR * second {
            v.iter_mut().for_each(|x| *x /= square.sqrt());
            out.push(v);
        }
    }
    out
}

/// `v` without its component along the unit vector `q`.
fn remove(v: &mut [f64], q: &[f64]) {
    let along = dot(v, q);
    v.iter_mut().zip(q).for_each(|(v, q)| *v -= along * q);
}

/// `P h P`, `P` the projector off the orthonormal `motions`.
fn project_out(h: &mut [f64], motions: &[Vec<f64>]) {
    let size = motions[0].len();
    // The rows, and by h's symmetry the rows of the transpose.
    for _ in 0..2 {
        for row in h.chunks_exact_mut(size) {
            motions.iter().for_each(|q| remove(row, q));
        }
        for i in 0..size {
            for j in 0..i {
                h.swap(i * size + j, j * size + i);
            }
        }
    }
}

fn center(positions: &[[f64; 3]], masses: &[f64]) -> [f64; 3] {
    let total: f64 = masses.iter().sum();
    let atoms = || positions.iter().zip(masses);
    [0, 1, 2].map(|k| atoms().map(|(r, m)| m * r[k]).sum::<f64>() / total)
}

fn positions(molecule: &Molecule) -> Vec<[f64; 3]> {
    let atoms = molecule.positions().into_iter();
    atoms.map(|r| [r.x, r.y, r.z]).collect()
}

/// `molecule` with each coordinate `3 A + k` moved by `step`'s.
fn moved(molecule: &Molecule, step: &[f64]) -> Molecule {
    let atoms = molecule.atoms().iter().zip(step.as_chunks::<3>().0);
    let atoms = atoms.map(|(atom, step)| Atom {
        position: Double3 {
            x: atom.position.x + step[0],
            y: atom.position.y + step[1],
            z: atom.position.z + step[2],
        },
        element: atom.element,
    });
    Molecule::new(atoms.collect(), molecule.charge(), molecule.multiplicity())
}
