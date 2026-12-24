//! Born-Oppenheimer dynamics on the solvated surface (#6399): velocity
//! Verlet on `scf`'s energy and gradient, or on the vacuum DF-RHF's. The
//! cavity is rebuilt at every geometry, its Lebedev directions fixed in the
//! laboratory, so points cross the switching regions and the drop threshold
//! as the atoms move and turn. Atomic units throughout.
//!
//! host_scf's `rhf` starts from the SAD density alone, so every step past
//! the first runs `restarted`, its loop from a density given.

use std::collections::{HashSet, VecDeque};

use contracts::debug_requires;
use faer::linalg::solvers::Solve;
use faer::{Mat, MatRef};
use fb_basis::molecule::atom::Atom;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_basis::{BasisSet, BasisStamp};
use fb_core::constants::ELECTRON_MASSES_PER_DALTON;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_host_scf::hook::Hook;
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::linalg::{eigh_generalized, inverse_sqrt, unpack_lower};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_integrals_host::s_overlap::overlap;

use crate::energy::{Pcm, dot, symmetric_charges};
use crate::matrices::Method;
use crate::scf::{Solvated, solvated_gradient};
use crate::surface::{self, Surface};

/// What the forces come from.
#[derive(Clone, Debug)]
pub struct Model {
    /// The orbital set, primitive-normalized.
    pub basis: BasisStamp,
    /// The fitting set, primitive-normalized.
    pub aux: BasisStamp,
    /// The solvent, or none.
    pub solvent: Option<Solvent>,
    /// The SCF's. What it leaves unconverged is a force no potential has, so
    /// `tolerance` bounds the energy's conservation.
    pub scf: Options,
}

/// A solvent and its cavity.
#[derive(Clone, Debug)]
pub struct Solvent {
    /// The method.
    pub method: Method,
    /// The dielectric constant.
    pub epsilon: f64,
    /// The cavity's discretization.
    pub cavity: surface::Options,
}

/// The surface points a step took out of the kept set, and those it brought
/// in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Crossings {
    /// Points kept before the step and not after it.
    pub dropped: usize,
    /// Points kept after the step and not before it.
    pub gained: usize,
}

/// A trajectory at its current step.
#[derive(Clone, Debug)]
pub struct Trajectory {
    model: Model,
    molecule: Molecule,
    velocities: Vec<f64>,
    point: Point,
}

/// The electrons at one geometry.
#[derive(Clone, Debug)]
struct Point {
    scf: Scf,
    gradient: Vec<f64>,
    surface: Option<Surface>,
}

impl Trajectory {
    /// `molecule` with the nuclei's `velocities`, `3 A + k`, its electrons
    /// converged from the SAD density.
    ///
    /// # Errors
    ///
    /// The placement's, the cavity's or the SCF's.
    #[debug_requires(eq!(velocities.len(), 3 * molecule.atoms().len()), "three velocities per atom")]
    #[debug_requires(model.scf.long_range.is_none(), "the SCF runs without a long-range exchange")]
    pub fn new(model: Model, molecule: Molecule, velocities: Vec<f64>) -> Result<Trajectory> {
        let point = Point::new(&model, &molecule, None)?;
        Ok(Trajectory {
            model,
            molecule,
            velocities,
            point,
        })
    }

    /// One step of velocity Verlet over the time `dt`, the SCF started from
    /// the last one's density. On an error the trajectory is unchanged.
    ///
    /// # Errors
    ///
    /// [`Trajectory::new`]'s.
    pub fn step(&mut self, dt: f64) -> Result<Crossings> {
        let masses = masses(&self.molecule);
        let kicked = |v: &[f64], gradient: &[f64]| -> Vec<f64> {
            let each = v.iter().zip(gradient).enumerate();
            each.map(|(i, (v, g))| v - 0.5 * dt * g / masses[i / 3])
                .collect()
        };
        let half = kicked(&self.velocities, &self.point.gradient);
        let atoms = self.molecule.atoms().iter().zip(half.chunks_exact(3));
        let atoms = atoms.map(|(atom, v)| Atom {
            position: Double3 {
                x: atom.position.x + dt * v[0],
                y: atom.position.y + dt * v[1],
                z: atom.position.z + dt * v[2],
            },
            element: atom.element,
        });
        let molecule = Molecule::new(
            atoms.collect(),
            self.molecule.charge(),
            self.molecule.multiplicity(),
        );
        let point = Point::new(&self.model, &molecule, Some(&self.point.scf.density))?;
        let crossings = match (&self.point.surface, &point.surface) {
            (Some(before), Some(after)) => crossings(before, after),
            _ => Crossings::default(),
        };
        self.velocities = kicked(&half, &point.gradient);
        self.molecule = molecule;
        self.point = point;
        Ok(crossings)
    }

    /// The nuclei now.
    #[must_use]
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }

    /// `dE/dR` now, `3 A + k`.
    #[must_use]
    pub fn gradient(&self) -> &[f64] {
        &self.point.gradient
    }

    /// The SCF now, its energy the potential's.
    #[must_use]
    pub fn scf(&self) -> &Scf {
        &self.point.scf
    }

    /// The kept surface points now, 0 in vacuum.
    #[must_use]
    pub fn points(&self) -> usize {
        self.point.surface.as_ref().map_or(0, Surface::len)
    }

    /// The nuclei's kinetic energy and the potential's, summed, hartree.
    #[must_use]
    pub fn energy(&self) -> f64 {
        let masses = masses(&self.molecule);
        let each = self.velocities.chunks_exact(3).zip(&masses);
        self.point.scf.energy + each.map(|(v, m)| 0.5 * m * dot(v, v)).sum::<f64>()
    }

    /// The nuclei's total linear momentum.
    #[must_use]
    pub fn linear_momentum(&self) -> [f64; 3] {
        let masses = masses(&self.molecule);
        let each = self.velocities.chunks_exact(3).zip(&masses);
        each.fold([0.0; 3], |p, (v, m)| [0, 1, 2].map(|k| p[k] + m * v[k]))
    }

    /// The nuclei's angular momentum about the origin, which is that about
    /// the centre of mass where the linear momentum is zero.
    #[must_use]
    pub fn angular_momentum(&self) -> [f64; 3] {
        let masses = masses(&self.molecule);
        let each = self.molecule.atoms().iter().zip(&masses);
        let each = each.zip(self.velocities.chunks_exact(3));
        each.fold([0.0; 3], |l, ((atom, m), v)| {
            let turn = cross(position(atom), [v[0], v[1], v[2]]);
            [0, 1, 2].map(|k| l[k] + m * turn[k])
        })
    }
}

/// The velocities `ω × (r_A − R)`, `R` the centre of mass: a rigid rotation
/// with no linear momentum.
#[must_use]
pub fn rotating(molecule: &Molecule, omega: [f64; 3]) -> Vec<f64> {
    let masses = masses(molecule);
    let total: f64 = masses.iter().sum();
    let atoms = || molecule.atoms().iter().map(position);
    let center = atoms().zip(&masses).fold([0.0; 3], |c, (r, m)| {
        [0, 1, 2].map(|k| c[k] + m * r[k] / total)
    });
    atoms()
        .flat_map(|r| cross(omega, [0, 1, 2].map(|k| r[k] - center[k])))
        .collect()
}

impl Point {
    fn new(model: &Model, molecule: &Molecule, start: Option<&[f64]>) -> Result<Point> {
        let (basis, aux) = (model.basis.place(molecule)?, model.aux.place(molecule)?);
        let core = core_hamiltonian(&basis, molecule);
        let pcm = model.solvent.as_ref().map(|solvent| {
            let Solvent {
                method,
                epsilon,
                cavity,
            } = solvent;
            Pcm::new(molecule, &basis, *method, *epsilon, cavity)
        });
        let pcm = pcm.transpose()?;
        let mut term = |d: &[f64]| match &pcm {
            Some(pcm) => pcm.term(d),
            None => (vec![0.0; d.len()], 0.0),
        };
        let options = &model.scf;
        let scf = match start {
            None => rhf(molecule, &basis, &aux, &core, Some(&mut term), options)?,
            Some(d) => restarted(molecule, &basis, &aux, &core, &mut term, d, options)?,
        };
        let Some(pcm) = pcm else {
            return Ok(Point {
                gradient: rhf_gradient(molecule, &basis, &aux, &scf, None).total,
                scf,
                surface: None,
            });
        };
        let v = pcm.potential(&scf.density);
        let charges = symmetric_charges(&pcm.solver, &v);
        let solvated = Solvated {
            solvation: 0.5 * dot(&charges, &v),
            charges,
            scf,
        };
        Ok(Point {
            gradient: solvated_gradient(molecule, &basis, &aux, &pcm, &solvated)?.total,
            scf: solvated.scf,
            surface: Some(pcm.surface),
        })
    }
}

/// host_scf's `rhf` from the symmetric density `start` in place of the SAD
/// one, `term` its hook: the same Fock matrix, energy, residual and DIIS.
/// `start` need not be idempotent, as a density of nearby nuclei is not. The
/// overlap keeps every direction, `rhf`'s floor being for bases larger than
/// this package runs.
///
/// # Errors
///
/// An overlap that is not positive definite, an eigensolve that fails, or a
/// residual over the tolerance after `options.max_iterations` builds.
#[debug_requires(eq!(start.len(), (basis.nao_sphe() as usize).pow(2)), "the density is nao × nao")]
#[debug_requires(options.long_range.is_none(), "a restart takes no long-range exchange")]
fn restarted(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    core: &[f64],
    term: &mut Hook<'_>,
    start: &[f64],
    options: &Options,
) -> Result<Scf> {
    let n = basis.nao_sphe() as usize;
    let occupied = usize::try_from(molecule.electron_count() / 2)
        .map_err(|_| Error::config("the molecule has no electrons"))?;
    let fit = Fit::new(basis, aux)?;
    let s = unpack_lower(n, &overlap(basis));
    let x = inverse_sqrt(&s, n)?;
    let nuclear = nuclear_repulsion_energy(molecule);
    let mut d = start.to_vec();
    let mut pairs = VecDeque::new();
    for iterations in 1..=options.max_iterations {
        let (j, k) = jk(&fit, &d);
        let (v, energy) = term(&d);
        let g: Vec<f64> = j
            .iter()
            .zip(&k)
            .map(|(j, k)| j - 0.5 * options.exchange * k)
            .collect();
        let energy = dot(&d, core) + 0.5 * dot(&d, &g) + energy + nuclear;
        let fock: Vec<f64> = (0..n * n).map(|i| core[i] + g[i] + v[i]).collect();
        let fds = view(&fock, n) * view(&d, n) * view(&s, n);
        let residual = view(&x, n) * (&fds - fds.transpose()) * view(&x, n);
        if residual.norm_max() < options.tolerance {
            let (orbital_energies, c) = eigh_generalized(&fock, &s, n)?;
            return Ok(Scf {
                energy,
                c,
                orbital_energies,
                density: d,
                fock,
                occupied,
                iterations,
                exchange: options.exchange,
                long_range: None,
                fit,
            });
        }
        if pairs.len() == options.diis_history {
            pairs.pop_front();
        }
        pairs.push_back((fock, residual));
        let (_, c) = eigh_generalized(&extrapolated(&pairs), &s, n)?;
        let occ = MatRef::from_column_major_slice(&c[..n * occupied], n, occupied);
        let density = occ * occ.transpose();
        d = (0..n * n).map(|i| 2.0 * density[(i % n, i / n)]).collect();
    }
    Err(Error::max_iterations_exceeded(format!(
        "the restarted RHF did not converge in {} Fock builds",
        options.max_iterations
    )))
}

/// Pulay's `Σ c_i F_i`, `Σ c_i = 1`, of the least `‖Σ c_i e_i‖`, the Gram
/// over its largest diagonal as in host_scf's; the newest `F` alone where
/// the subspace is singular.
fn extrapolated(pairs: &VecDeque<(Vec<f64>, Mat<f64>)>) -> Vec<f64> {
    let m = pairs.len();
    let gram = Mat::from_fn(m, m, |i, j| {
        let product = pairs[i].1.transpose() * &pairs[j].1;
        product.diagonal().column_vector().iter().sum::<f64>()
    });
    let scale = (0..m).fold(0.0_f64, |s, i| s.max(gram[(i, i)]));
    let bordered = Mat::from_fn(m + 1, m + 1, |i, j| match (i < m, j < m) {
        (true, true) => gram[(i, j)] / scale,
        (false, false) => 0.0,
        _ => 1.0,
    });
    let one = Mat::from_fn(m + 1, 1, |i, _| f64::from(u8::from(i == m)));
    let solved = bordered.partial_piv_lu().solve(&one);
    let mut c: Vec<f64> = (0..m).map(|i| solved[(i, 0)]).collect();
    if c.iter().any(|c| !c.is_finite()) {
        c = (0..m).map(|i| f64::from(u8::from(i + 1 == m))).collect();
    }
    let mut out = vec![0.0; pairs[0].0.len()];
    for (c, (f, _)) in c.iter().zip(pairs) {
        out.iter_mut().zip(f).for_each(|(out, f)| *out += c * f);
    }
    out
}

/// What of `before` `after` has not, and the reverse. The frame is fixed,
/// so a point is its owner and its direction, to the bit.
fn crossings(before: &Surface, after: &Surface) -> Crossings {
    let kept = |surface: &Surface| -> HashSet<(usize, [u64; 3])> {
        let normals = surface.normals.iter().map(|n| n.map(f64::to_bits));
        surface.owners.iter().copied().zip(normals).collect()
    };
    let (before, after) = (kept(before), kept(after));
    Crossings {
        dropped: before.difference(&after).count(),
        gained: after.difference(&before).count(),
    }
}

/// Each atom's mass, its most abundant isotope's, in electron masses.
fn masses(molecule: &Molecule) -> Vec<f64> {
    let daltons = molecule.masses().into_iter();
    daltons.map(|m| m * ELECTRON_MASSES_PER_DALTON).collect()
}

fn position(atom: &Atom) -> [f64; 3] {
    [atom.position.x, atom.position.y, atom.position.z]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn view(a: &[f64], n: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(a, n, n)
}
