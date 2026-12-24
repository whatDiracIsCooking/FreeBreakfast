//! The converged DF-RHF to first order along a nuclear direction v
//! (#6111): the orbitals, the density and the AO Fock matrix.
//!
//! - [`ScfReference`]: the SCF of one geometry with its fit and the Fock
//!   matrix's nuclear derivatives at a fixed density, built once and read by
//!   every direction.
//! - [`orbital_response`]: `(C_core^v, C_val^v, F_ao^v)`, and `U^v`, `D^v`
//!   and the first-order Fock matrix that the multipliers' tangent
//!   (`relax`) reads.
//!
//! `../README.md`, "The forward tangents", is the method,
//! `notes/orbital_response.md` the account.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use fb_dlpno_mp2_gradient::gradient::{Z_TOLERANCE, scf};
use fb_host_scf::cphf;
use fb_host_scf::jk::jk;
use fb_host_scf::jk_derivative::JkDerivative;
use fb_host_scf::rhf::Scf;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;

use crate::pno::add;

/// A converged SCF and what every direction at its geometry shares.
#[derive(Clone, Debug)]
pub struct ScfReference {
    /// The SCF, canonical orbitals, with its fit.
    pub scf: Scf,
    /// The frozen core: the first orbitals of the occupied ones.
    pub n_core: usize,
    /// The orbital basis, placed at the geometry.
    pub basis: BasisSet,
    /// The fitting set, placed at the geometry.
    pub aux: BasisSet,
    /// `F^(x)[D]` for each of the `3N` coordinates x, `nao × nao` each.
    fock_derivatives: Vec<f64>,
    /// The equations [`ScfReference::solve`] has solved, a clone's among
    /// them.
    solves: Arc<AtomicUsize>,
}

impl ScfReference {
    /// `reference`, a converged DF-RHF at `molecule`'s geometry, with its fit
    /// solved and its `3N` Fock derivatives formed.
    ///
    /// # Errors
    ///
    /// A set is not carried, or the fitting metric is not positive definite.
    pub fn new(molecule: &TestMolecule, reference: &Golden) -> Result<ScfReference> {
        let scf = scf(molecule, reference)?;
        let (basis, aux) = (molecule.basis()?, molecule.aux_basis()?);
        let atoms = basis.natoms() as usize;
        let mut fock = two_electron_derivatives(&scf, &basis, &aux, &scf.density);
        let mut one_electron = vec![0.0; fock.len()];
        kinetic_derivative_into(&basis, 0..atoms, &mut one_electron);
        add(&mut fock, 1.0, &one_electron);
        let charges = point_charges(&molecule.molecule);
        potential_en_derivative_into(&basis, &charges, 0..atoms, &mut one_electron);
        add(&mut fock, 1.0, &one_electron);
        Ok(ScfReference {
            scf,
            n_core: reference.n_frozen,
            basis,
            aux,
            fock_derivatives: fock,
            solves: Arc::default(),
        })
    }

    /// The AOs.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.basis.nao_sphe() as usize
    }

    /// `F^(v)[D]`, the Fock matrix's derivative along `v` at the fixed
    /// density of the SCF, `nao × nao`, symmetric.
    #[must_use]
    #[debug_requires(eq!(v.len(), 3 * self.basis.natoms() as usize), "v is 3N numbers")]
    pub fn fock_derivative(&self, v: &[f64]) -> Vec<f64> {
        along(&self.fock_derivatives, v)
    }

    /// `H X = right`, H the coupled-perturbed operator, `nvir × nocc`, to
    /// `gradient::Z_TOLERANCE`: the one way this crate's response equations
    /// are solved, so that they can be counted.
    ///
    /// # Errors
    ///
    /// As `fb_host_scf::cphf::solve_right_hand_sides`.
    pub(crate) fn solve(&self, right: &[f64]) -> Result<cphf::Response> {
        let options = cphf::Options {
            tolerance: Z_TOLERANCE,
            ..cphf::Options::default()
        };
        let solved = cphf::solve_right_hand_sides(&self.scf, &[right], None, &options)?;
        let count = solved.solutions.len();
        self.solves.fetch_add(count, Ordering::Relaxed);
        Ok(solved)
    }

    /// How many response equations were solved with this reference so far:
    /// [`orbital_response`]'s and `relax_tangent`'s, one a direction each.
    /// The gradient's own z-vector is not among them.
    #[must_use]
    pub fn solves(&self) -> usize {
        self.solves.load(Ordering::Relaxed)
    }

    /// `F^(x)[D]` for each of the `3N` coordinates x in turn.
    pub(crate) fn fock_derivatives(&self) -> &[f64] {
        &self.fock_derivatives
    }

    /// `Cᵀ X C` over every orbital, `nmo × nmo`, of a `nao × nao` X.
    pub(crate) fn in_orbitals(&self, x: &[f64]) -> Vec<f64> {
        let (nao, shape) = (self.nao(), (self.nao(), self.scf.nmo()));
        let half = matmul(x, (nao, nao), false, &self.scf.c, shape, false);
        matmul(&self.scf.c, shape, true, &half, shape, false)
    }
}

/// `G^(x)[X] = ∂(J[X] − ½ K[X])/∂x` at a fixed symmetric `x`, `nao × nao`
/// for each of the `3N` coordinates in turn: [`along`] gives a direction's.
pub(crate) fn two_electron_derivatives(
    scf: &Scf,
    basis: &BasisSet,
    aux: &BasisSet,
    x: &[f64],
) -> Vec<f64> {
    let mut jk = JkDerivative::new(basis, aux, &scf.fit, x, 1.0);
    let mut out = Vec::with_capacity(3 * basis.natoms() as usize * x.len());
    for coordinate in 0..3 * basis.natoms() as usize {
        let at = jk.at(coordinate);
        let k = at.k.expect("the exchange was asked for");
        out.extend(at.j.iter().zip(&k).map(|(j, k)| j - 0.5 * k));
    }
    out
}

/// `Σ_x v_x M^x` of the matrices M^x, one after another in `matrices`.
pub(crate) fn along(matrices: &[f64], v: &[f64]) -> Vec<f64> {
    let size = matrices.len() / v.len();
    let mut out = vec![0.0; size];
    for (matrix, &v) in matrices.chunks_exact(size).zip(v) {
        add(&mut out, v, matrix);
    }
    out
}

/// `G[X] = J[X] − ½ K[X]` of a symmetric `x`.
pub(crate) fn two_electron(scf: &Scf, x: &[f64]) -> Vec<f64> {
    let (mut g, k) = jk(&scf.fit, x);
    add(&mut g, -0.5, &k);
    g
}

/// A converged SCF's derivative along a direction, in the frame that turns
/// neither the core nor the valence nor the virtuals within themselves.
#[derive(Clone, Debug)]
pub struct OrbitalResponse {
    /// `C_core^v`, `nao × n_core`.
    pub c_core: Vec<f64>,
    /// `C_val^v`, `nao × n`.
    pub c_val: Vec<f64>,
    /// `F_ao^v`, `nao × nao`, symmetric.
    pub f_ao: Vec<f64>,
    /// `D^v`, the closed-shell density's, `nao × nao`, symmetric.
    pub density: Vec<f64>,
    /// `U^v`, `C^v = C U^v` over every orbital, `nmo × nmo`: `−½ Cᵀ S^v C`
    /// in the core's, the valence's and the virtuals' own blocks. Its
    /// virtual-occupied block is the coupled-perturbed solution.
    pub turn: Vec<f64>,
    /// `(Cᵀ F_ao C)^v`, `nmo × nmo`, symmetric: whole in the three blocks
    /// where `Cᵀ F_ao C` is `ε`, and zero between them, to the solver's
    /// residual.
    pub fock: Vec<f64>,
    /// The coupled-perturbed equations' Fock builds.
    pub iterations: usize,
}

/// The derivative of `reference` along `v`, `overlap_v` being `S^v`
/// (`IntegralsTangent::overlap`).
///
/// # Errors
///
/// As `fb_host_scf::cphf::solve_right_hand_sides`: the equations are not
/// solved to `gradient::Z_TOLERANCE`, or the SCF is not a minimum.
#[debug_requires(eq!(v.len(), 3 * reference.basis.natoms() as usize), "v is 3N numbers")]
#[debug_requires(eq!(overlap_v.len(), reference.scf.density.len()), "overlap_v is nao × nao")]
pub fn orbital_response(
    reference: &ScfReference,
    overlap_v: &[f64],
    v: &[f64],
) -> Result<OrbitalResponse> {
    let scf = &reference.scf;
    let (nao, nmo, nocc, n_core) = (reference.nao(), scf.nmo(), scf.occupied, reference.n_core);
    let nvir = nmo - nocc;
    let eps = &scf.orbital_energies;
    let c_occ = &scf.c[..nao * nocc];
    let s = reference.in_orbitals(overlap_v);

    // The density's part that keeps CᵀSC = 1, −2 C_occ Ŝ_oo C_occᵀ.
    let s_occ: Vec<f64> = (0..nocc)
        .flat_map(|i| &s[nmo * i..nmo * i + nocc])
        .map(|s| -2.0 * s)
        .collect();
    let half = matmul(c_occ, (nao, nocc), false, &s_occ, (nocc, nocc), false);
    let mut density = matmul(&half, (nao, nocc), false, c_occ, (nao, nocc), true);
    let mut f_ao = reference.fock_derivative(v);
    add(&mut f_ao, 1.0, &two_electron(scf, &density));

    // H U = ε_i Ŝ_ai − (Cᵀ (F^(v) + G[D_oo]) C)_ai.
    let f = reference.in_orbitals(&f_ao);
    let right: Vec<f64> = (0..nocc)
        .flat_map(|i| (nocc..nmo).map(move |a| (a, i)))
        .map(|(a, i)| eps[i] * s[a + nmo * i] - f[a + nmo * i])
        .collect();
    let solved = reference.solve(&right)?;
    add(&mut density, 1.0, &solved.densities[0]);
    add(&mut f_ao, 1.0, &two_electron(scf, &solved.densities[0]));
    let f = reference.in_orbitals(&f_ao);

    let block = |p: usize| usize::from(p >= n_core) + usize::from(p >= nocc);
    let mut turn = vec![0.0; nmo * nmo];
    for q in 0..nmo {
        for p in 0..nmo {
            // A later block's row in an earlier one's column is the
            // transpose's, by U + Uᵀ = −Ŝ; the solved ones are set first.
            turn[p + nmo * q] = match (block(p), block(q)) {
                (a, b) if a == b => -0.5 * s[p + nmo * q],
                (2, _) => solved.solutions[0][p - nocc + nvir * q],
                (0, 1) => (f[p + nmo * q] - eps[q] * s[p + nmo * q]) / (eps[q] - eps[p]),
                _ => continue,
            };
        }
    }
    for q in 0..nmo {
        for p in 0..nmo {
            if matches!((block(p), block(q)), (1, 0) | (0 | 1, 2)) {
                turn[p + nmo * q] = -turn[q + nmo * p] - s[p + nmo * q];
            }
        }
    }
    let fock = (0..nmo * nmo)
        .map(|at| {
            let (p, q) = (at % nmo, at / nmo);
            f[at] + turn[q + nmo * p] * eps[q] + eps[p] * turn[at]
        })
        .collect();
    let mut c_core = matmul(&scf.c, (nao, nmo), false, &turn, (nmo, nmo), false);
    c_core.truncate(nao * nocc);
    let c_val = c_core.split_off(nao * n_core);
    Ok(OrbitalResponse {
        c_core,
        c_val,
        f_ao,
        density,
        turn,
        fock,
        iterations: solved.iterations[0],
    })
}
