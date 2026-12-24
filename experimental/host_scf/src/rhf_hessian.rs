//! The nuclear Hessian of the DF-RHF.
//!
//! [`rhf_hessian`] is the second derivative of the energy of a converged
//! [`crate::rhf::Scf`] by every pair of nuclear coordinates, at the SCF's own
//! fraction `x` of exact exchange. The orbital and the fitting functions
//! both move with their atoms, at both orders.
//!
//! **The derivation.** The gradient ([`crate::rhf_gradient`]) is, with a
//! superscript a derivative of the integrals at fixed coefficients and
//! `W = ½ D F D`,
//!
//! ```text
//! E_R = Σ D h^R + E₂^R[D] − Σ W S^R + E_nuc^R.
//! ```
//!
//! Its derivative by a second coordinate `Q` is that of the integrals at
//! fixed `D` and `W`, and that of `D` and `W` through the orbitals. Since
//! `∂E₂^R/∂D = G^R[D]`, the derivative of `G = J − (x/2) K` at fixed `D`,
//!
//! ```text
//! E_RQ = Σ D h^RQ + E₂^RQ[D] − Σ W S^RQ + E_nuc^RQ
//!        + Σ (∂D/∂Q) F^R − Σ (∂W/∂Q) S^R,     F^R = h^R + G^R[D].
//! ```
//!
//! **The first line** is the fixed-density part:
//! `fb_integrals_host::df_hessian`'s one-electron and nuclear terms, and
//! [`crate::two_electron_hessian`]'s.
//!
//! **The orbitals' response.** Write `∂C_occ/∂Q = C_vir U + C_occ T`.
//! `Cᵀ S C = 1` at every geometry needs `T + Tᵀ = −S^Q_oo`, and a rotation
//! among the occupied orbitals changes nothing, so `T = −½ S^Q_oo`,
//! `S^Q_oo = C_occᵀ S^Q C_occ`. The density's derivative is
//!
//! ```text
//! ∂D = ∂D_oo + δD[U],   ∂D_oo = −2 C_occ S^Q_oo C_occᵀ,
//! ```
//!
//! `δD[U]` [`crate::cphf`]'s response density. The SCF's equations are
//! `C_virᵀ (F − ε_i S) C_i = 0` for each occupied `i`. Their derivative has
//! `∂F = F^Q + G[∂D]`, and `(F − ε_i S) C_occ` has no virtual part, so
//! `T` drops out and
//!
//! ```text
//! (ε_a − ε_i) U_ai + (C_virᵀ G[δD[U]] C_occ)_ai
//!     = −(C_virᵀ (F^Q + G[∂D_oo]) C_occ)_ai + ε_i (C_virᵀ S^Q C_occ)_ai,
//! ```
//!
//! whose left side is [`crate::cphf::product`]'s `H U`: one right-hand side
//! per coordinate for [`crate::cphf::solve_right_hand_sides`].
//!
//! **The second line** is the response part. `∂W` is `½ D F D`'s,
//! `½ (∂D F D + D F ∂D + D ∂F D)` with the whole `∂D` in `∂F`, so nothing
//! of the orbital energies' own derivative is needed. The matrix is not
//! symmetrized: `(R, Q)` contracts coordinate `R`'s integrals with `Q`'s
//! response, so its asymmetry is the equations' residual.
//!
//! **A caller's term** `E_term[D]` of the SCF ([`crate::hook`], "The
//! Hessian's terms") is a further part of `E₂`: its second derivative at
//! fixed `D` joins the first line, its `∂V/∂R` joins `F^R`, and its kernel
//! `k` joins `G` wherever `G` meets a change of the density, in `H`, in
//! `G[∂D_oo]` and in `∂F`. An [`Scf`] does not record that it ran with a
//! hook, so nothing here can tell that one is missing: without it the
//! Hessian is wrong with no sign of it. The same holds for an SCF on
//! another `core` than [`crate::rhf::core_hamiltonian`]'s, whose fixed term
//! is passed the same way.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_hessian};
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::cphf::{self, Kernel, solve_right_hand_sides};
use crate::hook::HessianHook;
use crate::jk_derivative::JkDerivative;
use crate::rhf::{Scf, to_vec, two_electron, view};
use crate::rhf_gradient::energy_weighted;
use crate::two_electron_hessian::two_electron_hessian;

/// A nuclear Hessian and its terms, hartree/bohr², each `3N × 3N` with
/// `(3 A + i, 3 B + j)` at `(3 A + i) * 3N + 3 B + j`.
#[derive(Clone, Debug, PartialEq)]
pub struct NuclearHessian {
    /// `d²E/dR dR'`, the terms' sum, symmetric to the response's residual.
    pub total: Vec<f64>,
    /// The terms, in the order and by the names of
    /// [`fb_integrals_host::df_hessian::TERMS`]: one-electron (kinetic,
    /// potential and overlap), nuclear repulsion, Coulomb, exchange and
    /// response, each signed as it adds.
    pub terms: [Vec<f64>; 5],
    /// The caller's term's second derivative at fixed density, if a hook was
    /// given; in `total` too. Its part of the response is in `terms`.
    pub hook: Option<Vec<f64>>,
    /// The orbital Hessian's products each coordinate's equations took.
    pub iterations: Vec<usize>,
}

/// The nuclear Hessian of `scf`, [`crate::rhf::rhf`]'s of `molecule` in
/// `basis` and `aux`, at the exchange fraction `scf` converged with, the
/// response solved to `options`. Its error is first order in the SCF's and
/// in the response's residual.
///
/// `hook` is the term the SCF ran with beside `core_hamiltonian`, called once
/// with the converged density ([`crate::hook`]'s contract), `None` if
/// nothing.
///
/// # Panics
///
/// If `hook`'s term is not `3N × 3N` with `3N` matrices `nao × nao`, or its
/// kernel returns another size than `nao × nao`.
///
/// # Errors
///
/// [`solve_right_hand_sides`]'s: the SCF is not a minimum, or a
/// coordinate's equations did not converge.
#[debug_requires(eq!(scf.fit.nao(), basis.nao_sphe() as usize), "basis is the SCF's")]
#[debug_requires(eq!(scf.fit.naux(), aux.nao_sphe() as usize), "aux is the SCF's")]
#[debug_requires(eq!(basis.natoms(), molecule.natoms()), "basis is placed on the molecule")]
#[debug_requires(eq!(aux.natoms(), molecule.natoms()), "aux is placed on the molecule")]
pub fn rhf_hessian(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    scf: &Scf,
    hook: Option<HessianHook<'_>>,
    options: &cphf::Options,
) -> Result<NuclearHessian> {
    let n3 = 3 * molecule.natoms() as usize;
    let weighted = energy_weighted(&scf.density, &scf.fock);
    let one_electron = {
        let t = kinetic_hessian(basis, &scf.density);
        let v = potential_en_hessian(basis, &point_charges(molecule), &scf.density);
        let s = overlap_hessian(basis, &weighted);
        let tv = t.iter().zip(&v);
        tv.zip(&s).map(|((t, v), s)| t + v - s).collect()
    };
    let two = two_electron_hessian(basis, aux, &scf.fit, &scf.density, scf.exchange);
    let mut first = FirstDerivatives::new(molecule, basis, aux, scf);
    let (second, kernel) = match hook {
        Some(HessianHook { term, kernel }) => {
            let term = term(&scf.density);
            assert_eq!(term.second.len(), n3 * n3, "the hook's term is 3N × 3N");
            first.add_potentials(&term.potentials);
            (Some(term.second), kernel)
        }
        None => (None, None),
    };
    let (response, iterations) = first.response(scf, kernel, options)?;
    let terms = [
        one_electron,
        nuclear_repulsion_hessian(molecule),
        two.coulomb,
        two.exchange,
        response,
    ];
    let total = (0..n3 * n3)
        .map(|at| terms.iter().chain(&second).map(|t| t[at]).sum())
        .collect();
    Ok(NuclearHessian {
        total,
        terms,
        hook: second,
        iterations,
    })
}

/// `S^R` and `F^R` for every nuclear coordinate, each column-major
/// `nao × nao`, one coordinate after another.
struct FirstDerivatives {
    /// `nao²`.
    size: usize,
    overlap: Vec<f64>,
    fock: Vec<f64>,
}

impl FirstDerivatives {
    fn new(molecule: &Molecule, basis: &BasisSet, aux: &BasisSet, scf: &Scf) -> FirstDerivatives {
        let size = scf.density.len();
        let atoms = molecule.natoms() as usize;
        let matrices = || vec![0.0; 3 * atoms * size];
        let (mut overlap, mut fock, mut potential) = (matrices(), matrices(), matrices());
        overlap_derivative_into(basis, 0..atoms, &mut overlap);
        kinetic_derivative_into(basis, 0..atoms, &mut fock);
        let charges = point_charges(molecule);
        potential_en_derivative_into(basis, &charges, 0..atoms, &mut potential);
        add(&mut fock, &potential);
        let mut two = JkDerivative::new(basis, aux, &scf.fit, &scf.density, scf.exchange);
        for (x, f) in fock.chunks_exact_mut(size).enumerate() {
            let g = two.at(x);
            add(f, &g.j);
            for (f, k) in f.iter_mut().zip(g.k.iter().flatten()) {
                *f -= 0.5 * scf.exchange * k;
            }
        }
        FirstDerivatives {
            size,
            overlap,
            fock,
        }
    }

    /// Adds a caller's `∂V/∂R` to `F^R`.
    fn add_potentials(&mut self, potentials: &[Vec<f64>]) {
        let matrices = self.fock.chunks_exact_mut(self.size);
        assert_eq!(potentials.len(), matrices.len(), "one ∂V/∂R a coordinate");
        for (f, v) in matrices.zip(potentials) {
            assert_eq!(v.len(), f.len(), "the hook's ∂V/∂R is nao × nao");
            add(f, v);
        }
    }

    /// The response part, `3N × 3N`, with the caller's `kernel`, and the
    /// products each coordinate took.
    fn response(
        &self,
        scf: &Scf,
        mut kernel: Option<&mut Kernel<'_>>,
        options: &cphf::Options,
    ) -> Result<(Vec<f64>, Vec<usize>)> {
        let (nao, nmo, nocc) = (self.size.isqrt(), scf.nmo(), scf.occupied);
        let c = view(&scf.c, nao, nmo);
        let (occupied, virtual_) = (c.subcols(0, nocc), c.subcols(nocc, nmo - nocc));
        // `(G + k)[δD]`.
        let g = |d: &[f64], kernel: &mut Option<&mut Kernel<'_>>| {
            let mut f = two_electron(&scf.fit, d, scf.exchange).0;
            if let Some(kernel) = kernel.as_mut() {
                let response = kernel(d);
                assert_eq!(response.len(), f.len(), "the kernel's matrix is nao × nao");
                add(&mut f, &response);
            }
            f
        };

        let coordinates = || {
            let overlaps = self.overlap.chunks_exact(self.size);
            overlaps.zip(self.fock.chunks_exact(self.size))
        };
        let mut right = Vec::new();
        let mut occupied_parts = Vec::new();
        for (s, f) in coordinates() {
            let s_occupied = square(s) * occupied;
            let s_oo = occupied.transpose() * &s_occupied;
            let d_oo = to_vec((occupied * s_oo * occupied.transpose() * -2.0).as_ref());
            let mut df = g(&d_oo, &mut kernel);
            add(&mut df, f);
            let by_fock = virtual_.transpose() * square(&df) * occupied;
            let by_overlap = virtual_.transpose() * s_occupied;
            let b = Mat::from_fn(nmo - nocc, nocc, |a, i| {
                scf.orbital_energies[i] * by_overlap[(a, i)] - by_fock[(a, i)]
            });
            right.push(to_vec(b.as_ref()));
            occupied_parts.push(d_oo);
        }
        let right: Vec<&[f64]> = right.iter().map(Vec::as_slice).collect();
        let solved = solve_right_hand_sides(scf, &right, kernel.as_deref_mut(), options)?;

        // Column Q of the matrix: every R's integrals with Q's response.
        let n3 = right.len();
        let mut out = vec![0.0; n3 * n3];
        let responses = occupied_parts.iter().zip(&solved.densities);
        for (q, ((d_oo, d_ov), (_, f))) in responses.zip(coordinates()).enumerate() {
            let mut dd = d_oo.clone();
            add(&mut dd, d_ov);
            let mut df = g(&dd, &mut kernel);
            add(&mut df, f);
            let dw = weighted_response(
                square(&scf.density),
                square(&scf.fock),
                square(&dd),
                square(&df),
            );
            for (r, (s, f)) in coordinates().enumerate() {
                out[r * n3 + q] = trace_product(&dd, f) - trace_product(&dw, s);
            }
        }
        Ok((out, solved.iterations))
    }
}

/// `∂W = ½ (∂D F D + D F ∂D + D ∂F D)`.
fn weighted_response(
    d: MatRef<'_, f64>,
    f: MatRef<'_, f64>,
    dd: MatRef<'_, f64>,
    df: MatRef<'_, f64>,
) -> Vec<f64> {
    let by_density = dd * f * d;
    let by_fock = d * df * d;
    to_vec(((&by_density + by_density.transpose() + by_fock) * 0.5).as_ref())
}

/// A column-major `nao × nao` matrix.
fn square(m: &[f64]) -> MatRef<'_, f64> {
    let nao = m.len().isqrt();
    view(m, nao, nao)
}

/// `a += b`.
fn add(a: &mut [f64], b: &[f64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}

/// `Σ A_μν B_μν`.
fn trace_product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |s, (a, b)| a.mul_add(*b, s))
}
