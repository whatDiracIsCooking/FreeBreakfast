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
//!
//! **The response part is shared** with [`crate::uhf_hessian`]: it is written
//! over `N` `Channel`s, each its own orbitals and Fock matrix, coupled by
//! the `Equations` alone. Here `N = 1` and an orbital holds 2 electrons.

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
#[debug_requires(scf.long_range.is_none(), "the SCF ran without a long-range exchange")]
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
    let one_electron = one_electron_hessian(molecule, basis, &scf.density, &weighted);
    let two = two_electron_hessian(basis, aux, &scf.fit, &scf.density, scf.exchange);
    let mut first = FirstDerivatives::new(
        molecule,
        basis,
        JkDerivative::new(basis, aux, &scf.fit, &scf.density, scf.exchange),
        0.5 * scf.exchange,
    );
    let (second, kernel) = match hook {
        Some(HessianHook { term, kernel }) => {
            let term = term(&scf.density);
            assert_eq!(term.second.len(), n3 * n3, "the hook's term is 3N × 3N");
            first.add_potentials([&term.potentials]);
            (Some(term.second), kernel)
        }
        None => (None, None),
    };
    let channel = Channel::of(scf);
    let mut equations = Restricted {
        scf,
        kernel,
        options,
    };
    let (response, iterations) = first.response(&[channel], &mut equations)?;
    let nuclear = nuclear_repulsion_hessian(molecule);
    let terms = [one_electron, nuclear, two.coulomb, two.exchange, response];
    Ok(NuclearHessian::of_terms(terms, second, iterations))
}

impl NuclearHessian {
    /// The terms and the `hook`'s second derivative, summed.
    pub(crate) fn of_terms(
        terms: [Vec<f64>; 5],
        hook: Option<Vec<f64>>,
        iterations: Vec<usize>,
    ) -> NuclearHessian {
        let total = (0..terms[0].len())
            .map(|at| terms.iter().chain(&hook).map(|t| t[at]).sum())
            .collect();
        NuclearHessian {
            total,
            terms,
            hook,
            iterations,
        }
    }
}

/// `Σ D h^RQ − Σ W S^RQ`, `W` the energy-weighted density `weighted`.
pub(crate) fn one_electron_hessian(
    molecule: &Molecule,
    basis: &BasisSet,
    density: &[f64],
    weighted: &[f64],
) -> Vec<f64> {
    let t = kinetic_hessian(basis, density);
    let v = potential_en_hessian(basis, &point_charges(molecule), density);
    let s = overlap_hessian(basis, weighted);
    let tv = t.iter().zip(&v);
    tv.zip(&s).map(|((t, v), s)| t + v - s).collect()
}

/// The orbitals that respond together: a closed shell's, or one spin's of a
/// UHF.
pub(crate) struct Channel<'a> {
    /// The orbitals, column-major `nao × nmo`, the occupied ones first.
    pub(crate) c: &'a [f64],
    pub(crate) orbital_energies: &'a [f64],
    /// `D = n C_occ C_occᵀ`, `n` the `occupation`.
    pub(crate) density: &'a [f64],
    pub(crate) fock: &'a [f64],
    pub(crate) occupied: usize,
    /// The electrons an occupied orbital holds, 2 or a spin's 1.
    pub(crate) occupation: f64,
}

/// The SCF's coupled-perturbed equations over its `N` channels, the caller's
/// kernel in both parts: all the response part reads of an SCF beside its
/// channels.
pub(crate) trait Equations<const N: usize> {
    /// `(G + k)[∂D]` of each channel, `∂D` a matrix for each.
    fn fock_response(&mut self, densities: [&[f64]; N]) -> [Vec<f64>; N];

    /// The solutions of `H U = b` for each `b` of `right`.
    fn solve(&mut self, right: &[[Vec<f64>; N]]) -> Result<Solved<N>>;
}

/// Each right-hand side's response densities `δD[U]`, a matrix for each
/// channel, and the products it took.
pub(crate) type Solved<const N: usize> = (Vec<[Vec<f64>; N]>, Vec<usize>);

/// The closed shell's [`Equations`], [`crate::cphf`]'s.
pub(crate) struct Restricted<'a, 'k> {
    pub(crate) scf: &'a Scf,
    pub(crate) kernel: Option<&'a mut Kernel<'k>>,
    pub(crate) options: &'a cphf::Options,
}

impl Equations<1> for Restricted<'_, '_> {
    fn fock_response(&mut self, [d]: [&[f64]; 1]) -> [Vec<f64>; 1] {
        let mut f = two_electron(&self.scf.fit, d, self.scf.exchange).0;
        if let Some(kernel) = self.kernel.as_mut() {
            let response = kernel(d);
            assert_eq!(response.len(), f.len(), "the kernel's matrix is nao × nao");
            add(&mut f, &response);
        }
        [f]
    }

    fn solve(&mut self, right: &[[Vec<f64>; 1]]) -> Result<Solved<1>> {
        let right: Vec<&[f64]> = right.iter().map(|[b]| b.as_slice()).collect();
        let kernel = self.kernel.as_deref_mut();
        let solved = solve_right_hand_sides(self.scf, &right, kernel, self.options)?;
        let densities = solved.densities.into_iter().map(|d| [d]).collect();
        Ok((densities, solved.iterations))
    }
}

/// `S^R` and each of `N` channels' `F^R` for every nuclear coordinate, each
/// column-major `nao × nao`, one coordinate after another.
pub(crate) struct FirstDerivatives<const N: usize> {
    /// `nao²`.
    size: usize,
    overlap: Vec<f64>,
    fock: [Vec<f64>; N],
}

impl<const N: usize> FirstDerivatives<N> {
    /// `F^R = h^R + ∂J − scale ∂K`, `two` with a `∂K` for each channel, or
    /// none at no exchange.
    pub(crate) fn new(
        molecule: &Molecule,
        basis: &BasisSet,
        mut two: JkDerivative<'_>,
        scale: f64,
    ) -> FirstDerivatives<N> {
        let size = (basis.nao_sphe() as usize).pow(2);
        let atoms = molecule.natoms() as usize;
        let matrices = || vec![0.0; 3 * atoms * size];
        let (mut overlap, mut shared, mut potential) = (matrices(), matrices(), matrices());
        overlap_derivative_into(basis, 0..atoms, &mut overlap);
        kinetic_derivative_into(basis, 0..atoms, &mut shared);
        let charges = point_charges(molecule);
        potential_en_derivative_into(basis, &charges, 0..atoms, &mut potential);
        add(&mut shared, &potential);
        let mut fock = std::array::from_fn(|_| shared.clone());
        for x in 0..3 * atoms {
            let (j, k) = two.parts(x);
            for (channel, fock) in fock.iter_mut().enumerate() {
                let f = &mut fock[x * size..][..size];
                add(f, &j);
                for (f, k) in f.iter_mut().zip(k.get(channel).into_iter().flatten()) {
                    *f -= scale * k;
                }
            }
        }
        FirstDerivatives {
            size,
            overlap,
            fock,
        }
    }

    /// Adds a caller's `∂V/∂R` of each channel to its `F^R`.
    pub(crate) fn add_potentials(&mut self, potentials: [&[Vec<f64>]; N]) {
        for (fock, potentials) in self.fock.iter_mut().zip(potentials) {
            let matrices = fock.chunks_exact_mut(self.size);
            assert_eq!(potentials.len(), matrices.len(), "one ∂V/∂R a coordinate");
            for (f, v) in matrices.zip(potentials) {
                assert_eq!(v.len(), f.len(), "the hook's ∂V/∂R is nao × nao");
                add(f, v);
            }
        }
    }

    /// The nuclear coordinates, `3N`.
    pub(crate) fn coordinates(&self) -> usize {
        self.overlap.len() / self.size
    }

    /// `S^R` at coordinate `x`.
    pub(crate) fn overlap(&self, x: usize) -> &[f64] {
        &self.overlap[x * self.size..][..self.size]
    }

    /// Each channel's `F^R` at coordinate `x`.
    fn fock(&self, x: usize) -> [&[f64]; N] {
        self.fock
            .each_ref()
            .map(|f| &f[x * self.size..][..self.size])
    }

    /// The response part, `3N × 3N`, a sum over the `channels` that
    /// `equations` couples, and the products each coordinate took.
    pub(crate) fn response(
        &self,
        channels: &[Channel<'_>; N],
        equations: &mut impl Equations<N>,
    ) -> Result<(Vec<f64>, Vec<usize>)> {
        let n3 = self.coordinates();
        let mut right = Vec::with_capacity(n3);
        let mut responses = Vec::with_capacity(n3);
        for x in 0..n3 {
            let s = self.overlap(x);
            let d_oo = channels.each_ref().map(|c| c.occupied_response(s));
            let df = self.fock_response(x, &d_oo, equations);
            right.push(std::array::from_fn(|c| {
                channels[c].right_hand_side(s, &df[c])
            }));
            responses.push(d_oo);
        }
        let (solved, iterations) = equations.solve(&right)?;

        // Column Q of the matrix: every R's integrals with Q's response.
        let mut out = vec![0.0; n3 * n3];
        for (q, (mut dd, d_ov)) in responses.into_iter().zip(&solved).enumerate() {
            for (dd, d_ov) in dd.iter_mut().zip(d_ov) {
                add(dd, d_ov);
            }
            let df = self.fock_response(q, &dd, equations);
            for (c, channel) in channels.iter().enumerate() {
                let dw = channel.weighted_response(&dd[c], &df[c]);
                for r in 0..n3 {
                    out[r * n3 + q] += trace_product(&dd[c], self.fock(r)[c])
                        - trace_product(&dw, self.overlap(r));
                }
            }
        }
        Ok((out, iterations))
    }

    /// Each channel's `∂F = F^x + (G + k)[∂D]`.
    pub(crate) fn fock_response(
        &self,
        x: usize,
        densities: &[Vec<f64>; N],
        equations: &mut impl Equations<N>,
    ) -> [Vec<f64>; N] {
        let mut df = equations.fock_response(densities.each_ref().map(Vec::as_slice));
        for (df, f) in df.iter_mut().zip(self.fock(x)) {
            add(df, f);
        }
        df
    }
}

impl<'a> Channel<'a> {
    /// The closed shell's one.
    pub(crate) fn of(scf: &'a Scf) -> Channel<'a> {
        Channel {
            c: &scf.c,
            orbital_energies: &scf.orbital_energies,
            density: &scf.density,
            fock: &scf.fock,
            occupied: scf.occupied,
            occupation: 2.0,
        }
    }

    /// `C_occ` and `C_vir`.
    fn orbitals(&self) -> (MatRef<'_, f64>, MatRef<'_, f64>) {
        let (nmo, nocc) = (self.orbital_energies.len(), self.occupied);
        let c = view(self.c, self.c.len() / nmo, nmo);
        (c.subcols(0, nocc), c.subcols(nocc, nmo - nocc))
    }

    /// `∂D_oo = −n C_occ S^Q_oo C_occᵀ` of the overlap's derivative `s`.
    pub(crate) fn occupied_response(&self, s: &[f64]) -> Vec<f64> {
        let (occupied, _) = self.orbitals();
        let s_oo = occupied.transpose() * (square(s) * occupied);
        to_vec((occupied * s_oo * occupied.transpose() * -self.occupation).as_ref())
    }

    /// `−C_virᵀ ∂F C_occ + C_virᵀ S^Q C_occ ε_occ`, column-major
    /// `nvir × nocc`, `df = F^Q + (G + k)[∂D_oo]`.
    pub(crate) fn right_hand_side(&self, s: &[f64], df: &[f64]) -> Vec<f64> {
        let (occupied, virtual_) = self.orbitals();
        let by_fock = virtual_.transpose() * square(df) * occupied;
        let by_overlap = virtual_.transpose() * (square(s) * occupied);
        let b = Mat::from_fn(virtual_.ncols(), occupied.ncols(), |a, i| {
            self.orbital_energies[i] * by_overlap[(a, i)] - by_fock[(a, i)]
        });
        to_vec(b.as_ref())
    }

    /// `∂W = (1/n) (∂D F D + D F ∂D + D ∂F D)`.
    fn weighted_response(&self, dd: &[f64], df: &[f64]) -> Vec<f64> {
        let (d, f) = (square(self.density), square(self.fock));
        let by_density = square(dd) * f * d;
        let by_fock = d * square(df) * d;
        let sum = &by_density + by_density.transpose() + by_fock;
        to_vec((sum * (1.0 / self.occupation)).as_ref())
    }
}

/// A column-major `nao × nao` matrix.
fn square(m: &[f64]) -> MatRef<'_, f64> {
    let nao = m.len().isqrt();
    view(m, nao, nao)
}

/// `a += b`.
pub(crate) fn add(a: &mut [f64], b: &[f64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}

/// `Σ A_μν B_μν`.
fn trace_product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |s, (a, b)| a.mul_add(*b, s))
}
