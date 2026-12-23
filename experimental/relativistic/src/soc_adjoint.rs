//! The adjoint form (#5653; `notes/soc_adjoint.md` is the account): the
//! whole `3 n_atom` nuclear gradient of a spin-orbit coupling `s_IJ`
//! ([`crate::soc_partials`]) or of a spin-orbit level's energy `E_n`
//! ([`crate::state_interaction`]) with one Z-vector solve, not one
//! response per coordinate.
//!
//! **The scalars.** `s_IJ` is [`Coupling`]'s. A level's energy is
//! Hellmann–Feynman in its vector `V_n` over the sublevels,
//!
//! ```text
//! dE_n = Σ_I w_I dE_I + V_n† dH^SO V_n,
//! ```
//!
//! `w_I` the level's weight on spin-free state I and `E_I` the state's
//! CASCI energy. Each block of `H^SO` is linear in its pair's `v_k`
//! ([`Coupling::contraction`]), so `V_n† dH^SO V_n = Σ_pairs Σ_k β_k dv_k`
//! at fixed `β_k = ∂(V_n† H^SO V_n)/∂v_k`, read off [`crate::soc::block`]
//! at a unit `v_k`; each pair's partials are then [`Coupling::weighted`]'s.
//! A degenerate set of levels is taken whole: its trace is the sum over
//! the set, and is what a set's member vectors fix.
//!
//! **The split.** Both scalars are functions of the operator, the orbitals
//! `C` and the CI vectors, and the latter two move with the nuclei as the
//! CASCI-in-RHF-orbitals point does (`notes/soc_harness.md`:
//! `dC/dt = C U`). With `g` [`Coupling::orbital_gradient`] summed over the
//! pairs, the derivative along a direction is
//!
//! ```text
//! dX/dt = explicit · d + ½ ⟨g, U⟩ + Σ_I ⟨r_I, dc_I/dt⟩ + Σ_I w_I dE_I/dt,
//! ```
//!
//! the explicit term the operator's own derivative and the
//! reorthonormalization's (`soc_tangent`'s, `−½ Cᵀ S^t C` the symmetric
//! part of `U`), `r_I` the CI partials. This module owns that explicit
//! term and the right-hand sides `g`, `r_I` and `w_I` ([`Adjoint`]). The
//! solves are the harness generator's (`reference/soc_harness.py
//! --adjoint`): the CI Z-vector in the fixed orbitals, then the CPHF one
//! with the CI multipliers' orbital source, transposed, and the
//! two-electron derivative contraction, which this crate has no integrals
//! for. It hands the multipliers back as [`Multipliers`]: a one-particle
//! density that meets the core Hamiltonian's derivative, an energy-weighted
//! one that meets the overlap's, and the two-electron and nuclear-repulsion
//! part as a gradient. [`Adjoint::gradient`] contracts the two densities
//! with the crate's S, T and V derivatives (`fb-integrals-host`) and adds
//! the rest.
//!
//! Every matrix is column-major, `[p + n q]`.

use contracts::debug_requires;
use faer::MatRef;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;

use crate::linalg::unpack_lower;
use crate::soc::{self, Density, c64};
use crate::soc_integral_gradient::soc_integral_gradient;
use crate::soc_partials::Coupling;
use crate::soc_tangent::{Point, symmetric_gradient};
use crate::spin_rdm::{CiVector, spin_densities, spin_flip_density};
use crate::state_interaction::StateInteraction;

/// One scalar's explicit gradient and the right-hand sides of its
/// Z-vector equations.
#[derive(Clone, Debug)]
pub struct Adjoint {
    nmo: usize,
    ncore: usize,
    ncas: usize,
    explicit: Vec<f64>,
    orbital: Vec<f64>,
    ci: Vec<Vec<f64>>,
    weights: Vec<f64>,
}

/// The generator's multipliers of one scalar, every matrix over the MOs.
#[derive(Clone, Copy, Debug)]
pub struct Multipliers<'a> {
    /// `nmo × nmo`, the coefficient of the core Hamiltonian's derivative,
    /// `Cᵀ (∂T + ∂V) C`.
    pub density: &'a [f64],
    /// `nmo × nmo`, the coefficient of the overlap's derivative,
    /// `Cᵀ ∂S C`.
    pub overlap: &'a [f64],
    /// `3 n_atom`: the two-electron integrals' derivative contracted with
    /// the multipliers, and the nuclear repulsion's weighted by `Σ_I w_I`.
    pub generator: &'a [f64],
}

/// The multiplicity `2S + 1` of a high-spin vector.
fn multiplicity(v: &CiVector) -> usize {
    v.nelec()[0].abs_diff(v.nelec()[1]) + 1
}

/// `H_spin-free + H^SO` of `states` (high spin, each of its own sector) at
/// `point`, diagonalized: [`soc::matrix`] over the active `Cᵀ h^k C` with
/// [`crate::spin_rdm`]'s densities, and the states' spin-free `energies`
/// (total, hartree).
///
/// # Errors
///
/// [`StateInteraction::new`]'s.
#[debug_requires(eq!(states.len(), energies.len()), "one energy per state")]
pub fn state_interaction(
    point: &Point<'_>,
    states: &[CiVector],
    energies: &[f64],
) -> Result<StateInteraction> {
    let n = nao(point);
    let ncas = states[0].norb();
    let active = soc::active(
        point.h_ao,
        &point.orbitals[n * point.ncore..n * (point.ncore + ncas)],
        n,
    );
    let mults: Vec<usize> = states.iter().map(multiplicity).collect();
    let hso = soc::matrix(&active, &mults, |i, j| {
        if mults[i] == mults[j] {
            spin_densities(&states[i], &states[j]).difference
        } else {
            spin_flip_density(&states[i], &states[j])
        }
    });
    StateInteraction::new(energies, &mults, &hso)
}

impl Adjoint {
    /// `s_IJ` of `states[pair[0]]` and `states[pair[1]]` at `point`.
    ///
    /// # Errors
    ///
    /// [`soc_integral_gradient`]'s.
    #[debug_requires(pair[0] < states.len() && pair[1] < states.len(), "the pair is of states")]
    pub fn coupling(point: &Point<'_>, states: &[CiVector], pair: [usize; 2]) -> Result<Self> {
        let n = nao(point);
        let coupling = Coupling::new(
            point.orbitals,
            n,
            point.ncore,
            point.h_ao,
            &states[pair[0]],
            &states[pair[1]],
        );
        Self::assemble(point, states, &[(coupling, pair)], vec![0.0; states.len()])
    }

    /// `Σ_{n ∈ set} E_n` of the levels `set` of `levels`
    /// ([`state_interaction`] of `states` at `point`): one level, or a
    /// degenerate set whole.
    ///
    /// # Errors
    ///
    /// [`soc_integral_gradient`]'s.
    #[debug_requires(
        eq!(levels.weights().len(), states.len() * levels.levels().len()),
        "levels are of these states"
    )]
    #[debug_requires(set.iter().all(|&k| k < levels.levels().len()), "the set is of levels")]
    pub fn level(
        point: &Point<'_>,
        states: &[CiVector],
        levels: &StateInteraction,
        set: &[usize],
    ) -> Result<Self> {
        let n = nao(point);
        let mults: Vec<usize> = states.iter().map(multiplicity).collect();
        let offsets: Vec<usize> = mults
            .iter()
            .scan(0, |at, &m| {
                let o = *at;
                *at += m;
                Some(o)
            })
            .collect();
        let dim: usize = mults.iter().sum();
        let vectors = levels.vectors();
        let mut pairs = Vec::new();
        for (i, &mi) in mults.iter().enumerate() {
            for (j, &mj) in mults.iter().enumerate() {
                // A state's own block has a symmetric density against an
                // antisymmetric h^k: its v_k is zero at every geometry.
                let flip = if mi == mj && mi > 1 && i != j {
                    false
                } else if mi == mj + 2 {
                    true
                } else {
                    continue;
                };
                // β_k: V† M_k V at the unit v_k, M_k the block there, its
                // adjoint (a flip's (j, i) block) adding the real part again.
                let beta = [0, 1, 2].map(|k| {
                    let unit = [0, 1, 2].map(|m| vec![f64::from(u8::from(m == k))]);
                    let one = [1.0];
                    let density = if flip {
                        Density::Flip(&one)
                    } else {
                        Density::Difference(&one)
                    };
                    let block = soc::block(&unit, mi, mj, density);
                    let mut sum = c64::new(0.0, 0.0);
                    for &level in set {
                        let v = &vectors[dim * level..dim * (level + 1)];
                        for col in 0..mj {
                            for row in 0..mi {
                                sum += v[offsets[i] + row].conj()
                                    * block[row + mi * col]
                                    * v[offsets[j] + col];
                            }
                        }
                    }
                    if flip { 2.0 * sum.re } else { sum.re }
                });
                let coupling = Coupling::new(
                    point.orbitals,
                    n,
                    point.ncore,
                    point.h_ao,
                    &states[i],
                    &states[j],
                )
                .weighted(beta);
                pairs.push((coupling, [i, j]));
            }
        }
        let nstates = states.len();
        let weights = (0..nstates)
            .map(|i| set.iter().map(|&k| levels.weights()[i + nstates * k]).sum())
            .collect();
        Self::assemble(point, states, &pairs, weights)
    }

    /// The sum over `pairs` of each pair's pieces.
    fn assemble(
        point: &Point<'_>,
        states: &[CiVector],
        pairs: &[(Coupling, [usize; 2])],
        weights: Vec<f64>,
    ) -> Result<Self> {
        let n = nao(point);
        let mut p = [(); 3].map(|()| vec![0.0; n * n]);
        let mut orbital = vec![0.0; n * n];
        let mut sigma = vec![0.0; n * n];
        let mut ci: Vec<Vec<f64>> = states
            .iter()
            .map(|s| vec![0.0; s.coefficients().len()])
            .collect();
        let s = unpack_lower(n, &overlap(point.basis));
        let add = |to: &mut [f64], from: &[f64]| to.iter_mut().zip(from).for_each(|(a, b)| *a += b);
        for (pair, [i, j]) in pairs {
            for (to, from) in p.iter_mut().zip(pair.operator_gradient()) {
                add(to, &from);
            }
            add(&mut orbital, &pair.orbital_gradient());
            add(
                &mut sigma,
                &symmetric_gradient(pair, point.orbitals, n, point.h_ao, &s),
            );
            let [bra, ket] = pair.ci_gradient();
            add(&mut ci[*i], &bra);
            add(&mut ci[*j], &ket);
        }
        let mut explicit = soc_integral_gradient(
            point.operator,
            point.basis,
            point.molecule,
            point.light_speed,
            &p,
        )?;
        // The reorthonormalization: ½ ⟨g^σ, −½ Cᵀ S^t C⟩.
        let folded = fold(point.orbitals, &sigma, n);
        for (e, x) in explicit
            .iter_mut()
            .zip(overlap_gradient(point.basis, &folded))
        {
            *e -= 0.25 * x;
        }
        Ok(Self {
            nmo: n,
            ncore: point.ncore,
            ncas: states[0].norb(),
            explicit,
            orbital,
            ci,
            weights,
        })
    }

    /// The gradient of the operator's own derivative and the
    /// reorthonormalization, `3 n_atom` at `3 A + k`: what needs no
    /// multiplier.
    #[must_use]
    pub fn explicit(&self) -> &[f64] {
        &self.explicit
    }

    /// `g`'s active columns, `nmo × ncas`: the orbital right-hand side,
    /// `½ ⟨g, U⟩` the scalar's dependence on `U`. `g` is antisymmetric and
    /// zero off the active rows and columns, so they are all of it.
    #[must_use]
    pub fn orbital_rhs(&self) -> &[f64] {
        &self.orbital[self.nmo * self.ncore..self.nmo * (self.ncore + self.ncas)]
    }

    /// `r_I = ∂X/∂c_I`, one per state in the states' order, each in its
    /// vector's layout.
    #[must_use]
    pub fn ci_rhs(&self) -> &[Vec<f64>] {
        &self.ci
    }

    /// `w_I`, each state's spin-free energy's weight: zero for a coupling,
    /// a level set's summed multiplet weights for a level.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The whole gradient, `3 n_atom` at `3 A + k`: [`Adjoint::explicit`]
    /// plus the multipliers contracted, `C P Cᵀ` with `∂T + ∂V` and
    /// `C W Cᵀ` with `∂S` over `point`'s basis, plus the generator's part.
    #[must_use]
    #[debug_requires(
        eq!(multipliers.density.len(), self.nmo * self.nmo)
            && eq!(multipliers.overlap.len(), self.nmo * self.nmo),
        "the multipliers are nmo × nmo"
    )]
    #[debug_requires(
        eq!(multipliers.generator.len(), self.explicit.len()),
        "the generator's part is 3 n_atom"
    )]
    pub fn gradient(&self, point: &Point<'_>, multipliers: &Multipliers<'_>) -> Vec<f64> {
        let n = self.nmo;
        let density = fold(point.orbitals, multipliers.density, n);
        let weighted = fold(point.orbitals, multipliers.overlap, n);
        let kinetic = kinetic_gradient(point.basis, &density);
        let potential =
            potential_en_gradient(point.basis, &point_charges(point.molecule), &density);
        let overlap = overlap_gradient(point.basis, &weighted);
        (0..self.explicit.len())
            .map(|a| {
                self.explicit[a] + kinetic[a] + potential[a] + overlap[a] + multipliers.generator[a]
            })
            .collect()
    }
}

/// `C M Cᵀ`, all `n × n`.
fn fold(orbitals: &[f64], m: &[f64], n: usize) -> Vec<f64> {
    let c = MatRef::from_column_major_slice(orbitals, n, n);
    let f = c * MatRef::from_column_major_slice(m, n, n) * c.transpose();
    (0..n * n).map(|k| f[(k % n, k / n)]).collect()
}

/// The function count of `point`'s basis.
fn nao(point: &Point<'_>) -> usize {
    point.basis.nao_sphe() as usize
}
