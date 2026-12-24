//! The singlet excitations of a solvated DF-RKS (#6410), TDA and TDDFT:
//! `fb_grid::ks_excitations`' dense solves, with the solvent's kernel in A
//! and in B ([`matrices`]); and the state-specific shift of the corrected
//! linear response ([`state_specific_shift`]).
//!
//! **Linear response.** The orbitals and their energies are the solvated
//! SCF's, so the ground state's solvent is in every gap. What the excitation
//! adds is what its transition density induces,
//!
//! ```text
//! A_ai,bj += 2 (ai|K_solvent|bj),   B_ai,bj += 2 (ai|K_solvent|bj),
//! ```
//!
//! the same in both, as `f_xc`'s. Which solvent answers is the cavity
//! passed, `ks_response`'s two regimes:
//!
//! - **vertical**, the one to take for an absorption or an emission:
//!   `ks_response::optical(&pcm, ε∞)`. The electrons of the solvent follow
//!   and its nuclei do not: `K∞`, the slow charges the ground state's;
//! - **equilibrium**, for a state that outlives the solvent's relaxation: the
//!   SCF's own `pcm`, `K₀`.
//!
//! **The corrected linear response.** The transition density's term is a
//! dispersion-like coupling, not the solvent's answer to the excited state's
//! charge. That answer, to first order in a perturbation of the state, comes
//! from its unrelaxed difference density `ΔD`. With `vertical` the final
//! state's free energy at the ground state's slow charges
//! (`nonequilibrium::Nonequilibrium::vertical`), quadratic in its density,
//!
//! ```text
//! vertical(D₀, D₀ + ΔD) − vertical(D₀, D₀) = tr F_solvent ΔD + ½ ΔD : K∞ : ΔD.
//! ```
//!
//! The first term is the ground state's field, already in the orbital
//! energies; the second is the shift. So a corrected energy is an eigenvalue
//! with the solvent frozen, `fb_grid::ks_excitations::{matrices, tda}` on the
//! solvated `Rks`, plus [`state_specific_shift`] at [`optical`]'s cavity: in
//! place of the transition density's term, never beside it.
//!
//! `ΔD` is TDA's, from X alone. TDDFT's has a Y in it, and the relaxed one of
//! either a Z-vector: neither is built.
//!
//! [`optical`]: crate::ks_response::optical

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_core::eq;
use fb_grid::ks_excitations::{self, Matrices};
use fb_grid::ks_scf::Rks;

use crate::energy::{Pcm, dot};
use crate::response::kernel;

/// The singlet A and B of `rks`, `ks::solvated_rks`'s, `pcm` the cavity that
/// answers (module doc), for `fb_grid::ks_excitations`' `tda` and `tddft`:
/// one solvent response a pair beside that crate's builds.
#[must_use]
pub fn matrices(rks: &Rks, pcm: &Pcm) -> Matrices {
    let mut out = ks_excitations::matrices(rks);
    let (occupied, virtual_) = orbitals(rks);
    let n = rks.scf.fit.nao();
    let mut at = 0;
    for j in occupied.col_iter() {
        for b in virtual_.col_iter() {
            // P + Pᵀ, summed so that it is symmetric exactly.
            let both: Vec<f64> = (0..n * n)
                .map(|at| {
                    let (mu, nu) = (at % n, at / n);
                    b[mu] * j[nu] + j[mu] * b[nu]
                })
                .collect();
            let f = kernel(pcm, &both);
            let f = MatRef::from_column_major_slice(&f, n, n);
            let column = virtual_.transpose() * f * occupied;
            for k in column.col_iter().flat_map(|c| c.iter()) {
                out.a[at] += k;
                out.b[at] += k;
                at += 1;
            }
        }
    }
    out
}

/// The unrelaxed difference density of the Tamm-Dancoff singlet `x`, a
/// column of `ks_excitations::Excitations::x`: with `X` its `nvir × nocc`
/// matrix, `ΔD = C_vir X Xᵀ C_virᵀ − C_occ Xᵀ X C_occᵀ`, column-major
/// `nao × nao`, symmetric: one electron moved, both spins summed.
#[debug_requires(
    eq!(x.len(), (rks.scf.nmo() - rks.scf.occupied) * rks.scf.occupied),
    "x is nvir × nocc"
)]
#[must_use]
pub fn difference_density(rks: &Rks, x: &[f64]) -> Vec<f64> {
    let (occupied, virtual_) = orbitals(rks);
    let x = MatRef::from_column_major_slice(x, virtual_.ncols(), occupied.ncols());
    let (electron, hole): (Mat<f64>, Mat<f64>) = (virtual_ * x, occupied * x.transpose());
    let (electron, hole) = (&electron * electron.transpose(), &hole * hole.transpose());
    let n = occupied.nrows();
    // The mean of the two triangles, so that it is symmetric exactly.
    let element = |i: usize, j: usize| electron[(i, j)] - hole[(i, j)];
    (0..n * n)
        .map(|at| 0.5 * (element(at % n, at / n) + element(at / n, at % n)))
        .collect()
}

/// `½ ΔD : K : ΔD`, hartree, at the symmetric `difference`, `fast` the
/// cavity that answers, `ks_response::optical`'s for a vertical transition
/// (module doc). It is negative: the solvent's answer to a charge lowers its
/// energy.
#[must_use]
pub fn state_specific_shift(fast: &Pcm, difference: &[f64]) -> f64 {
    0.5 * dot(difference, &kernel(fast, difference))
}

/// `rks`'s occupied and virtual orbitals as columns.
fn orbitals(rks: &Rks) -> (MatRef<'_, f64>, MatRef<'_, f64>) {
    let scf = &rks.scf;
    let c = MatRef::from_column_major_slice(&scf.c, scf.fit.nao(), scf.nmo());
    c.split_at_col(scf.occupied)
}
