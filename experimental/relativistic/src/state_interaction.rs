//! State interaction (#5648): `H_spin-free + H^SO` over every sublevel
//! `|I, M_S⟩` of a set of spin-free states, its eigenvalues (the
//! spin-orbit levels), its eigenvectors, and each level's weight on each
//! spin-free multiplet.
//!
//! **The matrix** is over the sublevels in [`crate::soc::matrix`]'s order
//! (state order, each state's `M` from `S` down) and phase (each lower
//! sublevel `S₋|S, M⟩` normalized, Condon–Shortley):
//!
//! ```text
//! H[(I,M), (J,M')] = E_I δ_IJ δ_MM' + ⟨I,M| H^SO |J,M'⟩,
//! ```
//!
//! with `E_I` the states' spin-free energies (total, hartree: the states
//! are eigenstates of the spin-free Hamiltonian, so its block is diagonal)
//! and `H^SO` the caller's, typically [`crate::soc::matrix`]. The states
//! may be of any multiplicity, mixed, doublets included.
//!
//! **The rounding.** A total energy reaches thousands of hartree (I: 6900),
//! where one ulp is 9e-13, while the couplings are 1e-3 to 1e-2. So the
//! matrix diagonalized is `H − E_min 1`, `E_min` the lowest spin-free
//! energy, and `E_min` is added back to each eigenvalue. Each `E_I − E_min`
//! is exact (Sterbenz) when the energies are within a factor two of each
//! other, as one molecule's are, so with `H^SO = 0` and a diagonal matrix
//! the levels are the energies bit for bit.
//!
//! **The layout.** [`StateInteraction::levels`] ascending;
//! [`StateInteraction::vectors`] column-major `dim × dim`, column `k` the
//! level `k`'s vector over the sublevels; [`StateInteraction::weights`]
//! column-major `states × dim`, `w[I + states k] = Σ_M |U[(I,M), k]|²`,
//! each column summing to one.

use contracts::debug_requires;
use faer::c64;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::linalg;

/// The spin-orbit states of a set of spin-free states: the levels, the
/// vectors and the multiplet weights (the module's doc).
#[derive(Clone, Debug)]
pub struct StateInteraction {
    levels: Vec<f64>,
    vectors: Vec<c64>,
    weights: Vec<f64>,
}

impl StateInteraction {
    /// Diagonalizes `diag(E_I) + hso` over the sublevels of the states of
    /// spin-free `energies` (total, hartree) and `multiplicities` (2S + 1
    /// each), `hso` column-major and Hermitian over every sublevel, in
    /// [`crate::soc::matrix`]'s order. Only its lower triangle is read.
    ///
    /// # Errors
    ///
    /// [`fb_core::error_handling::Error::numerical`] if the Hermitian
    /// eigensolver does not converge.
    #[debug_requires(eq!(energies.len(), multiplicities.len()), "one multiplicity per state")]
    #[debug_requires(multiplicities.iter().all(|&m| m >= 1), "a multiplicity is at least one")]
    #[debug_requires(
        eq!(hso.len(), multiplicities.iter().sum::<usize>().pow(2)),
        "hso is over the states' sublevels"
    )]
    pub fn new(energies: &[f64], multiplicities: &[usize], hso: &[c64]) -> Result<Self> {
        let owner: Vec<usize> = multiplicities
            .iter()
            .enumerate()
            .flat_map(|(i, &m)| std::iter::repeat_n(i, m))
            .collect();
        let dim = owner.len();
        let shift = energies.iter().copied().fold(f64::INFINITY, f64::min);
        let mut h = hso.to_vec();
        for (a, &i) in owner.iter().enumerate() {
            h[a + dim * a] += c64::new(energies[i] - shift, 0.0);
        }
        let (shifted, vectors) = linalg::eigh_hermitian(&h, dim)?;
        let levels = shifted.iter().map(|e| e + shift).collect();
        let states = multiplicities.len();
        let mut weights = vec![0.0; states * dim];
        for k in 0..dim {
            for (a, &i) in owner.iter().enumerate() {
                weights[i + states * k] += vectors[a + dim * k].norm_sqr();
            }
        }
        Ok(Self {
            levels,
            vectors,
            weights,
        })
    }

    /// The spin-orbit levels, ascending, total (hartree).
    #[must_use]
    pub fn levels(&self) -> &[f64] {
        &self.levels
    }

    /// The levels' vectors over the sublevels, column-major `dim × dim`,
    /// column `k` for level `k`, `U† U = 1`.
    #[must_use]
    pub fn vectors(&self) -> &[c64] {
        &self.vectors
    }

    /// Each level's weight on each spin-free state, column-major
    /// `states × dim`: `Σ_M |U[(I,M), k]|²`.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

/// The ²P splitting `E(²P½) − E(²P3/2)` of an atom's six levels from its
/// three ²P states, ascending ([`StateInteraction::levels`]): the mean of
/// the upper two less the mean of the lower four, positive for an inverted
/// p⁵ (Br, I), whose ²P3/2 is the lower. It does not check which levels
/// form the quartet; a p¹ atom's ordering is the other way.
#[must_use]
#[debug_requires(eq!(levels.len(), 6), "the six levels of three ²P states")]
pub fn p_splitting(levels: &[f64]) -> f64 {
    let base = levels[0];
    let quartet = levels[..4].iter().map(|e| e - base).sum::<f64>() / 4.0;
    let pair = levels[4..].iter().map(|e| e - base).sum::<f64>() / 2.0;
    pair - quartet
}
