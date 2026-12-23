//! What an excited-state method needs from the model (#5675), as functions
//! of densities: the fast/slow split of a vertical transition, and the one
//! field a set of states shares. No excited-state code. The README's
//! section has both functionals and what a gradient of each differentiates.

use contracts::debug_requires;
use fb_core::eq;

use crate::energy::{Pcm, dot, symmetric_charges};
use crate::matrices::{Matrices, Solver};

/// A cavity whose solvent answers a fast change of the solute at the
/// optical permittivity `ε∞ = n²` and a slow one at the static `ε`.
#[derive(Clone, Debug)]
pub struct Nonequilibrium<'a> {
    pcm: &'a Pcm,
    fast: Solver,
}

impl<'a> Nonequilibrium<'a> {
    /// `pcm`'s cavity with the optical permittivity `optical`, under the
    /// same method.
    #[must_use]
    pub fn new(pcm: &'a Pcm, optical: f64) -> Nonequilibrium<'a> {
        let matrices = Matrices::new(&pcm.surface);
        Nonequilibrium {
            pcm,
            fast: Solver::new(&matrices, pcm.method, optical),
        }
    }

    /// The charges frozen at `initial`: `q_s = (Q₀ − Q∞) v_i`, the
    /// equilibrium charges less the part that follows `ε∞`, both
    /// `energy::symmetric_charges`.
    #[must_use]
    pub fn slow_charges(&self, initial: &[f64]) -> Vec<f64> {
        self.slow(&self.pcm.potential(initial))
    }

    fn slow(&self, v: &[f64]) -> Vec<f64> {
        let static_charges = symmetric_charges(&self.pcm.solver, v);
        let fast = symmetric_charges(&self.fast, v);
        static_charges
            .iter()
            .zip(&fast)
            .map(|(q, f)| q - f)
            .collect()
    }

    /// The solvent's part of the final state's free energy after a vertical
    /// transition from `initial`, whose slow charges it keeps:
    ///
    /// `G = ½ v_f · Q∞ v_f + q_s · v_f − ½ q_s · v_i`,
    ///
    /// with its Fock term `∂G/∂D_f` (column-major `nao × nao`), the pair
    /// [`Pcm::term`] returns.
    #[must_use]
    pub fn vertical(&self, initial: &[f64], last: &[f64]) -> (Vec<f64>, f64) {
        let (v_i, v_f) = (self.pcm.potential(initial), self.pcm.potential(last));
        let (slow, fast) = (self.slow(&v_i), symmetric_charges(&self.fast, &v_f));
        let energy = 0.5 * dot(&fast, &v_f) + dot(&slow, &v_f) - 0.5 * dot(&slow, &v_i);
        let charges: Vec<f64> = slow.iter().zip(&fast).map(|(s, f)| s + f).collect();
        (self.pcm.fock(&charges), energy)
    }
}

/// Several states in the one field of their averaged density.
#[derive(Clone, Debug)]
pub struct StateAveraged {
    /// The Fock term of `D̄ = Σ w_I D_I`, [`Pcm::term`]'s: every state's.
    pub fock: Vec<f64>,
    /// `G(D̄)`, hartree, which is `Σ w_I energies[I]`.
    pub energy: f64,
    /// Each state's solvent energy in that field,
    /// `q̄ · v_I − ½ q̄ · v̄`, hartree.
    pub energies: Vec<f64>,
    /// `energies[I] − G(D_I) = −½ (v_I − v̄) · Q (v_I − v̄) ≥ 0`: what the
    /// state would gain from its own equilibrium field, hartree.
    pub penalties: Vec<f64>,
}

/// The solvent of the states of symmetric `densities` with `weights`
/// summing to one.
#[debug_requires(eq!(densities.len(), weights.len()), "one weight per state")]
#[debug_requires((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12, "the weights sum to one")]
#[must_use]
pub fn state_averaged(pcm: &Pcm, densities: &[&[f64]], weights: &[f64]) -> StateAveraged {
    let potentials: Vec<Vec<f64>> = densities.iter().map(|d| pcm.potential(d)).collect();
    let mut mean = vec![0.0; pcm.surface.len()];
    for (v, w) in potentials.iter().zip(weights) {
        for (mean, v) in mean.iter_mut().zip(v) {
            *mean += w * v;
        }
    }
    let charges = symmetric_charges(&pcm.solver, &mean);
    let energy = 0.5 * dot(&charges, &mean);
    let penalty = |v: &Vec<f64>| {
        let shift: Vec<f64> = v.iter().zip(&mean).map(|(v, m)| v - m).collect();
        -0.5 * dot(&symmetric_charges(&pcm.solver, &shift), &shift)
    };
    StateAveraged {
        fock: pcm.fock(&charges),
        energy,
        energies: potentials
            .iter()
            .map(|v| dot(&charges, v) - energy)
            .collect(),
        penalties: potentials.iter().map(penalty).collect(),
    }
}
