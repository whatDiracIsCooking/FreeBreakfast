//! What stands outside the residual, backwards (#6215; `../README.md`, "The
//! CCSD gradient", "The energy backwards" and "The weak pairs"):
//!
//! - [`pair_energy_adjoint`], of `Equations::pair_energy`: a strong pair's
//!   energy onto its doubles, both singles, its undressed `B_kc` and the
//!   singles' overlaps. Its amplitudes' part is the Λ equations' right-hand
//!   side;
//! - [`weak_adjoint`], of a weak pair's fixed amplitudes: the division that is
//!   that pair's whole Λ.
//!
//! `E_weak`, in the whole PAO domain, is `pno`'s. `notes/energy.md` is the
//! account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::{add, matmul, spin_summed};

use crate::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use crate::fock::exchange_adjoint;
use crate::spaces::singles_in_pair_adjoint;

/// The adjoint of `Equations::pair_energy` for pair `p`,
/// `(2 − δ_ij) ⟨t_ij + t_i t_jᵀ, 2 K − Kᵀ⟩`: into `t_bar` of the doubles and
/// of both singles, and to `out`, if there is one, `B̄_kc` of the pair's
/// **undressed** blocks and the overlaps that carry the singles. Nothing for
/// a weak pair, whose energy there is zero.
#[debug_requires(eq!(t.t2.len(), equations.pairs.len()), "each pair has its doubles")]
#[debug_requires(eq!(t_bar.t2.len(), t.t2.len()), "t_bar is t's shape")]
pub fn pair_energy_adjoint(
    equations: &Equations,
    p: usize,
    t: &Amplitudes,
    t_bar: &mut AmplitudesAdjoint,
    out: Option<(&mut BlocksAdjoint, &mut SpacesAdjoint)>,
) {
    if !equations.strong[p] {
        return;
    }
    let (bases, blocks) = (&equations.bases, &equations.pairs[p].0);
    let (n, square) = (blocks.n, (blocks.n, blocks.n));
    let [i, j] = blocks.ends;
    let weight = if i == j { 1.0 } else { 2.0 };
    let singles = bases.singles_in_pair(p, &t.t1);
    let (t_i, t_j) = (&singles[n * i..][..n], &singles[n * j..][..n]);
    let l = spin_summed(&equations.exchange[p], n);
    add(&mut t_bar.t2[p], weight, &l);
    let mut carried = vec![0.0; singles.len()];
    for (at, with, transpose) in [(i, t_j, false), (j, t_i, true)] {
        let of = matmul(&l, square, transpose, with, (n, 1), false);
        add(&mut carried[n * at..][..n], weight, &of);
    }
    let (blocks_bar, spaces_bar) = out.unzip();
    singles_in_pair_adjoint(bases, p, &t.t1, &carried, &mut t_bar.t1, spaces_bar);
    if let Some(blocks_bar) = blocks_bar {
        let mut tau = matmul(t_i, (n, 1), false, t_j, (n, 1), true);
        add(&mut tau, 1.0, &t.t2[p]);
        let mut k_bar = spin_summed(&tau, n);
        k_bar.iter_mut().for_each(|x| *x *= weight);
        exchange_adjoint(blocks, &k_bar, blocks_bar);
    }
}

/// [`weak_adjoint`]'s answer, what `pno::Own::Weak` takes and the two Fock
/// elements' share.
#[derive(Clone, Debug, PartialEq)]
pub struct WeakAdjoint {
    /// `k̄ = λ`, of the exchange block in the pair's PNOs, `n × n`.
    pub exchange: Vec<f64>,
    /// `f̄ = sym(λ tᵀ + λᵀ t)`, of the PNOs' whole Fock block, `n × n`.
    pub fock: Vec<f64>,
    /// `−⟨λ, t⟩`, of `F_ii` and of `F_jj` each.
    pub element: f64,
}

/// The adjoint of a weak pair's amplitudes `t`, `n × n` in its PNOs of
/// `energies`, from their `t_bar`: everything the strong pairs' residuals,
/// the singles residual and the pair's own parts left.
///
/// t solves `k + f t + t f − (F_ii + F_jj) t = 0`, so its multiplier is
/// `λ = −t̄ / Δ`, `Δ_ab = f_aa + f_bb − F_ii − F_jj`, and the rest is that
/// equation's partials at fixed t. f is the diagonal of `energies`, but its
/// adjoint is whole: f turns with the PNOs.
#[debug_requires(eq!(t.len(), energies.len().pow(2)), "t is n × n")]
#[debug_requires(eq!(t_bar.len(), t.len()), "t_bar is t's shape")]
#[debug_requires(
    energies.iter().all(|&e| e + e > f_ii + f_jj),
    "every denominator is positive"
)]
#[must_use]
pub fn weak_adjoint(
    t: &[f64],
    energies: &[f64],
    f_ii: f64,
    f_jj: f64,
    t_bar: &[f64],
) -> WeakAdjoint {
    let n = energies.len();
    let square = (n, n);
    let shift = f_ii + f_jj;
    let lambda: Vec<f64> = t_bar
        .iter()
        .enumerate()
        .map(|(at, x)| -x / (energies[at % n] + energies[at / n] - shift))
        .collect();
    let mut half = matmul(&lambda, square, false, t, square, true);
    let second = matmul(&lambda, square, true, t, square, false);
    add(&mut half, 1.0, &second);
    let fock = (0..n * n)
        .map(|at| 0.5 * (half[at] + half[at / n + n * (at % n)]))
        .collect();
    WeakAdjoint {
        element: -lambda.iter().zip(t).map(|(l, t)| l * t).sum::<f64>(),
        fock,
        exchange: lambda,
    }
}
