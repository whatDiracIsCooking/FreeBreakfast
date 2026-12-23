//! The local MP2 residual in PNOs, the energy and the Jacobi–DIIS solver
//! (#5529; paper I, Eqs. 13–14; `../README.md`, "The pipeline", step 8).
//!
//! For each kept pair ij, i ≤ j, the unknown is `T^ij`, `n_ij × n_ij` in
//! the pair's own PNOs (column-major; `T^ji = T^ijᵀ`, so `T^ii` is
//! symmetric). The residual:
//!
//! `R^ij = K^ij + (ε_a + ε_b − F_ii − F_jj) T^ij
//!         − Σ_{k≠i} F_ik S^{ij,kj} T^kj S^{kj,ij}
//!         − Σ_{k≠j} F_kj S^{ij,ik} T^ik S^{ik,ij}`
//!
//! the parenthesis multiplying element (a, b), each k sum over the
//! partners the pair lists, a term skipped when `|F_ik| < f_cut`. The
//! energy (Eq. 14) is `E = Σ_{i≤j} (1 + δ_ij)⁻¹ Σ_ab K^ij_ab (4 T^ij_ab −
//! 2 T^ij_ba)`, `pno::pair_energy` summed.
//!
//! - [`Equations`]: the inputs, plain per-pair arrays ([`Pair`]) and the
//!   partners each pair couples to ([`Partner`]), with the occupied Fock
//!   in LMOs and `f_cut`. The module computes no integral and builds no
//!   domain.
//! - [`residual`], [`energy`], [`jacobi`]: Eq. 13, Eq. 14, and one update
//!   `T^ij_ab −= R^ij_ab / (ε_a + ε_b − F_ii − F_jj)`.
//! - [`solve`]: Jacobi updates with DIIS over every pair's amplitudes,
//!   from `T = 0`, until the largest residual element is at most
//!   [`Solver::tolerance`]; running out of iterations is an error.
//!
//! `notes/residual.md` is the account, the Hylleraas functional among it.

use contracts::requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::linalg::{cholesky_solve, matmul};
use crate::pno::pair_energy;

/// One coupling of a pair: the occupied index k and the pair it reaches.
#[derive(Clone, Debug)]
pub struct Partner {
    /// The occupied orbital k of the term, `F_ik` (a `kj` partner) or
    /// `F_kj` (an `ik` partner).
    pub k: usize,
    /// The index, in [`Equations::pairs`], of the partner pair: `{k, j}`
    /// for a `kj` partner, `{i, k}` for an `ik` one, stored with its
    /// smaller index first like every pair.
    pub pair: usize,
    /// `S^{ij,kl} = d^ijᵀ S̃_{ij,kl} d^kl`, column-major `n_ij × n_kl`: the
    /// overlap of this pair's PNOs (rows) with the partner's (columns).
    /// `S^{kl,ij}` is its transpose.
    pub overlap: Vec<f64>,
}

/// One kept pair's inputs, in its own PNOs.
#[derive(Clone, Debug)]
pub struct Pair {
    /// The pair's first LMO, `i <= j`.
    pub i: usize,
    /// The pair's second LMO.
    pub j: usize,
    /// `K^ij` in the PNOs, column-major `n_ij × n_ij` (symmetric for
    /// i = j): `pno::Pair`'s exchange block.
    pub exchange: Vec<f64>,
    /// The PNO energies ε_a, `n_ij` of them.
    pub energies: Vec<f64>,
    /// The terms `F_ik S^{ij,kj} T^kj S^{kj,ij}`, k ≠ i: one per pair
    /// `{k, j}` in the list.
    pub kj: Vec<Partner>,
    /// The terms `F_kj S^{ij,ik} T^ik S^{ik,ij}`, k ≠ j: one per pair
    /// `{i, k}` in the list.
    pub ik: Vec<Partner>,
}

impl Pair {
    /// `n_ij`, the pair's PNOs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// The pair has no PNO.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }
}

/// The residual equations of every kept pair.
#[derive(Clone, Debug)]
pub struct Equations {
    /// The valence occupied LMOs, `n_occ`.
    pub n_occupied: usize,
    /// The occupied Fock `F_ik` in the LMOs, column-major `n_occ × n_occ`,
    /// symmetric.
    pub fock: Vec<f64>,
    /// The kept pairs.
    pub pairs: Vec<Pair>,
    /// A coupling `F_ik` is skipped when `|F_ik| < f_cut`
    /// (`Thresholds::f_cut`); zero sums every one.
    pub f_cut: f64,
}

/// The solver's controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solver {
    /// Converged when the largest residual element, in magnitude, is at
    /// most this, hartree.
    pub tolerance: f64,
    /// The most Jacobi updates; needing more is
    /// [`Error::max_iterations_exceeded`].
    pub max_iterations: usize,
    /// The DIIS subspace: the most recent updates extrapolated over; 0 or
    /// 1 is plain Jacobi.
    pub diis: usize,
}

impl Default for Solver {
    /// 1e-9 on the largest residual element, 100 updates, DIIS over 8.
    fn default() -> Self {
        Solver {
            tolerance: 1e-9,
            max_iterations: 100,
            diis: 8,
        }
    }
}

/// The converged amplitudes and their energy.
#[derive(Clone, Debug)]
pub struct Solution {
    /// `T^ij`, one per pair of [`Equations::pairs`], in its order.
    pub amplitudes: Vec<Vec<f64>>,
    /// Eq. 14 at [`Solution::amplitudes`], hartree.
    pub energy: f64,
    /// The Jacobi updates made.
    pub iterations: usize,
    /// The largest residual element at the amplitudes returned.
    pub residual: f64,
}

/// Every pair's residual `R^ij` (Eq. 13) at the amplitudes `t` (one
/// column-major `n_ij × n_ij` array per pair, in [`Equations::pairs`]'
/// order), each column-major `n_ij × n_ij`. One rayon task per pair.
#[requires(consistent(equations), "the pair list is consistent")]
#[requires(eq!(t.len(), equations.pairs.len()), "t holds one block per pair")]
#[requires(
    t.iter().zip(&equations.pairs).all(|(t, p)| t.len() == p.len() * p.len()),
    "each block is its pair's n × n"
)]
#[must_use]
pub fn residual(equations: &Equations, t: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..equations.pairs.len())
        .into_par_iter()
        .map(|p| pair_residual(equations, t, p))
        .collect()
}

/// The energy of Eq. 14 at the amplitudes `t`: [`pair_energy`] summed over
/// the pairs.
#[requires(eq!(t.len(), equations.pairs.len()), "t holds one block per pair")]
#[requires(
    t.iter().zip(&equations.pairs).all(|(t, p)| t.len() == p.len() * p.len()),
    "each block is its pair's n × n"
)]
#[must_use]
pub fn energy(equations: &Equations, t: &[Vec<f64>]) -> f64 {
    equations
        .pairs
        .iter()
        .zip(t)
        .map(|(pair, t)| pair_energy(&pair.exchange, t, pair.len(), pair.i == pair.j))
        .sum()
}

/// One Jacobi update of the amplitudes `t` by their residual `r`:
/// `T^ij_ab − R^ij_ab / (ε_a + ε_b − F_ii − F_jj)`.
#[requires(consistent(equations), "the pair list is consistent")]
#[requires(positive_denominators(equations), "every denominator is positive")]
#[requires(eq!(t.len(), equations.pairs.len()), "t holds one block per pair")]
#[requires(eq!(r.len(), equations.pairs.len()), "r holds one block per pair")]
#[requires(
    t.iter().zip(r).zip(&equations.pairs).all(|((t, r), p)| {
        t.len() == p.len() * p.len() && r.len() == t.len()
    }),
    "each block is its pair's n × n"
)]
#[must_use]
pub fn jacobi(equations: &Equations, t: &[Vec<f64>], r: &[Vec<f64>]) -> Vec<Vec<f64>> {
    equations
        .pairs
        .iter()
        .zip(t.iter().zip(r))
        .map(|(pair, (t, r))| {
            let n = pair.len();
            let shift = fock(equations, pair.i, pair.i) + fock(equations, pair.j, pair.j);
            let mut out = t.clone();
            for b in 0..n {
                for a in 0..n {
                    out[a + b * n] -= r[a + b * n] / (pair.energies[a] + pair.energies[b] - shift);
                }
            }
            out
        })
        .collect()
}

/// The amplitudes solving `R(T) = 0`: Jacobi updates from `T = 0`, each
/// extrapolated by DIIS (Pulay's, the residuals as error vectors) over the
/// last `solver.diis` updates, until the largest residual element is at
/// most `solver.tolerance`.
///
/// # Errors
///
/// [`Error::max_iterations_exceeded`] when `solver.max_iterations`
/// updates leave a residual element above the tolerance, and
/// [`Error::divergence`] when the residual is no longer finite.
#[requires(consistent(equations), "the pair list is consistent")]
#[requires(positive_denominators(equations), "every denominator is positive")]
pub fn solve(equations: &Equations, solver: &Solver) -> Result<Solution> {
    let mut t: Vec<Vec<f64>> = equations
        .pairs
        .iter()
        .map(|p| vec![0.0; p.len() * p.len()])
        .collect();
    // The recent updates and the residuals they were made from, oldest
    // first.
    let mut history: Vec<(Blocks, Blocks)> = Vec::new();
    for iteration in 0..=solver.max_iterations {
        let r = residual(equations, &t);
        let largest = max_abs(&r);
        if !largest.is_finite() {
            return Err(Error::divergence(format!(
                "the residual is not finite after {iteration} updates"
            )));
        }
        if largest <= solver.tolerance {
            return Ok(Solution {
                energy: energy(equations, &t),
                amplitudes: t,
                iterations: iteration,
                residual: largest,
            });
        }
        if iteration == solver.max_iterations {
            return Err(Error::max_iterations_exceeded(format!(
                "the largest residual element is {largest:e} after {iteration} updates, \
                 above the tolerance {:e}",
                solver.tolerance
            )));
        }
        let updated = jacobi(equations, &t, &r);
        history.push((updated, r));
        if history.len() > solver.diis.max(1) {
            history.remove(0);
        }
        t = extrapolate(&mut history);
    }
    unreachable!("the loop returns at its last iteration")
}

/// One column-major block per pair: amplitudes or residuals.
type Blocks = Vec<Vec<f64>>;

/// `R^ij` of the pair at index `p`.
fn pair_residual(equations: &Equations, t: &[Vec<f64>], p: usize) -> Vec<f64> {
    let pair = &equations.pairs[p];
    let n = pair.len();
    let shift = fock(equations, pair.i, pair.i) + fock(equations, pair.j, pair.j);
    let mut r = pair.exchange.clone();
    for b in 0..n {
        for a in 0..n {
            r[a + b * n] += (pair.energies[a] + pair.energies[b] - shift) * t[p][a + b * n];
        }
    }
    // A kj partner's T^kj is the stored block of {k, j} when it is stored
    // as (k, j), else its transpose; an ik partner's T^ik likewise.
    let terms = pair
        .kj
        .iter()
        .map(|partner| (partner, fock(equations, pair.i, partner.k), partner.k))
        .chain(
            pair.ik
                .iter()
                .map(|partner| (partner, fock(equations, partner.k, pair.j), pair.i)),
        );
    for (partner, f, first) in terms {
        if f.abs() < equations.f_cut {
            continue;
        }
        let other = &equations.pairs[partner.pair];
        let m = other.len();
        let transposed = other.i != first;
        // S T^kl Sᵀ: (S op(T)) Sᵀ.
        let st = matmul(
            &partner.overlap,
            (n, m),
            false,
            &t[partner.pair],
            (m, m),
            transposed,
        );
        let term = matmul(&st, (n, m), false, &partner.overlap, (n, m), true);
        r.iter_mut().zip(&term).for_each(|(x, y)| *x -= f * y);
    }
    r
}

/// The next amplitudes: the DIIS combination `Σ c_m T_m` of the updates
/// in `history`, `c` minimizing `|Σ c_m R_m|` with `Σ c_m = 1`, so
/// `c ∝ B⁻¹ 1` for the Gram matrix `B_mn = ⟨R_m, R_n⟩`. A `B` that is not
/// numerically positive definite loses its oldest vector until it is; one
/// vector left is its update alone.
pub fn extrapolate(history: &mut Vec<(Blocks, Blocks)>) -> Blocks {
    while history.len() > 1 {
        let m = history.len();
        let mut gram = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..=a {
                let value = dot(&history[a].1, &history[b].1);
                gram[a + b * m] = value;
                gram[b + a * m] = value;
            }
        }
        // Scaled to a unit largest diagonal, so the Cholesky factor's
        // failure means rank deficiency, not the residuals' size.
        let scale = (0..m).fold(0.0_f64, |s, a| s.max(gram[a + a * m]));
        gram.iter_mut().for_each(|x| *x /= scale);
        if let Ok(c) = cholesky_solve(&gram, m, &vec![1.0; m], 1) {
            let total: f64 = c.iter().sum();
            if total.is_finite() && total != 0.0 {
                let mut t: Vec<Vec<f64>> =
                    history[0].0.iter().map(|b| vec![0.0; b.len()]).collect();
                for (weight, (update, _)) in c.iter().zip(history.iter()) {
                    let weight = weight / total;
                    for (out, block) in t.iter_mut().zip(update) {
                        out.iter_mut()
                            .zip(block)
                            .for_each(|(x, y)| *x += weight * y);
                    }
                }
                return t;
            }
        }
        history.remove(0);
    }
    history[0].0.clone()
}

/// `F_pq`.
fn fock(equations: &Equations, p: usize, q: usize) -> f64 {
    equations.fock[p + q * equations.n_occupied]
}

/// `Σ ⟨a^ij, b^ij⟩` over the pairs' blocks.
fn dot(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>())
        .sum()
}

/// The largest element of every pair's block, in magnitude.
fn max_abs(r: &[Vec<f64>]) -> f64 {
    r.iter().flatten().fold(
        0.0_f64,
        |m, x| if x.is_nan() { f64::NAN } else { m.max(x.abs()) },
    )
}

/// Every pair's denominator `ε_a + ε_b − F_ii − F_jj` is positive: its
/// smallest, `2 min ε − F_ii − F_jj`, is.
fn positive_denominators(equations: &Equations) -> bool {
    equations.pairs.iter().all(|pair| {
        let shift = fock(equations, pair.i, pair.i) + fock(equations, pair.j, pair.j);
        pair.energies.iter().all(|&e| e + e > shift)
    })
}

/// The pair list is one the residual can read: the Fock is `n_occ ×
/// n_occ`; each pair has `i <= j < n_occ`, an `n_ij × n_ij` exchange
/// block; each partner names a pair of the list that is `{k, j}` (k ≠ i)
/// or `{i, k}` (k ≠ j), with an `n_ij × n_kl` overlap.
fn consistent(equations: &Equations) -> bool {
    let n_occ = equations.n_occupied;
    let pairs = &equations.pairs;
    let is = |q: usize, a: usize, b: usize| {
        q < pairs.len() && pairs[q].i == a.min(b) && pairs[q].j == a.max(b)
    };
    equations.fock.len() == n_occ * n_occ
        && pairs.iter().all(|pair| {
            let n = pair.len();
            pair.i <= pair.j
                && pair.j < n_occ
                && pair.exchange.len() == n * n
                && pair.kj.iter().all(|partner| {
                    partner.k != pair.i
                        && is(partner.pair, partner.k, pair.j)
                        && partner.overlap.len() == n * pairs[partner.pair].len()
                })
                && pair.ik.iter().all(|partner| {
                    partner.k != pair.j
                        && is(partner.pair, pair.i, partner.k)
                        && partner.overlap.len() == n * pairs[partner.pair].len()
                })
        })
}
