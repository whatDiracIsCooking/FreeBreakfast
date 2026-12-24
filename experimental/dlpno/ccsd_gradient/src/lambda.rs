//! The Λ equations in the pair spaces (#6223; `../README.md`, "The CCSD
//! gradient", "The Lagrangian"): `∂E_CCSD/∂t + Jᵀ λ = 0` over the singles and
//! the strong pairs' doubles, J the derivative of the truncated residual, by
//! the amplitudes' own iteration; and, at the solution, each weak pair's
//! multiplier, a division.
//!
//! `notes/lambda.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::{Amplitudes, DIIS, Equations};
use fb_dlpno_ccsd::linalg::{add, transposed};
use fb_dlpno_mp2::residual::extrapolate;

use crate::adjoint::AmplitudesAdjoint;
use crate::energy::{WeakAdjoint, pair_energy_adjoint, weak_adjoint};
use crate::residual::Point;

/// The norm of `∂L/∂t` the gradient's multipliers are solved to.
pub const RESIDUAL: f64 = 1e-12;

/// The updates [`solve`] is given at that norm.
pub const MAX_ITERATIONS: usize = 100;

/// [`solve`]'s answer.
#[derive(Clone, Debug)]
pub struct Multipliers {
    /// `λ_i`, per LMO, and `Λ_p`, per pair: the residual's shape, a weak
    /// pair's empty, a diagonal pair's symmetric. A pair is stored once, so
    /// an off-diagonal `Λ_p` is of that one residual.
    pub lambda: Amplitudes,
    /// Per pair, a weak one's multiplier through its amplitudes' division;
    /// `None` for a strong one.
    pub weak: Vec<Option<WeakAdjoint>>,
    /// The updates made.
    pub iterations: usize,
    /// The norm of `∂L/∂t` there, over the singles and the strong pairs'
    /// doubles.
    pub residual: f64,
}

/// `∂E_CCSD/∂t` at `t`, the strong pairs' energies': the equations'
/// right-hand side.
#[must_use]
pub fn energy_adjoint(equations: &Equations, t: &Amplitudes) -> AmplitudesAdjoint {
    let mut out = AmplitudesAdjoint::zeros(&equations.bases);
    for p in 0..equations.pairs.len() {
        pair_energy_adjoint(equations, p, t, &mut out, None);
    }
    out
}

/// The multipliers at converged amplitudes `t`: Jacobi updates
/// `λ − (∂L/∂t) / Δ` over the amplitudes' own `Δ`, from `λ = 0`, with DIIS
/// over the last [`DIIS`] of them, until the norm of `∂L/∂t` is at most
/// `residual`. Any `t` has a solution, but only at converged ones is it the
/// multiplier of the energy.
///
/// # Errors
///
/// [`Error::max_iterations_exceeded`] after `max_iterations` updates, naming
/// the norm reached, and `Error::unsupported` if the equations' `f_cut` is
/// not zero.
#[debug_requires(eq!(t.t2.len(), equations.pairs.len()), "each pair has its doubles, a weak one too")]
pub fn solve(
    equations: &Equations,
    t: &Amplitudes,
    residual: f64,
    max_iterations: usize,
) -> Result<Multipliers> {
    let bases = &equations.bases;
    let point = Point::new(equations, t);
    let source = energy_adjoint(equations, t);
    let zeros = AmplitudesAdjoint::zeros(bases);
    let mut lambda = strong(equations, zeros);
    let mut history = Vec::new();
    let mut iterations = 0;
    loop {
        // ∂L/∂t, of which the energy's part is all there is at λ = 0.
        let mut bar = source.clone();
        if iterations > 0 {
            bar.add(&point.transpose(&lambda)?);
        }
        let r = strong(equations, bar.clone());
        let norm = r.t1.iter().chain(&r.t2).flatten().map(|x| x * x);
        let norm = norm.sum::<f64>().sqrt();
        if norm <= residual {
            let weak = |p: usize| {
                (!equations.strong[p]).then(|| weak_multiplier(equations, p, t, &bar.t2[p]))
            };
            return Ok(Multipliers {
                lambda,
                weak: (0..equations.pairs.len()).map(weak).collect(),
                iterations,
                residual: norm,
            });
        }
        if iterations == max_iterations {
            return Err(Error::max_iterations_exceeded(format!(
                "the DLPNO-CCSD Λ equations' residual is {norm:e}, above {residual:e}, after \
                 {max_iterations} updates"
            )));
        }
        let next = equations.updated(&lambda, &r);
        let blocks = |x: Amplitudes| x.t1.into_iter().chain(x.t2).collect::<Vec<_>>();
        history.push((blocks(next), blocks(r)));
        if history.len() > DIIS {
            history.remove(0);
        }
        let mut new = extrapolate(&mut history);
        lambda.t2 = new.split_off(bases.n_lmo);
        lambda.t1 = new;
        iterations += 1;
    }
}

/// `bar` over what has a residual: a weak pair's doubles left out, and
/// `sym(t̄_ii)` for a diagonal pair.
fn strong(equations: &Equations, bar: AmplitudesAdjoint) -> Amplitudes {
    let AmplitudesAdjoint { t1, mut t2 } = bar;
    for (p, x) in t2.iter_mut().enumerate() {
        let [i, j] = equations.bases.pairs[p];
        if !equations.strong[p] {
            x.clear();
        } else if i == j {
            let n = equations.bases.pair[p].len();
            let turned = transposed(x, (n, n));
            add(x, 1.0, &turned);
            x.iter_mut().for_each(|x| *x *= 0.5);
        }
    }
    Amplitudes { t1, t2 }
}

/// Weak pair `p`'s, in its canonical PNOs, from its whole `t̄`.
fn weak_multiplier(equations: &Equations, p: usize, t: &Amplitudes, t_bar: &[f64]) -> WeakAdjoint {
    let space = &equations.bases.pair[p];
    let diagonal = space.fock.iter().step_by(space.len() + 1);
    let energies: Vec<f64> = diagonal.copied().collect();
    let [f_ii, f_jj] = equations.bases.pairs[p].map(|i| equations.fock_diagonal[i]);
    weak_adjoint(&t.t2[p], &energies, f_ii, f_jj, t_bar)
}
