//! The first-order amplitudes (#6594; `../README.md`, "The CCSD Hessian",
//! "The amplitudes to first order"):
//!
//! - [`weak_tangent`], the weak pairs' `t_w^v`, a division each;
//! - [`solve`], theirs and the solution of `J t^v = −R^{(v)}` over the singles
//!   and the strong pairs' doubles, by the amplitudes' own iteration.
//!
//! The iteration is `lambda`'s too, with `Jᵀ` for J. `notes/amplitudes.md` is
//! the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::{Amplitudes, DIIS, Equations};
use fb_dlpno_ccsd::linalg::{add, transposed};
use fb_dlpno_ccsd::pno_integrals::Bases;
use fb_dlpno_ccsd_gradient::adjoint::AmplitudesAdjoint;
use fb_dlpno_mp2::residual::extrapolate;

use crate::energy::WeakPoint;
use crate::residual::{InputsTangent, Point};

/// [`solve`]'s answer.
#[derive(Clone, Debug)]
pub struct AmplitudesTangent {
    /// `t^v`, every pair's: a weak one's is [`weak_tangent`]'s, a diagonal
    /// one's symmetric.
    pub t: Amplitudes,
    /// The updates made.
    pub iterations: usize,
    /// The norm of `J t^v + R^{(v)}` there.
    pub residual: f64,
}

/// `t_w^v` of every weak pair, in its canonical PNOs, `n × n`; empty for a
/// strong one. `exchange_v` has each weak pair's `k^v`, of the exchange block
/// its amplitudes `t` were made from; a strong pair's is not read.
#[debug_requires(eq!(t.t2.len(), equations.pairs.len()), "each pair has its doubles, a weak one too")]
#[debug_requires(eq!(exchange_v.len(), equations.pairs.len()), "each pair has its place")]
#[debug_requires(eq!(inputs_v.spaces.pair_fock.len(), equations.pairs.len()), "each pair has its f^v")]
#[must_use]
pub fn weak_tangent(
    equations: &Equations,
    t: &Amplitudes,
    inputs_v: &InputsTangent<'_>,
    exchange_v: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let of = |p: usize| {
        if equations.strong[p] {
            return Vec::new();
        }
        let energies = pno_energies(equations, p);
        weak_point(equations, p, &energies, inputs_v).amplitudes_tangent(&t.t2[p], &exchange_v[p])
    };
    (0..equations.pairs.len()).map(of).collect()
}

/// `t^v` at the converged amplitudes `point` is of, every input moving by
/// `inputs_v` and the weak pairs' exchange blocks by `exchange_v`, as
/// [`weak_tangent`] takes them: `t_w^v` first, then the rest from zero by
/// `x −= (J x + R^{(v)}) / Δ`, Δ the amplitudes' own, with DIIS over the last
/// [`DIIS`] of them, until the norm of `J x + R^{(v)}` is at most `residual`.
///
/// Any t has a solution, but only where R = 0 is it the derivative of the
/// amplitudes.
///
/// # Errors
///
/// [`Error::max_iterations_exceeded`] after `max_iterations` updates, naming
/// the norm reached, and [`Error::unsupported`] if the equations' `f_cut` is
/// not zero.
#[debug_requires(eq!(exchange_v.len(), point.equations.pairs.len()), "each pair has its place")]
pub fn solve(
    point: &Point<'_>,
    inputs_v: InputsTangent<'_>,
    exchange_v: &[Vec<f64>],
    residual: f64,
    max_iterations: usize,
) -> Result<AmplitudesTangent> {
    let equations = point.equations;
    let weak = weak_tangent(equations, point.t, &inputs_v, exchange_v);
    // The weak pairs' doubles are an input of the others' equations.
    let mut fixed = zeros(&equations.bases);
    for (x, weak) in fixed.t2.iter_mut().zip(&weak) {
        if !weak.is_empty() {
            x.clone_from(weak);
        }
    }
    let source = point.residual_tangent(&fixed, Some(inputs_v))?;
    let solved = iterate(
        equations,
        "first-order amplitude",
        &source,
        |x| point.residual_tangent(x, None),
        residual,
        max_iterations,
    )?;
    let mut t = solved.x;
    for (x, weak) in t.t2.iter_mut().zip(weak) {
        if !weak.is_empty() {
            *x = weak;
        }
    }
    Ok(AmplitudesTangent {
        t,
        iterations: solved.iterations,
        residual: solved.residual,
    })
}

/// The PNOs' energies of pair `p`, the diagonal of its Fock block.
pub(crate) fn pno_energies(equations: &Equations, p: usize) -> Vec<f64> {
    let space = &equations.bases.pair[p];
    space
        .fock
        .iter()
        .step_by(space.len() + 1)
        .copied()
        .collect()
}

/// Weak pair `p`'s equation, and how it moves.
pub(crate) fn weak_point<'a>(
    equations: &Equations,
    p: usize,
    energies: &'a [f64],
    inputs_v: &InputsTangent<'a>,
) -> WeakPoint<'a> {
    let [i, j] = equations.bases.pairs[p];
    let element_v = |i: usize| inputs_v.lmo_fock[i + equations.bases.n_lmo * i];
    WeakPoint {
        energies,
        shift: equations.fock_diagonal[i] + equations.fock_diagonal[j],
        fock_v: &inputs_v.spaces.pair_fock[p],
        shift_v: element_v(i) + element_v(j),
    }
}

/// Zero amplitudes over `bases`' spaces.
fn zeros(bases: &Bases) -> Amplitudes {
    let AmplitudesAdjoint { t1, t2 } = AmplitudesAdjoint::zeros(bases);
    Amplitudes { t1, t2 }
}

/// [`iterate`]'s answer.
pub(crate) struct Iterated {
    /// The solution, a weak pair's zeros.
    pub(crate) x: Amplitudes,
    /// `s + A x` as `operator` returns it, a weak pair's in it if it has one.
    pub(crate) left: Amplitudes,
    pub(crate) iterations: usize,
    /// The norm of `left` over the singles and the strong pairs' doubles.
    pub(crate) residual: f64,
}

/// `A x + s = 0` over the singles and the strong pairs' doubles, from x = 0:
/// `Equations::updated` with DIIS. `source` is s and `operator` A, J or its
/// transpose; of either's `t_ii` the symmetric part is taken, and the weak
/// pairs of neither are read. `what` names the equations in the error.
///
/// `ccsd_gradient::lambda::solve` is this loop with the energy's own
/// right-hand side made inside.
pub(crate) fn iterate(
    equations: &Equations,
    what: &str,
    source: &Amplitudes,
    operator: impl Fn(&Amplitudes) -> Result<Amplitudes>,
    residual: f64,
    max_iterations: usize,
) -> Result<Iterated> {
    let mut x = zeros(&equations.bases);
    let mut history = Vec::new();
    let mut iterations = 0;
    loop {
        let mut left = source.clone();
        if iterations > 0 {
            let of_x = operator(&x)?;
            let to = left.t1.iter_mut().chain(&mut left.t2);
            to.zip(of_x.t1.iter().chain(&of_x.t2))
                .for_each(|(x, y)| add(x, 1.0, y));
        }
        let r = strong(equations, left.clone());
        let norm = r.t1.iter().chain(&r.t2).flatten().map(|x| x * x);
        let norm = norm.sum::<f64>().sqrt();
        if norm <= residual {
            return Ok(Iterated {
                x,
                left,
                iterations,
                residual: norm,
            });
        }
        if iterations == max_iterations {
            return Err(Error::max_iterations_exceeded(format!(
                "the DLPNO-CCSD {what} equations' residual is {norm:e}, above {residual:e}, \
                 after {max_iterations} updates"
            )));
        }
        let next = equations.updated(&x, &r);
        let blocks = |x: Amplitudes| x.t1.into_iter().chain(x.t2).collect::<Vec<_>>();
        history.push((blocks(next), blocks(r)));
        if history.len() > DIIS {
            history.remove(0);
        }
        let mut new = extrapolate(&mut history);
        x.t2 = new.split_off(equations.bases.n_lmo);
        x.t1 = new;
        iterations += 1;
    }
}

/// `x` over what has a residual: a weak pair's doubles left out, and the
/// symmetric part of a diagonal pair's.
pub(crate) fn strong(equations: &Equations, mut x: Amplitudes) -> Amplitudes {
    for (p, x) in x.t2.iter_mut().enumerate() {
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
    x
}
