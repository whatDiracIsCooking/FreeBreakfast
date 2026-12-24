//! The first-order multipliers (#6595; `../README.md`, "The CCSD Hessian",
//! "The multipliers to first order"):
//!
//! - [`source`], `s^v = (∂E_CCSD/∂t)^v + (Jᵀ)^v λ` at fixed λ, no solve in it:
//!   all that the interchange takes;
//! - [`weak_tangent`], the weak pairs' `λ_w^v` and what it makes, from
//!   whatever `t̄_w^v` it is given;
//! - [`solve`], the strong part of `Jᵀ λ^v = −s^v` by `amplitudes`' iteration,
//!   then the weak pairs'.
//!
//! `notes/lambda.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::Amplitudes;
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint};
use fb_dlpno_ccsd_gradient::energy::WeakAdjoint;
use fb_dlpno_ccsd_gradient::lambda::Multipliers;
use fb_dlpno_ccsd_gradient::residual;

use crate::amplitudes::{iterate, pno_energies, strong, weak_point};
use crate::energy::energy_adjoint_tangent;
use crate::residual::{Along, InputsTangent, Reverse};

/// `s^v`, the derivative of `∂L/∂t = ∂E_CCSD/∂t + Jᵀ λ` along v at fixed λ,
/// `reverse` being at t and λ and `along` along `t^v`, a weak pair's in it,
/// and every input. A weak pair's is its `t̄_w^v` at `λ^v = 0`; a diagonal
/// pair's is as it falls, and has a meaning in its symmetric part.
///
/// # Errors
///
/// [`Error::unsupported`] if the equations' `f_cut` is not zero, or for an
/// `along` with its inputs at rest.
pub fn source(reverse: &Reverse<'_>, along: &Along<'_>) -> Result<AmplitudesAdjoint> {
    let inputs_v = inputs(along)?;
    let blocks_v = |v: &PairBlocks| BlocksAdjoint {
        ov: v.ov.clone(),
        ..BlocksAdjoint::zeros(0, 0, 0)
    };
    // The energy reads the undressed B_kc alone.
    let blocks_v: Vec<BlocksAdjoint> = inputs_v.pairs.iter().map(blocks_v).collect();
    let mut out = energy_adjoint_tangent(
        reverse.point.equations,
        (&blocks_v, inputs_v.spaces),
        [reverse.point.t, along.t],
    );
    out.add(&reverse.transpose_tangent(along, None)?);
    Ok(out)
}

/// The derivative of every weak pair's `weak_adjoint`, `weak` being the
/// reference's, `Multipliers::weak`, from `t̄_w^v` in `t_bar_v`:
/// [`source`]'s, with `Jᵀ λ^v` added unless `λ^v` is left out. `None` for a
/// strong pair.
///
/// # Errors
///
/// [`Error::unsupported`] for an `along` with its inputs at rest.
#[debug_requires(eq!(weak.len(), reverse.point.equations.pairs.len()), "each pair has its place")]
#[debug_requires(eq!(t_bar_v.len(), weak.len()), "each pair has its adjoint's tangent")]
pub fn weak_tangent(
    reverse: &Reverse<'_>,
    along: &Along<'_>,
    weak: &[Option<WeakAdjoint>],
    t_bar_v: &[Vec<f64>],
) -> Result<Vec<Option<WeakAdjoint>>> {
    let inputs_v = inputs(along)?;
    let equations = reverse.point.equations;
    let of = |(p, weak): (usize, &Option<WeakAdjoint>)| {
        let weak = weak.as_ref()?;
        let energies = pno_energies(equations, p);
        let t = [&reverse.point.t.t2[p][..], &along.t.t2[p]];
        let at = weak_point(equations, p, &energies, &inputs_v);
        Some(at.adjoint_tangent(t, weak, &t_bar_v[p]))
    };
    Ok(weak.iter().enumerate().map(of).collect())
}

/// `λ^v` at the multipliers `reverse` is of, `weak` the weak pairs' there:
/// `Jᵀ λ^v = −s^v` over the singles and the strong pairs' doubles by
/// `λ −= (Jᵀ λ + s^v) / Δ` with DIIS from zero, until the norm of
/// `Jᵀ λ^v + s^v` is at most `residual`, then [`weak_tangent`] of that sum.
///
/// The answer is [`Multipliers`] with every field's derivative: a diagonal
/// pair's `Λ_ii^v` symmetric, a weak pair's place in `lambda` empty.
///
/// # Errors
///
/// [`Error::max_iterations_exceeded`] after `max_iterations` updates, naming
/// the norm reached, and as [`source`].
#[debug_requires(eq!(weak.len(), reverse.point.equations.pairs.len()), "each pair has its place")]
pub fn solve(
    reverse: &Reverse<'_>,
    along: &Along<'_>,
    weak: &[Option<WeakAdjoint>],
    residual: f64,
    max_iterations: usize,
) -> Result<Multipliers> {
    let equations = reverse.point.equations;
    let as_amplitudes = |x: AmplitudesAdjoint| Amplitudes { t1: x.t1, t2: x.t2 };
    let source = as_amplitudes(source(reverse, along)?);
    // Jᵀ itself does not move here.
    let point = residual::Point::new(equations, reverse.point.t);
    let solved = iterate(
        equations,
        "first-order Λ",
        &source,
        |x| Ok(as_amplitudes(point.transpose(x)?)),
        residual,
        max_iterations,
    )?;
    Ok(Multipliers {
        weak: weak_tangent(reverse, along, weak, &solved.left.t2)?,
        lambda: strong(equations, solved.x),
        iterations: solved.iterations,
        residual: solved.residual,
    })
}

fn inputs<'v>(along: &Along<'v>) -> Result<InputsTangent<'v>> {
    along.inputs.ok_or_else(|| {
        Error::unsupported("the multipliers' source is of a direction in the inputs")
    })
}
