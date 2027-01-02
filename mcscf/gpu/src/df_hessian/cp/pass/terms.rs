//! What follows the response's passes: the columns-only exit, one root's
//! response, and a state average's root's terms and their sum.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;

use super::super::super::sa::{FIELD_TERMS, OperatorTerms, RotationAt};
use super::super::super::{Mix, Sa, matrices};
use super::super::{CpOutput, CpZ};
use super::{Asked, CpAt, Extents, First, PointTenants, RootPass, operator_at, point_at};
use crate::derivative::Point;
use crate::hessian_response::{Columns, DIPOLE, RESPONSE_TERMS};
use crate::sa_terms::Rhs;
use crate::third_derivative::Rotations;

/// The columns-only exit: with a mix D_x a_s into `d_a` and each further
/// multiplier's z·H_r·λ^x into `into`.
fn columns_exit(mix: Option<&Mix<'_>>, z_g_x: &[f64], d_a: &mut [f64], into: &mut [f64]) -> Status {
    match mix {
        Some(mix) => {
            mix.moved(z_g_x, d_a);
            if !into.is_empty() {
                mix.extra_moved(into)?;
            }
        }
        None if !into.is_empty() => {
            return Err(Error::config(
                "the casscf_hessian_response step: further multipliers' z·H_r·λ^x \
                 are a dynamic weights' mix's, and the weights are fixed",
            ));
        }
        None => {}
    }
    Ok(())
}

/// What follows the passes: nothing for the cubic and a path, the
/// columns-only exit, one root's response, or a state average's root's
/// terms and their sum.
pub(super) fn root_terms(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    t: &mut PointTenants<'_>,
    mut asked: Asked<'_, '_>,
    out: &mut CpOutput<'_>,
) -> Status {
    let Extents {
        n: m,
        dim,
        count,
        n3,
        nx,
        x2,
        ..
    } = at.e;
    let x = at.x;
    if asked.cubic.is_some() || asked.path.is_some() {
        return Ok(());
    }
    if let Some((_, into)) = &mut asked.columns_only {
        return columns_exit(t.mix.as_ref(), x.stacks.z_g_x, out.d_a, into);
    }

    let [rhs_orbital, rhs_ci, _] = x.stacks.rhs;
    if at.e.r == 1 {
        let _response = scope!("response");
        one_root(out, rhs_orbital, rhs_ci, count, dim, n3);
        return Ok(());
    }

    // A state average's root: L_xλ Λ and Λᵀ T(·, Λ, z) over the operator
    // at casscf_response's z.
    let z = x.z.as_ref().ok_or_else(|| {
        Error::config(
            "the casscf_hessian_response step: a state average's root reads \
             casscf_response's z, which the plan does not hold",
        )
    })?;
    let (block, sa) = t.root.terms()?;
    let on = RootPass {
        block,
        mix: &mut t.mix,
        squares: &mut t.squares,
        share: None,
    };
    average_terms(at, held, on, sa, z, &mut *asked.first, out)?;
    // The eliminated pairs' term ("Root rotations"), root I's read out,
    // from F^I, ppaa, papa and the roots at the average's weights, which
    // name the pairs; zero when none holding I is equal; the field's too.
    let _rotation = scope!(info, "rotation");
    let matrices = matrices(&mut t.matrices, (m, count));
    let point = point_at(at, &matrices, &t.gamma, &t.gamma2);
    let spot = rotation_at(at, &point, &out.lambda_orbital[..]);
    sa.rotation_term(held, &spot, &mut out.terms[3 * x2..4 * x2])?;
    // With dynamic weights H′ and H″ (`mix`'s), the field's before its block
    // sums its terms; none in the control with the corrections off.
    let f2 = n3 * DIPOLE;
    if let (Some(mix), Some(beta)) = (&mut t.mix, at.e.dynamic) {
        let terms = &mut out.terms[RESPONSE_TERMS.len() * x2..];
        let fields = &mut out.field_terms[FIELD_TERMS.len() * f2..];
        let on = x.corrections.then_some(beta);
        let (energies, g) = ((on, x.energies), z.roots[3]);
        let stacks = (x.stacks.energy_x, x.stacks.z_g_x);
        mix.corrections(energies, g, stacks, out.g_lambda, (terms, fields));
    }
    if let Some(squares) = &t.squares {
        let spot = rotation_at(at, &point, &out.lambda_orbital[..]);
        sa.rotation_field(held, &spot, &mut out.field_terms[..])?;
        Sa::split(
            squares,
            n3,
            nx,
            &mut out.terms[..],
            &mut out.field_terms[..],
            &mut out.field[..],
        );
    }
    response_sum(out, n3, x2);
    Ok(())
}

/// A state average's root's operator terms: L_xλ Λ and Λᵀ T(·, Λ, z)
/// over the operator at z, and with the field's tenants L_xF's.
fn average_terms(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    on: RootPass<'_, '_, '_>,
    sa: &mut Sa<'_>,
    z: &CpZ<'_>,
    first: &mut First<'_>,
    out: &mut CpOutput<'_>,
) -> Status {
    let Extents {
        r,
        dim,
        count,
        n3,
        nx,
        x2,
        ..
    } = at.e;
    let (weights, one_hot) = (at.x.weights, at.x.one_hot);
    let RootPass {
        block,
        mix,
        squares,
        ..
    } = on;
    // The root's own right-hand sides, with dynamic weights the mix v's
    // over every pair, which the converged weights name as they do Λ's.
    let [orbital, ci, theta] = at.x.stacks.root_rhs;
    let rhs = Rhs {
        orbital,
        ci,
        theta,
        weights: if mix.is_some() { weights } else { one_hot },
    };
    let lambda = (
        &out.lambda_orbital[..],
        &out.lambda_ci[..],
        &out.lambda_theta[..],
    );
    let columns = Columns::new(lambda, (count, dim * r), nx);
    let (lxl, rest) = out.terms.split_at_mut(x2);
    let (rest, _) = rest.split_at_mut(2 * x2);
    let (f2, xn) = (n3 * DIPOLE, n3 * nx);
    let (lxl, third, lxf): (&mut [f64], &mut [f64], &mut [f64]) = match squares {
        Some(squares) => {
            let (lxl, third) = squares[nx * nx..].split_at_mut(xn);
            (lxl, &mut third[..xn], &mut out.field_terms[f2..2 * f2])
        }
        None => (lxl, &mut rest[x2..], &mut []),
    };
    first(sa.first_derivatives());
    sa.operator_terms(
        block,
        &operator_at(at, z, weights, Rotations::Unequal, &columns, &rhs),
        held,
        OperatorTerms { lxl, third, lxf },
        None,
    )
}

/// Where a root's rotation terms are taken: `point`, root I and Λ's
/// orbital part.
#[expect(clippy::float_cmp, reason = "a one-hot weight is the literal 1.0")]
fn rotation_at<'a, 'p>(
    at: &CpAt<'a>,
    point: &'a Point<'p>,
    lambda_orbital: &'a [f64],
) -> RotationAt<'a, 'p> {
    let x = at.x;
    RotationAt {
        sets: at.sets,
        point,
        energies: x.energies,
        root: x.one_hot.iter().position(|w| *w == 1.0).unwrap_or(0),
        n3: at.e.n3,
        hamiltonian: x.stacks.hamiltonian,
        lambda_orbital,
    }
}

/// The response into `out`: L_xλ Λ, its transpose, and every other term.
fn response_sum(out: &mut CpOutput<'_>, n3: usize, x2: usize) {
    for (at, e) in out.response.iter_mut().enumerate() {
        let (x, y) = (at / n3, at % n3);
        *e = out.terms[y * n3 + x]
            + (out.terms.chunks_exact(x2))
                .map(|term| term[at])
                .sum::<f64>();
    }
}

/// One root's response into `out` (`docs/casscf_hessian.md`, "The
/// state-specific Hessian", "The dipole derivative"): `E_xλ λ^y = G^x_o ·
/// λ^y_o + G^x_c · λ^y_c` of the right-hand sides `(G_o, G_c)`, `count`
/// and `dim` a column, over the `n3` coordinates, and the field's E_xλ
/// λ^F, the same at y = F_c, the stacks' last three columns.
fn one_root(
    out: &mut CpOutput<'_>,
    rhs_orbital: &[f64],
    rhs_ci: &[f64],
    count: usize,
    dim: usize,
    n3: usize,
) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    let (lambda_o, lambda_c) = (&*out.lambda_orbital, &*out.lambda_ci);
    let product = |x: usize, y: usize| {
        dot(
            &rhs_orbital[x * count..][..count],
            &lambda_o[y * count..][..count],
        ) + dot(&rhs_ci[x * dim..][..dim], &lambda_c[y * dim..][..dim])
    };
    for (at, e) in out.response.iter_mut().enumerate() {
        *e = product(at / n3, at % n3);
    }
    for (at, e) in out.field.iter_mut().enumerate() {
        *e = product(at / DIPOLE, n3 + at % DIPOLE);
    }
}
