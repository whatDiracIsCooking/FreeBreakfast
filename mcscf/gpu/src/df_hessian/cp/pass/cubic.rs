//! The cubic's arms of the response's pass: a root's pass, at fixed and
//! at dynamic weights, and z^x's solve.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::flow::Held;

use super::super::super::sa::{OperatorTerms, RootColumns};
use super::super::super::{ColumnBlock, Mix, Sa, g_lambda};
use super::super::{CpOutput, CpZ, Cubic};
use super::{CpAt, CubicRoot, Extents, Swept, Turn, operator_at};
use crate::derivative::Point;
use crate::dynamic_hessian::{moved_weights, right_hand_side};
use crate::dynamic_weights::DynamicWeights;
use crate::hessian_response::Columns;
use crate::relaxed_hessian::RelaxedHessian;
use crate::root_rotation;
use crate::sa_terms::Rhs;
use crate::third_derivative::Rotations;
use crate::zvector::{BlockTenants, Lambda, rotating_pairs};

/// The cubic's root pass: b^x = (G_I^x + I^x z) + (∇²E_I λ^x + T(z, λ^x,
/// ·)) as covectors, the operator's terms on the first pass, and at fixed
/// weights an equal pair's eq. bphi source and block.
#[expect(clippy::float_cmp, reason = "a one-hot weight is the literal 1.0")]
pub(super) fn cubic_root(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    relaxed: RelaxedHessian<'_, '_>,
    on: CubicRoot<'_, '_, '_>,
    out: &mut CpOutput<'_>,
    turn: &Turn<'_>,
    point: &Point<'_>,
) -> Status {
    let Extents {
        r,
        dim,
        count,
        n3,
        nx,
        swept,
        ..
    } = at.e;
    let x = at.x;
    let CubicRoot {
        cubic,
        block,
        sa,
        mix,
        first,
        along,
    } = on;
    let [l_o, l_c, l_t] = cubic.lambda;
    let lambda = Columns::new((l_o, l_c, l_t), (count, dim * r), nx);
    let z = x.z.as_ref().ok_or_else(|| {
        Error::config(
            "the casscf_cubic_response step: a state average's root reads \
             casscf_response's z, which the plan does not hold",
        )
    })?;
    if turn.pass == 0 {
        cubic.b.iter_mut().for_each(|stack| stack.fill(0.0));
    }
    let mut relaxed = relaxed.at_weights(turn.weights);
    match (mix, at.e.dynamic) {
        (Some(mix), Some(beta)) if swept => {
            let on = Swept {
                cubic: &mut *cubic,
                block: &mut *block,
                mix,
                along,
                beta,
            };
            swept_root(at, held, &mut relaxed, on, z, out, turn)?;
        }
        _ => block.root_hessian(
            held,
            &mut relaxed,
            &RootColumns {
                lambda: &lambda,
                k: at.e.k,
                weights: x.weights,
                one_hot: turn.weights,
            },
            &mut [],
            Some(&mut cubic.b),
        )?,
    }
    drop(relaxed);
    // The operator's terms once, on the first pass.
    if turn.pass == 0 {
        first(sa.first_derivatives());
        cubic_operator(at, held, block, sa, z, &lambda, &mut cubic.b)?;
    }
    // Eq. bphi at an equal pair holding root I, from F^I, ppaa, papa
    // and the roots at the average's weights, which name the pairs.
    let root = x.one_hot.iter().position(|w| *w == 1.0).unwrap_or(0);
    let [coupling, phi] = &mut cubic.block;
    // No pair is eliminated at dynamic weights.
    if !swept {
        sa.rotation.block(
            held,
            at.sets,
            point,
            (&x.energies[..r], root),
            (&x.stacks.hamiltonian[..n3 * r * r], l_o),
            &mut root_rotation::Block {
                coupling,
                phi,
                source: &mut cubic.b[0][..],
            },
        )?;
    }
    Ok(())
}

/// The cubic's root pass at dynamic weights (eq. bdw), root `turn.pass`:
/// A_s over Λ and z, z·H_s·λ^x kept, then over v_s λ^x + w_s^x z into
/// b^x, and after the last root u_s^x g_s.
fn swept_root(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    on: Swept<'_, '_, '_>,
    z: &CpZ<'_>,
    out: &mut CpOutput<'_>,
    turn: &Turn<'_>,
) -> Status {
    let Extents {
        r,
        dim,
        count,
        nx,
        k,
        ..
    } = at.e;
    let (weights, one_hot, corrections) = (at.x.weights, at.x.one_hot, at.x.corrections);
    let Swept {
        cubic,
        block,
        mix,
        along,
        beta,
    } = on;
    let [l_o, l_c, l_t] = cubic.lambda;
    let [g_x, moved] = &mut cubic.scalars;
    let g = z.roots[3];
    if turn.pass == 0 {
        let lambda = Columns::new((l_o, l_c, l_t), (count, dim * r), nx);
        *along = Some(energies_along(at, held, mix, &lambda, z, beta, g_x)?);
    }
    let (total, w_x) = along.as_ref().expect("the first pass's");
    let s = turn.pass;
    // A_s over Λ and z: z·H_s·λ^x, the row of z, into D_x a_s.
    let (both, product) = mix.split();
    block.root_hessian(
        held,
        relaxed,
        &RootColumns {
            lambda: &both,
            k,
            weights,
            one_hot: turn.weights,
        },
        product,
        None,
    )?;
    for x in 0..nx {
        moved[s + r * x] = at.x.stacks.z_g_x[s + r * x] + product[nx * (nx + 1) + x];
    }
    // v_s λ^x + w_s^x z in z^x's slabs, which the solve writes last.
    let v_s = if corrections { z.mix[s] } else { one_hot[s] };
    let parts = [
        (&mut *out.lambda_orbital, l_o, both.orbital, count),
        (&mut *out.lambda_ci, l_c, both.ci, dim * r),
        (&mut *out.lambda_theta, l_t, both.theta, both.pairs),
    ];
    for (to, from, with, len) in parts {
        let z_part = &with[nx * len..(nx + 1) * len];
        for x in 0..nx {
            let w = w_x[s + r * x];
            for (i, e) in to[x * len..(x + 1) * len].iter_mut().enumerate() {
                *e = v_s * from[x * len + i] + w * z_part[i];
            }
        }
    }
    let y = Columns::new(
        (&*out.lambda_orbital, &*out.lambda_ci, &*out.lambda_theta),
        (count, dim * r),
        nx,
    );
    block.root_hessian(
        held,
        relaxed,
        &RootColumns {
            lambda: &y,
            k,
            weights,
            one_hot: turn.weights,
        },
        &mut [],
        Some(&mut cubic.b),
    )?;
    if s + 1 == r && corrections {
        weight_gradients(at, mix, g, beta, total, moved, cubic.b[0]);
    }
    Ok(())
}

/// dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x, the last into `g_x`, and w^x,
/// with `mix` filled over Λ and z.
fn energies_along(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    mix: &mut Mix<'_>,
    lambda: &Columns<'_>,
    z: &CpZ<'_>,
    beta: DynamicWeights,
    g_x: &mut [f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let x = at.x;
    mix.fill(held, lambda, ((&z.z_o, &z.z_c), z.theta), &[])?;
    g_lambda(z.roots[3], lambda.orbital, at.e.count, g_x);
    let total: Vec<f64> = (g_x.iter())
        .zip(x.stacks.energy_x)
        .map(|(l, e)| l + e)
        .collect();
    // R × 3 n_atom each, as the Hessian's corrections hold theirs.
    let mut w_x = right_hand_side(beta, &x.energies[..at.e.r], &total);
    if !x.corrections {
        w_x.fill(0.0);
    }
    Ok((total, w_x))
}

/// u_s^x g_s over the pairs added to b^x's orbital stack `b`, a_r = z·g_r,
/// from the roots' gradients `g`, dE_s/dx `total` and D_x a_s `moved`.
fn weight_gradients(
    at: &CpAt<'_>,
    mix: &mut Mix<'_>,
    g: &[f64],
    beta: DynamicWeights,
    total: &[f64],
    moved: &[f64],
    b: &mut [f64],
) {
    let Extents { r, count, nx, .. } = at.e;
    let (both, _) = mix.split();
    let z_o = &both.orbital[nx * count..(nx + 1) * count];
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>() };
    let a_r: Vec<f64> = (0..r).map(|t| dot(z_o, &g[t * count..][..count])).collect();
    let u_x = moved_weights(beta, &at.x.energies[..r], (total, &a_r, moved)).u_x;
    for x in 0..nx {
        let column = &mut b[x * count..(x + 1) * count];
        for t in 0..r {
            let u = u_x[t + r * x];
            let g_t = &g[t * count..][..count];
            for (e, v) in column.iter_mut().zip(g_t) {
                *e += u * v;
            }
        }
    }
}

/// The operator's terms into b^x, once, on the cubic's first pass.
fn cubic_operator(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    block: &mut ColumnBlock<'_>,
    sa: &mut Sa<'_>,
    z: &CpZ<'_>,
    lambda: &Columns<'_>,
    b: &mut [&mut [f64]; 3],
) -> Status {
    let Extents {
        r,
        dim,
        count,
        n3,
        swept,
        ..
    } = at.e;
    let [orbital, ci, theta] = at.x.stacks.root_rhs;
    // Root I's own stacks, its Θ over the one-hot's rotating pairs;
    // with dynamic weights the mix v's over every pair.
    let named = if swept { at.x.weights } else { at.x.one_hot };
    let rhs = Rhs {
        orbital: &orbital[..n3 * count],
        ci: &ci[..n3 * dim * r],
        theta: &theta[..n3 * rotating_pairs(named).filter(|&p| p).count()],
        weights: named,
    };
    sa.operator_terms(
        block,
        &operator_at(at, z, at.x.weights, Rotations::Unequal, lambda, &rhs),
        held,
        OperatorTerms {
            lxl: &mut [],
            third: &mut [],
            lxf: &mut [],
        },
        Some(b),
    )
}

/// The cubic's solve: Jᵀ z^x = −b^x into `out`'s λ slabs, by Woodbury on
/// z^x_0 = −A⁻¹ b^x at dynamic weights with the corrections on.
pub(super) fn cubic_solve(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    block: &mut BlockTenants<'_>,
    diagonal: &[f64],
    cubic: &Cubic<'_>,
    out: &mut CpOutput<'_>,
) -> Status {
    let (swept, corrections, tolerance) = (at.e.swept, at.x.corrections, at.x.tolerance);
    let [orbital, ci, theta] = &cubic.b;
    let rhs = (&orbital[..], &ci[..], &theta[..]);
    let mut into = Lambda {
        orbital: &mut *out.lambda_orbital,
        ci: &mut *out.lambda_ci,
        theta: &mut *out.lambda_theta,
        products: &mut *out.products,
        residuals: &mut *out.residuals,
    };
    // Jᵀ z^x = −b^x, by Woodbury on z^x_0 = −A⁻¹ b^x.
    *out.rho = match at.woodbury.filter(|_| swept && corrections) {
        Some(d) => {
            block.solve_transposed(held, relaxed, rhs, diagonal, tolerance, d, None, &mut into)?
        }
        None => block.solve(
            held, relaxed, rhs, diagonal, tolerance, None, None, &mut into,
        )?,
    };
    Ok(())
}
