//! The field's three components of the amplitudes' part (`docs/mp2_hessian.md`, "The
//! polarizability").

use fb_core::error_handling::Status;
use fb_core_gpu::device::{ForkStream, OP_N, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};

use super::{Buffers, Carved, Context, DIPOLE, GPU0};
use crate::ResponsePhase;
use crate::hessian::{
    Batch, FirstOrder, GEMM, OnGpu0, Responses, carry_back, first_order_y, fock_block, respond,
};

/// A field component's rotations: U^F and F̃^F's blocks, `C U^F`, `B̃^F = U^Fᵀ B + B U^F`, and its
/// column of the rotated stack.
fn field_rotation(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    component: usize,
    zero: &mut OnGpu0<'_>,
    out: &mut Buffers,
) -> Status {
    let (manager, eri, basis) = (cx.eri.manager, cx.eri.dims, cx.eri.basis);
    let (c, c_act, c_vir) = (cx.orb.c, cx.orb.c_act, cx.orb.c_vir);
    let (a, v) = (cx.orb.a, cx.orb.v);
    let (n, o, nf, qav, dn) = (cx.n, cx.o, cx.nf, cx.qav, cx.ext.dn);
    let eps = cx.inp.eps;
    let [u_field, mu_field, g_field] = cx.inp.field;
    let at = n * n * component;
    let mut staged = zero.h_u.take().expect("U's host end is home");
    staged.copy_from_slice(&u_field[at..][..n * n]);
    let (oo, vv) = out.fock.split_at_mut(DIPOLE * a * a);
    for (range, block) in [
        (nf..o, &mut oo[a * a * component..][..a * a]),
        (o..n, &mut vv[v * v * component..][..v * v]),
    ] {
        let of = FirstOrder {
            f: &mu_field[at..][..n * n],
            g: &g_field[at..][..n * n],
            u: &staged,
        };
        fock_block(n, &of, eps, range, block);
    }
    {
        let gpu = held.gpu(GPU0);
        let up = gpu.stream().upload(&mut zero.u, staged)?;
        // C U^F over the active and the virtual columns.
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            blas_extent(GEMM, a + v)?,
            dn,
            1.0,
            cx.inp.c_device,
            dn,
            &part(&zero.u, n * nf, n * (a + v)),
            dn,
            0.0,
            &mut part_mut(&mut zero.factors, 0, n * (a + v)),
            dn,
        )?;
        zero.h_u = Some(turn_read!(up)?);
    }
    let factor_o = part(&zero.factors, 0, n * a);
    let factor_v = part(&zero.factors, n * a, n * v);
    let bt = &mut out.b_tilde[qav * component..][..qav];
    manager.transform(eri, basis, held, (factor_o, a), (c_vir, v), (None, bt))?;
    let rest = &mut out.partner[..qav];
    manager.transform(eri, basis, held, (c_act, a), (factor_v, v), (None, rest))?;
    for (b, r) in bt.iter_mut().zip(&*rest) {
        *b += r;
    }
    manager.lambda(
        eri,
        basis,
        held,
        ((None, &out.gamma_t[..]), v),
        (factor_o, a),
        &mut out.lambda[..n * v],
    )?;
    carry_back(
        n,
        &c[..n * n],
        &out.lambda[..n * v],
        &mut out.rotated[n * v * (cx.x_all + component)..][..n * v],
    );
    Ok(())
}

/// The field's three components (`docs/mp2_hessian.md`, "The polarizability").
///
/// At `hessian_response`'s U^F, `F^[F] = μ_c` and G(D^F), the rotated stack K^F, `B̃^F = U^Fᵀ B +
/// B U^F` and F̃^F's blocks; then one response phase over the three, and each one's Y at
/// Γ^(F) = R^F, `T^[F]` and `M^F` being zero.
pub(super) fn field(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    rings: &[&ForkStream],
    phase: &ResponsePhase,
    t: &mut Carved<'_>,
    out: &mut Buffers,
) -> Status {
    let (n, qav, x_all) = (cx.n, cx.qav, cx.x_all);
    let (a, v) = (cx.orb.a, cx.orb.v);
    let stage = scope!("the field's first-order amplitudes");
    for component in 0..DIPOLE {
        field_rotation(cx, held, component, &mut t.zero, out)?;
    }
    respond(
        &mut held.all_gpus(),
        rings,
        &mut t.ons,
        phase,
        &Batch {
            a,
            v,
            b_ia: cx.inp.b_ia,
            b_x: &out.b_tilde[..DIPOLE * qav],
            fock: &out.fock[..DIPOLE * (a * a + v * v)],
        },
        Responses {
            gamma_x: &mut out.gamma_x[..DIPOLE * qav],
            shares: &mut out.shares[..],
            p_ij: &mut out.p_ij[a * a * x_all..],
            p_ab: &mut out.p_ab[v * v * x_all..],
        },
    )?;
    for component in 0..DIPOLE {
        first_order_y(
            &cx.eri,
            held,
            &cx.orb,
            &out.gamma_x[qav * component..][..qav],
            &mut out.gamma_x_t[..],
            &mut out.lambda[..],
            &mut out.y[n * (a + v) * (x_all + component)..][..n * (a + v)],
        )?;
    }
    drop(stage);
    Ok(())
}
