//! The generalized Fock F of [`k3`](super::k3()) at fixed MO-basis RDMs,
//! and its derivative along K.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};

use crate::{OP_N, OP_T, as_i32};

/// The generalized Fock F at fixed MO-basis RDMs into `fock`, `n_mo²` on
/// gpu0, and with `along` K its derivative F′ along C → C (1 + ε K) into
/// that `fock_k` (the module's formulas). `at` is L, `(Q, p, q)` at `Q +
/// n_aux (p + n_mo q)`, and h_MO; `density` D over the `n_occ` occupied
/// orbitals and their Γ, 8-fold symmetric, at `p + n_occ (q + n_occ (r +
/// n_occ s))` ([`occupied_rdms`](crate::exy::occupied_rdms)'). `work` is L's occupied block and G,
/// `n_aux n_occ²` each; `along`'s are L K (`n_aux n_mo²`), G′ and two
/// `n_mo × n_occ` products. Γ's symmetry makes G_Q symmetric, so G's rows
/// `(Q, r)` at `Q + n_aux r` and column q at `n_aux n_occ q` are a matrix,
/// and L's symmetry makes `Σ_(Q,r) L_Q,pr G_Q,rq` one gemm of L's first
/// `n_aux n_occ` rows transposed.
#[expect(
    clippy::type_complexity,
    reason = "K, the work along it and F′, together or not at all"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "F and its derivative F′ side by side, since each term of F′ reuses F's half-transform"
)]
pub(super) fn generalized(
    gpu: &GpuResources,
    (q, m, o): (usize, usize, usize),
    (factor, h_mo): (Part<'_, f64>, Part<'_, f64>),
    (d_occ, gamma_occ): (Part<'_, f64>, Part<'_, f64>),
    (l_occ, g): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    fock: &mut PartMut<'_, f64>,
    along: Option<(
        Part<'_, f64>,
        [&mut PartMut<'_, f64>; 4],
        &mut PartMut<'_, f64>,
    )>,
) -> Status {
    let (qi, mi, oi, o2) = (as_i32(q)?, as_i32(m)?, as_i32(o)?, as_i32(o * o)?);
    let (qo, qm) = (as_i32(q * o)?, as_i32(q * m)?);
    let occupied = |gpu: &GpuResources, from: &Part<'_, f64>, into: &mut PartMut<'_, f64>| {
        for t in 0..o {
            gpu.stream().copy_device(
                &mut part_mut(into, q * o * t, q * o),
                &part(from, q * m * t, q * o),
            )?;
        }
        Ok::<(), fb_core::error_handling::Error>(())
    };
    // G = L_occ Γ, F = h_MO[:, occ] D + Σ_(Q,r) L_Q,rp G_Q,rq.
    occupied(gpu, &factor, l_occ)?;
    gpu.gemm(
        OP_N, OP_N, qi, o2, o2, 1.0, &*l_occ, qi, &gamma_occ, o2, 0.0, g, qi,
    )?;
    gpu.stream().zero(fock)?;
    {
        let mut occ = part_mut(fock, 0, m * o);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            oi,
            oi,
            1.0,
            &part(&h_mo, 0, m * o),
            mi,
            &d_occ,
            oi,
            0.0,
            &mut occ,
            mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, oi, qo, 1.0, &factor, qm, &*g, qo, 1.0, &mut occ, mi,
        )?;
    }
    let Some((kappa, [y, g_k, work, work_k], fock_k)) = along else {
        return Ok(());
    };
    // Y = L K, `(Q, p, r)` at `Q + n_aux (p + n_mo r)`: L′_Q,pr = Y_Q,pr +
    // Y_Q,rp. G′ = 2 Y_occ Γ, Γ symmetric in its last pair.
    gpu.gemm(
        OP_N, OP_N, qm, mi, mi, 1.0, &factor, qm, &kappa, mi, 0.0, y, qm,
    )?;
    occupied(gpu, &part(&*y, 0, q * m * m), l_occ)?;
    gpu.gemm(
        OP_N, OP_N, qi, o2, o2, 2.0, &*l_occ, qi, &gamma_occ, o2, 0.0, g_k, qi,
    )?;
    gpu.stream().zero(fock_k)?;
    let mut occ = part_mut(fock_k, 0, m * o);
    // h′[:, occ] D = Kᵀ (h_MO[:, occ] D) + h_MO (K[:, occ] D).
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        oi,
        oi,
        1.0,
        &part(&h_mo, 0, m * o),
        mi,
        &d_occ,
        oi,
        0.0,
        work,
        mi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, oi, mi, 1.0, &kappa, mi, &*work, mi, 0.0, &mut occ, mi,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        oi,
        oi,
        1.0,
        &part(&kappa, 0, m * o),
        mi,
        &d_occ,
        oi,
        0.0,
        work_k,
        mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, &*work_k, mi, 1.0, &mut occ, mi,
    )?;
    // Σ_(Q,r) Y_Q,rp G_Q,rq and Σ_(Q,r) L_Q,rp G′_Q,rq, each one gemm.
    gpu.gemm(
        OP_T, OP_N, mi, oi, qo, 1.0, &*y, qm, &*g, qo, 1.0, &mut occ, mi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, oi, qo, 1.0, &factor, qm, &*g_k, qo, 1.0, &mut occ, mi,
    )?;
    // Σ_(Q,r) Y_Q,pr G_Q,rq, an occupied r at a time.
    let g_len = q * o * (o - 1) + q;
    for r in 0..o {
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            qi,
            1.0,
            &part(&*y, q * m * r, q * m),
            qi,
            &part(&*g, q * r, g_len),
            qo,
            1.0,
            &mut occ,
            mi,
        )?;
    }
    Ok(())
}
