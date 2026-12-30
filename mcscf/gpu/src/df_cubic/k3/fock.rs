//! The generalized Fock F of [`k3`](super::k3()) at fixed MO-basis RDMs,
//! and its derivative along K.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut};

use crate::{OP_N, OP_T, as_i32};

/// The extents of [`generalized`]: `n_aux`, `n_mo` and the `n_occ` occupied
/// orbitals.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    pub(super) q: usize,
    pub(super) m: usize,
    pub(super) o: usize,
}

/// [`Extents`] and their products as the BLAS extents the gemms take.
#[derive(Clone, Copy)]
struct Narrow {
    q: usize,
    m: usize,
    o: usize,
    qi: i32,
    mi: i32,
    oi: i32,
    o2: i32,
    qo: i32,
    qm: i32,
}

/// What [`generalized`] reads on gpu0.
///
/// `factor` is L, `(Q, p, q)` at `Q + n_aux (p + n_mo q)`, and `h_mo` h_MO;
/// `d_occ` D over the `n_occ` occupied orbitals and `gamma_occ` their Γ,
/// 8-fold symmetric, at `p + n_occ (q + n_occ (r + n_occ s))`
/// ([`occupied_rdms`](crate::exy::occupied_rdms)').
#[derive(Clone, Copy)]
pub(super) struct Read<'a> {
    pub(super) factor: Part<'a, f64>,
    pub(super) h_mo: Part<'a, f64>,
    pub(super) d_occ: Part<'a, f64>,
    pub(super) gamma_occ: Part<'a, f64>,
}

/// The work of [`generalized`]: L's occupied block and G, `n_aux n_occ²`
/// each.
pub(super) struct Work<'w, 'a> {
    pub(super) l_occ: &'w mut PartMut<'a, f64>,
    pub(super) g: &'w mut PartMut<'a, f64>,
}

/// K, the work along it and F′, together or not at all.
///
/// The work is `y`, L K (`n_aux n_mo²`), `g_k`, G′ (`n_aux n_occ²`), and
/// the two `n_mo × n_occ` products `work` and `work_k`.
pub(super) struct Along<'w, 'a> {
    pub(super) kappa: Part<'a, f64>,
    pub(super) y: &'w mut PartMut<'a, f64>,
    pub(super) g_k: &'w mut PartMut<'a, f64>,
    pub(super) work: &'w mut PartMut<'a, f64>,
    pub(super) work_k: &'w mut PartMut<'a, f64>,
    pub(super) fock_k: &'w mut PartMut<'a, f64>,
}

/// The generalized Fock F at fixed MO-basis RDMs into `fock`, `n_mo²` on
/// gpu0, and with `along` K its derivative F′ along C → C (1 + ε K) into
/// its `fock_k` (the module's formulas).
///
/// Γ's symmetry makes G_Q symmetric, so G's rows `(Q, r)` at `Q + n_aux r`
/// and column q at `n_aux n_occ q` are a matrix, and L's symmetry makes
/// `Σ_(Q,r) L_Q,pr G_Q,rq` one gemm of L's first `n_aux n_occ` rows
/// transposed.
#[track_caller]
pub(super) fn generalized(
    gpu: &GpuResources,
    extents: Extents,
    read: Read<'_>,
    work: Work<'_, '_>,
    fock: &mut PartMut<'_, f64>,
    along: Option<Along<'_, '_>>,
) -> Status {
    let Extents { q, m, o } = extents;
    let (qi, mi, oi, o2) = (as_i32(q)?, as_i32(m)?, as_i32(o)?, as_i32(o * o)?);
    let (qo, qm) = (as_i32(q * o)?, as_i32(q * m)?);
    let e = Narrow {
        q,
        m,
        o,
        qi,
        mi,
        oi,
        o2,
        qo,
        qm,
    };
    at_density(gpu, e, read, &mut *work.l_occ, &mut *work.g, fock)?;
    let Some(along) = along else {
        return Ok(());
    };
    along_kappa(gpu, e, read, work, along)
}

/// The first `n_occ` columns of each of `from`'s first `n_occ` slabs into
/// `into`: an `n_aux × n_mo × n_mo` array's occupied block.
#[track_caller]
fn occupied(
    gpu: &GpuResources,
    e: Narrow,
    from: &Part<'_, f64>,
    into: &mut PartMut<'_, f64>,
) -> Status {
    let Narrow { q, m, o, .. } = e;
    for t in 0..o {
        gpu.stream().copy_device(
            &mut part_mut(into, q * o * t, q * o),
            &part(from, q * m * t, q * o),
        )?;
    }
    Ok(())
}

/// G = L_occ Γ into `g` and F = h_MO\[:, occ\] D + Σ_(Q,r) L_Q,rp G_Q,rq
/// into `fock`.
#[track_caller]
fn at_density(
    gpu: &GpuResources,
    e: Narrow,
    read: Read<'_>,
    l_occ: &mut PartMut<'_, f64>,
    g: &mut PartMut<'_, f64>,
    fock: &mut PartMut<'_, f64>,
) -> Status {
    let Narrow {
        m,
        o,
        qi,
        mi,
        oi,
        o2,
        qo,
        qm,
        ..
    } = e;
    let Read {
        factor,
        h_mo,
        d_occ,
        gamma_occ,
    } = read;
    // G = L_occ Γ, F = h_MO[:, occ] D + Σ_(Q,r) L_Q,rp G_Q,rq.
    occupied(gpu, e, &factor, l_occ)?;
    gpu.gemm(
        OP_N, OP_N, qi, o2, o2, 1.0, &*l_occ, qi, &gamma_occ, o2, 0.0, g, qi,
    )?;
    gpu.stream().zero(fock)?;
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
    )
}

/// F′ along K into `along`'s `fock_k`, G in `work` [`at_density`]'s.
#[track_caller]
fn along_kappa(
    gpu: &GpuResources,
    e: Narrow,
    read: Read<'_>,
    work: Work<'_, '_>,
    along: Along<'_, '_>,
) -> Status {
    let Narrow {
        q,
        m,
        o,
        qi,
        mi,
        oi,
        o2,
        qo,
        qm,
    } = e;
    let Read {
        factor,
        h_mo,
        d_occ,
        gamma_occ,
    } = read;
    let Work { l_occ, g } = work;
    let Along {
        kappa,
        y,
        g_k,
        work,
        work_k,
        fock_k,
    } = along;
    // Y = L K, `(Q, p, r)` at `Q + n_aux (p + n_mo r)`: L′_Q,pr = Y_Q,pr +
    // Y_Q,rp. G′ = 2 Y_occ Γ, Γ symmetric in its last pair.
    gpu.gemm(
        OP_N, OP_N, qm, mi, mi, 1.0, &factor, qm, &kappa, mi, 0.0, y, qm,
    )?;
    occupied(gpu, e, &part(&*y, 0, q * m * m), l_occ)?;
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
