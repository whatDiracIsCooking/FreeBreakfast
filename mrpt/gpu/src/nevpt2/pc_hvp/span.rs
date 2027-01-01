//! Turns the kept span along a direction and differentiates the span bar.
//!
//! # The kept span's rotation
//!
//! The C++'s `span = true` (the energy README's "The PC Hessian-vector
//! product", `pc_hvp_keep`). S = V σ Vᵀ, V's first `n_d` columns `V_n`
//! dropped and the other `m` `V_k` kept, moves along the direction by
//! `E = Vᵀ Ṡ V`, Ṡ the metric's polarization (below); `V_k` rotates into the dropped modes
//! by `Θ = E_nk ⊘ Γ`, `Γ_nl = σ_l − σ_n`, and U with it,
//! `U̇ = V_n Θ′`, `Θ′ = Θ V_kᵀ U` (its part within the kept span changes
//! no energy). A pair within σ's round-off, `ε √d` of S's largest, rotates
//! nothing, at second order as at first, as the reverse's span bar skips
//! it. Four terms join the module's two, each a fixed walk over the base
//! walk's matrices:
//!
//! - **The rows' leak**, `Vᵀ b` of every row, read by a walk at U = V
//!   with nothing held (its eigenvalues 1e30, so its amplitudes are
//!   round-off and it meets no pole): it gives the span's share of ẏ,
//!   `U̇ᵀ b = Θ′ᵀ V_nᵀ b`, before the multipliers' tangent is formed;
//! - **K̇′'s share**, `X + Xᵀ`, `X = Θ′ᵀ V_nᵀ K U`, on the host over the
//!   base walk's K (Ṡ′ has none: `U̇ᵀ S U = σ_n Θ′ᵀ V_nᵀ U = 0`);
//! - **U's tangent**: at fixed inputs and multipliers the bars are
//!   quadratic in U (T = S U, the matrix bars `U M Uᵀ` and `T̄ Uᵀ + U M_Δ
//!   Uᵀ`, and the span bar's R = Ū Uᵀ with `K U` in Ū), so the symmetric
//!   difference at `U ± s U̇` is exact, s the power of two nearest `‖U‖ /
//!   ‖U̇‖`: two walks;
//! - **the span bar's derivative in V and σ** at fixed R (Daleckii–Krein):
//!   with Y = V_n Ψ V_kᵀ, Ψ = (V_nᵀ R V_k) ⊘ Γ,
//!
//!   ```text
//!   Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ] V_kᵀ + V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ
//!   ```
//!
//!   R_kk = V_kᵀ R V_k (R V_n = 0), Ū's rows `Vᵀ Ū = Σ_rows (Vᵀ b) ȳᵀ +
//!   Vᵀ K U (M + Mᵀ)` from the leak, as the reverse's span bar reads Ū
//!   (`S U (M_Δ + M_Δᵀ)` has no dropped part, and the C++ leaves it out of
//!   R_kk too). Every divided difference is a product of two first-order
//!   ones, so no pair on one side of the cut divides. It goes onto S̄ as
//!   `U M_Δ Uᵀ` of a walk at U = 1 with nothing else held, and so through
//!   the regrouping S̄ takes, symmetrized as the span bar is.
//!
//! Four more walks a direction where the cut drops a mode, and their
//! `d × d` products on the device. On `n2_ccpvdz_cas44_casscf_df` at a floor of 2e-3,
//! which drops real modes of Srs, Sij, Sir, Sr and Si, the product meets
//! the reverse's difference within 2e-9 of its largest term along a CI
//! direction; left out, it misses by 4e-3 to 7e-2 of it
//! (`nevpt2_pc_hvp_walk_device.rs`).

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part,
};

use super::algebra::{put, with_read};
use crate::class::Class;
use crate::class_solve::dispatch;

/// The eigenvalues a probe walk holds (the rows' leak at U = V, and the
/// span bar's derivative at U = 1): far past every Δ, so its amplitudes are
/// round-off and no pole is met; its energy is not read.
pub(in crate::nevpt2) const FAR: f64 = 1e30;

/// What the kept span's rotation keeps on the host along one direction
/// (the module's "The kept span's rotation"), `nd` of S's modes dropped
/// and `m` kept, every matrix column-major; its d² matrices are on the
/// device.
pub(in crate::nevpt2) struct Span {
    pub(in crate::nevpt2) nd: usize,
    /// `Γ_nl = σ_l − σ_n`, `nd × m`, 0 where the pair is within σ's
    /// round-off (it rotates nothing).
    pub(in crate::nevpt2) gap: Vec<f64>,
}

impl Span {
    /// `x ⊘ Γ`, `nd × m`, 0 where the pair rotates nothing.
    pub(in crate::nevpt2) fn by_gaps(&self, x: &mut [f64]) {
        for (v, g) in x.iter_mut().zip(&self.gap) {
            *v = if *g > 0.0 { *v / g } else { 0.0 };
        }
    }
}

/// The kept span's turn along `s_dot` (the module's "The kept span's
/// rotation"), over S's eigenvectors `v` (`d × d`, the dropped first), its
/// eigenvalues `sigma` and U (`d × m`): `E = Vᵀ Ṡ V` into `e`, `Θ = E_nk ⊘
/// Γ` into `theta`, `Θ′ = Θ V_kᵀ U` into `theta_u` and `U̇ = V_n Θ′` into
/// `u_dot`, through the tiles `t`; it returns the gaps and Θ′ on the host.
#[expect(
    clippy::disallowed_macros,
    reason = "the gaps, Θ and Θ′ on the host, nd × m each"
)]
#[track_caller]
pub(in crate::nevpt2) fn span_turn<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    (s_dot, v, u): (&impl DeviceSlice<f64>, Part<'_, f64>, Part<'_, f64>),
    sigma: &[f64],
    (t1, t2): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (e, theta, theta_u, u_dot): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
) -> Result<(Span, Vec<f64>)> {
    let d = sigma.len();
    let m = DeviceSlice::len(&u) / d;
    let nd = d - m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let (v_n, v_k) = (part(&v, 0, d * nd), part(&v, d * nd, d * m));
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, s_dot, di, &v, di, 0.0, t1, di)?;
    gpu.gemm(OP_T, OP_N, di, di, di, 1.0, &v, di, &*t1, di, 0.0, e, di)?;
    // Θ on the host from E's kept columns, a pair within σ's round-off
    // rotating nothing.
    let round_off = f64::EPSILON * (d as f64).sqrt() * sigma[d - 1];
    let mut gap = vec![0.0; nd * m];
    let mut th = vec![0.0; nd * m];
    with_read(gpu, host, &part(&*e, d * nd, d * m), |x| {
        for l in 0..m {
            for n in 0..nd {
                let g = sigma[nd + l] - sigma[n];
                if g > round_off {
                    gap[n + nd * l] = g;
                    th[n + nd * l] = x[n + d * l] / g;
                }
            }
        }
    })?;
    put(gpu, host, theta, &th)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &v_k, di, &u, di, 0.0, t2, mi)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, 1.0, &*theta, ndi, &*t2, mi, 0.0, theta_u, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &*theta_u, ndi, 0.0, u_dot, di,
    )?;
    let theta_host = with_read(gpu, host, &part(&*theta_u, 0, nd * m), <[f64]>::to_vec)?;
    Ok((Span { nd, gap }, theta_host))
}

/// The span bar's derivative in V and σ at fixed R = Ū Uᵀ (the module's
/// "The kept span's rotation"), from `Vᵀ Ū` (`vu_bar`, `d × m`), V and U,
/// E and Θ as [`span_turn`] left them: `Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ
/// R_kk) ⊘ Γ] V_kᵀ + V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ` into `out` (`d × d`),
/// through six tiles of `d²`.
#[expect(
    clippy::disallowed_macros,
    reason = "Ψ and the divided differences on the host, nd × m each"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the span, its matrices, the tiles and the result"
)]
#[track_caller]
pub(in crate::nevpt2) fn span_bar_dot<
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    sp: &Span,
    (v, u, vu_bar): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (e, theta): (Part<'_, f64>, Part<'_, f64>),
    [t0, t2, t3, dk, dd, kk]: [&mut T; 6],
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let nd = sp.nd;
    let m = sp.gap.len() / nd;
    let d = nd + m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let (v_n, v_k) = (part(&v, 0, d * nd), part(&v, d * nd, d * m));
    // R = Ū Uᵀ's columns on V_k: (Vᵀ Ū)(Uᵀ V_k), d × m.
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &v_k, di, 0.0, t0, mi)?;
    gpu.gemm(
        OP_N, OP_N, di, mi, mi, 1.0, &vu_bar, di, &*t0, mi, 0.0, t2, di,
    )?;
    let mut psi = vec![0.0; nd * m];
    with_read(gpu, host, &part(&*t2, 0, d * m), |r| {
        for l in 0..m {
            for n in 0..nd {
                psi[n + nd * l] = r[n + d * l];
            }
        }
    })?;
    sp.by_gaps(&mut psi);
    put(gpu, host, t3, &psi)?;
    // (E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ, R_kk = V_kᵀ R V_k.
    let e_kk = part(&e, nd + d * nd, d * m - nd);
    let r_kk = part(&*t2, nd, d * m - nd);
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, &*t3, ndi, 0.0, dk, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &*t3, ndi, &e_kk, di, 1.0, dk, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &r_kk, di, 1.0, dk, ndi,
    )?;
    let mut divided = with_read(gpu, host, &part(&*dk, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut divided);
    put(gpu, host, dk, &divided)?;
    // Ψ Θᵀ and −Θᵀ Ψ.
    gpu.gemm(
        OP_N, OP_T, ndi, ndi, mi, 1.0, &*t3, ndi, &theta, ndi, 0.0, dd, ndi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, mi, ndi, -1.0, &theta, ndi, &*t3, ndi, 0.0, kk, mi,
    )?;
    for (k, (left, mid, right, (a, b))) in [
        (v_n, part(&*dk, 0, nd * m), v_k, (ndi, mi)),
        (v_n, part(&*dd, 0, nd * nd), v_n, (ndi, ndi)),
        (v_k, part(&*kk, 0, m * m), v_k, (mi, mi)),
    ]
    .into_iter()
    .enumerate()
    {
        let beta = if k == 0 { 0.0 } else { 1.0 };
        gpu.gemm(OP_N, OP_N, di, b, a, 1.0, &left, di, &mid, a, 0.0, t0, di)?;
        gpu.gemm(
            OP_N, OP_T, di, di, b, 1.0, &*t0, di, &right, di, beta, out, di,
        )?;
    }
    Ok(())
}
