//! Works the kept span's block frame at second order: its turn Ẍ, Q̈ and
//! σ̈, and the span bar's second derivative at fixed R.
//!
//! # The kept span
//!
//! Its turn at second order, `span_turn_second`'s, is in the block frame.
//! Along S(s) = S + s Ṡ + ½ s² S̈, in S's eigenbasis `E = Vᵀ Ṡ V` and `F =
//! Vᵀ S̈ V`, the kept span of S(s) is that of `V_k + V_n Z(s)`, Z the
//! Riccati equation's root, `Ż = Θ` and
//!
//! ```text
//! Z̈ = (F_nk + 2 (E_nn Θ − Θ E_kk)) ⊘ Γ
//! ```
//!
//! so `U(s) = U + V_n X(s)`, `X = Z V_kᵀ U`, keeps U's gauge. The frame
//! `V(s) = V Q(s)` orthonormal and block-diagonalizing S(s) to second
//! order, with no turn within a block, has `Q̇ = [[0, Θ], [−Θᵀ, 0]]` and
//! `Q̈ = [[−Θ Θᵀ, Z̈], [−Z̈ᵀ, −Θᵀ Θ]]`, and its blocks' own second
//! derivatives have the diagonal `σ̈_l = F_ll + 2 Σ_n E_nl Θ_nl` (kept)
//! and `σ̈_n = F_nn − 2 Σ_l E_nl Θ_nl` (dropped). Every divisor is a gap
//! Γ across the cut, a pair within σ's round-off rotating nothing, as at
//! first order. An isolated eigenvalue's own second derivative adds its
//! side's `2 Σ_j E_ij² / (σ_i − σ_j)`, which divides within a side and is
//! not taken: a degenerate cluster's trace has none of its own pairs.
//!
//! The span bar's second derivative at fixed R, `span_bar_second`'s, is
//! the line derivative of [`super::super::pc_hvp`]'s first order Ẏ along `Ṡ(s) =
//! Ṡ + s S̈`, taken in the same frame. There Ψ solves the Sylvester
//! equation `Ψ B − A Ψ = R_nk` of the blocks A and B of S(s) in the
//! frame, and Ẏ's `(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ` is X of `X B − A X =
//! C`, so with `Ȧ = E_nn` and `Ḃ = E_kk` every divided difference is a
//! cross-cut one, R' = Vᵀ R V:
//!
//! ```text
//! Ψ̇ = (C + R'_nn Θ) ⊘ Γ,      C = E_nn Ψ − Ψ E_kk − Θ R'_kk,   X = C ⊘ Γ
//! Ẋ = (Ġ_nn Ψ + E_nn Ψ̇ − Ψ̇ E_kk − Ψ Ġ_kk − Z̈ R'_kk − Θ Ṙ'_kk + E_nn X − X E_kk) ⊘ Γ
//! Ġ_nn = F_nn − Θ E_nkᵀ − E_nk Θᵀ,   Ġ_kk = F_kk + Θᵀ E_nk + E_nkᵀ Θ,   Ṙ'_kk = Θᵀ R'_nk + R'_kn Θ
//! ```
//!
//! Θ's own tangent in the frame is Z̈, and the frame's turn Q̇ moves the
//! blocks of `[[Ψ Θᵀ, X], [0, −Θᵀ Ψ]]`, so
//!
//! ```text
//! Ÿ = V [[Ψ̇ Θᵀ + Ψ Z̈ᵀ + X Θᵀ,  Ẋ − Θ Θᵀ Ψ − Ψ Θᵀ Θ], [−2 Θᵀ Ψ Θᵀ,  −Z̈ᵀ Ψ − Θᵀ Ψ̇ − Θᵀ X]] Vᵀ
//! ```
//!
//! No pair within a side divides, nor needs σ̈ or Q̈'s blocks within a side.
//! It is Ẏ's derivative as Ẏ ships, which reads R only on the kept columns:
//! along a line that keeps R V_n = 0 the true one adds `V_n [(Ṙ'_nn Θ) ⊘
//! Γ] V_kᵀ` at the R tangent's `Ṙ'_nn = V_nᵀ Ṙ V_n`, which
//! [`class_energy_second`](super::class_energy_second) adds.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part, part_mut,
};

use super::super::pc::dispatch;
use super::super::pc_hvp::{Span, put, with_read};
use crate::class::Class;

/// The kept span's turn at second order along a line whose metric's second
/// tangent is `s_ddot` (the module's "The kept span"), over V, U and the
/// span `sp`, E and Θ [`span_turn`](super::super::pc_hvp::span_turn) left at them: Ẍ into `x_ddot` (`nd ×
/// m`), V̈'s blocks `Q̈ = Vᵀ V̈` into `q_ddot` (`d × d`), through the tiles
/// `t0` and `t1` of `d²`; it returns σ̈.
#[debug_requires(le!(1, sp.nd), "the cut drops a mode")]
#[expect(
    clippy::too_many_arguments,
    reason = "span_turn's, the span and its first order in its place"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "one turn's blocks through two scratch matrices, each line of the equations spending the last"
)]
pub(super) fn span_turn_second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    sp: &Span,
    (s_ddot, v, u): (&impl DeviceSlice<f64>, Part<'_, f64>, Part<'_, f64>),
    (e, theta): (Part<'_, f64>, Part<'_, f64>),
    (t0, t1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (x_ddot, q_ddot): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Result<Vec<f64>> {
    let nd = sp.nd;
    let m = sp.gap.len() / nd;
    let d = nd + m;
    let (di, mi, ndi, d1) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
        dispatch(class, d + 1)?,
    );
    let v_k = part(&v, d * nd, d * m);
    // F = Vᵀ S̈ V, and its diagonal, stride d + 1, into t1's head.
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, s_ddot, di, &v, di, 0.0, t1, di)?;
    gpu.gemm(OP_T, OP_N, di, di, di, 1.0, &v, di, &*t1, di, 0.0, t0, di)?;
    gpu.geam(OP_N, OP_N, 1, di, 1.0, &*t0, d1, 0.0, &*t0, d1, t1, 1)?;
    let f_diag = with_read(gpu, host, &part(&*t1, 0, d), <[f64]>::to_vec)?;
    // Z̈ = (F_nk + 2 (E_nn Θ − Θ E_kk)) ⊘ Γ, into t1's head.
    let e_kk = part(&e, nd + d * nd, d * m - nd);
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 2.0, &e, di, &theta, ndi, 0.0, t1, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -2.0, &theta, ndi, &e_kk, di, 1.0, t1, ndi,
    )?;
    let f_nk = part(&*t0, d * nd, d * m);
    gpu.geam(
        OP_N, OP_N, ndi, mi, 1.0, &*t1, ndi, 1.0, &f_nk, di, x_ddot, ndi,
    )?;
    let mut z = with_read(gpu, host, &part(&*x_ddot, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut z);
    put(gpu, host, t1, &z)?;
    // σ̈ from E_nk Θ across the cut, Θ = E_nk ⊘ Γ.
    let mut sigma_ddot = f_diag;
    with_read(gpu, host, &part(&e, d * nd, d * m), |x| {
        for (l, (col, gaps)) in x.chunks(d).zip(sp.gap.chunks(nd)).enumerate() {
            for (n, (&e_nl, &g)) in col[..nd].iter().zip(gaps).enumerate() {
                let share = if g > 0.0 { 2.0 * e_nl * e_nl / g } else { 0.0 };
                sigma_ddot[nd + l] += share;
                sigma_ddot[n] -= share;
            }
        }
    })?;
    // Ẍ = Z̈ V_kᵀ U.
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &v_k, di, &u, di, 0.0, t0, mi)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, 1.0, &*t1, ndi, &*t0, mi, 0.0, x_ddot, ndi,
    )?;
    // Q̈'s blocks at leading dimension d: −Θ Θᵀ, −Z̈ᵀ, Z̈ and −Θᵀ Θ.
    let block = |at: usize, rows: usize, cols: usize| (at, d * (cols - 1) + rows);
    let (nn, kn, nk, kk) = (
        block(0, nd, nd),
        block(nd, m, nd),
        block(d * nd, nd, m),
        block(nd + d * nd, m, m),
    );
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        -1.0,
        &theta,
        ndi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(q_ddot, nn.0, nn.1),
        di,
    )?;
    gpu.geam(
        OP_T,
        OP_N,
        mi,
        ndi,
        -1.0,
        &*t1,
        ndi,
        0.0,
        &*t1,
        mi,
        &mut part_mut(q_ddot, kn.0, kn.1),
        di,
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        ndi,
        mi,
        1.0,
        &*t1,
        ndi,
        0.0,
        &*t1,
        ndi,
        &mut part_mut(q_ddot, nk.0, nk.1),
        di,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        -1.0,
        &theta,
        ndi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(q_ddot, kk.0, kk.1),
        di,
    )?;
    Ok(sigma_ddot)
}

/// The span bar's second derivative in V and σ at fixed R = Ū Uᵀ along a
/// line whose metric's second tangent is `s_ddot` (the module's "The kept
/// span"), from `Vᵀ Ū` (`vu_bar`, `d × m`), V and U, E and Θ as
/// [`span_turn`](super::super::pc_hvp::span_turn) left them and Q̈ as
/// `span_turn_second` left it: Ÿ into `out` (`d × d`), through six tiles of
/// `d²`.
#[debug_requires(le!(1, sp.nd), "the cut drops a mode")]
#[debug_requires(le!(sp.nd, sp.gap.len()), "the cut keeps a mode")]
#[expect(
    clippy::too_many_arguments,
    reason = "span_bar_dot's, the line's second tangent and Q̈ beside it"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the one body: R′, Ġ, the four divided differences and Ÿ's blocks"
)]
#[track_caller]
pub(super) fn span_bar_second<
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    sp: &Span,
    (s_ddot, v, u, vu_bar): (
        &impl DeviceSlice<f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
    ),
    (e, theta, q_ddot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    [ta, tb, tc, psi_t, x_t, psi_dot_t]: [&mut T; 6],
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
    // The blocks of a d × d at leading dimension d.
    let block = |at: usize, rows: usize, cols: usize| (at, d * (cols - 1) + rows);
    let (nn, kn, nk, kk) = (
        block(0, nd, nd),
        block(nd, m, nd),
        block(d * nd, nd, m),
        block(nd + d * nd, m, m),
    );
    // An nd × m block's host copy, from its d × m columns.
    let rows = |x: &[f64]| -> Vec<f64> { x.chunks(d).flat_map(|c| c[..nd].to_vec()).collect() };
    let (e_nk, e_kk, z_ddot) = (
        part(&e, nk.0, nk.1),
        part(&e, kk.0, kk.1),
        part(&q_ddot, nk.0, nk.1),
    );
    // R' = (Vᵀ Ū)(Uᵀ V) into tb, F = Vᵀ S̈ V into tc.
    gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &v, di, 0.0, ta, mi)?;
    gpu.gemm(
        OP_N, OP_N, di, di, mi, 1.0, &vu_bar, di, &*ta, mi, 0.0, tb, di,
    )?;
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, s_ddot, di, &v, di, 0.0, ta, di)?;
    gpu.gemm(OP_T, OP_N, di, di, di, 1.0, &v, di, &*ta, di, 0.0, tc, di)?;
    let (r_nn, r_kn, r_nk, r_kk) = (
        part(&*tb, nn.0, nn.1),
        part(&*tb, kn.0, kn.1),
        part(&*tb, nk.0, nk.1),
        part(&*tb, kk.0, kk.1),
    );
    // Ψ = R'_nk ⊘ Γ.
    let mut psi = with_read(gpu, host, &part(&*tb, d * nd, d * m), rows)?;
    sp.by_gaps(&mut psi);
    put(gpu, host, psi_t, &psi)?;
    // C = E_nn Ψ − Ψ E_kk − Θ R'_kk, X = C ⊘ Γ and Ψ̇ = (C + R'_nn Θ) ⊘ Γ.
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, &*psi_t, ndi, 0.0, ta, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &*psi_t, ndi, &e_kk, di, 1.0, ta, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &r_kk, di, 1.0, ta, ndi,
    )?;
    let mut x = with_read(gpu, host, &part(&*ta, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut x);
    put(gpu, host, x_t, &x)?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &r_nn, di, &theta, ndi, 1.0, ta, ndi,
    )?;
    let mut psi_dot = with_read(gpu, host, &part(&*ta, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut psi_dot);
    put(gpu, host, psi_dot_t, &psi_dot)?;
    // Ġ's diagonal blocks onto F's: F_nn − Θ E_nkᵀ − E_nk Θᵀ and F_kk +
    // Θᵀ E_nk + E_nkᵀ Θ.
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        -1.0,
        &theta,
        ndi,
        &e_nk,
        di,
        1.0,
        &mut part_mut(tc, nn.0, nn.1),
        di,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        -1.0,
        &e_nk,
        di,
        &theta,
        ndi,
        1.0,
        &mut part_mut(tc, nn.0, nn.1),
        di,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        1.0,
        &theta,
        ndi,
        &e_nk,
        di,
        1.0,
        &mut part_mut(tc, kk.0, kk.1),
        di,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        1.0,
        &e_nk,
        di,
        &theta,
        ndi,
        1.0,
        &mut part_mut(tc, kk.0, kk.1),
        di,
    )?;
    // Ṙ'_kk = Θᵀ R'_nk + R'_kn Θ into ta.
    gpu.gemm(
        OP_T, OP_N, mi, mi, ndi, 1.0, &theta, ndi, &r_nk, di, 0.0, ta, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, mi, ndi, 1.0, &r_kn, di, &theta, ndi, 1.0, ta, mi,
    )?;
    // Ẋ ⊙ Γ into out's head.
    let (g_nn, g_kk) = (part(&*tc, nn.0, nn.1), part(&*tc, kk.0, kk.1));
    let (psi_d, x_d, psi_dot_d) = (
        part(&*psi_t, 0, nd * m),
        part(&*x_t, 0, nd * m),
        part(&*psi_dot_t, 0, nd * m),
    );
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &g_nn, di, &psi_d, ndi, 0.0, out, ndi,
    )?;
    for right in [&psi_dot_d, &x_d] {
        gpu.gemm(
            OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, right, ndi, 1.0, out, ndi,
        )?;
    }
    for (left, right) in [(&psi_dot_d, &e_kk), (&psi_d, &g_kk), (&x_d, &e_kk)] {
        gpu.gemm(
            OP_N, OP_N, ndi, mi, mi, -1.0, left, ndi, right, di, 1.0, out, ndi,
        )?;
    }
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &z_ddot, di, &r_kk, di, 1.0, out, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &*ta, mi, 1.0, out, ndi,
    )?;
    let mut x_dot = with_read(gpu, host, &part(&*out, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut x_dot);
    // Ÿ's blocks in the frame into tc, ΘᵀΨ and ΨΘᵀ in ta.
    let mm = m * m;
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        mi,
        ndi,
        1.0,
        &theta,
        ndi,
        &psi_d,
        ndi,
        0.0,
        &mut part_mut(ta, 0, mm),
        mi,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        ndi,
        ndi,
        mi,
        1.0,
        &psi_d,
        ndi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(ta, mm, nd * nd),
        ndi,
    )?;
    let (th_psi, psi_th) = (part(&*ta, 0, mm), part(&*ta, mm, nd * nd));
    {
        let mut at = part_mut(tc, nn.0, nn.1);
        for (k, (left, right)) in [(&psi_dot_d, &theta), (&x_d, &theta)]
            .into_iter()
            .enumerate()
        {
            let beta = if k == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_N, OP_T, ndi, ndi, mi, 1.0, left, ndi, right, ndi, beta, &mut at, di,
            )?;
        }
        gpu.gemm(
            OP_N, OP_T, ndi, ndi, mi, 1.0, &psi_d, ndi, &z_ddot, di, 1.0, &mut at, di,
        )?;
    }
    {
        put(gpu, host, tb, &x_dot)?;
        let mut at = part_mut(tc, nk.0, nk.1);
        gpu.geam(
            OP_N, OP_N, ndi, mi, 1.0, &*tb, ndi, 0.0, &*tb, ndi, &mut at, di,
        )?;
        gpu.gemm(
            OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, &th_psi, mi, 1.0, &mut at, di,
        )?;
        gpu.gemm(
            OP_N, OP_N, ndi, mi, ndi, -1.0, &psi_th, ndi, &theta, ndi, 1.0, &mut at, di,
        )?;
    }
    gpu.gemm(
        OP_N,
        OP_T,
        mi,
        ndi,
        mi,
        -2.0,
        &th_psi,
        mi,
        &theta,
        ndi,
        0.0,
        &mut part_mut(tc, kn.0, kn.1),
        di,
    )?;
    {
        let mut at = part_mut(tc, kk.0, kk.1);
        gpu.gemm(
            OP_T, OP_N, mi, mi, ndi, -1.0, &z_ddot, di, &psi_d, ndi, 0.0, &mut at, di,
        )?;
        for right in [&psi_dot_d, &x_d] {
            gpu.gemm(
                OP_T, OP_N, mi, mi, ndi, -1.0, &theta, ndi, right, ndi, 1.0, &mut at, di,
            )?;
        }
    }
    // Ÿ = V (the frame's blocks) Vᵀ.
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, &v, di, &*tc, di, 0.0, tb, di)?;
    gpu.gemm(OP_N, OP_T, di, di, di, 1.0, &*tb, di, &v, di, 0.0, out, di)?;
    Ok(())
}
