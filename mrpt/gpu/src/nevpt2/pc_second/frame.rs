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

use super::super::pc_hvp::{Span, put, with_read};
use crate::class::Class;
use crate::class_solve::dispatch;

/// The orders of a metric cut into `nd` dropped and `m` kept modes, `d` in
/// all, and each as the BLAS dispatches it.
#[derive(Clone, Copy)]
struct Dims {
    d: usize,
    m: usize,
    nd: usize,
    di: i32,
    mi: i32,
    ndi: i32,
}

/// One block of a `d × d` at leading dimension `d`: where it starts and the
/// doubles it spans.
#[derive(Clone, Copy)]
struct Block {
    at: usize,
    len: usize,
}

/// The four blocks of a `d × d` in the frame, the dropped modes first: the
/// rows' side, then the columns'.
struct Blocks {
    nn: Block,
    kn: Block,
    nk: Block,
    kk: Block,
}

impl Dims {
    /// The orders of the cut `sp` holds, as `class` dispatches them.
    #[track_caller]
    fn of(class: Class, sp: &Span) -> Result<Self> {
        let nd = sp.nd;
        let m = sp.gap.len() / nd;
        let d = nd + m;
        let (di, mi, ndi) = (
            dispatch(class, d)?,
            dispatch(class, m)?,
            dispatch(class, nd)?,
        );
        Ok(Self {
            d,
            m,
            nd,
            di,
            mi,
            ndi,
        })
    }

    /// The blocks of a d × d at leading dimension d.
    fn blocks(self) -> Blocks {
        let Self { d, m, nd, .. } = self;
        let block = |at: usize, rows: usize, cols: usize| Block {
            at,
            len: d * (cols - 1) + rows,
        };
        Blocks {
            nn: block(0, nd, nd),
            kn: block(nd, m, nd),
            nk: block(d * nd, nd, m),
            kk: block(nd + d * nd, m, m),
        }
    }
}

/// What the second order reads of a line at the base walk's frame.
pub(super) struct Frame<'a, S> {
    /// The span the first-order turn left: the dropped count and the gaps.
    pub(super) sp: &'a Span,
    /// The metric's raw second tangent S̈, `d × d`.
    pub(super) s_ddot: &'a S,
    /// S's eigenvectors V, `d × d`, the dropped first.
    pub(super) v: Part<'a, f64>,
    /// U, `d × m`.
    pub(super) u: Part<'a, f64>,
    /// E = Vᵀ Ṡ V, `d × d`.
    pub(super) e: Part<'a, f64>,
    /// Θ, `nd × m`.
    pub(super) theta: Part<'a, f64>,
}

/// What the span bar's second derivative reads beside the frame.
pub(super) struct Bar<'a> {
    /// `Vᵀ Ū`, `d × m`.
    pub(super) vu_bar: Part<'a, f64>,
    /// Q̈ as [`span_turn_second`] left it, `d × d`.
    pub(super) q_ddot: Part<'a, f64>,
}

/// The kept span's turn at second order along the line `frame` holds (the
/// module's "The kept span"), E and Θ
/// [`span_turn`](super::super::pc_hvp::span_turn) left at them.
///
/// Ẍ goes into `x_ddot` (`nd × m`) and V̈'s blocks `Q̈ = Vᵀ V̈` into `q_ddot`
/// (`d × d`), through the two `tiles` of `d²`; it returns σ̈.
#[debug_requires(le!(1, frame.sp.nd), "the cut drops a mode")]
#[track_caller]
pub(super) fn span_turn_second<H, T>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    frame: &Frame<'_, impl DeviceSlice<f64>>,
    tiles: [&mut T; 2],
    x_ddot: &mut impl DeviceSliceMut<f64>,
    q_ddot: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
{
    let (sp, s_ddot, v, u, e, theta) = (
        frame.sp,
        frame.s_ddot,
        frame.v,
        frame.u,
        frame.e,
        frame.theta,
    );
    let [t0, t1] = tiles;
    let dims = Dims::of(class, sp)?;
    let Dims {
        d,
        m,
        nd,
        di,
        mi,
        ndi,
    } = dims;
    let d1 = dispatch(class, d + 1)?;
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
    q_ddot_blocks(gpu, dims, theta, &*t1, q_ddot)?;
    Ok(sigma_ddot)
}

/// Lays Q̈'s blocks into `q_ddot` from Θ and Z̈ (`z_ddot`'s head, `nd × m`).
#[track_caller]
fn q_ddot_blocks(
    gpu: &GpuResources,
    dims: Dims,
    theta: Part<'_, f64>,
    z_ddot: &impl DeviceSlice<f64>,
    q_ddot: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Dims { di, mi, ndi, .. } = dims;
    // Q̈'s blocks at leading dimension d: −Θ Θᵀ, −Z̈ᵀ, Z̈ and −Θᵀ Θ.
    let Blocks { nn, kn, nk, kk } = dims.blocks();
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
        &mut part_mut(q_ddot, nn.at, nn.len),
        di,
    )?;
    gpu.geam(
        OP_T,
        OP_N,
        mi,
        ndi,
        -1.0,
        z_ddot,
        ndi,
        0.0,
        z_ddot,
        mi,
        &mut part_mut(q_ddot, kn.at, kn.len),
        di,
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        ndi,
        mi,
        1.0,
        z_ddot,
        ndi,
        0.0,
        z_ddot,
        ndi,
        &mut part_mut(q_ddot, nk.at, nk.len),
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
        &mut part_mut(q_ddot, kk.at, kk.len),
        di,
    )?;
    Ok(())
}

/// The span bar's second derivative in V and σ at fixed R = Ū Uᵀ along the
/// line `frame` holds (the module's "The kept span"), E and Θ as
/// [`span_turn`](super::super::pc_hvp::span_turn) left them.
///
/// Ÿ goes into `out` (`d × d`), through the six `tiles` of `d²`.
#[debug_requires(le!(1, frame.sp.nd), "the cut drops a mode")]
#[debug_requires(le!(frame.sp.nd, frame.sp.gap.len()), "the cut keeps a mode")]
#[track_caller]
pub(super) fn span_bar_second<H, T>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    frame: &Frame<'_, impl DeviceSlice<f64>>,
    bar: &Bar<'_>,
    tiles: [&mut T; 6],
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
{
    let (sp, s_ddot, v, u, theta) = (frame.sp, frame.s_ddot, frame.v, frame.u, frame.theta);
    let [ta, tb, tc, psi_t, x_t, psi_dot_t] = tiles;
    let dims = Dims::of(class, sp)?;
    let Dims {
        d,
        m,
        nd,
        di,
        mi,
        ndi,
    } = dims;
    let Blocks { kn, nk, .. } = dims.blocks();
    // An nd × m block's host copy, from its d × m columns.
    let rows = |x: &[f64]| -> Vec<f64> { x.chunks(d).flat_map(|c| c[..nd].to_vec()).collect() };
    // R' = (Vᵀ Ū)(Uᵀ V) into tb, F = Vᵀ S̈ V into tc.
    gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &v, di, 0.0, ta, mi)?;
    gpu.gemm(
        OP_N,
        OP_N,
        di,
        di,
        mi,
        1.0,
        &bar.vu_bar,
        di,
        &*ta,
        mi,
        0.0,
        tb,
        di,
    )?;
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, s_ddot, di, &v, di, 0.0, ta, di)?;
    gpu.gemm(OP_T, OP_N, di, di, di, 1.0, &v, di, &*ta, di, 0.0, tc, di)?;
    // Ψ = R'_nk ⊘ Γ.
    let mut psi = with_read(gpu, host, &part(&*tb, d * nd, d * m), rows)?;
    sp.by_gaps(&mut psi);
    put(gpu, host, psi_t, &psi)?;
    x_and_psi_dot(
        gpu,
        host,
        dims,
        frame,
        [&*tb, &*psi_t],
        [&mut *ta, &mut *x_t, &mut *psi_dot_t],
    )?;
    g_diagonal(gpu, dims, frame, tc)?;
    // Ṙ'_kk = Θᵀ R'_nk + R'_kn Θ into ta.
    {
        let (r_kn, r_nk) = (part(&*tb, kn.at, kn.len), part(&*tb, nk.at, nk.len));
        gpu.gemm(
            OP_T, OP_N, mi, mi, ndi, 1.0, &theta, ndi, &r_nk, di, 0.0, ta, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, ndi, 1.0, &r_kn, di, &theta, ndi, 1.0, ta, mi,
        )?;
    }
    let x_dot = x_dot_by_gaps(
        gpu,
        host,
        dims,
        frame,
        bar,
        [&*ta, &*tb, &*tc, &*psi_t, &*x_t, &*psi_dot_t],
        out,
    )?;
    frame_blocks(
        gpu,
        host,
        dims,
        frame,
        bar,
        &x_dot,
        [ta, tb, tc, psi_t, x_t, psi_dot_t],
    )?;
    // Ÿ = V (the frame's blocks) Vᵀ.
    gpu.gemm(OP_N, OP_N, di, di, di, 1.0, &v, di, &*tc, di, 0.0, tb, di)?;
    gpu.gemm(OP_N, OP_T, di, di, di, 1.0, &*tb, di, &v, di, 0.0, out, di)?;
    Ok(())
}

/// X = C ⊘ Γ into `x_t` and Ψ̇ into `psi_dot_t` (`nd × m` each), from R′ in
/// `tb` and Ψ in `psi_t`, through `ta`.
#[track_caller]
fn x_and_psi_dot<H, T>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dims: Dims,
    frame: &Frame<'_, impl DeviceSlice<f64>>,
    [tb, psi_t]: [&T; 2],
    [ta, x_t, psi_dot_t]: [&mut T; 3],
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
{
    let Dims {
        m, nd, di, mi, ndi, ..
    } = dims;
    let Blocks { nn, kk, .. } = dims.blocks();
    let (sp, e, theta) = (frame.sp, frame.e, frame.theta);
    let e_kk = part(&e, kk.at, kk.len);
    let (r_nn, r_kk) = (part(tb, nn.at, nn.len), part(tb, kk.at, kk.len));
    // C = E_nn Ψ − Ψ E_kk − Θ R'_kk, X = C ⊘ Γ and Ψ̇ = (C + R'_nn Θ) ⊘ Γ.
    gpu.gemm(
        OP_N, OP_N, ndi, mi, ndi, 1.0, &e, di, psi_t, ndi, 0.0, ta, ndi,
    )?;
    gpu.gemm(
        OP_N, OP_N, ndi, mi, mi, -1.0, psi_t, ndi, &e_kk, di, 1.0, ta, ndi,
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
    Ok(())
}

/// Ġ's diagonal blocks onto F's in `tc`.
#[track_caller]
fn g_diagonal(
    gpu: &GpuResources,
    dims: Dims,
    frame: &Frame<'_, impl DeviceSlice<f64>>,
    tc: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Dims { di, mi, ndi, .. } = dims;
    let Blocks { nn, nk, kk, .. } = dims.blocks();
    let (e, theta) = (frame.e, frame.theta);
    let e_nk = part(&e, nk.at, nk.len);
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
        &mut part_mut(tc, nn.at, nn.len),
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
        &mut part_mut(tc, nn.at, nn.len),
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
        &mut part_mut(tc, kk.at, kk.len),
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
        &mut part_mut(tc, kk.at, kk.len),
        di,
    )?;
    Ok(())
}

/// Ẋ on the host, its `⊙ Γ` through `out`'s head, from Ġ's blocks in `tc`,
/// Ṙ′_kk in `ta`, R′ in `tb` and Ψ, X and Ψ̇ in their tiles.
#[track_caller]
fn x_dot_by_gaps<H, T>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dims: Dims,
    frame: &Frame<'_, impl DeviceSlice<f64>>,
    bar: &Bar<'_>,
    [ta, tb, tc, psi_t, x_t, psi_dot_t]: [&T; 6],
    out: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
{
    let Dims {
        m, nd, di, mi, ndi, ..
    } = dims;
    let Blocks { nn, nk, kk, .. } = dims.blocks();
    let (sp, e, theta) = (frame.sp, frame.e, frame.theta);
    let (e_kk, z_ddot, r_kk) = (
        part(&e, kk.at, kk.len),
        part(&bar.q_ddot, nk.at, nk.len),
        part(tb, kk.at, kk.len),
    );
    // Ẋ ⊙ Γ into out's head.
    let (g_nn, g_kk) = (part(tc, nn.at, nn.len), part(tc, kk.at, kk.len));
    let (psi_d, x_d, psi_dot_d) = (
        part(psi_t, 0, nd * m),
        part(x_t, 0, nd * m),
        part(psi_dot_t, 0, nd * m),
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
        OP_N, OP_N, ndi, mi, mi, -1.0, &theta, ndi, ta, mi, 1.0, out, ndi,
    )?;
    let mut x_dot = with_read(gpu, host, &part(&*out, 0, nd * m), <[f64]>::to_vec)?;
    sp.by_gaps(&mut x_dot);
    Ok(x_dot)
}

/// Ÿ's blocks in the frame into `tc`, from Ψ, X and Ψ̇ in their tiles and
/// Ẋ (`x_dot`), through `ta` and `tb`.
#[track_caller]
fn frame_blocks<H, T>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dims: Dims,
    frame: &Frame<'_, impl DeviceSlice<f64>>,
    bar: &Bar<'_>,
    x_dot: &[f64],
    [ta, tb, tc, psi_t, x_t, psi_dot_t]: [&mut T; 6],
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
{
    let Dims {
        m, nd, di, mi, ndi, ..
    } = dims;
    let Blocks { nn, kn, nk, kk } = dims.blocks();
    let theta = frame.theta;
    let z_ddot = part(&bar.q_ddot, nk.at, nk.len);
    let (psi_d, x_d, psi_dot_d) = (
        part(&*psi_t, 0, nd * m),
        part(&*x_t, 0, nd * m),
        part(&*psi_dot_t, 0, nd * m),
    );
    // Ÿ's blocks in the frame into tc, ΘᵀΨ and ΨΘᵀ in ta.
    let mm = m * m;
    theta_psi(gpu, dims, theta, psi_d, ta)?;
    let (th_psi, psi_th) = (part(&*ta, 0, mm), part(&*ta, mm, nd * nd));
    {
        let mut at = part_mut(tc, nn.at, nn.len);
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
        put(gpu, host, tb, x_dot)?;
        let mut at = part_mut(tc, nk.at, nk.len);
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
        &mut part_mut(tc, kn.at, kn.len),
        di,
    )?;
    {
        let mut at = part_mut(tc, kk.at, kk.len);
        gpu.gemm(
            OP_T, OP_N, mi, mi, ndi, -1.0, &z_ddot, di, &psi_d, ndi, 0.0, &mut at, di,
        )?;
        for right in [&psi_dot_d, &x_d] {
            gpu.gemm(
                OP_T, OP_N, mi, mi, ndi, -1.0, &theta, ndi, right, ndi, 1.0, &mut at, di,
            )?;
        }
    }
    Ok(())
}

/// ΘᵀΨ (`m × m`) and then ΨΘᵀ (`nd × nd`) into `ta`'s head.
#[track_caller]
fn theta_psi(
    gpu: &GpuResources,
    dims: Dims,
    theta: Part<'_, f64>,
    psi_d: Part<'_, f64>,
    ta: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Dims { m, nd, mi, ndi, .. } = dims;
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
    Ok(())
}
