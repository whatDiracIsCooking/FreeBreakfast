//! The kept span's rotation (`docs/caspt2_gradient.md`, "The kept span").
//!
//! ```text
//! G = V_nᵀ Ū Uᵀ V_k = 2 V_nᵀ A Ā V_k + (V_nᵀ (S T̄ + S₁ t̄1) + R) Uᵀ V_k
//! Y = V_n [G_nl / (σ_l − σ_n)] V_kᵀ
//! ```
//!
//! over the class's [`Span`], Ā, T̄ and t̄1 the walk's
//! ([`super`], "The bars"). R holds the residuals the class does not read,
//! the couplings' and a multistate state's own, already over V_n
//! ([`Form::outside`]). One S serves both ± blocks:
//! `S_± = c S` for Sijr and Srsi, and S commutes with the swap for Srs and
//! Sij, so no pair (n, l) of opposite signs contributes.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, blas_extent, part,
    split_at_mut,
};
use fb_recipes::{Parity, axpy, symmetrize};

use super::{BASIS, Form};
use crate::caspt2::Span;
use crate::class_solve::Walk;

impl Span {
    /// The kept modes.
    fn kept(&self) -> usize {
        self.sigma.len() - self.dropped
    }

    /// The doubles of residuals over the dropped modes, `dropped × m`
    /// column-major, m the kept ones.
    #[must_use]
    pub fn residuals(&self) -> usize {
        self.dropped * self.kept()
    }
}

/// What b's residual is of: S as b reads it, S₁, T̄ and t̄1, row-major,
/// `d × d`, `d × n1`, `d × m` and `n1 × m`.
#[derive(Clone, Copy)]
pub(super) struct LinearResidual<'a>(pub(super) [Part<'a, f64>; 4]);

impl LinearResidual<'_> {
    /// `V_nᵀ (S T̄ + S₁ t̄1)` into `out`, `n_d × m` column-major, `v_n` its
    /// `d × n_d`; `work` holds `d m`.
    #[track_caller]
    pub(super) fn over(
        &self,
        gpu: &GpuResources,
        [d, m]: [usize; 2],
        v_n: Part<'_, f64>,
        out: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let extent = |x| blas_extent(BASIS, x);
        let (di, mi, ni) = (extent(d)?, extent(m)?, extent(v_n.len() / d)?);
        let [s, s1, bar, one_bar] = &self.0;
        gpu.gemm(OP_T, OP_T, di, mi, di, 1.0, s, di, bar, mi, 0.0, work, di)?;
        if !s1.is_empty() {
            let one = extent(s1.len() / d)?;
            gpu.gemm(
                OP_T, OP_T, di, mi, one, 1.0, s1, one, one_bar, mi, 1.0, work, di,
            )?;
        }
        gpu.gemm(
            OP_T, OP_N, ni, mi, di, 1.0, &v_n, di, &*work, di, 0.0, out, ni,
        )
    }
}

/// Adds Y of `of`'s span onto `s_bar`, `d²`, unsymmetrized, or nothing
/// where it has none: U, A as it is built and the symmetric Ā, and `b`
/// what [`LinearResidual`] holds; `work` holds four `d²`.
#[track_caller]
pub(super) fn turned<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: &Form<'_>,
    [u, a, a_bar]: [Part<'_, f64>; 3],
    b: [Part<'_, f64>; 4],
    s_bar: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let Some(span) = &of.basis.span else {
        return Ok(());
    };
    let gpu = walk.gpu;
    let (n, m) = (span.dropped, span.kept());
    let d = span.v.len() / span.sigma.len();
    let extent = |x| blas_extent(BASIS, x);
    let (di, mi, ni) = (extent(d)?, extent(m)?, extent(n)?);
    let (mut v, mut rest) = split_at_mut(work, span.v.len());
    let (mut x, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut g, mut rest) = split_at_mut(&mut rest, n * m);
    let (mut r, mut z) = split_at_mut(&mut rest, n * m);
    walk.put(&mut v, span.v.iter().copied())?;
    let (v_n, v_k) = (part(&v, 0, d * n), part(&v, d * n, d * m));

    // R and b's, against Uᵀ V_k.
    LinearResidual(b).over(gpu, [d, m], v_n, &mut r, &mut z)?;
    if let Some(outside) = of.outside {
        walk.put(&mut g, outside.iter().copied())?;
        axpy(gpu, 1.0, &g, &mut r)?;
    }
    gpu.gemm(
        OP_T, OP_N, mi, mi, di, 1.0, &u, di, &v_k, di, 0.0, &mut z, mi,
    )?;
    gpu.gemm(OP_N, OP_N, ni, mi, mi, 1.0, &r, ni, &z, mi, 0.0, &mut g, ni)?;
    // 2 V_nᵀ A, then against Ā V_k.
    symmetrize(gpu, d, (0.5, Parity::Symmetric), &a, &mut x)?;
    gpu.gemm(
        OP_T, OP_N, ni, di, di, 2.0, &v_n, di, &x, di, 0.0, &mut z, ni,
    )?;
    gpu.gemm(
        OP_N, OP_N, di, mi, di, 1.0, &a_bar, di, &v_k, di, 0.0, &mut x, di,
    )?;
    gpu.gemm(OP_N, OP_N, ni, mi, di, 1.0, &z, ni, &x, di, 1.0, &mut g, ni)?;
    let over = |g: &[f64]| divided(span, d, g);
    let psi = walk.read(&g, over)?;
    walk.put(&mut g, psi.into_iter())?;
    gpu.gemm(
        OP_N, OP_N, di, mi, ni, 1.0, &v_n, di, &g, ni, 0.0, &mut x, di,
    )?;
    gpu.gemm(
        OP_N, OP_T, di, di, mi, 1.0, &x, di, &v_k, di, 1.0, s_bar, di,
    )
}

/// `g_nl / (σ_l − σ_n)`; a pair within σ's round-off, `ε √d` of the
/// largest, is undetermined and turns nothing.
fn divided(span: &Span, d: usize, g: &[f64]) -> Vec<f64> {
    let (dropped, kept) = span.sigma.split_at(span.dropped);
    let floor = f64::EPSILON * (d as f64).sqrt() * kept[kept.len() - 1];
    (g.chunks(dropped.len()).zip(kept))
        .flat_map(|(column, l)| {
            column.iter().zip(dropped).map(move |(g, n)| {
                let gap = l - n;
                if gap > floor { g / gap } else { 0.0 }
            })
        })
        .collect()
}
