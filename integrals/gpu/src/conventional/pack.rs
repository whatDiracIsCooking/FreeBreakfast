//! A product's densities combined and packed over AO pairs, and a packed
//! product unpacked, on one GPU's stream (`docs/conventional_eri.md`,
//! "The packing"): O(n_ao²) elements, n_ao copies of a packed row each.

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, wwr_blas_fill_mode,
    wwr_blas_operation,
};

use super::pidx;
use crate::df_eri::Density;

/// `Σ_i w[i] D_i` into `m`, `n × n` column-major, on `gpu`'s stream, each
/// `D_i` the density `d[i]` stands for: itself, `2 C Cᵀ` from its
/// occupied orbitals, or `L Rᵀ + R Lᵀ` from a left factor against a right
/// one ([`Density`]). A factor's term is added by gemm into `m`; a dense
/// one through `t`, its sum with `m`, copied back. A density of weight 0
/// adds nothing, and with every weight 0 `m` is zero.
///
/// # Errors
/// The library's refusal, or a copy's failure.
#[debug_requires(eq!(d.len(), w.len()), "a weight a density")]
#[debug_requires(eq!(m.len(), n * n), "M is n × n")]
#[debug_requires(eq!(t.len(), n * n), "T is n × n")]
pub(crate) fn combine(
    gpu: &mut GpuResources,
    n: usize,
    (d, w): (&[Density<'_>], &[f64]),
    m: &mut impl DeviceSliceMut<f64>,
    t: &mut impl DeviceSliceMut<f64>,
) -> Status {
    gpu.stream().zero(&mut *m)?;
    let ni = n as i32;
    let (op_n, op_t) = (
        wwr_blas_operation::WWR_BLAS_OP_N,
        wwr_blas_operation::WWR_BLAS_OP_T,
    );
    for (density, &w) in d.iter().zip(w) {
        if w == 0.0 {
            continue;
        }
        match *density {
            Density::Dense(dense) => {
                gpu.geam(op_n, op_n, ni, ni, w, &dense, ni, 1.0, &*m, ni, &mut *t, ni)?;
                gpu.stream().copy_device(&mut *m, &*t)?;
            }
            Density::Occupied(c, k) if k > 0 => {
                let ki = k as i32;
                gpu.gemm(
                    op_n,
                    op_t,
                    ni,
                    ni,
                    ki,
                    2.0 * w,
                    &c,
                    ni,
                    &c,
                    ni,
                    1.0,
                    &mut *m,
                    ni,
                )?;
            }
            Density::Shared(l, r, k) if k > 0 => {
                let ki = k as i32;
                gpu.gemm(op_n, op_t, ni, ni, ki, w, &l, ni, &r, ni, 1.0, &mut *m, ni)?;
                gpu.gemm(op_n, op_t, ni, ni, ki, w, &r, ni, &l, ni, 1.0, &mut *m, ni)?;
            }
            Density::Occupied(..) | Density::Shared(..) => {}
        }
    }
    Ok(())
}

/// `D`, `n × n` column-major, packed into `dp`, `n (n + 1) / 2` long, on
/// `gpu`'s stream:
///
/// ```text
/// dp[pidx(l, s)] = D_ls + D_sl   (l != s),    dp[pidx(l, l)] = D_ll,
/// ```
///
/// so a sum over every ordered pair `(l, s)` is a sum over packed pairs
/// and `J = A dp`. `w`, `n × n`, is its scratch: `D + Dᵀ` with `D`'s
/// diagonal, whose column `m` above the diagonal is packed row `m`. A
/// non-symmetric `D` packs its symmetric part, twice it off the diagonal.
///
/// # Errors
/// The library's refusal of the sum, or a copy's failure.
#[debug_requires(eq!(d.len(), n * n), "D is n × n")]
#[debug_requires(le!(n * n, w.len()), "the scratch holds an n × n matrix")]
#[debug_requires(eq!(dp.len(), pidx(n, 0)), "dp holds the packed pairs")]
pub(crate) fn pack(
    gpu: &mut GpuResources,
    n: usize,
    d: &impl DeviceSlice<f64>,
    w: &mut impl DeviceSliceMut<f64>,
    dp: &mut impl DeviceSliceMut<f64>,
) -> Status {
    if n == 0 {
        return Ok(());
    }
    let ni = n as i32;
    let (op_n, op_t) = (
        wwr_blas_operation::WWR_BLAS_OP_N,
        wwr_blas_operation::WWR_BLAS_OP_T,
    );
    gpu.geam(op_n, op_t, ni, ni, 1.0, d, ni, 1.0, d, ni, w, ni)?;
    // The diagonal, D's own: a 1 × n matrix at leading dimension n + 1 is
    // the diagonal of an n × n one.
    gpu.geam(op_n, op_n, 1, ni, 1.0, d, ni + 1, 0.0, d, ni + 1, w, ni + 1)?;
    for m in 0..n {
        let row = part(w, m * n, m + 1);
        gpu.stream()
            .copy_device(&mut part_mut(dp, pidx(m, 0), m + 1), &row)?;
    }
    Ok(())
}

/// `y`, a packed product `n (n + 1) / 2` long, unpacked into `f`, `n × n`
/// column-major, on `gpu`'s stream: `f_mn = f_nm = y[pidx(m, n)]`, exactly
/// symmetric. Packed row `m` is `f`'s column `m` above the diagonal, the
/// lower triangle its mirror.
///
/// # Errors
/// A copy's failure, or the mirror's launch.
#[debug_requires(eq!(y.len(), pidx(n, 0)), "y holds the packed pairs")]
#[debug_requires(eq!(f.len(), n * n), "F is n × n")]
pub(crate) fn unpack(
    gpu: &mut GpuResources,
    n: usize,
    y: &impl DeviceSlice<f64>,
    f: &mut impl DeviceSliceMut<f64>,
) -> Status {
    for m in 0..n {
        let row = part(y, pidx(m, 0), m + 1);
        gpu.stream()
            .copy_device(&mut part_mut(f, m * n, m + 1), &row)?;
    }
    let ni = n as i32;
    fb_recipes::mirror_triangle(gpu, wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_UPPER, ni, f, ni)
}
