//! A product's densities combined on one GPU's stream, before
//! `fb_integrals_sys::pack_lower` packs the sum over AO pairs, one launch,
//! and `fb_integrals_sys::unpack_lower` unpacks the product, one launch
//! (`docs/conventional_eri.md`, "The packing").

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, wwr_blas_operation};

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
