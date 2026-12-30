//! The Roothaan step of the loop ([`Loop`](crate::Loop)), and the closed
//! shell's density from its orbitals: `F' = X F X`, its eigensolve,
//! `C = X C'`, and `D = 2 C_occ C_occᵀ`, each on the GPU's stream.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources};
use fb_recipes::congruence;

use crate::{OP_N, OP_T, blas_dims};

/// The Roothaan step's matrices: the operator and X it reads, the scratch
/// it writes through, and the orbitals it leaves.
pub(crate) struct Roothaan<'a, F, X, T, O, E, W, I, C> {
    pub(crate) f: &'a F,
    pub(crate) x: &'a X,
    pub(crate) t: &'a mut T,
    pub(crate) f_ortho: &'a mut O,
    pub(crate) epsilon: &'a mut E,
    pub(crate) work: &'a mut W,
    pub(crate) info: &'a mut I,
    pub(crate) c: &'a mut C,
}

/// The Roothaan step at the operator `r.f`: `F' = X F X`, its eigensolve
/// and the orbitals `C = X C'`, on the GPU's stream.
pub(crate) fn roothaan<F, X, T, O, E, W, I, C>(
    gpu: &GpuResources,
    n: usize,
    r: Roothaan<'_, F, X, T, O, E, W, I, C>,
) -> Status
where
    F: DeviceSlice<f64>,
    X: DeviceSlice<f64>,
    T: DeviceSliceMut<f64>,
    O: DeviceSliceMut<f64>,
    E: DeviceSliceMut<f64>,
    W: DeviceSliceMut<f64>,
    I: DeviceSliceMut<i32>,
    C: DeviceSliceMut<f64>,
{
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "layout's refusal of an n² past the i32"
    )]
    let ni = n as i32;
    // X is symmetric, so Xᵀ F X is X (F X).
    let x = (OP_N, r.x);
    congruence(gpu, (n, n, n, n), x, r.f, x, (1.0, 0.0), r.t, r.f_ortho)?;
    // Not `fb_recipes::symmetric`'s `generalized`, which reads Xᵀ and the flag at once.
    gpu.syevd(n, r.f_ortho, r.epsilon, r.work, r.info)?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        ni,
        ni,
        1.0,
        r.x,
        ni,
        &*r.f_ortho,
        ni,
        0.0,
        r.c,
        ni,
    )
}

/// A closed shell's density from its orbitals, `D = 2 C_occ C_occᵀ`, C's
/// first `n_occ` columns, on the GPU's stream: the loop's, and the one a
/// caller forms a density from orbitals by.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's `i32`;
/// an enqueue's failure.
pub fn closed_density(
    gpu: &GpuResources,
    n: usize,
    n_occ: usize,
    c: &impl DeviceSlice<f64>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let [ni, occ] = blas_dims([n, n_occ])?;
    gpu.gemm(OP_N, OP_T, ni, ni, occ, 2.0, c, ni, c, ni, 0.0, d, ni)
}
