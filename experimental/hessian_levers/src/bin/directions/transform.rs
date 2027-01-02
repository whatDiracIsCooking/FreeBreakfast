//! The one-index transform's B part and its adjoint.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, part};

/// A block's extents, as the BLAS takes them.
#[derive(Clone, Copy)]
pub struct Extents {
    pub m: usize,
    pub q: usize,
    pub mi: i32,
    pub qi: i32,
    /// `n_aux n_mo`.
    pub qmi: i32,
}

impl Extents {
    /// # Panics
    /// Past the 32-bit extents, which the step layer refuses first.
    #[must_use]
    pub fn new(m: usize, q: usize) -> Extents {
        let narrow = |n: usize| i32::try_from(n).expect("a 32-bit extent");
        Extents {
            m,
            q,
            mi: narrow(m),
            qi: narrow(q),
            qmi: narrow(q * m),
        }
    }
}

/// `b_out_Q += B_Q t + tᵀ B_Q` for every Q, B in `[p][q][Q]`: the B half of
/// `hessian_tangents::Transform::one_index`
/// (`mrpt/gpu/src/nevpt2/hessian_tangents.rs`), which is private, copied at
/// 1bc1a84f4. `4 n_aux n_mo³` flops.
///
/// # Errors
/// A gemm's.
pub fn one_index(
    gpu: &GpuResources,
    e: Extents,
    b: &Part<'_, f64>,
    t: &impl DeviceSlice<f64>,
    b_out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Extents { mi, qi, qmi, .. } = e;
    gpu.gemm(OP_N, OP_N, qmi, mi, mi, 1.0, b, qmi, t, mi, 1.0, b_out, qmi)?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        qi,
        mi,
        mi,
        1.0,
        b,
        qi,
        i64::from(qmi),
        t,
        mi,
        0,
        1.0,
        b_out,
        qi,
        i64::from(qmi),
        mi,
    )
}

/// `out = O*_B(Λ) = Σ_Q (B_Qᵀ Λ_Q + B_Q Λ_Qᵀ)`, `n_mo²` column-major,
/// [`one_index`]'s adjoint for a B symmetric in its pair and any Λ:
/// ⟨O*_B(Λ), t⟩ = ⟨Λ, O(B, t)⟩. The first term is one gemm over B as the
/// `(n_aux n_mo) × n_mo` matrix; the second sums over Λ's second index, one
/// gemm of `n_aux` rows each. `4 n_aux n_mo³` flops.
///
/// # Errors
/// A gemm's.
pub fn one_index_adjoint(
    gpu: &GpuResources,
    e: Extents,
    b: &Part<'_, f64>,
    lambda: &Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Extents { m, q, mi, qi, qmi } = e;
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, 1.0, b, qmi, lambda, qmi, 0.0, out, mi,
    )?;
    // Σ_r B[Q, r, p] Λ[Q, s, p], the slab of p of each.
    for p in 0..m {
        let at = p * q * m;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            qi,
            1.0,
            &part(b, at, q * m),
            qi,
            &part(lambda, at, q * m),
            qi,
            1.0,
            out,
            mi,
        )?;
    }
    Ok(())
}

/// [`one_index_adjoint`] where every Λ_Q is symmetric too: `2 Σ_Q B_Qᵀ
/// Λ_Q`, half the flops.
///
/// # Errors
/// The gemm's.
pub fn one_index_adjoint_symmetric(
    gpu: &GpuResources,
    e: Extents,
    b: &Part<'_, f64>,
    lambda: &Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Extents { mi, qmi, .. } = e;
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, 2.0, b, qmi, lambda, qmi, 0.0, out, mi,
    )
}
