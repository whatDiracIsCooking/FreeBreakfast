//! Forms the tangents of the orbital source term X and of A along a product's directions.
//!
//! # X and A
//!
//! [`source_tangent`] forms the orbital source term's tangent in the MO
//! basis (`cpp-final`'s `add_source`), B whole: X = 2 h h̄ + 2 Σ_L B^L Λ_L
//! is [`crate::nevpt2::adjoint::orbital_source`]'s X exactly (Cᵀ B_AO C Λ = B_MO Λ),
//! so its tangent is
//!
//! ```text
//! Ẋ = 2 h ḣ̄ + 2 Σ_L B^L Λ̇_L + 2 ḣ h̄ + 2 Σ_L Ḃ^L Λ_L,    Ȧ = Ẋ − Ẋᵀ
//! ```
//!
//! at the summed adjoint (E_corr's and Φ's) and its summed tangent, four
//! gemms a direction, B read as an `(n_aux n_mo) × n_mo` matrix by its
//! symmetry in the pair.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, part, part_mut,
};
use fb_recipes::einsum::{Block, permute};

use crate::nevpt2::adjoint::Functional;

/// Writes the orbital source term's tangent in the MO basis into `source`
/// (the module's "X and A").
///
/// It is taken along each direction (ḣ, Ḃ), stacked as [`adjoint_tangent`]
/// takes them, with the adjoint `(h_bar, lambda)` at the point and its
/// tangent `(h_bar_dot, lambda_dot)` stacked the same way (E_corr's and
/// Φ's summed, symmetric, in [`sc_adjoint`]'s layouts), direction k's Ẋ
/// and Ȧ written at `k n_mo²` of `x_dot` and `a_dot`, each `n_mo²`
/// column-major, X_xy at `x + n_mo y`, as
/// [`crate::nevpt2::adjoint::orbital_source`] lays X and A out. Four gemms, a copy
/// and a permute a direction, on `gpu`'s stream.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for an extent past the
/// BLAS's 32-bit dispatch; a gemm's, a copy's or a permute's failure.
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(adjoint.0.len(), f.n_mo() * f.n_mo()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()) && eq!(adjoint.1.len(), b_mo.len()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len()),
    "ḣ and Ḃ are whole directions"
)]
#[debug_requires(
    eq!(tangent.0.len(), directions.0.len()) && eq!(tangent.1.len(), directions.1.len()),
    "ḣ̄ and Λ̇ are a direction's each"
)]
#[debug_requires(
    eq!(source.0.len(), directions.0.len()) && eq!(source.1.len(), directions.0.len()),
    "Ẋ and Ȧ are n_mo² a direction"
)]
#[track_caller]
pub fn source_tangent(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    adjoint: (Part<'_, f64>, Part<'_, f64>),
    directions: (Part<'_, f64>, Part<'_, f64>),
    tangent: (Part<'_, f64>, Part<'_, f64>),
    source: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq) = (m * m, q * m * m);
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 source tangent: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, qmi) = (blas("n_mo", m)?, blas("n_aux n_mo", q * m)?);
    let (h_bar, lambda) = adjoint;
    let (h_dot, b_dot) = directions;
    let (h_bar_dot, lambda_dot) = tangent;
    let (x_dot, a_dot) = source;
    let count = h_dot.len() / m2;
    let transposed = Block::whole(&[m, m]).permuted(&[1, 0]);
    for k in 0..count {
        let mut x = part_mut(x_dot, k * m2, m2);
        let (hd, bd) = (part(&h_dot, k * m2, m2), part(&b_dot, k * bq, bq));
        let (hbd, ld) = (part(&h_bar_dot, k * m2, m2), part(&lambda_dot, k * bq, bq));
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &h_mo, mi, &hbd, mi, 0.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &b_mo, qmi, &ld, qmi, 1.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &hd, mi, &h_bar, mi, 1.0, &mut x, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &bd, qmi, &lambda, qmi, 1.0, &mut x, mi,
        )?;
        let mut a = part_mut(a_dot, k * m2, m2);
        gpu.stream().copy_device(&mut a, &x)?;
        permute(
            gpu,
            -1.0,
            (&x, &transposed),
            1.0,
            (&mut a, &Block::whole(&[m, m])),
        )?;
    }
    Ok(())
}
