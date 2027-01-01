//! Forms the rotation cross terms τκ and κκ and the κ_oo rows as Gram matrices of `n_mo²` stacks.
//!
//! # The rotation cross terms and the κ_oo rows
//!
//! Write N for the functional, I = (h_MO, B_MO) and O(M, κ) = κᵀ M + M κ.
//! Along the one path C(R) exp(K), K = κ_nr + κ_oo, the product leaves
//!
//! ```text
//! τκ_AB = ⟨N_I, O(I^A, κ^B) + O(I^B, κ^A)⟩
//! κκ_AB = ⟨N_I, ½ O(O(I, κ^A), κ^B) + (A ↔ B)⟩
//! ```
//!
//! For symmetric M, h̄ and Λ, ⟨N_I, O(M, κ)⟩ = ⟨κ, X(M)⟩ with
//! X(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q), X_N = X(I) the source term. Per
//! coordinate: X(t_A) from t's ḣ and Ḃ; Y_A = X(O(I, κ^A)) =
//! κᵀ X_N + 2 h κ h̄ + 2 Σ_Q B_Q κ Λ_Q; and X(I^A) = X(t_A) − Y_A. Then
//!
//! ```text
//! τκ_AB = ⟨κ^B, X(I^A)⟩ + ⟨κ^A, X(I^B)⟩      κκ_AB = ½ (⟨κ^B, Y_A⟩ + ⟨κ^A, Y_B⟩)
//! κ_oo row_AB = ½ (⟨κ_oo^B, [X_N, κ_nr^A]⟩ + ⟨κ_oo^A, [X_N, κ_nr^B]⟩)
//! ```
//!
//! κ the total, each a Gram matrix of `n_mo²` stacks ([`rotation_terms`]).
//! The κ_oo rows are Z · g's, by BCH's term on the mixed pairs and the
//! Z-vector equation; E_cas's are zero at the converged CASSCF, and N's own
//! κ_oo terms are in t's κ, so the product, τκ and κκ carry them. Each is
//! symmetric by construction.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::adjoint::read;
use crate::functional::Functional;

/// The rotation cross terms and the κ_oo rows (the module's "The rotation
/// cross terms and the κ_oo rows"), each `k × k` column-major and
/// symmetric by construction.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RotationTerms {
    /// τκ.
    pub tau: Vec<f64>,
    /// κκ.
    pub kappa: Vec<f64>,
    /// The κ_oo rows.
    pub kappa_oo: Vec<f64>,
}

/// The `(device, pinned)` doubles [`rotation_terms`] takes over `k`
/// coordinates: X_N, X(t), Y, V and κ_oo (`n_mo²` a coordinate), a work
/// `n_mo²`, κ Λ (`n_aux n_mo²`) and a Gram matrix; and a host end of k².
///
/// ```
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian::rotation_scratch;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(rotation_scratch(&f, 3), (2 * 121 + 4 * 3 * 121 + 10 * 121 + 9, 9));
/// ```
#[must_use]
pub fn rotation_scratch(f: &Functional, k: usize) -> (usize, usize) {
    let m2 = f.n_mo() * f.n_mo();
    (2 * m2 + 4 * k * m2 + f.counts.aux * m2 + k * k, k * k)
}

/// The lengths [`rotation_terms`] reads its stacks by and the extents it
/// hands the BLAS.
struct Extents {
    m2: usize,
    bq: usize,
    mi: i32,
    qi: i32,
    qmi: i32,
    m2i: i32,
    ki: i32,
    stride: i64,
}

/// The point and the adjoint [`rotation_terms`] is taken at.
struct Point<'a> {
    h_mo: Part<'a, f64>,
    b_mo: Part<'a, f64>,
    h_bar: Part<'a, f64>,
    lambda: Part<'a, f64>,
}

/// The coordinates' stacks: ḣ, Ḃ, κ and κ_nr.
struct Stacks<'a> {
    t_h: Part<'a, f64>,
    t_b: Part<'a, f64>,
    kappa: Part<'a, f64>,
    kappa_nr: Part<'a, f64>,
}

/// The scratch a coordinate's stage writes: the stacks of X(t), Y and V,
/// the `n_mo²` work and κ Λ.
struct Tenants<'a, 'b> {
    x_t: &'a mut PartMut<'b, f64>,
    y: &'a mut PartMut<'b, f64>,
    v: &'a mut PartMut<'b, f64>,
    work: &'a mut PartMut<'b, f64>,
    kl: &'a mut PartMut<'b, f64>,
}

/// Narrows the extents of `k` coordinates over `m` orbitals and `q`
/// auxiliary functions, one past the BLAS's 32-bit dispatch refused
/// `InvalidConfig`.
fn rotation_extents(m: usize, q: usize, k: usize) -> Result<Extents> {
    let (m2, bq) = (m * m, q * m * m);
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 rotation terms: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (mi, qi, qmi, m2i, ki) = (
        blas("n_mo", m)?,
        blas("n_aux", q)?,
        blas("n_aux n_mo", q * m)?,
        blas("n_mo²", m2)?,
        blas("k", k)?,
    );
    let stride = i64::from(qmi);
    Ok(Extents {
        m2,
        bq,
        mi,
        qi,
        qmi,
        m2i,
        ki,
        stride,
    })
}

/// Forms X(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q) into `out`, M_B read as the
/// `(n_aux n_mo) × n_mo` matrix of rows (Q, r) by its symmetry in the pair.
#[track_caller]
fn x_of(
    gpu: &GpuResources,
    e: &Extents,
    at: &Point<'_>,
    m_h: &Part<'_, f64>,
    m_b: &Part<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (mi, qmi) = (e.mi, e.qmi);
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, 2.0, m_h, mi, &at.h_bar, mi, 0.0, out, mi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, 2.0, m_b, qmi, &at.lambda, qmi, 1.0, out, mi,
    )
}

/// Forms coordinate `i`'s X(t_i), Y_i and V_i into their stacks.
#[track_caller]
fn coordinate_stacks(
    gpu: &GpuResources,
    e: &Extents,
    at: &Point<'_>,
    stacks: &Stacks<'_>,
    x_n: &Part<'_, f64>,
    i: usize,
    to: Tenants<'_, '_>,
) -> Status {
    let &Extents {
        m2,
        bq,
        mi,
        qi,
        qmi,
        stride,
        ..
    } = e;
    let (h_mo, b_mo, h_bar, lambda) = (&at.h_mo, &at.b_mo, &at.h_bar, &at.lambda);
    let Tenants {
        x_t,
        y,
        v,
        work,
        kl,
    } = to;
    let ki_ = part(&stacks.kappa, i * m2, m2);
    let nr = part(&stacks.kappa_nr, i * m2, m2);
    x_of(
        gpu,
        e,
        at,
        &part(&stacks.t_h, i * m2, m2),
        &part(&stacks.t_b, i * bq, bq),
        &mut part_mut(x_t, i * m2, m2),
    )?;
    // Y_i = κᵀ X_N + 2 h κ h̄ + 2 Σ_Q B_Q κ Λ_Q, (Λ_Q κᵀ) per slab as
    // Λ's [Q, q] slab times κᵀ.
    let mut yi = part_mut(y, i * m2, m2);
    gpu.gemm(
        OP_T, OP_N, mi, mi, mi, 1.0, &ki_, mi, x_n, mi, 0.0, &mut yi, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, 1.0, h_mo, mi, &ki_, mi, 0.0, work, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, 2.0, &*work, mi, h_bar, mi, 1.0, &mut yi, mi,
    )?;
    gpu.gemm_strided_batched(
        OP_N, OP_T, qi, mi, mi, 1.0, lambda, qi, stride, &ki_, mi, 0, 0.0, kl, qi, stride, mi,
    )?;
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, 2.0, b_mo, qmi, &*kl, qmi, 1.0, &mut yi, mi,
    )?;
    // V_i = X_N κ_nr − κ_nr X_N.
    let mut vi = part_mut(v, i * m2, m2);
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, 1.0, x_n, mi, &nr, mi, 0.0, &mut vi, mi,
    )?;
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, -1.0, &nr, mi, x_n, mi, 1.0, &mut vi, mi,
    )
}

/// Returns the rotation cross terms τκ and κκ and the κ_oo rows over the k
/// coordinates (the module's "The rotation cross terms and the κ_oo
/// rows").
///
/// They are taken at the adjoint `(h_bar, lambda)` (`n_mo²` and `n_aux
/// n_mo²`, symmetric, in `sc_adjoint`'s layouts: E_corr's and Φ's summed,
/// or the QD Lagrangian's) and the point `(h_mo, b_mo)`; `stacks` the
/// coordinates' ḣ and Ḃ (the total tangent's, `n_mo²` and `n_aux n_mo²` a
/// coordinate) and κ (the total) and κ_nr (`n_mo²` column-major each), on
/// gpu0. Per coordinate five gemms and a strided-batched one, then three
/// Gram matrices, each down through the host end. `scratch` and the host
/// end hold [`rotation_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under [`rotation_scratch`]'s
/// or an extent past the BLAS's 32-bit dispatch; a gemm's, a copy's, a
/// permute's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(adjoint.0.len(), f.n_mo() * f.n_mo()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()) && eq!(adjoint.1.len(), b_mo.len()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    eq!(stacks.0.len() % h_mo.len(), 0)
        && eq!(stacks.1.len() * h_mo.len(), stacks.0.len() * b_mo.len())
        && eq!(stacks.2.len(), stacks.0.len())
        && eq!(stacks.3.len(), stacks.0.len()),
    "the stacks are whole coordinates"
)]
#[track_caller]
pub fn rotation_terms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    adjoint: (Part<'_, f64>, Part<'_, f64>),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<RotationTerms> {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let m2 = m * m;
    let k = stacks.0.len() / m2;
    let (need, pinned) = rotation_scratch(f, k);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 rotation terms: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} they take",
            scratch.len()
        )));
    }
    let e = rotation_extents(m, q, k)?;
    let Extents { bq, m2i, ki, .. } = e;
    let (h_bar, lambda) = adjoint;
    let (t_h, t_b, kappa, kappa_nr) = stacks;
    let at = Point {
        h_mo,
        b_mo,
        h_bar,
        lambda,
    };
    let stacks = Stacks {
        t_h,
        t_b,
        kappa,
        kappa_nr,
    };

    let (mut x_n, mut rest) = split_at_mut(scratch, m2);
    let (mut x_t, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut y, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut v, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut t_oo, mut rest) = split_at_mut(&mut rest, k * m2);
    let (mut work, mut rest) = split_at_mut(&mut rest, m2);
    let (mut kl, mut gram_out) = split_at_mut(&mut rest, bq);

    x_of(gpu, &e, &at, &at.h_mo, &at.b_mo, &mut x_n)?;
    let x_n = part(&x_n, 0, m2);
    for i in 0..k {
        let to = Tenants {
            x_t: &mut x_t,
            y: &mut y,
            v: &mut v,
            work: &mut work,
            kl: &mut kl,
        };
        coordinate_stacks(gpu, &e, &at, &stacks, &x_n, i, to)?;
    }
    let Stacks {
        kappa, kappa_nr, ..
    } = stacks;
    // X(I^i) = X(t_i) − Y_i, and κ_oo = κ − κ_nr.
    let flat = Block::whole(&[k * m2]);
    permute(gpu, -1.0, (&y, &flat), 1.0, (&mut x_t, &flat))?;
    gpu.stream().copy_device(&mut t_oo, &kappa)?;
    permute(gpu, -1.0, (&kappa_nr, &flat), 1.0, (&mut t_oo, &flat))?;

    // (i, j) = ⟨a_i, b_j⟩ over two stacks of k columns of n_mo².
    let mut gram = |a: &Part<'_, f64>, b: &Part<'_, f64>| -> Result<Vec<f64>> {
        let mut out = part_mut(&mut gram_out, 0, k * k);
        gpu.gemm(
            OP_T, OP_N, ki, ki, m2i, 1.0, a, m2i, b, m2i, 0.0, &mut out, ki,
        )?;
        read(gpu, host, &out)
    };
    let g_tau = gram(&kappa, &part(&x_t, 0, k * m2))?;
    let g_kappa = gram(&kappa, &part(&y, 0, k * m2))?;
    let g_oo = gram(&part(&t_oo, 0, k * m2), &part(&v, 0, k * m2))?;
    let sym = |g: &[f64], scale: f64| -> Vec<f64> {
        (0..k * k)
            .map(|at| scale * (g[at] + g[(at % k) * k + at / k]))
            .collect()
    };
    Ok(RotationTerms {
        tau: sym(&g_tau, 1.0),
        kappa: sym(&g_kappa, 0.5),
        kappa_oo: sym(&g_oo, 0.5),
    })
}
