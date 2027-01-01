//! Computes the rotation terms R_ABC over n coordinates, Eq. rot3
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative").
//!
//! They are t's parts with κ and no second- or third-derivative integral,
//! at N's adjoint a = (h̄, Λ) and at each coordinate's first-order adjoint
//! 𝔞^C, and the CI vectors' jets at y and ẏ^C.
//!
//! # The orbital lines
//!
//! With J^A = O(I, κ^A) and the tangent t_A = I^A + J^A, the two orbital
//! lines of eq. rot3 regroup as one sum over the six orderings σ:
//!
//! ```text
//! T1(A, B, C) = ⟨a, O(O(M^A, κ^B), κ^C)⟩     M^A = ½ t_A − ⅓ J^A = ½ I^A + ⅙ J^A
//! T2(A, B, C) = ⟨𝔞^C, O(P^A, κ^B)⟩           P^A = t_A − ½ J^A = I^A + ½ J^A
//! ```
//!
//! the first line's ½ Σ_(BC|A) and ⅙ Σ_perm folded into M^A, the second's
//! τκ + κκ (the Hessian's, `nevpt2::hessian`'s "The rotation cross terms
//! and the κ_oo rows") into P^A. For symmetric M and b, ⟨b, O(M, κ)⟩ =
//! ⟨κ, X_b(M)⟩ with X_b(M) = 2 (M_h h̄_b + Σ_Q M_Q Λ_b,Q), so per coordinate
//! A, as the Hessian's Y,
//!
//! ```text
//! T1(A, B, C) = ⟨κ^C, κ^Bᵀ X_a(M^A) + 2 M^A_h κ^B h̄ + 2 Σ_Q M^A_Q κ^B Λ_Q⟩
//! T2(A, B, C) = ⟨κ^B, X_𝔞^C(P^A)⟩
//! ```
//!
//! each an `n × n` Gram matrix of `n_mo²` stacks, X_𝔞^C(P^A) for every C
//! by two gemms over the first-order adjoints' stacks.
//!
//! # The CI line
//!
//! The roots' generator 𝒦^A = Ξ^A Cᵀ − C Ξ^Aᵀ + C Θ^A Cᵀ is read from the
//! tangents' raw ċ^A_r by the QD product's rule
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"): with
//! D^A = Cᵀ ċ^A, ξ^A_r = ċ^A_r − C D^A_·r and Θ^A = ½ (D^A − D^Aᵀ). With
//! G^AB = Ξ^Aᵀ Ξ^B, and CᵀΞ = 0,
//!
//! ```text
//! 𝒦^A 𝒦^B C       = −C G^AB + Ξ^A Θ^B + C Θ^A Θ^B
//! 𝒦^A 𝒦^B 𝒦^C C   = Ξ^A (Θ^B Θ^C − G^BC) + C (Θ^A Θ^B Θ^C − Θ^A G^BC − G^AB Θ^C)
//! ```
//!
//! so the line Σ_r (⟨y_r, c_r^ABC⟩ + Σ_(AB|C) ⟨c_r^AB, ẏ_r^C⟩) is a sum
//! over the orderings of ⅙ tr(Yᵀ 𝒦^σ1 𝒦^σ2 𝒦^σ3 C) + ½ tr(Ẏ^σ3ᵀ 𝒦^σ1 𝒦^σ2
//! C), traces of R × R products of the Grams of (C, ċ, y, ẏ): seven gemms
//! over the determinants, the rest on the host. At one root Θ = 0 and it
//! is the page's ⅔ Σ_(AB|C) (u_A·u_B) (F_c·u_C) when y is F_c and ẏ^C the
//! product's.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use crate::functional::Functional;
use crate::nevpt2::adjoint::read;

/// How far the roots may be from orthonormal, each element of CᵀC − 1:
/// the QD product's.
const ORTHONORMAL: f64 = 1e-10;

/// The doubles of the CI line's seven Grams over `k` coordinates of
/// `roots` roots: CᵀC, Cᵀċ, Cᵀy, Cᵀẏ, ċᵀċ, ċᵀy and ċᵀẏ.
fn ci_grams_len(k: usize, roots: usize) -> usize {
    let kr = k * roots;
    2 * roots * roots + 3 * kr * roots + 2 * kr * kr
}

/// Returns the `(device, pinned)` doubles [`rotation_terms`] takes over
/// `k` coordinates of `roots` roots.
///
/// They are J, M and Λ κᵀ (`n_aux n_mo²` each, J and M with their `n_mo²`
/// h parts), X_a(M) and a work `n_mo²`, a stack of `k n_mo²`, a Gram
/// matrix of k², and the CI line's Grams (`2 R² + 3 k R² + 2 k² R²`),
/// which the host end reads.
///
/// ```
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic::rotation::rotation_scratch;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let grams = 2 * 4 + 3 * 3 * 4 + 2 * 36;
/// assert_eq!(rotation_scratch(&f, 3, 2), (3 * 1210 + 4 * 121 + 3 * 121 + 9 + grams, grams));
/// ```
#[must_use]
pub fn rotation_scratch(f: &Functional, k: usize, roots: usize) -> (usize, usize) {
    let m2 = f.n_mo() * f.n_mo();
    let grams = ci_grams_len(k, roots);
    (
        3 * f.counts.aux * m2 + 4 * m2 + k * m2 + k * k + grams,
        grams,
    )
}

/// Returns Eq. rot3's R_ABC over the k coordinates (the module's sums),
/// `k³` at `(A k + B) k + C`, symmetric by its sum over the orderings.
///
/// At the point `(h_mo, b_mo, c)`, `c` the `roots` orthonormal CI vectors
/// one after another; N's adjoint `(h̄, Λ, y)`; the first-order adjoints
/// 𝔞^C's `(h̄, Λ, ẏ)` stacked a coordinate each; and the tangents' stacks
/// `(ḣ, Ḃ, ċ, κ)`, t_A's total (`n_mo²`, `n_aux n_mo²`, `roots n_det` and
/// κ = κ_nr + κ_oo's `n_mo²` column-major, a coordinate each). Every h and
/// B is in `sc_adjoint`'s layouts and symmetric, each κ antisymmetric; all
/// on gpu0. Per coordinate a few gemms of `n_aux n_mo³` a coordinate and
/// two Gram matrices down through the host end, then the CI line's Grams.
/// `scratch` and the host end hold [`rotation_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under [`rotation_scratch`]'s,
/// an extent past the BLAS's 32-bit dispatch, or roots not orthonormal
/// within 1e-10, naming the pair; a gemm's, a permute's, a copy's or a
/// read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(le!(1, roots), "one root at least")]
#[debug_requires(
    eq!(point.0.len(), f.n_mo() * f.n_mo()) && eq!(adjoint.0.len(), point.0.len()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(point.1.len(), f.counts.aux * f.n_mo() * f.n_mo()) && eq!(adjoint.1.len(), point.1.len()),
    "B and Λ are n_aux n_mo²"
)]
#[debug_requires(
    eq!(point.2.len() % roots, 0) && eq!(adjoint.2.len(), point.2.len()),
    "c and y are the roots' vectors"
)]
#[debug_requires(
    eq!(stacks.0.len() % point.0.len(), 0)
        && eq!(stacks.1.len() * point.0.len(), stacks.0.len() * point.1.len())
        && eq!(stacks.2.len() * point.0.len(), stacks.0.len() * point.2.len())
        && eq!(stacks.3.len(), stacks.0.len()),
    "the stacks are whole coordinates"
)]
#[debug_requires(
    eq!(first_order.0.len(), stacks.0.len())
        && eq!(first_order.1.len(), stacks.1.len())
        && eq!(first_order.2.len(), stacks.2.len()),
    "a first-order adjoint a coordinate"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn rotation_terms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    roots: usize,
    point: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    adjoint: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    first_order: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (host, scratch): (&mut Option<H>, &mut impl DeviceSliceMut<f64>),
) -> Result<Vec<f64>> {
    let m2 = f.n_mo() * f.n_mo();
    let k = stacks.0.len() / m2;
    let (r, dim) = (roots, point.2.len() / roots);
    let (need, pinned) = rotation_scratch(f, k, r);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 cubic rotation terms: the scratch is {} doubles and the host end {room}, \
             under the {need} and {pinned} they take",
            scratch.len()
        )));
    }
    let x = Extents::new(f, k, r, dim)?;
    let bq = x.bq;
    let line = Line {
        gpu,
        x,
        h_mo: point.0,
        b_mo: point.1,
        c: point.2,
        h_bar: adjoint.0,
        lambda: adjoint.1,
        y: adjoint.2,
        first_h: first_order.0,
        first_l: first_order.1,
        first_y: first_order.2,
        t_h: stacks.0,
        t_b: stacks.1,
        t_c: stacks.2,
        kappa: stacks.3,
    };

    let (j_h, mut rest) = split_at_mut(scratch, m2);
    let (j_b, mut rest) = split_at_mut(&mut rest, bq);
    let (mm_h, mut rest) = split_at_mut(&mut rest, m2);
    let (mm_b, mut rest) = split_at_mut(&mut rest, bq);
    let (kl, mut rest) = split_at_mut(&mut rest, bq);
    let (xm, mut rest) = split_at_mut(&mut rest, m2);
    let (work, mut rest) = split_at_mut(&mut rest, m2);
    let (stack, mut rest) = split_at_mut(&mut rest, k * m2);
    let (gram, mut grams) = split_at_mut(&mut rest, k * k);
    let mut carved = Carved {
        j_h,
        j_b,
        mm_h,
        mm_b,
        kl,
        xm,
        work,
        stack,
        gram,
    };

    // T1 and T2 at (A k + B) k + C, before the orderings' sum.
    #[expect(clippy::disallowed_macros, reason = "two k³ tensors on the host")]
    let (mut t1, mut t2) = (vec![0.0; k * k * k], vec![0.0; k * k * k]);
    for a in 0..k {
        line.one_index(a, &mut carved)?;
        line.m_and_p(a, &mut carved)?;
        line.x_of_m(&mut carved)?;
        line.t1_stack(&mut carved)?;
        let g = line.gram(host, &mut carved)?;
        for b in 0..k {
            for cc in 0..k {
                t1[(a * k + b) * k + cc] = g[cc + k * b];
            }
        }
        line.t2_stack(&mut carved)?;
        let g = line.gram(host, &mut carved)?;
        for b in 0..k {
            for cc in 0..k {
                t2[(a * k + b) * k + cc] = g[b + k * cc];
            }
        }
    }
    let ci = line.ci_terms(host, &mut grams)?;
    Ok(ordered_sum(k, &t1, &t2, &ci))
}

/// The extents [`rotation_terms`]' stages take, each within the BLAS's
/// 32-bit dispatch.
#[derive(Clone, Copy)]
struct Extents {
    /// `n_mo²`.
    m2: usize,
    /// `n_aux n_mo²`.
    bq: usize,
    /// The coordinates.
    k: usize,
    /// The roots.
    r: usize,
    /// `n_mo`.
    mi: i32,
    /// `n_aux`.
    qi: i32,
    /// `n_aux n_mo`.
    qmi: i32,
    /// `n_mo²`.
    m2i: i32,
    /// The coordinates.
    ki: i32,
    /// `k n_mo`.
    kmi: i32,
    /// The roots.
    ri: i32,
    /// `k roots`.
    kri: i32,
    /// `n_det`.
    di: i32,
    /// A slab's stride in B's layout, `n_aux n_mo`.
    stride: i64,
}

impl Extents {
    /// The extents at `f`'s shape over `k` coordinates of `r` roots of
    /// `dim` determinants.
    ///
    /// # Errors
    /// `InvalidConfig` naming the first extent past the BLAS's 32-bit
    /// dispatch.
    fn new(f: &Functional, k: usize, r: usize, dim: usize) -> Result<Self> {
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (m2, bq) = (m * m, q * m * m);
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let blas = |what: &str, extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "nevpt2 cubic rotation terms: {what} of {extent} is past the BLAS's 32-bit \
                     dispatch"
                ))
            })
        };
        let (mi, qi, qmi, m2i, ki, kmi) = (
            blas("n_mo", m)?,
            blas("n_aux", q)?,
            blas("n_aux n_mo", q * m)?,
            blas("n_mo²", m2)?,
            blas("k", k)?,
            blas("k n_mo", k * m)?,
        );
        let (ri, kri, di) = (
            blas("roots", r)?,
            blas("k roots", k * r)?,
            blas("n_det", dim)?,
        );
        let stride = i64::from(qmi);
        Ok(Self {
            m2,
            bq,
            k,
            r,
            mi,
            qi,
            qmi,
            m2i,
            ki,
            kmi,
            ri,
            kri,
            di,
            stride,
        })
    }
}

/// What [`rotation_terms`]' stages read, all on gpu0.
struct Line<'a> {
    gpu: &'a GpuResources,
    x: Extents,
    /// The point's h, `n_mo²`.
    h_mo: Part<'a, f64>,
    /// The point's B, `n_aux n_mo²`.
    b_mo: Part<'a, f64>,
    /// The roots' CI vectors, one after another.
    c: Part<'a, f64>,
    /// N's adjoint's h̄.
    h_bar: Part<'a, f64>,
    /// N's adjoint's Λ.
    lambda: Part<'a, f64>,
    /// N's adjoint's y.
    y: Part<'a, f64>,
    /// The first-order adjoints' h̄, a coordinate each.
    first_h: Part<'a, f64>,
    /// The first-order adjoints' Λ, a coordinate each.
    first_l: Part<'a, f64>,
    /// The first-order adjoints' ẏ, a coordinate each.
    first_y: Part<'a, f64>,
    /// The tangents' ḣ, a coordinate each.
    t_h: Part<'a, f64>,
    /// The tangents' Ḃ, a coordinate each.
    t_b: Part<'a, f64>,
    /// The tangents' ċ, a coordinate each.
    t_c: Part<'a, f64>,
    /// The tangents' κ, `n_mo²` column-major a coordinate.
    kappa: Part<'a, f64>,
}

/// The scratch's tenants the orbital lines write, in the scratch's order.
struct Carved<'s> {
    /// J's h part, then P's.
    j_h: PartMut<'s, f64>,
    /// J's B part, then P's.
    j_b: PartMut<'s, f64>,
    /// M's h part.
    mm_h: PartMut<'s, f64>,
    /// M's B part.
    mm_b: PartMut<'s, f64>,
    /// Λ κᵀ, slab by slab.
    kl: PartMut<'s, f64>,
    /// X_a(M).
    xm: PartMut<'s, f64>,
    /// A work `n_mo²`.
    work: PartMut<'s, f64>,
    /// A stack of `k n_mo²`.
    stack: PartMut<'s, f64>,
    /// A Gram matrix of k².
    gram: PartMut<'s, f64>,
}

impl Line<'_> {
    /// J = κ^Aᵀ I + I κ^A into J's tenants.
    #[track_caller]
    fn one_index(&self, a: usize, carved: &mut Carved<'_>) -> Status {
        let Self {
            gpu,
            kappa,
            h_mo,
            b_mo,
            ..
        } = self;
        let Extents {
            m2,
            mi,
            qi,
            qmi,
            stride,
            ..
        } = self.x;
        let Carved { j_h, j_b, .. } = carved;
        let ka = part(kappa, a * m2, m2);
        // J = κᵀ I + I κ: h whole; B's outer index by one gemm over B as
        // the (n_aux n_mo) × n_mo matrix, its inner one slab by slab.
        gpu.gemm(OP_T, OP_N, mi, mi, mi, 1.0, &ka, mi, h_mo, mi, 0.0, j_h, mi)?;
        gpu.gemm(OP_N, OP_N, mi, mi, mi, 1.0, h_mo, mi, &ka, mi, 1.0, j_h, mi)?;
        gpu.gemm(
            OP_N, OP_N, qmi, mi, mi, 1.0, b_mo, qmi, &ka, mi, 0.0, j_b, qmi,
        )?;
        gpu.gemm_strided_batched(
            OP_N, OP_N, qi, mi, mi, 1.0, b_mo, qi, stride, &ka, mi, 0, 1.0, j_b, qi, stride, mi,
        )
    }

    /// M^A = ½ t_A − ⅓ J into M's tenants, then J's become P^A = t_A − ½ J.
    #[track_caller]
    fn m_and_p(&self, a: usize, carved: &mut Carved<'_>) -> Status {
        let Self { gpu, t_h, t_b, .. } = self;
        let Extents { m2, bq, .. } = self.x;
        let Carved {
            j_h,
            j_b,
            mm_h,
            mm_b,
            ..
        } = carved;
        let (tha, tba) = (part(t_h, a * m2, m2), part(t_b, a * bq, bq));
        let (flat_h, flat_b) = (Block::whole(&[m2]), Block::whole(&[bq]));
        // M = ½ t − ⅓ J, then J becomes P = t − ½ J.
        for (t, j, mm, flat) in [(&tha, j_h, mm_h, &flat_h), (&tba, j_b, mm_b, &flat_b)] {
            gpu.stream().copy_device(mm, t)?;
            permute(gpu, -1.0 / 3.0, (&*j, flat), 0.5, (mm, flat))?;
            permute(gpu, 1.0, (t, flat), -0.5, (j, flat))?;
        }
        Ok(())
    }

    /// X_a(M^A) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q) into its tenant.
    #[track_caller]
    fn x_of_m(&self, carved: &mut Carved<'_>) -> Status {
        let Self {
            gpu, h_bar, lambda, ..
        } = self;
        let Extents { mi, qmi, .. } = self.x;
        let Carved { mm_h, mm_b, xm, .. } = carved;
        // X_a(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q), M_B read as the
        // (n_aux n_mo) × n_mo matrix of rows (Q, r) by its symmetry.
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 2.0, &*mm_h, mi, h_bar, mi, 0.0, xm, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, qmi, 2.0, &*mm_b, qmi, lambda, qmi, 1.0, xm, mi,
        )
    }

    /// T1's stack at M^A, a coordinate B a column of `n_mo²`.
    #[track_caller]
    fn t1_stack(&self, carved: &mut Carved<'_>) -> Status {
        let Self {
            gpu,
            kappa,
            h_bar,
            lambda,
            ..
        } = self;
        let Extents {
            k,
            m2,
            mi,
            qi,
            qmi,
            stride,
            ..
        } = self.x;
        let Carved {
            mm_h,
            mm_b,
            kl,
            xm,
            work,
            stack,
            ..
        } = carved;
        // T1's stack: κ^Bᵀ X_a(M) + 2 M_h κ^B h̄ + 2 Σ_Q M_Q κ^B Λ_Q a B,
        // (Λ_Q κᵀ) per slab as Λ's [Q, q] slab times κᵀ.
        for b in 0..k {
            let kb = part(kappa, b * m2, m2);
            let mut yb = part_mut(stack, b * m2, m2);
            gpu.gemm(
                OP_T, OP_N, mi, mi, mi, 1.0, &kb, mi, &*xm, mi, 0.0, &mut yb, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &*mm_h, mi, &kb, mi, 0.0, work, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 2.0, &*work, mi, h_bar, mi, 1.0, &mut yb, mi,
            )?;
            gpu.gemm_strided_batched(
                OP_N, OP_T, qi, mi, mi, 1.0, lambda, qi, stride, &kb, mi, 0, 0.0, kl, qi, stride,
                mi,
            )?;
            gpu.gemm(
                OP_T, OP_N, mi, mi, qmi, 2.0, &*mm_b, qmi, &*kl, qmi, 1.0, &mut yb, mi,
            )?;
        }
        Ok(())
    }

    /// The stack's Gram matrix with κ, (i, j) = ⟨κ^i, stack_j⟩ over the k
    /// columns of `n_mo²`, down through the host end.
    #[track_caller]
    fn gram<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        host: &mut Option<H>,
        carved: &mut Carved<'_>,
    ) -> Result<Vec<f64>> {
        let Self { gpu, kappa, .. } = self;
        let Extents { k, ki, m2i, .. } = self.x;
        let Carved { stack, gram, .. } = carved;
        let mut out = part_mut(gram, 0, k * k);
        gpu.gemm(
            OP_T, OP_N, ki, ki, m2i, 1.0, kappa, m2i, &*stack, m2i, 0.0, &mut out, ki,
        )?;
        read(gpu, host, &out)
    }

    /// T2's stack at P^A, X_𝔞^C(P^A) a coordinate C a column of `n_mo²`.
    #[track_caller]
    fn t2_stack(&self, carved: &mut Carved<'_>) -> Status {
        let Self {
            gpu,
            first_h,
            first_l,
            ..
        } = self;
        let Extents { mi, kmi, qmi, .. } = self.x;
        let Carved {
            j_h, j_b, stack, ..
        } = carved;
        // T2's stack: X_𝔞^C(P) for every C, the first-order adjoints read
        // as n_mo × (k n_mo) and (n_aux n_mo) × (k n_mo) matrices.
        gpu.gemm(
            OP_N, OP_N, mi, kmi, mi, 2.0, &*j_h, mi, first_h, mi, 0.0, stack, mi,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, kmi, qmi, 2.0, &*j_b, qmi, first_l, qmi, 1.0, stack, mi,
        )
    }

    /// The CI line's ordered terms ([`ci_line`]'s) from its seven Grams,
    /// made in `grams` and read down through the host end.
    ///
    /// # Errors
    /// `InvalidConfig` for roots not orthonormal, after the read; a gemm's
    /// or the read's failure.
    #[track_caller]
    fn ci_terms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        host: &mut Option<H>,
        grams: &mut PartMut<'_, f64>,
    ) -> Result<Vec<f64>> {
        let Self {
            gpu,
            c,
            y,
            first_y,
            t_c,
            ..
        } = self;
        let Extents {
            k, r, ri, kri, di, ..
        } = self.x;
        // The CI line's Grams, each column-major at its rows: CᵀC, Cᵀċ, Cᵀy,
        // Cᵀẏ, ċᵀċ, ċᵀy, ċᵀẏ.
        let (one, run) = ((ri, r), (kri, k * r));
        let shapes = [
            (c, c, one, one),
            (c, t_c, one, run),
            (c, y, one, one),
            (c, first_y, one, run),
            (t_c, t_c, run, run),
            (t_c, y, run, one),
            (t_c, first_y, run, run),
        ];
        let mut at = 0;
        for (left, right, (rows, n_rows), (cols, n_cols)) in shapes {
            let len = n_rows * n_cols;
            let mut out = part_mut(grams, at, len);
            gpu.gemm(
                OP_T, OP_N, rows, cols, di, 1.0, left, di, right, di, 0.0, &mut out, rows,
            )?;
            at += len;
        }
        let all = read(gpu, host, &part_mut(grams, 0, at))?;
        let mut from = 0;
        let [cc_, cu, cy, cdy, uu, uy, udy] = shapes.map(|(_, _, (_, n_rows), (_, n_cols))| {
            let len = n_rows * n_cols;
            from += len;
            &all[from - len..from]
        });
        refuse_unorthonormal(cc_, r)?;
        Ok(ci_line(k, r, [cu, cy, cdy, uu, uy, udy]))
    }
}

/// Refuses `r` roots whose Gram matrix `cc` is not the unit within
/// [`ORTHONORMAL`], naming the first pair.
fn refuse_unorthonormal(cc: &[f64], r: usize) -> Status {
    for s in 0..r {
        for t in 0..r {
            let off = cc[s + r * t] - f64::from(u8::from(s == t));
            if off.abs() > ORTHONORMAL {
                return Err(Error::config(format!(
                    "nevpt2 cubic rotation terms: the roots are not orthonormal, ⟨c_{s}, c_{t}⟩ \
                     off by {off:e}, past {ORTHONORMAL:e}"
                )));
            }
        }
    }
    Ok(())
}

/// The sum over the six orderings of T1 + T2 + the CI line's terms, `k³`
/// at `(A k + B) k + C`.
fn ordered_sum(k: usize, t1: &[f64], t2: &[f64], ci: &[f64]) -> Vec<f64> {
    let orderings = |a: usize, b: usize, cc: usize| {
        [
            (a, b, cc),
            (a, cc, b),
            (b, a, cc),
            (b, cc, a),
            (cc, a, b),
            (cc, b, a),
        ]
    };
    let at3 = |(a, b, cc): (usize, usize, usize)| (a * k + b) * k + cc;
    (0..k * k * k)
        .map(|e| {
            (orderings(e / (k * k), (e / k) % k, e % k).iter())
                .map(|&o| t1[at3(o)] + t2[at3(o)] + ci[at3(o)])
                .sum()
        })
        .collect()
}

/// The CI line's ordered terms ⅙ tr(Yᵀ 𝒦^A 𝒦^B 𝒦^C C) + ½ tr(Ẏ^Cᵀ 𝒦^A
/// 𝒦^B C) at `(A k + B) k + C` (the module's "The CI line"), from the
/// Grams Cᵀċ, Cᵀy, Cᵀẏ, ċᵀċ, ċᵀy and ċᵀẏ of `k` coordinates of `r`
/// roots, column-major.
fn ci_line(k: usize, r: usize, grams: [&[f64]; 6]) -> Vec<f64> {
    let [cu, cy, cdy, uu, uy, udy] = grams;
    let kr = k * r;
    // R × R matrices row-major, (i, j) at i r + j.
    let d = |a: usize, s: usize, t: usize| cu[s + r * (a * r + t)];
    let theta: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            (0..r * r)
                .map(|e| 0.5 * (d(a, e / r, e % r) - d(a, e % r, e / r)))
                .collect()
        })
        .collect();
    // G^AB_qr = ξ^A_q·ξ^B_r.
    let g: Vec<Vec<f64>> = (0..k * k)
        .map(|ab| {
            let (a, b) = (ab / k, ab % k);
            (0..r * r)
                .map(|e| {
                    let (qq, rr) = (e / r, e % r);
                    uu[(a * r + qq) + kr * (b * r + rr)]
                        - (0..r).map(|s| d(a, s, qq) * d(b, s, rr)).sum::<f64>()
                })
                .collect()
        })
        .collect();
    // (YᵀΞ^A)_rq and (YᵀC)_rs.
    let y_xi: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            (0..r * r)
                .map(|e| {
                    let (rr, qq) = (e / r, e % r);
                    uy[(a * r + qq) + kr * rr]
                        - (0..r).map(|s| cy[s + r * rr] * d(a, s, qq)).sum::<f64>()
                })
                .collect()
        })
        .collect();
    let y_c: Vec<f64> = (0..r * r).map(|e| cy[e % r + r * (e / r)]).collect();
    // (Ẏ^Cᵀ C)_rs and (Ẏ^Cᵀ Ξ^A)_rq at C k + A.
    let dy = |cc: usize, s: usize, rr: usize| cdy[s + r * (cc * r + rr)];
    let dy_c: Vec<Vec<f64>> = (0..k)
        .map(|cc| (0..r * r).map(|e| dy(cc, e % r, e / r)).collect())
        .collect();
    let dy_xi: Vec<Vec<f64>> = (0..k * k)
        .map(|ca| {
            let (cc, a) = (ca / k, ca % k);
            (0..r * r)
                .map(|e| {
                    let (rr, qq) = (e / r, e % r);
                    udy[(a * r + qq) + kr * (cc * r + rr)]
                        - (0..r).map(|s| d(a, s, qq) * dy(cc, s, rr)).sum::<f64>()
                })
                .collect()
        })
        .collect();
    let mul = |x: &[f64], z: &[f64]| -> Vec<f64> {
        (0..r * r)
            .map(|e| (0..r).map(|l| x[(e / r) * r + l] * z[l * r + e % r]).sum())
            .collect()
    };
    let trace =
        |x: &[f64], z: &[f64]| -> f64 { (0..r * r).map(|e| x[e] * z[(e % r) * r + e / r]).sum() };
    let lin = |terms: &[(f64, &[f64])]| -> Vec<f64> {
        (0..r * r)
            .map(|e| terms.iter().map(|(s, x)| s * x[e]).sum())
            .collect()
    };
    #[expect(clippy::disallowed_macros, reason = "the k³ ordered terms on the host")]
    let mut out = vec![0.0; k * k * k];
    for a in 0..k {
        for b in 0..k {
            let ab = &g[a * k + b];
            let tab = mul(&theta[a], &theta[b]);
            for cc in 0..k {
                let bc = &g[b * k + cc];
                let tbc = mul(&theta[b], &theta[cc]);
                let on_xi = lin(&[(1.0, &tbc), (-1.0, bc)]);
                let on_c = lin(&[
                    (1.0, &mul(&tab, &theta[cc])),
                    (-1.0, &mul(&theta[a], bc)),
                    (-1.0, &mul(ab, &theta[cc])),
                ]);
                let third = trace(&y_xi[a], &on_xi) + trace(&y_c, &on_c);
                let second = trace(&dy_c[cc], &lin(&[(1.0, &tab), (-1.0, ab)]))
                    + trace(&dy_xi[cc * k + a], &theta[b]);
                out[(a * k + b) * k + cc] = third / 6.0 + 0.5 * second;
            }
        }
    }
    out
}
