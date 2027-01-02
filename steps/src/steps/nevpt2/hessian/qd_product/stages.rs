//! The stages of [`qd_product`](super::qd_product): its lengths, the
//! pairing of a product with the stacks, the pairs breaking a ket's
//! symmetry, and a pair's product as each other's partners.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_mrpt::nevpt2::hessian::breaking_pairs;
use fb_mrpt::nevpt2::hessian_product::{QdScHessianProduct, product_len, qd_sc_hessian_product};
use fb_mrpt::nevpt2::qd_hvp::QdEmptyReport;

use crate::steps::GPU0;
use crate::steps::nevpt2::hessian::product::{At, Run, Wz};
use crate::steps::nevpt2::hessian::qd_pairs::QdCarve;
use crate::steps::nevpt2::hessian::tenants::BATCH;

/// The product's lengths: the coordinates, a coordinate's ḣ, Ḃ and ċ
/// (every root's) and its product, and the gemms' extents.
pub(super) struct Lens {
    pub(super) k: usize,
    m2: usize,
    bq: usize,
    rd: usize,
    /// [`product_len`], a direction's product.
    pub(super) len: usize,
    ki: i32,
    rows: [i32; 3],
}

impl Lens {
    /// The lengths at `at`.
    ///
    /// # Errors
    /// `Unsupported` for an extent past the BLAS's 32-bit dispatch.
    pub(super) fn of(at: &At<'_>) -> Result<Self> {
        let (m2, rd) = (at.f.n_mo() * at.f.n_mo(), at.vectors.len());
        let bq = at.f.counts.aux * m2;
        let k = at.stacks.0.len() / m2;
        let blas = |what: &str, extent: usize| {
            blas_extent(what, extent).map_err(|e| e.with_context("nevpt2_hessian_response"))
        };
        let (ki, rows) = (
            blas("k", k)?,
            [
                blas("n_mo²", m2)?,
                blas("n_aux n_mo²", bq)?,
                blas("n n_det", rd)?,
            ],
        );
        Ok(Self {
            k,
            m2,
            bq,
            rd,
            len: product_len(at.f, rd),
            ki,
            rows,
        })
    }
}

/// ⟨t_i, P_j⟩ over the first `count` directions of `product`, into
/// `into`'s `k × count`, column-major.
///
/// The product is laid out field by field (ḣ̄, then Λ̇, then ẏ), each
/// paired with its stack of `at` by a gemm.
///
/// # Errors
/// A gemm's failure.
pub(super) fn pair_with(
    gpu: &GpuResources,
    at: &At<'_>,
    l: &Lens,
    product: &Part<'_, f64>,
    count: usize,
    into: &mut DeviceScratch<'_, f64>,
) -> Status {
    let (ki, rows) = (l.ki, l.rows);
    let n = i32::try_from(count).unwrap_or_default();
    let lens = [l.m2, l.bq, l.rd];
    let mut from = 0;
    for (i, (stack, len)) in [&at.stacks.0, &at.stacks.1, &at.stacks.2]
        .into_iter()
        .zip(lens)
        .enumerate()
    {
        let field = part(product, from, count * len);
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(
            OP_T,
            OP_N,
            ki,
            n,
            rows[i],
            1.0,
            stack,
            rows[i],
            &field,
            rows[i],
            beta,
            &mut part_mut(into, 0, l.k * count),
            ki,
        )?;
        from += count * len;
    }
    Ok(())
}

/// The pairs of coordinates both breaking a ket's symmetry, over every
/// ket of `reports`, each pair once in the kets' order.
pub(super) fn breaking(reports: &[QdEmptyReport]) -> Vec<(usize, usize)> {
    let kets = reports.first().map_or(0, |r| r.kets.len());
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for ket in 0..kets {
        let reports: Vec<_> = (reports.iter()).map(|r| r.kets[ket].clone()).collect();
        for pair in breaking_pairs(&reports) {
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    pairs
}

/// The product of the pair `(i, j)` as each other's partners.
///
/// The directions (t_j, t_i) are copied into `carve`'s first set and the
/// partners (t_i, t_j) into its second, and [`qd_sc_hessian_product`]
/// writes the two products after the coordinates' `k`.
///
/// # Errors
/// A copy's failure; [`qd_sc_hessian_product`]'s, as they stand.
///
/// # Panics
/// If `carve` holds no partnered pair's sets: a PC layout's.
pub(super) fn partnered<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    wz: Wz<'_>,
    l: &Lens,
    [i, j]: [usize; 2],
    carve: &mut QdCarve<'_>,
    run: Run<'_, '_, '_, D>,
) -> Result<QdScHessianProduct> {
    let QdCarve { products, pair, .. } = carve;
    let [two, swap] = (pair.as_mut()).expect("SC-QD's layout has a partnered pair's two sets");
    let (stacks, roots) = (at.stacks, at.weights.len());
    let (m2, bq, rd) = (l.m2, l.bq, l.rd);
    {
        let stream = held.gpu(GPU0).stream();
        let mut from = 0;
        for (stack, l) in [(&stacks.0, m2), (&stacks.1, bq), (&stacks.2, rd)] {
            for (to, (first, second)) in [(&mut *two, (j, i)), (&mut *swap, (i, j))] {
                stream.copy_device(&mut part_mut(to, from, l), &part(stack, first * l, l))?;
                stream.copy_device(&mut part_mut(to, from + l, l), &part(stack, second * l, l))?;
            }
            from += 2 * l;
        }
    }
    let d = (
        part(&*two, 0, 2 * m2),
        part(&*two, 2 * m2, 2 * bq),
        part(&*two, 2 * (m2 + bq), 2 * rd),
    );
    // Each direction's weight slot is its coordinate's, none at fixed
    // weights; a partner takes none (its ẇ reaches no table the walk
    // reads: `fb_mrpt::nevpt2::hessian_product`'s "The QD product").
    let d_w = wz.w_dot.map(|w| {
        let one = |c: usize| w[c * roots..(c + 1) * roots].iter().copied();
        one(j).chain(one(i)).collect::<Vec<f64>>()
    });
    let p = (
        part(&*swap, 0, 2 * m2),
        part(&*swap, 2 * m2, 2 * bq),
        part(&*swap, 2 * (m2 + bq), 2 * rd),
    );
    let into = &mut part_mut(products, l.k * l.len, 2 * l.len);
    qd_sc_hessian_product(
        held.gpu(GPU0),
        at.f,
        at.point_mo,
        (run.sigma, at.strings),
        (at.weights, at.vectors),
        (wz.w, wz.z),
        BATCH,
        (d.0, d.1, d.2, d_w.as_deref()),
        p,
        into,
        (run.end, run.h_work, run.pool),
        run.work,
    )
}
