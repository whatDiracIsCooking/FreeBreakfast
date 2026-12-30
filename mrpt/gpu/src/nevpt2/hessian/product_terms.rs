//! Pairs the SC product along every coordinate's tangent with every tangent, the partnered pairs taken again.
//!
//! # Σ ⟨t_A, product(t_B)⟩ and the partnered pairs
//!
//! [`sc_product_terms`] runs [`sc_hessian_product`] along every
//! coordinate's t, pairs each product with every t_i (three gemvs: h̄'s,
//! Λ's and y's), and reads each direction's [`EmptyReport`]. A coordinate
//! **breaks the symmetry** when it populates an empty perturber against
//! the **largest** population scale over the coordinates, not its own
//! ([`breaking_pairs`]): the rows are orthonormal, so every coordinate has
//! one size, and one that moves nothing (a rigid translation) has a
//! round-off scale against which round-off populates everything. Every
//! pair of breaking coordinates is taken again as each other's partners
//! (the ray's limit at the pair's mean η, element (i, j) from the product
//! along t_j partnered by t_i). A pair the walk refuses (its weighted ρ_τ
//! past 1e-6) is collected, and when any is the call is `Numerical`,
//! naming every refused pair: refused, never reported.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_T, Part, part, part_mut,
    split_at_mut,
};

use super::super::adjoint::{Functional, read};
use super::super::hessian_product::{product_len, sc_hessian_product, sc_hessian_product_scratch};
use super::super::sc_hvp::{EmptyReport, POPULATED};
use crate::class::Batch;

/// Returns the pairs (i, j), i < j, of coordinates that both break the
/// symmetry (the module's "Σ ⟨t_A, product(t_B)⟩ and the partnered
/// pairs").
///
/// A coordinate breaks it when its report's population is past
/// [`POPULATED`] of the **largest** scale over every coordinate's report.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::breaking_pairs;
/// use fb_mrpt::nevpt2::sc_hvp::EmptyReport;
///
/// let report = |population: f64, scale: f64| EmptyReport { population, scale, ..EmptyReport::default() };
/// // A translation's round-off population against its own round-off
/// // scale breaks nothing against the vibrations' scale.
/// let reports = [report(1.0, 2.0), report(1e-29, 1e-28), report(0.5, 1.0), report(0.0, 1.0)];
/// assert_eq!(breaking_pairs(&reports), vec![(0, 2)]);
/// ```
#[must_use]
pub fn breaking_pairs(reports: &[EmptyReport]) -> Vec<(usize, usize)> {
    let scale = reports.iter().fold(0.0_f64, |s, r| s.max(r.scale));
    let breaks: Vec<bool> = reports
        .iter()
        .map(|r| r.population > POPULATED * scale)
        .collect();
    let mut pairs = Vec::new();
    for j in 0..reports.len() {
        for i in 0..j {
            if breaks[i] && breaks[j] {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// What [`sc_product_terms`] returns.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ProductTerms {
    /// Σ ⟨t_i, product(t_j)⟩, `k × k` column-major, (i, j) at `i + k j`,
    /// not symmetrized.
    pub hvp: Vec<f64>,
    /// The pairs taken again as each other's partners.
    pub pairs: Vec<(usize, usize)>,
    /// The largest accepted pair's weighted defect, 0 when none.
    pub defect: f64,
    /// Each coordinate's own report.
    pub reports: Vec<EmptyReport>,
}

/// Returns the `(device, pinned, host work)` doubles [`sc_product_terms`]
/// takes over `k` coordinates.
///
/// They are every coordinate's product, a pair's two directions and two
/// partners and its two products, and the pairing's `k × k`, beside
/// [`sc_hessian_product_scratch`]'s over the more of k and four sets; the
/// host end holding at least `k²`.
///
/// # Errors
/// [`sc_hessian_product_scratch`]'s.
pub fn sc_product_terms_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    k: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(CiLayout::Full);
    let (device, pinned, work) = sc_hessian_product_scratch(f, sigma, k.max(4), batch)?;
    Ok((terms_held(f, n_det, k) + device, pinned.max(k * k), work))
}

/// Returns the device doubles one direction of the product's chunk adds to
/// [`sc_product_terms_scratch`]: its set of [`sc_hessian_product`]'s held
/// head, its tangent and its projected u.
///
/// [`sc_product_terms_scratch`] holds the more of k and four of them; a
/// caller charging the product at a chunk of w directions takes the
/// difference off, since the product takes its directions in chunks of the
/// most its scratch holds.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian::sc_product_terms_direction;
/// use fb_mrpt::nevpt2::hessian_product::sc_hessian_product_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let at = |w| sc_hessian_product_scratch(&f, &sigma, w, Batch::Budget).unwrap().0;
/// assert_eq!(at(3) - at(2), sc_product_terms_direction(&f, &sigma));
/// ```
#[must_use]
pub fn sc_product_terms_direction(f: &Functional, sigma: &SigmaSpans) -> usize {
    f.outputs_len() + sigma.dim(CiLayout::Full)
}

/// [`sc_product_terms`]'s held head.
fn terms_held(f: &Functional, n_det: usize, k: usize) -> usize {
    let (m2, bq) = (f.n_mo() * f.n_mo(), f.counts.aux * f.n_mo() * f.n_mo());
    let len = product_len(f, n_det);
    k * len + 4 * (m2 + bq + n_det) + 2 * len + k * k
}

/// Returns the pairings Σ ⟨t_i, product(t_j)⟩ over the k coordinates'
/// tangents (the module's "Σ ⟨t_A, product(t_B)⟩ and the partnered
/// pairs").
///
/// The product is SC's product at the point `(h_mo, b_mo, vector)` and the
/// fixed multipliers `z` as [`sc_hessian_product`] takes them; `stacks`
/// the coordinates' ḣ, Ḃ and ċ, `n_mo²`, `n_aux n_mo²` and `n_det` a
/// coordinate, on gpu0. Each product is paired with every t_i by three
/// gemvs; every pair of [`breaking_pairs`] is taken again as each other's
/// partners. `scratch`, the host end and `work` hold
/// [`sc_product_terms_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch under [`sc_product_terms_scratch`]'s held
/// head or a host end under k², or an extent past the BLAS's 32-bit
/// dispatch; [`sc_hessian_product`]'s, but a pair's `Numerical`, which is
/// collected: `Numerical` naming every refused pair with its message.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(stacks.1.len(), stacks.0.len() * f.counts.aux)
        && eq!(stacks.2.len() * f.n_mo() * f.n_mo(), stacks.0.len() * vector.len()),
    "the stacks are whole coordinates"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "sc_hessian_product's, the stacks in place of the directions"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the products, their pairing, and the pairs, in order"
)]
#[track_caller]
pub fn sc_product_terms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z, batch): (Part<'_, f64>, Part<'_, f64>, Batch),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ProductTerms> {
    let (m2, bq, n_det) = (
        f.n_mo() * f.n_mo(),
        f.counts.aux * f.n_mo() * f.n_mo(),
        vector.len(),
    );
    let k = stacks.0.len() / m2;
    let held = terms_held(f, n_det, k);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < held || room < k * k {
        return Err(Error::config(format!(
            "nevpt2 SC Hessian: the scratch is {} doubles and the host end {room}, under the \
             {held} and {} its head and its pairing hold",
            scratch.len(),
            k * k
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 SC Hessian: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (m2i, bqi, ni, ki) = (
        blas("n_mo²", m2)?,
        blas("n_aux n_mo²", bq)?,
        blas("n_det", n_det)?,
        blas("k", k)?,
    );
    let len = product_len(f, n_det);
    let (mut all, mut rest) = split_at_mut(scratch, k * len);
    let (mut two, mut rest) = split_at_mut(&mut rest, 2 * (m2 + bq + n_det));
    let (mut swap, mut rest) = split_at_mut(&mut rest, 2 * (m2 + bq + n_det));
    let (mut pair_product, mut rest) = split_at_mut(&mut rest, 2 * len);
    let (mut paired, mut work_d) = split_at_mut(&mut rest, k * k);
    let none = part(&stacks.0, 0, 0);

    let sizes = ((m2, bq, n_det), (m2i, bqi, ni, ki));

    // Every coordinate's product, paired.
    let whole = sc_hessian_product(
        gpu,
        f,
        integrals,
        (&mut *sigma, strings),
        vector,
        z,
        batch,
        stacks,
        (none, none, none),
        (&mut all, false),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    #[expect(clippy::disallowed_macros, reason = "the k × k pairing on the host")]
    let mut hvp = vec![0.0; k * k];
    for j in 0..k {
        let mut column = part_mut(&mut paired, 0, k);
        pair_with(
            gpu,
            &stacks,
            sizes,
            (&part(&all, 0, k * len), (j, k)),
            &mut column,
        )?;
        let got = read(gpu, host, &column)?;
        hvp[k * j..k * (j + 1)].copy_from_slice(&got);
    }

    // The pairs, as each other's partners: directions (t_j, t_i), partners
    // (t_i, t_j).
    let pairs = breaking_pairs(&whole.reports);
    let mut defect = 0.0_f64;
    let mut refused = String::new();
    for &(i, j) in &pairs {
        {
            let (mut th, mut rest) = split_at_mut(&mut two, 2 * m2);
            let (mut tb, mut tc) = split_at_mut(&mut rest, 2 * bq);
            let (mut sh, mut rest) = split_at_mut(&mut swap, 2 * m2);
            let (mut sb, mut sc) = split_at_mut(&mut rest, 2 * bq);
            let stream = gpu.stream();
            for (stack, l, t, s) in [
                (&stacks.0, m2, &mut th, &mut sh),
                (&stacks.1, bq, &mut tb, &mut sb),
                (&stacks.2, n_det, &mut tc, &mut sc),
            ] {
                stream.copy_device(&mut part_mut(t, 0, l), &part(stack, j * l, l))?;
                stream.copy_device(&mut part_mut(t, l, l), &part(stack, i * l, l))?;
                stream.copy_device(&mut part_mut(s, 0, l), &part(stack, i * l, l))?;
                stream.copy_device(&mut part_mut(s, l, l), &part(stack, j * l, l))?;
            }
        }
        let directions = (
            part(&two, 0, 2 * m2),
            part(&two, 2 * m2, 2 * bq),
            part(&two, 2 * (m2 + bq), 2 * n_det),
        );
        let partners = (
            part(&swap, 0, 2 * m2),
            part(&swap, 2 * m2, 2 * bq),
            part(&swap, 2 * (m2 + bq), 2 * n_det),
        );
        let got = sc_hessian_product(
            gpu,
            f,
            integrals,
            (&mut *sigma, strings),
            vector,
            z,
            batch,
            directions,
            partners,
            (&mut pair_product, false),
            (&mut *host, &mut *work),
            &mut work_d,
        );
        let got = match got {
            Ok(got) => got,
            Err(e) if e.kind == ErrorKind::Numerical => {
                refused.push_str(&format!("; ({i}, {j}): {}", e.message));
                continue;
            }
            Err(e) => return Err(e),
        };
        for report in &got.reports {
            defect = report.defects.iter().fold(defect, |d, &x| d.max(x));
        }
        let product = part(&pair_product, 0, 2 * len);
        for (u, (row, column)) in [(0, (i, j)), (1, (j, i))] {
            let mut col = part_mut(&mut paired, 0, k);
            pair_with(gpu, &stacks, sizes, (&product, (u, 2)), &mut col)?;
            hvp[row + k * column] = read(gpu, host, &col)?[row];
        }
    }
    if !refused.is_empty() {
        return Err(Error::numerical(format!(
            "nevpt2 SC Hessian: SC-NEVPT2 has no Hessian on these coordinate pairs: their empty \
             perturbers' energy is not a quadratic form on the pair{refused}"
        )));
    }
    Ok(ProductTerms {
        hvp,
        pairs,
        defect,
        reports: whole.reports,
    })
}

/// `column` = ⟨t_i, P_j⟩ over every coordinate i: three gemvs over the
/// `stacks` of ḣ, Ḃ and ċ against direction `j`'s h̄, Λ and y of a product
/// of `count` directions laid out field by field.
#[expect(
    clippy::type_complexity,
    reason = "the stacks, their sizes and the product, each spelled out once"
)]
pub(super) fn pair_with(
    gpu: &GpuResources,
    stacks: &(Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ((m2, bq, n_det), (m2i, bqi, ni, ki)): ((usize, usize, usize), (i32, i32, i32, i32)),
    (product, (j, count)): (&Part<'_, f64>, (usize, usize)),
    column: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (h_at, l_at, y_at) = (j * m2, count * m2 + j * bq, count * (m2 + bq) + j * n_det);
    gpu.gemv(
        OP_T,
        m2i,
        ki,
        1.0,
        &stacks.0,
        m2i,
        &part(product, h_at, m2),
        0.0,
        column,
    )?;
    gpu.gemv(
        OP_T,
        bqi,
        ki,
        1.0,
        &stacks.1,
        bqi,
        &part(product, l_at, bq),
        1.0,
        column,
    )?;
    gpu.gemv(
        OP_T,
        ni,
        ki,
        1.0,
        &stacks.2,
        ni,
        &part(product, y_at, n_det),
        1.0,
        column,
    )
}
