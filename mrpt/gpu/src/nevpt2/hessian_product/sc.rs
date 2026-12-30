//! Computes SC's Hessian-vector product of one state on the unit sphere, in chunks
//! of directions.
//!
//! # The product on the sphere
//!
//! [`sc_hessian_product`] is SC's product of E_corr + Φ in (h, B, c): the
//! Hessian of the Rayleigh-normalized functional F(h, B, c) =
//! (E_corr + Φ)(h, B, c / |c|), degree 0 in c, at the unit `vector`
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"; the README's
//! "The CI direction is on the unit sphere"). With P = 1 − c cᵀ and
//! u = ċ − (c·ċ) c, h̄, Λ, X and A are the raw ones' tangents along
//! (ḣ, Ḃ, u), and F's c-gradient P y / |c| (y = y^corr + y^c) moves by
//!
//! ```text
//! P ẏ(ḣ, Ḃ, u) − u (c·y) − c (u·y) − (c·ċ) P y
//! ```
//!
//! the first extra term the sphere's −(u·v) N_c·c on CI–CI pairs, which a
//! linear unnormalized c misses; along c itself the product's y is −P y,
//! Euler's identity for a functional of degree 0. The off-shell extension
//! is the gradient's, the rank-reduced one: the product differentiates the
//! same functional `sc_adjoint` and the gradient's multipliers do.
//!
//! # Partners
//!
//! Along a pair of directions that both populate an empty perturber, the
//! class walk takes the pair's mean η and scores it by ρ_τ
//! ([`class_energies_hvp_partnered`], `docs/nevpt2_hessian.md`, "SC"). A
//! caller hands one partner a direction, laid out as the directions are:
//! its ċ is projected off c the same way, its [`builders_tangent`] is
//! built once beside the directions', and the walk along direction k takes
//! partner k. Where no perturber is empty a partner changes nothing, bit
//! for bit: the walk reads its tables only past the population floor.
//!
//! # Batched from the budget
//!
//! The directions are taken in chunks, the widest the caller's scratch
//! holds past [`sc_hessian_product_scratch`]'s head and work: a direction
//! is one set of the head's per-direction share, a partnered one two. Each
//! chunk runs the whole product over its directions, the base point's
//! adjoint again, so a chunk's directions see the same arithmetic as in
//! one pass, and the class energies, Φ and the reports are the first
//! chunk's and every chunk's in order.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::body::adjoint_tangent;
#[cfg(doc)]
use super::phi::phi_tangent_scratch;
use super::phi::{phi_held, phi_tangent};
use super::source::source_tangent;
use crate::class::Batch;
use crate::nevpt2::adjoint::{Built, Functional, read};
use crate::nevpt2::sc::ClassEnergies;
use crate::nevpt2::sc_adjoint::{
    EnergyBars, class_energies_adjoint, class_energies_adjoint_scratch,
};
use crate::nevpt2::sc_hvp::{
    EmptyReport, class_energies_hvp_partnered, class_energies_hvp_scratch,
};
use crate::nevpt2::tangent::builders_tangent;
use crate::nevpt2::zc;

/// How far |c|² may sit from 1: the Rayleigh normalization's formulas are
/// taken at a unit vector, and a converged CI root is one to rounding.
pub(super) const UNIT: f64 = 1e-10;

/// The doubles one direction's product takes in [`sc_hessian_product`]'s
/// `product` over `n_det` determinants: ḣ̄ (`n_mo²`), Λ̇ (`n_aux n_mo²`),
/// ẏ (`n_det`), Ẋ and Ȧ (`n_mo²` each).
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::product_len;
/// use fb_mrpt::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// assert_eq!(product_len(&f, 36), 3 * 121 + 10 * 121 + 36);
/// ```
#[must_use]
pub fn product_len(f: &Functional, n_det: usize) -> usize {
    let m2 = f.n_mo() * f.n_mo();
    3 * m2 + f.counts.aux * m2 + n_det
}

/// What [`sc_hessian_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScHessianProduct {
    /// SC's class energies at the point, as `sc_energy`'s.
    pub energies: ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// Per direction, the class walk's report of its empty perturbers.
    pub reports: Vec<EmptyReport>,
}

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`sc_hessian_product`] takes at `f`'s shape over `count` sets, the
/// sigma `sigma` lays out and the walk's `batch`.
///
/// A direction one set and a partnered direction two (its partner's
/// tangent beside its own): the held head (the builders' value twice, Ē
/// and one direction's Ė, the base adjoint, 𝒲 and a dot, and a set's
/// tangent and projected u each) beside the more of
/// [`Functional::adjoint_tangent_scratch`]'s at SC's walks and
/// [`phi_tangent_scratch`]'s, which take the rest in turn; the host end
/// the more of theirs; and the host work [`zc::adjoint`]'s. A smaller
/// scratch is taken in chunks of directions (the module's "Batched from
/// the budget"), at least one direction's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::{phi_tangent_scratch, sc_hessian_product_scratch};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let one = sc_hessian_product_scratch(&f, &sigma, 1, Batch::Width(0)).unwrap();
/// let two = sc_hessian_product_scratch(&f, &sigma, 2, Batch::Width(0)).unwrap();
/// assert_eq!(two.0 - one.0, f.outputs_len() + 36);
/// assert_eq!(one.2, phi_tangent_scratch(&f, &sigma).2);
/// ```
///
/// # Errors
/// The walks' scratch's and [`Functional::adjoint_tangent_scratch`]'s.
pub fn sc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    count: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, 1, sigma);
    let (work, pinned) = product_work(f, n_det, batch, zc)?;
    Ok((
        product_fixed(f, n_det) + count * product_set(f, n_det) + work,
        pinned,
        zc.2,
    ))
}

/// The `(device, pinned)` doubles past the held head: the more of the
/// adjoint's tangent's at SC's walks and Φ's tangent's, `zc` being
/// [`zc::adjoint_scratch`]'s at one root.
fn product_work(
    f: &Functional,
    n_det: usize,
    batch: Batch,
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let (ad, ap) = class_energies_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = class_energies_hvp_scratch(&f.counts, batch)?;
    let (td, tp) = f.adjoint_tangent_scratch(n_det, (ad.max(hd), ap.max(hp)))?;
    Ok((td.max(phi_held(f, n_det) + zc.0), tp.max(zc.1)))
}

/// The held head's part no set takes: the builders' value and the
/// partners' (the same arrays), Ē, Ė, the base adjoint, 𝒲 and a dot.
pub(super) fn product_fixed(f: &Functional, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    2 * f.outputs_len() + 2 * f.arrays_len() + m * m + q * m * m + n_det + a * a + 1
}

/// One set's share of the held head: its tangent and its projected u.
pub(super) fn product_set(f: &Functional, n_det: usize) -> usize {
    f.outputs_len() + n_det
}

/// Returns SC-NEVPT2's Hessian-vector product of E_corr + Φ in (h, B, c)
/// at the point `(h_mo, b_mo, vector)` and the fixed multipliers `z` (the
/// module's "The product on the sphere").
///
/// It is for one root of weight 1, all-electron, the class walks SC's at
/// `batch`.
///
/// `vector` is the unit root over `strings` in the sigma's full layout,
/// `sigma` the caller's over the same strings (its integrals are left
/// [`zc::adjoint`]'s). The directions are stacked as [`adjoint_tangent`]
/// takes them, ċ any vector: direction k's ḣ at `k n_mo²`, Ḃ at
/// `k n_aux n_mo²` and ċ at `k n_det`. `partners` is empty, or one partner
/// a direction laid out the same way, projected the same way, and handed
/// to [`class_energies_hvp_partnered`] with its direction (the module's
/// "Partners"); `parts` must be false. Per direction the product
/// goes into `product`, [`product_len`] doubles a direction laid out field
/// by field over the directions: every ḣ̄ (`n_mo²` each), then every Λ̇,
/// ẏ, Ẋ and Ȧ, ḣ̄ and Λ̇ in [`sc_adjoint`]'s layouts, ẏ F's (on the
/// sphere), Ẋ and Ȧ [`source_tangent`]'s. It returns the class energies,
/// Φ and each direction's [`EmptyReport`], its `defects` its partner's.
/// The host end and `work` hold [`sc_hessian_product_scratch`]'s; the
/// directions are taken in chunks of the most `scratch` holds (the
/// module's "Batched from the budget"), all of them in one at
/// [`sc_hessian_product_scratch`]'s over every set.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for `parts`, a `partners`
/// neither empty nor one a direction, a scratch under one direction's (two
/// sets where partnered), an extent past the BLAS's 32-bit dispatch, or a
/// `vector` whose |c|² is more than 1e-10 from 1; then
/// [`adjoint_tangent`]'s, the walks' (a partner pair refused `Numerical`),
/// [`builders_tangent`]'s, [`zc::adjoint`]'s, [`phi_tangent`]'s and
/// [`source_tangent`]'s; a gemv's, a read's, a copy's or a permute's
/// failure.
///
/// # Panics
/// [`adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vector.len()),
    "ḣ, Ḃ and ċ are whole directions"
)]
#[debug_requires(
    eq!(
        product.len(),
        directions.0.len() / h_mo.len() * product_len(f, vector.len())
    ),
    "product holds every direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the integrals, the strings and sigma, the root, z, the batch, the directions, the partners, the product and the three scratches"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "the refusals, the carve and the walk over the directions, which name the same slots"
)]
pub fn sc_hessian_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    batch: Batch,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    partners: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (product, parts): (&mut impl DeviceSliceMut<f64>, bool),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ScHessianProduct> {
    if parts {
        return Err(Error::config(format!(
            "{WHO}: the parts are not built (#4018)"
        )));
    }
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let count = directions.0.len() / m2;
    let partnered = !(partners.0.is_empty() && partners.1.is_empty() && partners.2.is_empty());
    let lens =
        |d: &(Part<'_, f64>, Part<'_, f64>, Part<'_, f64>)| (d.0.len(), d.1.len(), d.2.len());
    if partnered && lens(&partners) != lens(&directions) {
        return Err(Error::config(format!(
            "{WHO}: the partners are none or one a direction: {} doubles of ḣ, {} of Ḃ and {} of \
             ċ for {count} directions",
            partners.0.len(),
            partners.1.len(),
            partners.2.len()
        )));
    }
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        1,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = product_work(f, n_det, batch, zc)?;
    let (fixed, per) = (
        product_fixed(f, n_det),
        (1 + usize::from(partnered)) * product_set(f, n_det),
    );
    let width = (scratch.len().saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || scratch.len() < fixed + need {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under the {} one direction takes",
            scratch.len(),
            fixed + need + per
        )));
    }

    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * n_det);
    let (mut xt, mut at) = split_at_mut(&mut rest, count * m2);
    let sizes = (m2, bq, n_det);
    #[expect(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    let mut first = None;
    let mut k = 0;
    loop {
        let w = width.min(count - k);
        let counts = f.counts;
        let (energies, phi, got) = chunk(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (vector, z, WHO),
            (
                stacked(&directions, (k, w), sizes),
                stacked(&partners, (k, w), sizes),
            ),
            (
                &mut part_mut(&mut ht, k * m2, w * m2),
                &mut part_mut(&mut lt, k * bq, w * bq),
                &mut part_mut(&mut yt, k * n_det, w * n_det),
                &mut part_mut(&mut xt, k * m2, w * m2),
                &mut part_mut(&mut at, k * m2, w * m2),
            ),
            (&mut *host, &mut *work),
            scratch,
            (
                |x: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &x.inputs(),
                        batch,
                        bars,
                        lambda,
                        host,
                        scratch,
                    )
                },
                |x: &Built<'_>,
                 dot: &Built<'_>,
                 partner: Option<&Built<'_>>,
                 _: Part<'_, f64>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch| {
                    let partner = partner.map(|p| (p.blocks(), p.inputs()));
                    let direction = (dot.blocks(), dot.inputs());
                    let one;
                    let list: &[_] = match &partner {
                        Some((blocks, inputs)) => {
                            one = [(blocks, inputs)];
                            &one
                        }
                        None => &[],
                    };
                    class_energies_hvp_partnered(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &x.inputs(),
                        (&direction.0, &direction.1),
                        list,
                        batch,
                        bars,
                        lambda,
                        host,
                        scratch,
                    )
                    .map(|(_, report)| report)
                },
            ),
        )?;
        reports.extend(got);
        first.get_or_insert((energies, phi));
        k += w;
        if k >= count {
            break;
        }
    }
    let (energies, phi) = first.ok_or_else(|| Error::config(format!("{WHO}: no chunk ran")))?;
    Ok(ScHessianProduct {
        energies,
        phi,
        reports,
    })
}

/// Directions `k .. k + w` of the stacked `d` (ḣ, Ḃ, ċ), each at its
/// `sizes`; an empty `d` stays empty.
pub(super) fn stacked<'a>(
    d: &'a (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    (k, w): (usize, usize),
    (m2, bq, n_det): (usize, usize, usize),
) -> (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>) {
    let take = |p: &'a Part<'a, f64>, l: usize| match p.is_empty() {
        true => part(p, 0, 0),
        false => part(p, k * l, w * l),
    };
    (take(&d.0, m2), take(&d.1, bq), take(&d.2, n_det))
}

/// [`sc_hessian_product`]'s name in its errors.
const WHO: &str = "nevpt2::sc_hessian_product";

/// One chunk of a product's directions, each with its partner where
/// `partners` is not empty, into the chunk's fields of the product, the
/// class walk backwards and its second order `walks`: the second given,
/// beside the value's and the direction's [`Built`], the partner's and
/// the direction's projected u. It returns the walk's energies, Φ and each
/// direction's report; `who` names the product in its errors.
#[expect(
    clippy::too_many_arguments,
    reason = "the products', the product's five fields apart, and the walks"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the projection, the partners' tangent, the adjoint's tangent, Φ's, X and A, and the sphere's terms, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the directions and partners, the product's five fields and the walks' closures"
)]
#[track_caller]
pub(super) fn chunk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z, who): (Part<'_, f64>, Part<'_, f64>, &str),
    (directions, partners): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    (ht, lt, yt, xt, at): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp): (
        impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        impl FnMut(
            &Built<'_>,
            &Built<'_>,
            Option<&Built<'_>>,
            Part<'_, f64>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ),
) -> Result<(ClassEnergies, f64, Vec<R>)> {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let count = directions.0.len() / m2;
    let partnered = !partners.0.is_empty();
    let n_p = usize::from(partnered) * count;
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let ni = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{who}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;

    let (outputs, arrays) = (f.outputs_len(), f.arrays_len());
    let (mut value, mut rest) = split_at_mut(scratch, outputs);
    let (mut p_value, mut rest) = split_at_mut(&mut rest, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, count * outputs);
    let (mut p_tangents, mut rest) = split_at_mut(&mut rest, n_p * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut u, mut rest) = split_at_mut(&mut rest, count * n_det);
    let (mut p_u, mut rest) = split_at_mut(&mut rest, n_p * n_det);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>| -> Result<f64> {
        gpu.gemv(OP_T, ni, 1, 1.0, x, ni, v, 0.0, &mut dot)?;
        Ok(read(gpu, host, &dot)?[0])
    };

    // The unit root, and each u = ċ − (c·ċ) c, the partners' alike.
    let norm2 = inner(&vector, &vector)?;
    if (norm2 - 1.0).abs() > UNIT {
        return Err(Error::config(format!(
            "{who}: |c|² is {norm2:.17}: the vector must be a unit vector within {UNIT:e}"
        )));
    }
    let (h_dot, b_dot, c_dot) = directions;
    let one = Block::whole(&[n_det]);
    let mut project =
        |from: &Part<'_, f64>, to: &mut PartMut<'_, f64>, n: usize| -> Result<Vec<f64>> {
            #[expect(clippy::disallowed_methods, reason = "a double a direction")]
            let mut along = Vec::with_capacity(n);
            for k in 0..n {
                let cd = part(from, k * n_det, n_det);
                let ck = inner(&vector, &cd)?;
                let mut uk = part_mut(to, k * n_det, n_det);
                gpu.stream().copy_device(&mut uk, &cd)?;
                permute(gpu, -ck, (&vector, &one), 1.0, (&mut uk, &one))?;
                along.push(ck);
            }
            Ok(along)
        };
    let along = project(&c_dot, &mut u, count)?;
    project(&partners.2, &mut p_u, n_p)?;

    // The partners' builders' tangent, handed to the walk with their
    // directions, one a direction in order.
    let partner_outputs = match partnered {
        true => {
            builders_tangent(
                gpu,
                f,
                (h_mo, b_mo),
                strings,
                &vector,
                (partners.0, partners.1, part(&p_u, 0, n_p * n_det)),
                (&mut p_value, &mut p_tangents),
                host,
                &mut work_d,
            )?
            .1
        }
        false => Vec::new(),
    };
    let mut next = 0;

    // E_corr's adjoint and its tangent along (ḣ, Ḃ, u).
    let len_y = count * n_det;
    let (energies, reports) = adjoint_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        strings,
        &vector,
        (h_dot, b_dot, part(&u, 0, len_y)),
        (
            walk,
            |x: &Built<'_>,
             dot: &Built<'_>,
             bars: &mut EnergyBars<'_>,
             lambda,
             host: &mut Option<H>,
             scratch| {
                let k = next;
                next += 1;
                let partner = partner_outputs.get(k).map(|p| &p.built);
                hvp(
                    x,
                    dot,
                    partner,
                    part(&u, k * n_det, n_det),
                    bars,
                    lambda,
                    host,
                    scratch,
                )
            },
        ),
        (&mut value, &mut tangents, &mut bars, &mut bar_dot),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut *ht, &mut *lt, &mut *yt),
        host,
        &mut work_d,
    )?;

    // Φ's adjoint onto E_corr's, its tangent onto the product's, and X's
    // and A's tangents at the sums.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (&[1.0], vector),
        z,
        (&mut h_bar, &mut lambda, &mut y, &mut w_act),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    phi_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        vector,
        z,
        (b_dot, part(&u, 0, len_y)),
        (&mut *lt, &mut *yt),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&h_bar, 0, m2), part(&lambda, 0, bq)),
        (h_dot, b_dot),
        (part(&*ht, 0, count * m2), part(&*lt, 0, count * bq)),
        (&mut *xt, &mut *at),
    )?;

    // The sphere's terms: ẏ ← P ẏ − u (c·y) − c (u·y) − (c·ċ) P y.
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>| -> Result<f64> {
        gpu.gemv(OP_T, ni, 1, 1.0, x, ni, v, 0.0, &mut dot)?;
        Ok(read(gpu, host, &dot)?[0])
    };
    let yv = part(&y, 0, n_det);
    let cy = inner(&vector, &yv)?;
    for (k, &ck) in along.iter().enumerate() {
        let uk = part(&u, k * n_det, n_det);
        let uy = inner(&uk, &yv)?;
        let c_ydot = inner(&vector, &part(&*yt, k * n_det, n_det))?;
        let mut yk = part_mut(yt, k * n_det, n_det);
        let c_scale = -c_ydot - uy + ck * cy;
        permute(gpu, c_scale, (&vector, &one), 1.0, (&mut yk, &one))?;
        permute(gpu, -cy, (&uk, &one), 1.0, (&mut yk, &one))?;
        permute(gpu, -ck, (&yv, &one), 1.0, (&mut yk, &one))?;
    }
    Ok((energies, phi, reports))
}
