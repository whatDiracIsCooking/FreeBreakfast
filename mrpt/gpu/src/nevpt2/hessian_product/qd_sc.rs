//! Computes SC-QD's Hessian-vector product over a root set and its weight slot.
//!
//! # The QD product
//!
//! [`qd_sc_hessian_product`] is SC-QD's product of E\[W\] + Φ^SA in
//! (h, B, {c_r}) and its weight slot (the README's "The SC-QD Hessian-vector
//! product in (h, B, {c_r})"): [`qd_adjoint_tangent`] over SC's pair walks,
//! Φ^SA's share by the same exact stencil at the weights and every root,
//! and X and A at the summed adjoint, as [`sc_hessian_product`] composes
//! them. A CI
//! direction moves the root set by c_r(K) = e^K c_r (`nevpt2.tex`, Eq.
//! `qd-K`), so a raw ċ is first taken to the generators',
//!
//! ```text
//! u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s)
//! ```
//!
//! and the builders' tangent, the walk and Φ^SA run along (ḣ, Ḃ, u). The
//! product's y is the gradient over raw CI directions of the Hessian in K,
//!
//! ```text
//! y = K*(Σ_r ẏ_r c_rᵀ + ½ Σ_r [ȳ_r u_rᵀ − (K_u ȳ_r) c_rᵀ]),
//! K*(M) = (M − Mᵀ) C − ½ C (Q − Qᵀ),   Q = Cᵀ M C,
//! ```
//!
//! ȳ every root's raw adjoint (E\[W\]'s and Φ^SA's), K_u y = Σ_r [u_r (c_r·y)
//! − c_r (ξ_r·y)] with ξ_r = u_r − Σ_s c_s (c_s·u_r): the first term is Π ẏ,
//! the second the root set's curvature ½ {K_t, K_u} c_r. M is a sum of
//! rank-one terms over Ẏ, Ȳ, U and C, so y = Ẏ K_ẏ + Ȳ K_ȳ + U K_u + C K_c
//! with n × n coefficients formed on the host from five overlaps (Cᵀ C,
//! Cᵀ Ẏ, Cᵀ Ȳ, Cᵀ U and Uᵀ Ȳ, a gemm and a read each), the vectors never
//! leaving the card. At one root, ċ ⊥ c, it is [`sc_hessian_product`]'s y
//! but along c: the sphere's −c (u·y) is the normalization's, which the
//! exponential parametrization does not have. A partner is passed to the
//! walk, which scores it.
//!
//! **The raw ẏ**, Σ_r ẏ_r c_rᵀ's own ẏ_r before K* takes it, is the tangent
//! of every root's raw ȳ_r along (ḣ, Ḃ, u, ẇ). Along an orthonormal path of
//! the roots, where c_s·ċ_r = −c_r·ċ_s and so u = ċ, it is the CI part of
//! N″ t, the first-order adjoint the cubic's 𝔞^C takes
//! (`docs/nevpt2_cubic.md`, eq. nabc); a product given room for it past its
//! fields keeps it there.
//!
//! **The weight slot** ẇ rides the QD body and Φ^SA's stencil, whose line
//! is (B + t Ḃ, c + t u, w + t ẇ): Φ^SA is linear in w through γ_SA, so its
//! adjoint stays a polynomial of degree four on the line and the stencil is
//! still exact. The product's **ṗ** is E\[W\]'s from the body plus Φ^SA's,
//! p_r^Φ = ⟨𝒲, γ_r⟩ with 𝒲 = ∂Φ/∂γ quadratic in B and blind to c and w:
//!
//! ```text
//! ṗ_r^Φ = ⟨𝒲̇, γ_r⟩ + ⟨𝒲, γ̇_r⟩
//! ```
//!
//! 𝒲̇ the same stencil over [`zc::adjoint`]'s 𝒲, γ_r and γ̇_r the builders'
//! value and tangent. ⟨ẇ_a, ṗ_b⟩ joins ⟨ḣ_a, ḣ̄_b⟩ + ⟨Ḃ_a, Λ̇_b⟩ + ⟨ċ_a, ẏ_b⟩
//! in a pairing of two directions, so the product with its weight row is
//! the Hessian of E\[W\] + Φ^SA in (h, B, K, w). A partner takes no weight
//! slot (`docs/nevpt2_hessian.md`, "The Hessian-vector product"): its ẇ
//! would reach the builders through ε alone (G, then ε_core and ε_virt).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part_mut, split_at_mut,
};

use super::phi::phi_held;
#[cfg(doc)]
use super::qd_body::qd_adjoint_tangent;
use super::qd_body::qd_adjoint_tangent_scratch;
use super::qd_chunk::{QdAlong, QdDirections, QdFields, QdRoom, QdSets, qd_chunk};
#[cfg(doc)]
use super::sc::sc_hessian_product;
use super::sc::{Directions, Ends, Fields, Lens, Point, Walks, product_len};
use crate::class::Batch;
use crate::integrals::Counts;
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::pc_adjoint::{HeldPool, Report as Lender};
#[cfg(doc)]
use crate::nevpt2::qd_adjoint::qd_adjoint;
use crate::nevpt2::qd_adjoint::{self, QdAdjoint, QdBuilt};
use crate::nevpt2::qd_hvp::{
    QdEmptyReport, sc_effective_hamiltonian_hvp_pooled, sc_effective_hamiltonian_hvp_scratch,
};
use crate::nevpt2::sc::ClassEnergies;
use crate::nevpt2::sc_adjoint::{
    sc_effective_hamiltonian_adjoint_scratch, sc_effective_hamiltonian_adjoint_seeds,
    sc_effective_hamiltonian_adjoint_seeds_host,
};
use crate::nevpt2::tangent::qd_outputs_len;
use crate::nevpt2::zc;

/// What [`qd_sc_hessian_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdScHessianProduct {
    /// [`qd_adjoint()`]'s at the point: the pair walk's n² elements, ε_SA,
    /// γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// Per direction, the pair walk's report of its empty tuples.
    pub reports: Vec<QdEmptyReport>,
    /// ṗ_r of direction k at `k n + r`: the tangent of p_r =
    /// ∂(E\[W\] + Φ^SA)/∂w_r, the weights' explicit derivative, along the
    /// whole direction, its weight slot included (the module's "The QD
    /// product").
    pub p_dot: Vec<f64>,
}

/// [`qd_sc_hessian_product`]'s name in its errors.
const QD_SC_WHO: &str = "nevpt2::qd_sc_hessian_product";

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`qd_sc_hessian_product`] takes at `f`'s shape over `roots` roots,
/// `count` sets, the sigma `sigma` lays out and the walk's `batch`.
///
/// A direction one set and a partnered direction two: the held head (the
/// QD builders' value twice, Ē and one direction's Ė, the base adjoint,
/// the moved ẏ, 𝒲 and the roots' overlaps, and a set's tangent and
/// generator u each) beside the more of [`qd_adjoint_tangent_scratch`]'s
/// at SC's pair walks (the transition dm3 bars held whole, n(n − 1) n_act⁶
/// twice among them) and Φ^SA's at the roots, which take the rest in turn;
/// the host end the more of theirs; and the host work [`zc::adjoint`]'s at
/// the roots. A smaller scratch is taken in chunks of directions, as
/// [`sc_hessian_product`]'s, at least one direction's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::{qd_sc_hessian_product_scratch, sc_hessian_product_scratch};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let two = qd_sc_hessian_product_scratch(&f, &sigma, 2, 1, Batch::Width(0)).unwrap();
/// let more = qd_sc_hessian_product_scratch(&f, &sigma, 2, 3, Batch::Width(0)).unwrap();
/// let one = sc_hessian_product_scratch(&f, &sigma, 1, Batch::Width(0)).unwrap();
/// // Two roots hold every ordered pair's transition bars, more than one root's.
/// assert!(two.0 > one.0 + 2 * 4usize.pow(6));
/// assert!(more.0 > two.0);
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_adjoint_tangent_scratch`]'s.
pub fn qd_sc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    count: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, roots, sigma);
    let (work, pinned) = qd_product_work(f, roots, n_det, batch, zc)?;
    Ok((
        qd_product_fixed(f, roots, n_det) + count * qd_product_set(f, roots, n_det) + work,
        pinned,
        zc.2,
    ))
}

/// The `(device, pinned)` doubles past the QD product's held head: the more
/// of [`qd_adjoint_tangent`]'s at SC's pair walks and Φ^SA's tangent's,
/// `zc` being [`zc::adjoint_scratch`]'s at the roots.
fn qd_product_work(
    f: &Functional,
    roots: usize,
    n_det: usize,
    batch: Batch,
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let (ad, ap) = sc_effective_hamiltonian_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = sc_effective_hamiltonian_hvp_scratch(&f.counts, batch)?;
    let (td, tp) = qd_adjoint_tangent_scratch(f, roots, n_det, (ad.max(hd), ap.max(hp)))?;
    Ok((td.max(phi_held(f, roots * n_det) + zc.0), tp.max(zc.1)))
}

/// The QD product's held head that no set takes: the builders' value and
/// the partners', Ē, Ė, the base adjoint, the moved ẏ, 𝒲 and four n × n
/// overlaps, and the most unused doubles `sc`'s "The even carve" leaves
/// after the four runs of sets and before the work.
pub(super) fn qd_product_fixed(f: &Functional, roots: usize, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let bars = qd_adjoint::arrays_len(f, roots).1;
    let tenants = 2 * qd_outputs_len(f, roots)
        + 2 * bars
        + m * m
        + q * m * m
        + 2 * roots * n_det
        + a * a
        + 4 * roots * roots;
    tenants + 4 + tenants % 2
}

/// One set's share of the QD product's held head: its tangent and its u.
pub(super) fn qd_product_set(f: &Functional, roots: usize, n_det: usize) -> usize {
    qd_outputs_len(f, roots) + roots * n_det
}

/// Returns SC-QD-NEVPT2's Hessian-vector product of E\[W\] + Φ^SA in (h,
/// B, {c_r}) and, with a weight slot, in the weights (the module's "The QD
/// product").
///
/// It is taken at the point `(h_mo, b_mo, vectors)` and the weights
/// `weights`, any symmetric `w` and the fixed multipliers `z` (the
/// module's "The QD product"), all-electron, the pair walks SC's at
/// `batch`.
///
/// `vectors` are the roots over `strings` in the sigma's full layout,
/// stacked root r at `r n_det`, orthonormal; `sigma` the caller's over the
/// same strings (its integrals are left [`zc::adjoint`]'s). The directions
/// are stacked as [`qd_adjoint_tangent`] takes them, every ċ_r any vector:
/// direction k's ḣ at `k n_mo²`, Ḃ at `k n_aux n_mo²` and ċ_r at
/// `(k n + r) n_det`; the fourth entry is the weights' tangent ẇ, ẇ_r at
/// `k n + r`, or `None` at fixed weights. `partners` is empty, or one
/// partner a direction, its (ḣ, Ḃ, {ċ_r}) laid out and projected the same
/// way and no weight slot (the module's "The QD product"), handed to
/// [`sc_effective_hamiltonian_hvp_pooled`] with its direction, the pair
/// walks' rows and the base adjoint's perturbers lent from `pool`
/// ([`qd_sc_hessian_product_pool`]'s slabs at the roots) and back in it by
/// the return. Per
/// direction the product goes into `product`, [`product_len`] at
/// `n n_det` doubles a direction laid out field by field over the
/// directions: every ḣ̄ (`n_mo²` each), then every Λ̇, ẏ (every root's,
/// root r's at `r n_det`), Ẋ and Ȧ, ḣ̄ and Λ̇ in [`sc_adjoint`]'s layouts, ẏ
/// in the generators' image (the module's "The QD product"), Ẋ and Ȧ
/// [`source_tangent`]'s, and, where `product` holds `n n_det` doubles a
/// direction past them, every raw ẏ, laid as ẏ is (the module's "The raw
/// ẏ"). It returns [`qd_adjoint()`]'s result, Φ^SA, each
/// direction's [`QdEmptyReport`] and ṗ (the module's "The QD product").
/// The host end and `work` hold
/// [`qd_sc_hessian_product_scratch`]'s; the directions are taken in chunks
/// of the most `scratch` holds, all of them in one at
/// [`qd_sc_hessian_product_scratch`]'s over every set.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a `partners` neither
/// empty nor one a direction, a scratch under one
/// direction's (two sets where partnered), an extent past the BLAS's
/// 32-bit dispatch, or two roots whose overlap is more than 1e-10 from
/// δ_rs; then [`qd_adjoint_tangent`]'s, the pair walks' (a partnered
/// pair past 1e-6 `Numerical`), [`qd_builders_tangent`]'s,
/// [`zc::adjoint`]'s, Φ^SA's and [`source_tangent`]'s; a gemm's, a read's,
/// a copy's or a permute's failure.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s; if the host end is not home: an earlier read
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
    eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vectors.len()),
    "ḣ, Ḃ and every ċ_r are whole directions"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * h_mo.len()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    directions.3.is_none_or(|w| w.chunks(weights.len().max(1)).all(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    })),
    "each direction's ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    [0, directions.2.len()].map(|raw| {
        directions.0.len() / h_mo.len() * product_len(f, vectors.len()) + raw
    })
    .contains(&product.len()),
    "product holds every direction's fields, and every raw ẏ or none"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the integrals, the strings and sigma, the roots, W and z, the batch, the directions, the partners, the product and the three scratches"
)]
#[expect(
    clippy::type_complexity,
    reason = "the directions with their weight slot, as qd_adjoint_tangent takes them"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the exact symmetry its caller builds, element copied to element"
)]
pub fn qd_sc_hessian_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    batch: Batch,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    partners: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work, pool): (&mut Option<H>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdScHessianProduct> {
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let directions = Directions::from((h_dot, b_dot, c_dot));
    let partners = Directions::from(partners);
    let (m, q, n) = (f.n_mo(), f.counts.aux, weights.len());
    let ny = vectors.len();
    let (m2, bq) = (m * m, q * m * m);
    let count = directions.h.len() / m2;
    let per = Lens {
        h: m2,
        b: bq,
        c: ny,
    };
    let point = Point {
        f,
        h_mo,
        b_mo,
        strings,
        weights,
        vector: vectors,
        z,
        who: QD_SC_WHO,
    };
    let room = scratch.len();
    let width = qd_sc_width(&point, sigma, batch, &directions, &partners, per, room)?;

    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * ny);
    let (mut xt, mut rest) = split_at_mut(&mut rest, count * m2);
    let (mut at, mut raw) = split_at_mut(&mut rest, count * m2);
    let raws = !raw.is_empty();
    let walks = ScQdWalks {
        gpu,
        counts: f.counts,
        roots: n,
        w,
        batch,
        pool,
    };
    #[expect(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    #[expect(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    let mut first = None;
    let mut k = 0;
    loop {
        let width = width.min(count - k);
        let chunked = qd_chunk(
            gpu,
            point,
            &mut *sigma,
            QdSets {
                directions: QdDirections {
                    set: directions.run(k, width, per),
                    w_dot: w_dot.map(|w| &w[k * n..(k + width) * n]),
                },
                partners: partners.run(k, width, per),
            },
            QdFields {
                fields: Fields {
                    h: &mut part_mut(&mut ht, k * m2, width * m2),
                    lambda: &mut part_mut(&mut lt, k * bq, width * bq),
                    y: &mut part_mut(&mut yt, k * ny, width * ny),
                    x: &mut part_mut(&mut xt, k * m2, width * m2),
                    a: &mut part_mut(&mut at, k * m2, width * m2),
                },
                raw: raws
                    .then(|| part_mut(&mut raw, k * ny, width * ny))
                    .as_mut(),
            },
            Ends {
                host: &mut *host,
                work: &mut *work,
                scratch: &mut *scratch,
            },
            Walks {
                back: |qd: &QdBuilt<'_>, room: QdRoom<'_, '_, '_, '_, '_, H>| walks.back(qd, room),
                second: |along: QdAlong<'_, '_>, room: QdRoom<'_, '_, '_, '_, '_, H>| {
                    walks.second(&along, room)
                },
            },
        )?;
        reports.extend(chunked.reports);
        p_dot.extend(chunked.p_dot);
        first.get_or_insert((chunked.adjoint, chunked.phi));
        k += width;
        if k >= count {
            break;
        }
    }
    let (adjoint, phi) =
        first.ok_or_else(|| Error::config(format!("{QD_SC_WHO}: no chunk ran")))?;
    Ok(QdScHessianProduct {
        adjoint,
        phi,
        reports,
        p_dot,
    })
}

/// The directions one chunk of [`qd_sc_hessian_product`] takes in `room`
/// doubles of scratch at the point `at`, `per` one direction's doubles of
/// each field.
///
/// # Errors
/// `InvalidConfig` for partners neither none nor one a direction, or a
/// room under one direction's; the walks' scratch's.
fn qd_sc_width(
    at: &Point<'_>,
    sigma: &Sigma<'_>,
    batch: Batch,
    directions: &Directions<'_>,
    partners: &Directions<'_>,
    per: Lens,
    room: usize,
) -> Result<usize> {
    let (f, n) = (at.f, at.weights.len());
    let n_det = per.c / n.max(1);
    let count = directions.h.len() / per.h;
    let partnered = !(partners.h.is_empty() && partners.b.is_empty() && partners.c.is_empty());
    if partnered && partners.lens() != directions.lens() {
        return Err(Error::config(format!(
            "{QD_SC_WHO}: the partners are none or one a direction: {} doubles of ḣ, {} of Ḃ and \
             {} of ċ for {count} directions",
            partners.h.len(),
            partners.b.len(),
            partners.c.len()
        )));
    }
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        n,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = qd_product_work(f, n, n_det, batch, zc)?;
    let (fixed, set) = (
        qd_product_fixed(f, n, n_det),
        (1 + usize::from(partnered)) * qd_product_set(f, n, n_det),
    );
    let width = (room.saturating_sub(fixed + need) / set).min(count);
    if (count > 0 && width == 0) || room < fixed + need {
        return Err(Error::config(format!(
            "{QD_SC_WHO}: the scratch is {room} doubles, under the {} one direction takes",
            fixed + need + set
        )));
    }
    Ok(width)
}

/// What SC-QD's pair walks read: the guard, the counts, the roots, H̄ = W,
/// the batch and the pool their rows and perturbers are lent from.
#[derive(Clone, Copy)]
struct ScQdWalks<'r> {
    gpu: &'r GpuResources,
    counts: Counts,
    roots: usize,
    w: &'r [f64],
    batch: Batch,
    pool: &'r HeldPool,
}

impl ScQdWalks<'_> {
    /// SC's pair walk backwards at the value `qd`, its perturbers lent
    /// from the pool; returns the n² elements.
    fn back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        qd: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<Vec<ClassEnergies>> {
        let QdRoom {
            bars,
            mut lambda,
            transition,
            host,
            scratch,
        } = room;
        let len = sc_effective_hamiltonian_adjoint_seeds_host(&self.counts, self.roots, 1);
        let mut perturbers = Lender::lend(&self.pool, "the base adjoint's perturbers", len)?;
        sc_effective_hamiltonian_adjoint_seeds(
            self.gpu,
            &self.counts,
            &qd.blocks(),
            &qd.pairs(),
            &[self.w],
            self.batch,
            &mut [bars],
            std::slice::from_mut(&mut lambda),
            |_, bra, ket, rdms| transition(bra, ket, rdms),
            &mut perturbers,
            host,
            scratch,
        )
    }

    /// SC's pair walk's second order along one direction, with its partner
    /// where there is one; returns the walk's report of its empty
    /// perturbers.
    fn second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        along: &QdAlong<'_, '_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<QdEmptyReport> {
        let QdRoom {
            bars,
            lambda: (lambda, frozen),
            transition,
            host,
            scratch,
        } = room;
        let (blocks, pairs) = (along.dot.blocks(), along.dot.pairs());
        let partner = along.partner.map(|p| (p.blocks(), p.pairs()));
        let one;
        let list: &[_] = match &partner {
            Some((blocks, pairs)) => {
                one = [(blocks, &pairs[..])];
                &one
            }
            None => &[],
        };
        sc_effective_hamiltonian_hvp_pooled(
            self.gpu,
            &self.counts,
            &along.x.blocks(),
            &along.x.pairs(),
            self.w,
            self.batch,
            &[(&blocks, &pairs[..])],
            list,
            bars,
            (std::slice::from_mut(lambda), frozen),
            |_, bra, ket, got| transition(bra, ket, got),
            host,
            scratch,
            self.pool,
        )
        .and_then(|(_, reports)| {
            reports.into_iter().next().ok_or_else(|| {
                Error::config(format!("{QD_SC_WHO}: the walk reported no direction"))
            })
        })
    }
}
