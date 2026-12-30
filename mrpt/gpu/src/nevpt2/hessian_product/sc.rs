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
//! for bit: the walk reads its tables only past the population floor, and
//! the partners' sets move no later tenant of the scratch off its parity
//! (the module's "The even carve").
//!
//! # Batched from the budget
//!
//! The directions are taken in chunks, the widest the caller's scratch
//! holds past [`sc_hessian_product_scratch`]'s head and work: a direction
//! is one set of the head's per-direction share, a partnered one two. Each
//! chunk runs the whole product over its directions, the base point's
//! adjoint again, so a chunk's directions see the same arithmetic as in
//! one pass whatever the chunk's width (the module's "The even carve"),
//! and the class energies, Φ and the reports are the first chunk's and
//! every chunk's in order.
//!
//! # The even carve
//!
//! A device operation may group a sum by its operand's address modulo 16
//! bytes, and the SC classes' conditioning lifts that regrouping from the
//! last bit to ρ_t (`docs/nevpt2_hessian.md`, "SC"). So no tenant's offset from
//! the scratch's start may depend on how many sets a chunk holds: each
//! run of sets in the held head (the tangents, the partners', the u and
//! the partners') is followed by one unused double where its length is
//! odd, and the work past the head starts at an even offset. With that a
//! chunk of any width, partnered or not, hands every operation operands at
//! the offsets, modulo two doubles, of one pass over all the directions.
//! `product_fixed` counts the unused doubles at their most.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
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
use crate::integrals::Counts;
use crate::nevpt2::adjoint::{Built, Functional, read};
use crate::nevpt2::sc::ClassEnergies;
use crate::nevpt2::sc_adjoint::{
    EnergyBars, class_energies_adjoint, class_energies_adjoint_scratch,
};
use crate::nevpt2::sc_hvp::{
    EmptyReport, class_energies_hvp_partnered, class_energies_hvp_scratch,
};
use crate::nevpt2::tangent::{Outputs, builders_tangent};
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
/// tangent and projected u each, and the unused doubles of the module's
/// "The even carve") beside the more of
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
/// partners' (the same arrays), Ē, Ė, the base adjoint, 𝒲 and a dot, and
/// the most unused doubles the module's "The even carve" leaves.
pub(super) fn product_fixed(f: &Functional, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let tenants = 2 * f.outputs_len() + 2 * f.arrays_len() + m * m + q * m * m + n_det + a * a + 1;
    tenants + SET_RUNS + tenants % 2
}

/// The runs of sets in the held head, each followed by one unused double
/// where its length is odd: the tangents, the partners', the u and the
/// partners'.
const SET_RUNS: usize = 4;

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
    let (directions, partners) = (Directions::from(directions), Directions::from(partners));
    let count = directions.h.len() / m2;
    let per = Lens {
        h: m2,
        b: bq,
        c: n_det,
    };
    let width = sc_width(f, sigma, batch, &directions, &partners, per, scratch.len())?;

    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * n_det);
    let (mut xt, mut at) = split_at_mut(&mut rest, count * m2);
    let point = Point {
        f,
        h_mo,
        b_mo,
        strings,
        weights: &[1.0],
        vector,
        z,
        who: WHO,
    };
    #[expect(clippy::disallowed_methods, reason = "a report a direction")]
    let mut reports = Vec::with_capacity(count);
    let mut first = None;
    let mut k = 0;
    loop {
        let w = width.min(count - k);
        let counts = f.counts;
        let (energies, phi, got) = chunk(
            gpu,
            point,
            &mut *sigma,
            Sets {
                directions: directions.run(k, w, per),
                partners: partners.run(k, w, per),
            },
            Fields {
                h: &mut part_mut(&mut ht, k * m2, w * m2),
                lambda: &mut part_mut(&mut lt, k * bq, w * bq),
                y: &mut part_mut(&mut yt, k * n_det, w * n_det),
                x: &mut part_mut(&mut xt, k * m2, w * m2),
                a: &mut part_mut(&mut at, k * m2, w * m2),
            },
            Ends {
                host: &mut *host,
                work: &mut *work,
                scratch: &mut *scratch,
            },
            Walks {
                back: |x: &Built<'_>, room: Room<'_, '_, '_, '_, H>| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &x.inputs(),
                        batch,
                        room.bars,
                        room.lambda,
                        room.host,
                        room.scratch,
                    )
                },
                second: |along: Along<'_, '_>, room: Room<'_, '_, '_, '_, H>| {
                    second_walk(gpu, &counts, batch, &along, room)
                },
            },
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

/// The directions one chunk of [`sc_hessian_product`] takes in `room`
/// doubles of scratch, `per` one direction's doubles of each field.
///
/// # Errors
/// `InvalidConfig` for partners neither none nor one a direction, or a
/// room under one direction's; the walks' scratch's.
fn sc_width(
    f: &Functional,
    sigma: &Sigma<'_>,
    batch: Batch,
    directions: &Directions<'_>,
    partners: &Directions<'_>,
    per: Lens,
    room: usize,
) -> Result<usize> {
    let (n_det, count) = (per.c, directions.h.len() / per.h);
    let partnered = !(partners.h.is_empty() && partners.b.is_empty() && partners.c.is_empty());
    if partnered && partners.lens() != directions.lens() {
        return Err(Error::config(format!(
            "{WHO}: the partners are none or one a direction: {} doubles of ḣ, {} of Ḃ and {} of \
             ċ for {count} directions",
            partners.h.len(),
            partners.b.len(),
            partners.c.len()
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
    let (fixed, set) = (
        product_fixed(f, n_det),
        (1 + usize::from(partnered)) * product_set(f, n_det),
    );
    let width = (room.saturating_sub(fixed + need) / set).min(count);
    if (count > 0 && width == 0) || room < fixed + need {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {room} doubles, under the {} one direction takes",
            fixed + need + set
        )));
    }
    Ok(width)
}

/// SC's second order along one direction, with its partner where there is
/// one; returns the walk's report of its empty perturbers.
fn second_walk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    batch: Batch,
    along: &Along<'_, '_>,
    room: Room<'_, '_, '_, '_, H>,
) -> Result<EmptyReport> {
    let partner = along.partner.map(|p| (p.blocks(), p.inputs()));
    let direction = (along.dot.blocks(), along.dot.inputs());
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
        counts,
        &along.x.blocks(),
        &along.x.inputs(),
        (&direction.0, &direction.1),
        list,
        batch,
        room.bars,
        room.lambda,
        room.host,
        room.scratch,
    )
    .map(|(_, report)| report)
}

/// The point a product is taken at: the functional, the integrals, the
/// roots at their weights, the fixed multipliers and the product's name in
/// its errors.
#[derive(Clone, Copy)]
pub(super) struct Point<'r> {
    pub(super) f: &'r Functional,
    pub(super) h_mo: Part<'r, f64>,
    pub(super) b_mo: Part<'r, f64>,
    pub(super) strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    /// A weight a root, `[1.0]` at one root.
    pub(super) weights: &'r [f64],
    /// The roots, stacked.
    pub(super) vector: Part<'r, f64>,
    pub(super) z: Part<'r, f64>,
    pub(super) who: &'r str,
}

/// Stacked directions, field by field: every ḣ, every Ḃ and every ċ.
#[derive(Clone, Copy)]
pub(super) struct Directions<'r> {
    pub(super) h: Part<'r, f64>,
    pub(super) b: Part<'r, f64>,
    pub(super) c: Part<'r, f64>,
}

impl<'r> From<(Part<'r, f64>, Part<'r, f64>, Part<'r, f64>)> for Directions<'r> {
    fn from((h, b, c): (Part<'r, f64>, Part<'r, f64>, Part<'r, f64>)) -> Self {
        Self { h, b, c }
    }
}

impl Directions<'_> {
    /// The doubles of ḣ, Ḃ and ċ.
    fn lens(&self) -> [usize; 3] {
        [self.h.len(), self.b.len(), self.c.len()]
    }

    /// Directions `k .. k + w`, each `per`'s doubles; empty stays empty.
    pub(super) fn run(&self, k: usize, w: usize, per: Lens) -> Directions<'_> {
        fn take<'a>(p: &'a Part<'_, f64>, from: usize, len: usize) -> Part<'a, f64> {
            match p.is_empty() {
                true => part(p, 0, 0),
                false => part(p, from, len),
            }
        }
        Directions {
            h: take(&self.h, k * per.h, w * per.h),
            b: take(&self.b, k * per.b, w * per.b),
            c: take(&self.c, k * per.c, w * per.c),
        }
    }
}

/// One direction's doubles of ḣ, Ḃ and ċ.
#[derive(Clone, Copy)]
pub(super) struct Lens {
    pub(super) h: usize,
    pub(super) b: usize,
    pub(super) c: usize,
}

/// A chunk's directions and their partners, none or one a direction.
#[derive(Clone, Copy)]
pub(super) struct Sets<'r> {
    pub(super) directions: Directions<'r>,
    pub(super) partners: Directions<'r>,
}

/// A chunk's five fields of the product: ḣ̄, Λ̇, ẏ, Ẋ and Ȧ.
pub(super) struct Fields<'r, 'a> {
    pub(super) h: &'r mut PartMut<'a, f64>,
    pub(super) lambda: &'r mut PartMut<'a, f64>,
    pub(super) y: &'r mut PartMut<'a, f64>,
    pub(super) x: &'r mut PartMut<'a, f64>,
    pub(super) a: &'r mut PartMut<'a, f64>,
}

/// A product's scratch: the host end, the host work and the device's.
pub(super) struct Ends<'r, H, S> {
    pub(super) host: &'r mut Option<H>,
    pub(super) work: &'r mut [f64],
    pub(super) scratch: &'r mut S,
}

/// A product's class walks: the walk backwards and its second order along
/// one direction.
pub(super) struct Walks<W, V> {
    pub(super) back: W,
    pub(super) second: V,
}

/// What a second walk reads: the builders' value, the direction's tangent,
/// its partner's where there is one, and the direction's projected u.
pub(super) struct Along<'r, 'a> {
    pub(super) x: &'r Built<'a>,
    pub(super) dot: &'r Built<'a>,
    pub(super) partner: Option<&'r Built<'a>>,
    pub(super) u: Part<'r, f64>,
}

/// What a class walk writes: the bars, Λ at its frozen offset, the host
/// end and the scratch.
pub(super) struct Room<'r, 'b, 'l, 's, H> {
    pub(super) bars: &'r mut EnergyBars<'b>,
    pub(super) lambda: (&'r mut PartMut<'l, f64>, usize),
    pub(super) host: &'r mut Option<H>,
    pub(super) scratch: &'r mut PartMut<'s, f64>,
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
/// `sets.partners` is not empty, into the chunk's fields of the product,
/// the class walk backwards and its second order `walks`.
///
/// The second is given, beside the value's and the direction's [`Built`],
/// the partner's and the direction's projected u. It returns the walk's
/// energies, Φ and each direction's report; `at.who` names the product in
/// its errors.
#[track_caller]
pub(super) fn chunk<H, S, W, V, R>(
    gpu: &GpuResources,
    at: Point<'_>,
    sigma: &mut Sigma<'_>,
    sets: Sets<'_>,
    mut fields: Fields<'_, '_>,
    ends: Ends<'_, H, S>,
    walks: Walks<W, V>,
) -> Result<(ClassEnergies, f64, Vec<R>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
    W: FnOnce(&Built<'_>, Room<'_, '_, '_, '_, H>) -> Result<ClassEnergies>,
    V: FnMut(Along<'_, '_>, Room<'_, '_, '_, '_, H>) -> Result<R>,
{
    let n = Sizes::of(&at, &sets)?;
    let Ends {
        host,
        work,
        scratch,
    } = ends;

    // The module's "The even carve": one unused double after an odd run of
    // sets, and the work at an even offset.
    let (outputs, arrays, room) = (at.f.outputs_len(), at.f.arrays_len(), scratch.len());
    let (value, mut rest) = split_at_mut(scratch, outputs);
    let (mut p_value, mut rest) = split_at_mut(&mut rest, outputs);
    let (tangents, mut rest) = split_at_mut(&mut rest, n.count * outputs);
    let (_, mut rest) = split_at_mut(&mut rest, n.count * outputs % 2);
    let (mut p_tangents, mut rest) = split_at_mut(&mut rest, n.n_p * outputs);
    let (_, mut rest) = split_at_mut(&mut rest, n.n_p * outputs % 2);
    let (bars, mut rest) = split_at_mut(&mut rest, arrays);
    let (bar_dot, mut rest) = split_at_mut(&mut rest, arrays);
    let (h_bar, mut rest) = split_at_mut(&mut rest, n.m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, n.bq);
    let (y, mut rest) = split_at_mut(&mut rest, n.n_det);
    let (u, mut rest) = split_at_mut(&mut rest, n.count * n.n_det);
    let (_, mut rest) = split_at_mut(&mut rest, n.count * n.n_det % 2);
    let (p_u, mut rest) = split_at_mut(&mut rest, n.n_p * n.n_det);
    let (_, mut rest) = split_at_mut(&mut rest, n.n_p * n.n_det % 2);
    let (w_act, mut rest) = split_at_mut(&mut rest, n.a * n.a);
    let (dot, mut rest) = split_at_mut(&mut rest, 1);
    let odd = (room - rest.len()) % 2;
    let (_, work_d) = split_at_mut(&mut rest, odd);
    let mut c = Chunk {
        gpu,
        at,
        sets,
        n,
        host,
        value,
        tangents,
        bars,
        bar_dot,
        h_bar,
        lambda,
        y,
        u,
        p_u,
        w_act,
        dot,
        work: work_d,
    };

    let along = c.projected()?;
    let partners = c.partner_tangents(&mut p_value, &mut p_tangents)?;
    let (energies, reports) = c.adjoint(&mut fields, &partners, walks)?;
    let phi = c.phi(sigma, &mut fields, work)?;
    c.sphere(&along, fields.y)?;
    Ok((energies, phi, reports))
}

/// The extents of one chunk: `n_mo²`, `n_aux n_mo²`, the determinants (as
/// the BLAS takes them too), `n_act`, the directions and the partners.
#[derive(Clone, Copy)]
struct Sizes {
    m2: usize,
    bq: usize,
    n_det: usize,
    ni: i32,
    a: usize,
    count: usize,
    partnered: bool,
    n_p: usize,
}

impl Sizes {
    /// The extents at the point `at` over the directions `sets`.
    ///
    /// # Errors
    /// `InvalidConfig` for determinants past the BLAS's 32-bit dispatch.
    fn of(at: &Point<'_>, sets: &Sets<'_>) -> Result<Self> {
        let (m, q, a) = (at.f.n_mo(), at.f.counts.aux, at.f.counts.act);
        let (m2, bq, n_det) = (m * m, q * m * m, at.vector.len());
        let count = sets.directions.h.len() / m2;
        let partnered = !sets.partners.h.is_empty();
        let n_p = usize::from(partnered) * count;
        let who = at.who;
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let ni = i32::try_from(n_det).map_err(|_| {
            Error::config(format!(
                "{who}: {n_det} determinants are past the BLAS's 32-bit dispatch"
            ))
        })?;
        Ok(Self {
            m2,
            bq,
            n_det,
            ni,
            a,
            count,
            n_p,
            partnered,
        })
    }
}

/// `x · v` over `ni` determinants, by a gemv into `dot` and a read.
fn inner<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    ni: i32,
    x: &Part<'_, f64>,
    v: &Part<'_, f64>,
    dot: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<f64> {
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    gpu.gemv(OP_T, ni, 1, 1.0, x, ni, v, 0.0, dot)?;
    Ok(read(gpu, host, &*dot)?[0])
}

/// One chunk's reads and the tenants of its scratch its stages share.
struct Chunk<'r, 's, H> {
    gpu: &'r GpuResources,
    at: Point<'r>,
    sets: Sets<'r>,
    n: Sizes,
    host: &'r mut Option<H>,
    /// The builders' value.
    value: PartMut<'s, f64>,
    /// Each direction's tangent of it.
    tangents: PartMut<'s, f64>,
    /// Ē, the base point's bars.
    bars: PartMut<'s, f64>,
    /// One direction's Ė.
    bar_dot: PartMut<'s, f64>,
    /// h̄ at the point.
    h_bar: PartMut<'s, f64>,
    /// Λ at the point.
    lambda: PartMut<'s, f64>,
    /// y at the point.
    y: PartMut<'s, f64>,
    /// Each direction's u = ċ − (c·ċ) c.
    u: PartMut<'s, f64>,
    /// Each partner's u.
    p_u: PartMut<'s, f64>,
    /// 𝒲 at the point.
    w_act: PartMut<'s, f64>,
    /// A dot's result.
    dot: PartMut<'s, f64>,
    /// The work past the held head.
    work: PartMut<'s, f64>,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Chunk<'_, '_, H> {
    /// Checks the unit root and projects each ċ off it, the partners'
    /// alike; returns each direction's c·ċ.
    fn projected(&mut self) -> Result<Vec<f64>> {
        let (vector, who) = (self.at.vector, self.at.who);
        let norm2 = inner(
            self.gpu,
            self.n.ni,
            &vector,
            &vector,
            &mut self.dot,
            self.host,
        )?;
        if (norm2 - 1.0).abs() > UNIT {
            return Err(Error::config(format!(
                "{who}: |c|² is {norm2:.17}: the vector must be a unit vector within {UNIT:e}"
            )));
        }
        let along = self.project(false)?;
        self.project(true)?;
        Ok(along)
    }

    /// Each u = ċ − (c·ċ) c of the directions, or of the partners where
    /// `partners`, into its tenant; returns each c·ċ.
    fn project(&mut self, partners: bool) -> Result<Vec<f64>> {
        let (vector, n_det) = (self.at.vector, self.n.n_det);
        let (from, to, n) = match partners {
            true => (self.sets.partners.c, &mut self.p_u, self.n.n_p),
            false => (self.sets.directions.c, &mut self.u, self.n.count),
        };
        let one = Block::whole(&[n_det]);
        #[expect(clippy::disallowed_methods, reason = "a double a direction")]
        let mut along = Vec::with_capacity(n);
        for k in 0..n {
            let cd = part(&from, k * n_det, n_det);
            let ck = inner(self.gpu, self.n.ni, &vector, &cd, &mut self.dot, self.host)?;
            let mut uk = part_mut(to, k * n_det, n_det);
            self.gpu.stream().copy_device(&mut uk, &cd)?;
            permute(self.gpu, -ck, (&vector, &one), 1.0, (&mut uk, &one))?;
            along.push(ck);
        }
        Ok(along)
    }

    /// The partners' builders' tangent into `value` and `tangents`, handed
    /// to the walk with their directions, one a direction in order; none
    /// where no direction is partnered.
    fn partner_tangents<'t>(
        &mut self,
        value: &mut PartMut<'_, f64>,
        tangents: &'t mut PartMut<'_, f64>,
    ) -> Result<Vec<Outputs<'t>>> {
        let (at, partners, n) = (self.at, self.sets.partners, self.n);
        if !n.partnered {
            return Ok(Vec::new());
        }
        let built = builders_tangent(
            self.gpu,
            at.f,
            (at.h_mo, at.b_mo),
            at.strings,
            &at.vector,
            (partners.h, partners.b, part(&self.p_u, 0, n.n_p * n.n_det)),
            (value, tangents),
            self.host,
            &mut self.work,
        )?;
        Ok(built.1)
    }

    /// E_corr's adjoint and its tangent along (ḣ, Ḃ, u) onto `fields`, the
    /// second walk along direction k given partner k of `partners`;
    /// returns the walk's energies and each direction's report.
    fn adjoint<W, V, R>(
        &mut self,
        fields: &mut Fields<'_, '_>,
        partners: &[Outputs<'_>],
        walks: Walks<W, V>,
    ) -> Result<(ClassEnergies, Vec<R>)>
    where
        W: FnOnce(&Built<'_>, Room<'_, '_, '_, '_, H>) -> Result<ClassEnergies>,
        V: FnMut(Along<'_, '_>, Room<'_, '_, '_, '_, H>) -> Result<R>,
    {
        let (at, directions, n_det) = (self.at, self.sets.directions, self.n.n_det);
        let len_y = self.n.count * n_det;
        let Walks {
            back,
            second: mut hvp,
        } = walks;
        let u = &self.u;
        let mut next = 0;
        adjoint_tangent(
            self.gpu,
            at.f,
            (at.h_mo, at.b_mo),
            at.strings,
            &at.vector,
            (directions.h, directions.b, part(u, 0, len_y)),
            (
                |x: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda: (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    back(
                        x,
                        Room {
                            bars,
                            lambda,
                            host,
                            scratch,
                        },
                    )
                },
                |x: &Built<'_>,
                 dot: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda: (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let k = next;
                    next += 1;
                    let partner = partners.get(k).map(|p| &p.built);
                    let u = part(u, k * n_det, n_det);
                    hvp(
                        Along { x, dot, partner, u },
                        Room {
                            bars,
                            lambda,
                            host,
                            scratch,
                        },
                    )
                },
            ),
            (
                &mut self.value,
                &mut self.tangents,
                &mut self.bars,
                &mut self.bar_dot,
            ),
            (&mut self.h_bar, &mut self.lambda, &mut self.y),
            (&mut *fields.h, &mut *fields.lambda, &mut *fields.y),
            self.host,
            &mut self.work,
        )
    }

    /// Φ's adjoint onto E_corr's, its tangent onto the product's, and X's
    /// and A's tangents at the sums; returns Φ.
    fn phi(
        &mut self,
        sigma: &mut Sigma<'_>,
        fields: &mut Fields<'_, '_>,
        work: &mut [f64],
    ) -> Result<f64> {
        let (gpu, at, n) = (self.gpu, self.at, self.n);
        let (h_dot, b_dot) = (self.sets.directions.h, self.sets.directions.b);
        let len_y = n.count * n.n_det;
        let phi = zc::adjoint(
            gpu,
            at.f,
            (at.h_mo, at.b_mo),
            (&mut *sigma, at.strings),
            (at.weights, at.vector),
            at.z,
            (
                &mut self.h_bar,
                &mut self.lambda,
                &mut self.y,
                &mut self.w_act,
            ),
            (&mut *self.host, &mut *work),
            &mut self.work,
        )?;
        phi_tangent(
            gpu,
            at.f,
            (at.h_mo, at.b_mo),
            (sigma, at.strings),
            at.vector,
            at.z,
            (b_dot, part(&self.u, 0, len_y)),
            (&mut *fields.lambda, &mut *fields.y),
            (&mut *self.host, &mut *work),
            &mut self.work,
        )?;
        source_tangent(
            gpu,
            at.f,
            (at.h_mo, at.b_mo),
            (part(&self.h_bar, 0, n.m2), part(&self.lambda, 0, n.bq)),
            (h_dot, b_dot),
            (
                part(&*fields.h, 0, n.count * n.m2),
                part(&*fields.lambda, 0, n.count * n.bq),
            ),
            (&mut *fields.x, &mut *fields.a),
        )?;
        Ok(phi)
    }

    /// The sphere's terms: ẏ ← P ẏ − u (c·y) − c (u·y) − (c·ċ) P y, `along`
    /// each direction's c·ċ.
    fn sphere(&mut self, along: &[f64], yt: &mut PartMut<'_, f64>) -> Status {
        let (gpu, vector, n_det, ni) = (self.gpu, self.at.vector, self.n.n_det, self.n.ni);
        let one = Block::whole(&[n_det]);
        let yv = part(&self.y, 0, n_det);
        let cy = inner(gpu, ni, &vector, &yv, &mut self.dot, self.host)?;
        for (k, &ck) in along.iter().enumerate() {
            let uk = part(&self.u, k * n_det, n_det);
            let uy = inner(gpu, ni, &uk, &yv, &mut self.dot, self.host)?;
            let ydot = part(&*yt, k * n_det, n_det);
            let c_ydot = inner(gpu, ni, &vector, &ydot, &mut self.dot, self.host)?;
            let mut yk = part_mut(yt, k * n_det, n_det);
            let c_scale = -c_ydot - uy + ck * cy;
            permute(gpu, c_scale, (&vector, &one), 1.0, (&mut yk, &one))?;
            permute(gpu, -cy, (&uk, &one), 1.0, (&mut yk, &one))?;
            permute(gpu, -ck, (&yv, &one), 1.0, (&mut yk, &one))?;
        }
        Ok(())
    }
}
