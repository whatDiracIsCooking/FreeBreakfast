//! Builds N's three parts at one root (`docs/nevpt2_cubic.md`, "The
//! correlation energy's third derivative", "One root, assembled").
//!
//! They are `skeleton_second` (k = 2 of N, [`skeleton_second`] at the
//! first-order adjoints 𝔞^C), `rotation` (eq. rot3, [`rotation_terms`])
//! and `product` (N‴ over every triple, [`product_terms`]), each `(3
//! n_atom)³` at `(A n + B) n + C`, named as `cubic.json`'s `terms` names
//! them. With k = 3's skeleton, ⟨N_I, I^ABC⟩, their sum is eq. nabc's
//! D_ABC N.
//!
//! Every coordinate's tangent and first-order adjoint is held at once:
//! [`rotation_terms`] pairs each 𝔞^C with every coordinate's κ and t, and
//! [`product_terms`] each line with every t_C.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

use super::product::product_terms;
use super::rotation::{rotation_scratch, rotation_terms};
use super::skeleton_second::{skeleton_second, skeleton_second_scratch};
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::sc_hvp::EmptyReport;
use fb_mcscf::adjoint_xy::{Skeleton, Tenants};

/// The GPU the parts run on, the build's.
const GPU0: usize = 0;

/// Returns the `(device, pinned)` doubles [`n_parts`]' first scratch and
/// host end take over `n` coordinates: the larger of
/// [`skeleton_second_scratch`]'s and [`rotation_scratch`]'s at one root.
///
/// The product's chunk is its own ([`line_len`](super::product::line_len)
/// a line).
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic::n_parts::n_parts_scratch;
/// use fb_mrpt::nevpt2::cubic::rotation::rotation_scratch;
/// use fb_mrpt::nevpt2::cubic::skeleton_second::skeleton_second_scratch;
/// use fb_mrpt::integrals::Counts;
///
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let (device, pinned) = n_parts_scratch(&f, 9);
/// let (s, r) = (skeleton_second_scratch(&f), rotation_scratch(&f, 9, 1));
/// assert_eq!((device, pinned), (s.0.max(r.0), s.1.max(r.1)));
/// ```
#[must_use]
pub fn n_parts_scratch(f: &Functional, n: usize) -> (usize, usize) {
    let (s, r) = (skeleton_second_scratch(f), rotation_scratch(f, n, 1));
    (s.0.max(r.0), s.1.max(r.1))
}

/// N's parts over every coordinate added onto `into`'s `skeleton_second`,
/// `rotation` and `product`, each `(3 n_atom)³`; returns the product's
/// raw asymmetry, which `raw` holds after the call ([`product_terms`]').
///
/// The build's arguments come first, as [`skeleton_second`] takes them.
/// Then on gpu0 the point `(h_MO, B_MO, c)`, the root unit; N's adjoint
/// `(h̄, Λ, y)`, E_corr's and Φ's at the point's z^c; every coordinate's
/// first-order adjoint 𝔞^C `(h̄^C, Λ^C, ẏ^C)`, the Hessian's product along
/// t_C; and the tangents `(ḣ, Ḃ, ċ, κ)`, ċ off the root and κ the total
/// κ_nr + κ_oo, a coordinate each in the coordinates' order. `product`
/// writes one line's g″ on gpu0 as [`product_terms`]' closure does, and
/// `empty` is its reports under SC. `scratch` and `host` hold
/// [`n_parts_scratch`]'s, `pieces` is the build's host end; `chunk` and
/// its host end are the product's lines.
///
/// # Errors
/// [`product_terms`]' refusal of a coordinate before anything is
/// enqueued, then [`skeleton_second`]'s, [`rotation_terms`]' and
/// [`product_terms`]' failures, each part's accumulator holding what came
/// before.
///
/// # Panics
/// [`skeleton_second`]'s, [`rotation_terms`]' and [`product_terms`]'.
#[debug_requires(
    eq!(first_order.0.len(), stacks.0.len())
        && eq!(first_order.1.len(), stacks.1.len())
        && eq!(first_order.2.len(), stacks.2.len()),
    "a first-order adjoint a coordinate"
)]
#[debug_requires(
    eq!(into.0.len(), into.1.len()) && eq!(into.2.len(), into.1.len()),
    "the parts are one size"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the build's arguments, then the point, the adjoints, the stacks and the ends, each once"
)]
#[expect(
    clippy::type_complexity,
    reason = "the stacks and the parts, spelled out once"
)]
#[track_caller]
pub fn n_parts<P, H, G>(
    tenants: &mut Tenants<'_>,
    f: &Functional,
    manager: &EriManager,
    eri: (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    build: (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>),
        ((&[f64], &[f64]), &[PointCharge]),
    ),
    point: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    adjoint: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    first_order: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (empty, mut product): (&[EmptyReport], P),
    (host, scratch): (&mut Option<H>, &mut impl DeviceSliceMut<f64>),
    (chunk, chunk_host): (&mut impl DeviceSliceMut<f64>, &mut Option<G>),
    pieces: Skeleton<'_>,
    raw: &mut [f64],
    into: (&mut [f64], &mut [f64], &mut [f64]),
) -> Result<f64>
where
    P: FnMut(
        &GpuResources,
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        &mut PartMut<'_, f64>,
    ) -> Status,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    G: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let n = stacks.0.len() / (f.n_mo() * f.n_mo());
    let (skeleton, rotation, products) = into;
    let (cs, fit, ao) = build;
    let asymmetry = {
        let gpu = held.gpu(GPU0);
        product_terms(
            gpu,
            f,
            (stacks.0, stacks.1, stacks.2, None),
            empty,
            |(h, b, c, _), out, _| product(gpu, (h, b, c), out),
            (chunk, chunk_host),
            (raw, products),
        )?
    };
    skeleton_second(
        tenants,
        f,
        manager,
        eri,
        held,
        cs,
        fit,
        ao,
        (point.0, point.1),
        (adjoint.0, adjoint.1),
        0..n,
        (first_order.0, first_order.1),
        stacks.3,
        (&mut *host, &mut *scratch),
        pieces,
        skeleton,
    )?;
    let r = rotation_terms(
        held.gpu(GPU0),
        f,
        1,
        point,
        adjoint,
        first_order,
        stacks,
        (host, scratch),
    )?;
    rotation.iter_mut().zip(&r).for_each(|(o, v)| *o += v);
    Ok(asymmetry)
}
