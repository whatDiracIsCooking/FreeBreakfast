//! Computes the one-root body's N and Φ side (`docs/nevpt2_cubic.md`, "One
//! root, assembled").
//!
//! Its parts are N's parts by [`n_parts`] (`skeleton_second` at 𝔞^C,
//! `rotation`, `product`) and `multiplier_zc`, Σ_(AB|C) ⟨z^c,C, D_AB f⟩:
//! [`multiplier_z`] over [`phi_parts`] at each z^c,C, then
//! [`skeleton_second`] at the Φ adjoint it leaves, with no κ, its own
//! call. Each `(3 n_atom)³` over the caller's coordinates, unsummed.
//!
//! **One coordinate set.** Every part takes the caller's stacks: the
//! tangents, the first-order adjoints and z^c,C a coordinate each, in one
//! order. Under SC a coordinate that populates a symmetry-empty perturber
//! is refused ("Where there is no cubic"); at a Cs point the caller's
//! coordinates are the unit Cartesians projected into the plane. The
//! skeletons' first two indices are the integrals' own, the nuclear
//! Cartesians, the rest the caller's, so along the caller's directions
//! each tensor is the one over its coordinates.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

use super::super::n_parts::{n_parts, n_parts_scratch};
use super::super::product::line_len;
use super::super::skeleton_second::{skeleton_second, skeleton_second_scratch};
use super::super::{multiplier_z, phi_parts, phi_parts_scratch};
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::sc_hvp::EmptyReport;
use fb_mcscf::adjoint_xy::{self, Skeleton};

/// The GPU the parts run on, the build's.
const GPU0: usize = 0;

/// Holds [`functional`]'s tenants of the caller's step scratch.
///
/// They are `adjoint_xy`'s from the region's start, as it lays them, and
/// on gpu0 past the caller's layout the parts' scratch, the product's
/// chunk, Φ's adjoint (h̄, Λ, y, 𝒲), the product's Λ̇ and ẏ along every
/// t_B and a zero κ.
pub struct Spans {
    skeleton: adjoint_xy::Spans,
    scratch: Span<f64>,
    chunk: Span<f64>,
    phi: [Span<f64>; 4],
    product: [Span<f64>; 2],
    kappa: Span<f64>,
    host: (usize, usize, usize),
}

impl Spans {
    /// The layout over `n` coordinates at `f`'s shape and the root's sigma
    /// `sigma`, for the manager of `dims` and `n_atom` atoms, the product's
    /// chunk holding `lines` lines: `skeleton`'s bytes are the region's
    /// start of `device` and `pinned`, which the caller reserves first, and
    /// the rest is laid past what `device` holds.
    #[debug_requires(eq!(n, 3 * n_atom), "the coordinates are 3 n_atom")]
    #[must_use]
    pub fn new(
        device: &mut Layout,
        (dims, n_atom): (&EriDims, usize),
        (f, sigma): (&Functional, &SigmaSpans),
        n: usize,
        lines: usize,
    ) -> Spans {
        let (m, q, act) = (f.n_mo(), f.counts.aux, f.counts.act);
        let (m2, qm2) = (m * m, q * m * m);
        let dim = sigma.dim(CiLayout::Full);
        let (parts, phi) = (n_parts_scratch(f, n), phi_parts_scratch(f, sigma, n));
        let second = skeleton_second_scratch(f);
        Spans {
            skeleton: adjoint_xy::Spans::new(dims, n_atom, m, 1),
            scratch: device.span(parts.0.max(phi.0).max(second.0)),
            chunk: device.span(lines.max(1) * line_len(f, dim, n)),
            phi: [m2, qm2, dim, act * act].map(|l| device.span(l)),
            product: [n * qm2, n * dim].map(|l| device.span(l)),
            kappa: device.span(m2),
            host: (parts.1.max(phi.1).max(second.1), lines.max(1) * n, phi.2),
        }
    }

    /// The skeleton's layout, the region's start on every GPU.
    #[must_use]
    pub fn skeleton(&self) -> &adjoint_xy::Spans {
        &self.skeleton
    }

    /// The host ends [`functional`] takes, doubles: the pinned one, the
    /// product's chunk's, and the heap work.
    #[must_use]
    pub fn host(&self) -> (usize, usize, usize) {
        self.host
    }

    /// The tenants on `lease`.
    #[must_use]
    pub fn carve<'a>(self, lease: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| lease.device(GPU0, span);
        Tenants {
            skeleton: self.skeleton.carve(lease),
            scratch: dev(self.scratch),
            chunk: dev(self.chunk),
            phi: self.phi.map(dev),
            product: self.product.map(dev),
            kappa: dev(self.kappa),
        }
    }
}

/// [`Spans`] carved.
pub struct Tenants<'a> {
    skeleton: adjoint_xy::Tenants<'a>,
    scratch: DeviceScratch<'a, f64>,
    chunk: DeviceScratch<'a, f64>,
    phi: [DeviceScratch<'a, f64>; 4],
    product: [DeviceScratch<'a, f64>; 2],
    kappa: DeviceScratch<'a, f64>,
}

/// N's parts and `multiplier_zc` (the module's) added onto `into`'s
/// `skeleton_second`, `rotation`, `product` and `multiplier_zc`, each
/// `(3 n_atom)³`; returns the product's raw asymmetry, which `raw` holds.
///
/// The build's arguments come first, as [`n_parts`] takes them. Then on
/// gpu0 the point `(h_MO, B_MO, c)`, the root unit, with its sigma and
/// strings; N's adjoint `(h̄, Λ, y)`; every coordinate's first-order
/// adjoint 𝔞^C `(h̄^C, Λ^C, ẏ^C)`; the tangents `(ḣ, Ḃ, ċ, κ, κ_nr)`, ċ
/// off the root, κ the total; and z^c,C, `n_mo²` a coordinate. `product`
/// writes one line's g″ as [`n_parts`]' closure does, handed the root's
/// sigma and the heap work, and `empty` is its reports under SC. The host
/// ends hold [`Spans::host`]'s.
///
/// # Errors
/// [`n_parts`]', [`phi_parts`]', [`skeleton_second`]'s and a zero's, each
/// part's accumulator holding what came before.
///
/// # Panics
/// [`n_parts`]', [`phi_parts`]' and [`skeleton_second`]'s.
#[debug_requires(
    eq!(zc.len(), stacks.0.len())
        && eq!(stacks.4.len(), stacks.0.len())
        && eq!(stacks.3.len(), stacks.0.len()),
    "z^c, κ and κ_nr a coordinate each, as ḣ"
)]
#[debug_requires(
    eq!(into.0.len(), into.1.len())
        && eq!(into.2.len(), into.1.len())
        && eq!(into.3.len(), into.1.len()),
    "the parts are one size"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "n_parts' arguments, then the root's tables, z^c and the ends, each once"
)]
#[expect(
    clippy::type_complexity,
    reason = "the stacks and the parts, spelled out once"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "four parts over one walk of the coordinates, whose tangents they share"
)]
pub fn functional<P, H, G>(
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
    (point, root): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    ),
    adjoint: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    first_order: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    stacks: (
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
    ),
    zc: Part<'_, f64>,
    (empty, mut product): (&[EmptyReport], P),
    (host, chunk_host, work): (&mut Option<H>, &mut Option<G>, &mut [f64]),
    pieces: Skeleton<'_>,
    raw: &mut [f64],
    into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) -> Result<f64>
where
    P: FnMut(
        &GpuResources,
        (&mut Sigma<'_>, &mut [f64]),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        &mut PartMut<'_, f64>,
    ) -> Status,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    G: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let m2 = f.n_mo() * f.n_mo();
    let n = stacks.0.len() / m2;
    let (sigma, strings) = root;
    let (skeleton, rotation, products, zc_into) = into;
    let Tenants {
        skeleton: build_tenants,
        scratch,
        chunk,
        phi,
        product: tangents_out,
        kappa,
    } = tenants;
    let asymmetry = n_parts(
        build_tenants,
        f,
        manager,
        eri,
        held,
        build,
        point,
        adjoint,
        first_order,
        (stacks.0, stacks.1, stacks.2, stacks.3),
        (
            empty,
            |gpu: &GpuResources, line, out: &mut PartMut<'_, f64>| {
                product(gpu, (&mut *sigma, &mut *work), line, out)
            },
        ),
        (&mut *host, &mut *scratch),
        (&mut *chunk, chunk_host),
        Skeleton {
            phi: &mut *pieces.phi,
            density: &mut *pieces.density,
            weight: &mut *pieces.weight,
            w: &mut *pieces.w,
        },
        raw,
        (skeleton, rotation, products),
    )?;

    // multiplier_zc, one C at a time: Φ's parts at z^c,C, then the
    // skeleton at the Φ adjoint they leave, with no κ.
    let (cs, fit, ao) = build;
    held.gpu(GPU0).stream().zero(&mut part_mut(kappa, 0, m2))?;
    let [h_bar, lambda, y, w_act] = phi;
    let (lambda_dot, y_dot) = {
        let [l, y] = tangents_out;
        (l, y)
    };
    let (ml, mb) = (h_bar.len(), lambda.len());
    #[expect(
        clippy::disallowed_macros,
        reason = "one coordinate's n² block on the host"
    )]
    let mut block = vec![0.0; n * n];
    for c in 0..n {
        let z = part(&zc, c * m2, m2);
        multiplier_z(
            c..c + 1,
            &mut block,
            |_, b| {
                phi_parts(
                    held.gpu(GPU0),
                    f,
                    (point.0, point.1),
                    (&mut *sigma, strings),
                    point.2,
                    z,
                    stacks,
                    (&mut *h_bar, &mut *lambda, &mut *y, &mut *w_act),
                    (&mut *lambda_dot, &mut *y_dot),
                    (&mut *host, &mut *work),
                    &mut *scratch,
                    b,
                )
            },
            &mut *zc_into,
        )?;
        let phi_adjoint = (part(&*h_bar, 0, ml), part(&*lambda, 0, mb));
        skeleton_second(
            build_tenants,
            f,
            manager,
            eri,
            held,
            cs,
            fit,
            ao,
            (point.0, point.1),
            phi_adjoint,
            c..c + 1,
            phi_adjoint,
            part(&*kappa, 0, m2),
            (&mut *host, &mut *scratch),
            Skeleton {
                phi: &mut *pieces.phi,
                density: &mut *pieces.density,
                weight: &mut *pieces.weight,
                w: &mut *pieces.w,
            },
            &mut *zc_into,
        )?;
    }
    Ok(asymmetry)
}
