//! A QD state's body (`docs/nevpt2_cubic.md`, "A QD state", "One root,
//! assembled"): [`qd_body`], term (i)'s Lagrangian L\[W\]'s parts past
//! k = 3 at one symmetric W, its two sides in one layout and the twelve
//! parts summed by [`accumulate`], the QD sibling of
//! [`one_root`](super::one_root::one_root).
//!
//! - [`casscf`]: E_ρ's places at ρ = diag W, the Z terms, the κ_oo rows,
//!   `multiplier_z`, ζ's Hessian shares at ζ^C and ζ's third share.
//! - [`functional`]: E^corr\[W\] + Φ^SA's parts and `multiplier_zc`.
//!
//! **One coordinate set**, as the one-root body's: every stack is a column
//! a coordinate in the caller's order, and the integral derivatives inside
//! the parts are over the nuclear Cartesians. L\[W\] is linear in W and
//! x^A blind to it, so one CP solve's stacks serve a call at every W.

pub mod casscf;
pub mod functional;

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Layout, Lease};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, Part, PartMut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

use super::accumulate;
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::sc_hvp::EmptyReport;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::df_cubic::K2Inputs;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::relaxed_hessian::RelaxedHessian;

/// [`qd_body`]'s tenants of the caller's step scratch: the skeleton's at
/// the region's start, which the caller reserves first, then past the
/// caller's layouts [`functional::Spans`] and past those
/// [`casscf::Spans`], so a lease carves each byte once.
pub struct Spans {
    functional: functional::Spans,
    casscf: casscf::Spans,
}

impl Spans {
    /// The layout for `n_atom` atoms of the manager of `dims` at `f`'s
    /// shape, the state average at `weights` over the roots' sigma `sigma`
    /// and strings `sets`, the product's chunk holding `lines` lines and
    /// the CASSCF walks taking runs of at most `most` atoms, laid past what
    /// `device` and `pinned` hold.
    ///
    /// # Errors
    /// [`casscf::Spans::new`]'s.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (f, sigma, sets): (&Functional, &SigmaSpans, &(StringSet, StringSet)),
        weights: &[f64],
        (lines, most): (usize, usize),
    ) -> Result<Spans> {
        let orbitals = (f.n_mo(), f.counts.core, f.counts.act);
        let functional = functional::Spans::new(
            device,
            (dims, n_atom),
            (f, sigma, weights.len()),
            3 * n_atom,
            lines,
        );
        let casscf = casscf::Spans::new(
            (device, pinned),
            (dims, n_atom),
            orbitals,
            sets,
            weights,
            most,
        )?;
        Ok(Spans { functional, casscf })
    }

    /// The skeleton's layout, the region's start on every GPU.
    #[must_use]
    pub fn skeleton(&self) -> &adjoint_xy::Spans {
        self.functional.skeleton()
    }

    /// [`functional::Spans::host`]'s host ends.
    #[must_use]
    pub fn host(&self) -> (usize, usize, usize) {
        self.functional.host()
    }

    /// The `(device, pinned)` bytes on gpu0, the layouts' tenants before
    /// these included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.casscf.bytes()
    }

    /// The `(device, pinned)` bytes on every other GPU, the larger of the
    /// skeleton's and the CASSCF side's.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        let (s, c) = (self.skeleton().others(), self.casscf.others());
        (s.0.max(c.0), s.1.max(c.1))
    }

    /// The tenants carved from `lease`, once for every W's call.
    ///
    /// # Panics
    /// [`casscf::Spans::carve`]'s.
    #[must_use]
    pub fn carve<'a>(self, lease: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            functional: self.functional.carve(lease),
            casscf: self.casscf.carve(lease),
        }
    }
}

/// [`Spans`] carved: [`functional::functional`]'s tenants and
/// [`casscf::casscf`]'s.
pub struct Tenants<'a> {
    /// The E^corr\[W\] + Φ^SA side's.
    pub functional: functional::Tenants<'a>,
    /// The CASSCF side's.
    pub casscf: casscf::Tenants<'a>,
}

/// Term (i)'s cubic at one symmetric W into `total`, symmetrized: the
/// twelve parts the sides compute added onto `parts`, the CASSCF side's
/// eight ([`casscf::casscf`]'s seven in its order, then
/// [`casscf::zeta_third`]'s) and then the functional side's
/// `skeleton_second`, `rotation`, `product` and `multiplier_zc`; and the
/// sum by [`accumulate`] of `k3`, the caller's k = 3 arrays (none where it
/// adds them itself), and those. Returns the product's raw asymmetry, the
/// sum's asymmetry and its sum rule, a sum over the atoms that vanishes
/// only with k = 3 in it.
///
/// The weights are fixed. The arguments are [`functional::functional`]'s
/// with no weight slot, its strings the CASSCF
/// side's too, then [`casscf::casscf`]'s past its tenants and strings: the
/// operator, `(average, roots, columns)`, `(w, z, zeta)`, W, the
/// Lagrangian's (Z, {z_r}, Θ) and its ζ as [`casscf::zeta_third`] takes
/// it, and the host stacks `(lambdas, zetas, kappa, shares, x_n)`. W is
/// the one `adjoint`, `first_order` and `product` were taken at.
///
/// # Errors
/// [`functional::functional`]'s, [`casscf::casscf`]'s and
/// [`casscf::zeta_third`]'s, each part holding what came before.
///
/// # Panics
/// [`functional::functional`]'s, [`casscf::casscf`]'s and
/// [`casscf::zeta_third`]'s.
#[debug_requires(
    k3.iter().all(|p| p.len() == total.len())
        && parts.iter().all(|p| p.len() == total.len()),
    "k = 3 and every part are total's size"
)]
#[debug_requires(
    eq!(average.0.point.weights, point.1.0),
    "the two sides are at one state average"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the two sides' arguments, each once, then k = 3 and the sums"
)]
#[allow(
    clippy::type_complexity,
    reason = "the sides' stacks, spelled out as they take them"
)]
#[track_caller]
pub fn qd_body<P, H, G>(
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
    point: (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (
            &[f64],
            (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        ),
    ),
    (adjoint, first_order, stacks, zc): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
        ),
        Part<'_, f64>,
    ),
    (empty, mut product): (&[EmptyReport], P),
    ends: (&mut Option<H>, &mut Option<G>, &mut [f64]),
    (pieces, raw): (Skeleton<'_>, &mut [f64]),
    relaxed: &mut RelaxedHessian<'_, '_>,
    average: (&K2Inputs<'_>, &[K2Inputs<'_>], &Columns<'_>),
    (w, z, zeta): (&[f64], &[f64], &[f64]),
    host: (&[f64], &[f64], (&[f64], &[f64]), &[f64], &[f64]),
    k3: &[&[f64]],
    parts: [&mut [f64]; 12],
    total: &mut [f64],
) -> Result<(f64, f64, f64)>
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
    let strings = point.1.1.1;
    let [
        e2,
        e1,
        e0,
        z_terms,
        koo,
        mz,
        zeta_hessian,
        zeta_third,
        skeleton_second,
        rotation,
        products,
        mzc,
    ] = parts;
    let asymmetry = functional::functional(
        &mut tenants.functional,
        f,
        manager,
        eri,
        held,
        build,
        point,
        adjoint,
        first_order,
        (stacks.0, stacks.1, stacks.2, stacks.3, stacks.4, None),
        zc,
        (
            empty,
            |gpu: &GpuResources,
             ends: (&mut Sigma<'_>, &mut [f64]),
             (h, b, c, _): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
             out: &mut PartMut<'_, f64>,
             _: &mut [f64]| product(gpu, ends, (h, b, c), out),
        ),
        ends,
        pieces,
        raw,
        (
            &mut *skeleton_second,
            &mut *rotation,
            &mut *products,
            &mut *mzc,
        ),
    )?;
    casscf::casscf(
        manager,
        eri.0,
        held,
        (&mut tenants.casscf, relaxed, strings),
        average,
        (w, z),
        host,
        [
            &mut *e2,
            &mut *e1,
            &mut *e0,
            &mut *z_terms,
            &mut *koo,
            &mut *mz,
            &mut *zeta_hessian,
        ],
    )?;
    casscf::zeta_third(
        manager,
        eri.0,
        held,
        (&mut tenants.casscf, strings),
        average.0,
        zeta,
        &mut *zeta_third,
    )?;
    let own: [&[f64]; 12] = [
        e2,
        e1,
        e0,
        z_terms,
        koo,
        mz,
        zeta_hessian,
        zeta_third,
        skeleton_second,
        rotation,
        products,
        mzc,
    ];
    let n = stacks.0.len() / (f.n_mo() * f.n_mo());
    #[allow(
        clippy::disallowed_methods,
        reason = "the parts' slices, a handful of pointers"
    )]
    let all: Vec<&[f64]> = k3.iter().copied().chain(own).collect();
    let (sum_asymmetry, sum_rule) = accumulate(&all, total, n);
    Ok((asymmetry, sum_asymmetry, sum_rule))
}
