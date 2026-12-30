//! The one-root body (`docs/nevpt2_cubic.md`, "One root, assembled"):
//! [`one_root`], its two sides in one layout and the ten parts summed by
//! [`accumulate`].
//!
//! - [`casscf`]: the CASSCF parts, the κ_oo rows and `multiplier_z`.
//! - [`functional`]: N's parts and `multiplier_zc`.
//!
//! **One coordinate set.** The body hands the caller's stacks to every
//! part, each a column a coordinate in one order; under SC none may
//! populate a symmetry-empty perturber ("Where there is no cubic"). The
//! integral derivatives inside the parts are over the nuclear Cartesians,
//! so at a Cs point, whose coordinates are the unit Cartesians projected
//! into the plane, the total is the in-plane cubic once projected on
//! every index.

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

/// Holds [`one_root`]'s tenants of the caller's step scratch.
///
/// They are the skeleton's at the region's start, which the caller
/// reserves first, then past the caller's layouts [`functional::Spans`]
/// and past those [`casscf::Spans`], so a lease carves each byte once.
pub struct Spans {
    functional: functional::Spans,
    casscf: casscf::Spans,
}

impl Spans {
    /// The layout for `n_atom` atoms of the manager of `dims` at `f`'s
    /// shape, the root's sigma `sigma` and strings `sets`, the product's
    /// chunk holding `lines` lines and the CASSCF walks taking runs of at
    /// most `most` atoms, laid past what `device` and `pinned` hold.
    ///
    /// # Errors
    /// [`casscf::Spans::new`]'s.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (f, sigma, sets): (&Functional, &SigmaSpans, &(StringSet, StringSet)),
        (lines, most): (usize, usize),
    ) -> Result<Spans> {
        let orbitals = (f.n_mo(), f.counts.core, f.counts.act);
        let functional =
            functional::Spans::new(device, (dims, n_atom), (f, sigma), 3 * n_atom, lines);
        let casscf = casscf::Spans::new((device, pinned), (dims, n_atom), orbitals, sets, most)?;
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

    /// The tenants carved from `lease`, once for the body.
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

/// [`Spans`] carved.
pub struct Tenants<'a> {
    functional: functional::Tenants<'a>,
    casscf: casscf::Tenants<'a>,
}

/// Writes one root's cubic into `total`, symmetrized.
///
/// It is the eight parts the sides compute added onto `parts`, in
/// `cubic.json`'s `terms` order past k = 3 (`cas`, `z_terms`,
/// `skeleton_second`, `rotation`, `product`, `koo_rows`, `multiplier_z`,
/// `multiplier_zc`), and the sum by [`accumulate`] of k = 3's `(e3,
/// skeleton)` and those. Returns the product's raw asymmetry, the sum's
/// asymmetry and its sum rule.
///
/// The arguments are [`functional::functional`]'s, its `root` strings the
/// CASSCF side's too, then [`casscf::casscf`]'s past its tenants and
/// strings: the operator, `(input, columns)`, the Lagrangian's (Z, z) and
/// the host stacks `(lambdas, kappa, shares, x_n)`.
///
/// # Errors
/// [`functional::functional`]'s and [`casscf::casscf`]'s, each part
/// holding what came before.
///
/// # Panics
/// [`functional::functional`]'s and [`casscf::casscf`]'s.
#[debug_requires(
    eq!(k3.0.len(), total.len()) && eq!(k3.1.len(), total.len()),
    "k = 3 is total's size"
)]
#[debug_requires(
    parts.iter().all(|p| p.len() == total.len()),
    "every part is total's size"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the two sides' arguments, each once, then k = 3 and the sums"
)]
#[expect(
    clippy::type_complexity,
    reason = "the sides' stacks, spelled out as they take them"
)]
#[track_caller]
pub fn one_root<P, H, G>(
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
    product: (&[EmptyReport], P),
    ends: (&mut Option<H>, &mut Option<G>, &mut [f64]),
    (pieces, raw): (Skeleton<'_>, &mut [f64]),
    (relaxed, inputs, z): (
        &mut RelaxedHessian<'_, '_>,
        (&K2Inputs<'_>, &Columns<'_>),
        &[f64],
    ),
    host: (&[f64], (&[f64], &[f64]), &[f64], &[f64]),
    k3: (&[f64], &[f64]),
    parts: [&mut [f64]; 8],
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
    let strings = root.1;
    let [
        cas,
        z_terms,
        skeleton_second,
        rotation,
        products,
        koo,
        mz,
        mzc,
    ] = parts;
    let asymmetry = functional::functional(
        &mut tenants.functional,
        f,
        manager,
        eri,
        held,
        build,
        (point, root),
        adjoint,
        first_order,
        stacks,
        zc,
        product,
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
        inputs,
        z,
        host,
        [&mut *cas, &mut *z_terms, &mut *koo, &mut *mz],
    )?;
    let n = stacks.0.len() / (f.n_mo() * f.n_mo());
    let all: [&[f64]; 10] = [
        k3.0,
        k3.1,
        cas,
        z_terms,
        skeleton_second,
        rotation,
        products,
        koo,
        mz,
        mzc,
    ];
    let (sum_asymmetry, sum_rule) = accumulate(&all, total, n);
    Ok((asymmetry, sum_asymmetry, sum_rule))
}
