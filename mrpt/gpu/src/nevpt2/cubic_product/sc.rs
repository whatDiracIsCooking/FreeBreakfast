//! Computes SC's second line tangent, [`sc_cubic_product`], over
//! [`sc_cubic_product_scratch`]'s scratch.
//!
//! # On the sphere
//!
//! The product is the Rayleigh-normalized functional F(h, B, c) =
//! (E_corr + Φ)(h, B, c / |c|)'s, as [`sc_hessian_product`](crate::nevpt2::hessian_product::sc_hessian_product)'s, at the unit
//! `vector` along d = (ḣ, Ḃ, ċ) with ċ raw: the inputs run along the curve
//! (h + s ḣ, B + s Ḃ, ĉ(s)), ĉ = (c + s ċ) / |c + s ċ|, whose CI tangents at
//! 0 are u = ċ − α c and ĉ″ = −2 α u − |u|² c, α = c·ċ. So the raw
//! adjoint's second derivative along the curve is the line's above along
//! e = (ḣ, Ḃ, u) plus the raw first tangent along (0, 0, ĉ″), which
//! [`adjoint_tangent`] and [`phi_tangent`] take beside e's. h̄, Λ and the
//! source term are of degree 0 in c and read the curve's; F's c-gradient
//! P(ĉ) y(ĉ) / |c + s ċ| at second order is
//!
//! ```text
//! Ÿ = ỹ″ − 2 α ẏ + (2 α² − |u|²) y + k_u u + k_c c
//! k_u = 4 α (c·y) − 2 (u·y) − 2 (c·ẏ)
//! k_c = (3 |u|² − 2 α²) (c·y) + 4 α (u·y) + 2 α (c·ẏ) − 2 (u·ẏ) − c·ỹ″
//! ```
//!
//! y, ẏ and ỹ″ the raw y^corr + y^c and its first and second derivatives
//! along the curve, the Hessian's sphere terms one order up.
//!
//! # Empty perturbers
//!
//! A cubic has no ray's limit: a coordinate that populates an empty
//! perturber is refused by its caller (`docs/nevpt2_cubic.md`, "Where there
//! is no cubic"). The product reports, as the Hessian's does, the walk's
//! [`EmptyReport`] along the line (each empty perturber's population, the
//! scale and each kept perturber's ρ_t) and each class's empty perturbers'
//! N̈ along it.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part};

use super::line::{At, Inputs, LineWalks, Room, line_product, line_scratch};
use crate::class::{Batch, Class};
use crate::functional::Functional;
use crate::integrals::Counts;
use crate::nevpt2::adjoint::Built;
#[cfg(doc)]
use crate::nevpt2::adjoint::sc_adjoint;
use crate::nevpt2::hessian_product::product_len;
#[cfg(doc)]
use crate::nevpt2::hessian_product::{adjoint_tangent, phi_tangent};
use crate::nevpt2::sc::ClassEnergies;
use crate::nevpt2::sc_adjoint::{class_energies_adjoint, class_energies_adjoint_scratch};
use crate::nevpt2::sc_hvp::{
    EmptyReport, class_energies_hvp_partnered, class_energies_hvp_scratch,
};
use crate::nevpt2::sc_second::{class_energy_second, second_scratch};
#[cfg(doc)]
use crate::nevpt2::tangent::builders_tangent;
#[cfg(doc)]
use crate::zc;

/// [`sc_cubic_product`]'s name in its errors.
const WHO: &str = "nevpt2::sc_cubic_product";

/// What [`sc_cubic_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScCubicProduct {
    /// SC's class energies at the point, as `sc_energy`'s.
    pub energies: ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// The walk's report of its empty perturbers along the line.
    pub report: EmptyReport,
    /// Per class in [`Class::ALL`]'s order, each empty perturber's index in
    /// the amplitudes' order with its N̈ along the line.
    pub empty: [Vec<(usize, f64)>; 8],
}

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`sc_cubic_product`] takes at `f`'s shape over the sigma `sigma` lays
/// out, the walks at `batch`.
///
/// They are the held head beside the most of [`adjoint_tangent`]'s at SC's
/// walks, [`builders_tangent`]'s, every class's [`second_scratch`],
/// [`sc_adjoint`]'s, [`zc::adjoint`]'s and [`phi_tangent`]'s, which take
/// the rest in turn; the host end the most of theirs, and the host work
/// [`zc::adjoint`]'s.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::sc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::sc_hessian_product_scratch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = sc_cubic_product_scratch(&f, &sigma, Batch::Width(0)).unwrap();
/// let hessian = sc_hessian_product_scratch(&f, &sigma, 2, Batch::Width(0)).unwrap();
/// assert!(cubic.0 > hessian.0);
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's, [`Functional::adjoint_tangent_scratch`]'s,
/// [`Functional::tangent_scratch`]'s and [`Functional::adjoint_scratch`]'s.
pub fn sc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let (ad, ap) = class_energies_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = class_energies_hvp_scratch(&f.counts, batch)?;
    let second = Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = second_scratch(class, &f.counts, batch)?;
        Ok::<_, Error>((d.max(cd), p.max(cp)))
    })?;
    line_scratch(f, sigma, ad.max(hd), ap.max(hp), second.0, second.1)
}

/// Returns SC-NEVPT2's second line tangent of E_corr + Φ's adjoint in (h,
/// B, c) at the point `(h_mo, b_mo, vector)` and the fixed multipliers `z`
/// along one `line`.
///
/// The line is (ḣ, Ḃ, ċ), ċ raw (the module's "On the sphere"), one root
/// of weight 1, all-electron, the class walks SC's at `batch`. It is the
/// second derivative at 0 of
/// [`sc_hessian_product`](crate::nevpt2::hessian_product::sc_hessian_product)'s
/// adjoint and source term at the inputs moved by s along the line, and so
/// of its product along the line at them.
///
/// `vector` is the unit root over `strings` in the sigma's full layout,
/// `sigma` the caller's over the same strings (its integrals are left
/// [`zc::adjoint`]'s), and the line laid out as
/// [`sc_hessian_product`](crate::nevpt2::hessian_product::sc_hessian_product)
/// lays a direction out. The product goes into `product`, [`product_len`]
/// doubles laid out as one direction's of that product: ḧ̄, Λ̈, Ÿ, Ẍ and
/// Ä. It returns the class
/// energies, Φ, the walk's report along the line and each class's empty
/// perturbers (the module's "Empty perturbers"). The host end and `work`
/// hold [`sc_cubic_product_scratch`]'s, and so does `scratch`.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under its
/// held head or an extent past the BLAS's 32-bit dispatch, and before the
/// adjoint runs for a `vector` whose |c|² is more than 1e-10 from 1; then
/// [`adjoint_tangent`]'s, the walks', [`zc::adjoint`]'s, [`phi_tangent`]'s,
/// [`builders_tangent`]'s, [`builders_second`]'s, [`class_energy_second`]'s,
/// [`sc_adjoint`]'s and [`source_tangent`]'s; a gemv's, a read's, a copy's,
/// a zero's or a permute's failure.
///
/// # Panics
/// [`adjoint_tangent`]'s and [`class_energy_second`]'s; if the host end is
/// not home: an earlier read failed and took it.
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
    eq!(line.0.len(), h_mo.len()) && eq!(line.1.len(), b_mo.len()) && eq!(line.2.len(), vector.len()),
    "ḣ, Ḃ and ċ are h's, B's and the vector's lengths"
)]
#[debug_requires(
    eq!(product.len(), product_len(f, vector.len())),
    "product is one direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the class's empty perturbers, a row each"
)]
#[track_caller]
pub fn sc_cubic_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    batch: Batch,
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ScCubicProduct> {
    let mut walks = ScLineWalks {
        gpu,
        counts: f.counts,
        batch,
        empty: std::array::from_fn(|_| vec![]),
    };
    let (h_dot, b_dot, c_dot) = line;
    let inputs = Inputs {
        gpu,
        f,
        h_mo,
        b_mo,
        strings,
        vector,
        z,
        h_dot,
        b_dot,
        c_dot,
        who: WHO,
    };
    let (energies, phi, report) =
        line_product(inputs, sigma, product, host, work, scratch, &mut walks)?;
    Ok(ScCubicProduct {
        energies,
        phi,
        report,
        empty: walks.empty,
    })
}

/// What SC's walks read, and each class's empty perturbers' N̈ along the
/// line, kept from the bars' second tangent.
struct ScLineWalks<'r> {
    gpu: &'r GpuResources,
    counts: Counts,
    batch: Batch,
    empty: [Vec<(usize, f64)>; 8],
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> LineWalks<H> for ScLineWalks<'_> {
    type Report = EmptyReport;

    /// Every class's walk backwards at the value `x`.
    #[track_caller]
    fn walk_back(
        &mut self,
        x: &Built<'_>,
        room: &mut Room<'_, '_, '_, '_, H>,
    ) -> Result<ClassEnergies> {
        class_energies_adjoint(
            self.gpu,
            &self.counts,
            &x.blocks(),
            &x.inputs(),
            self.batch,
            room.bars,
            (&mut *room.lambda, room.frozen),
            room.host,
            room.scratch,
        )
    }

    /// Every class's second order along `dot`, with no partner; it returns
    /// the walk's report of its empty perturbers.
    #[track_caller]
    fn second_order(
        &mut self,
        x: &Built<'_>,
        dot: &Built<'_>,
        _: Option<Part<'_, f64>>,
        room: &mut Room<'_, '_, '_, '_, H>,
    ) -> Result<EmptyReport> {
        class_energies_hvp_partnered(
            self.gpu,
            &self.counts,
            &x.blocks(),
            &x.inputs(),
            (&dot.blocks(), &dot.inputs()),
            &[],
            self.batch,
            room.bars,
            (&mut *room.lambda, room.frozen),
            room.host,
            room.scratch,
        )
        .map(|(_, report)| report)
    }

    /// Every class's bars' second tangent at the value `at` along `first`
    /// and `second`, its empty perturbers' N̈ kept.
    #[track_caller]
    fn bars_second(
        &mut self,
        at: At<'_, '_>,
        first: At<'_, '_>,
        second: At<'_, '_>,
        room: &mut Room<'_, '_, '_, '_, H>,
    ) -> Status {
        let ((blocks, inputs), line) = (at, (first, second));
        for (k, &class) in Class::ALL.iter().enumerate() {
            let (_, got) = class_energy_second(
                self.gpu,
                class,
                &self.counts,
                blocks,
                inputs,
                line,
                self.batch,
                room.bars,
                (&mut *room.lambda, room.frozen),
                room.host,
                room.scratch,
            )?;
            self.empty[k] = got;
        }
        Ok(())
    }
}
