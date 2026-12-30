//! Computes PC's second line tangent, [`pc_cubic_product`], over
//! [`pc_cubic_product_scratch`]'s scratch and [`pc_cubic_product_pool`]'s
//! slabs.
//!
//! # PC
//!
//! PC's is SC's walk for walk, as
//! [`pc_hessian_product`](crate::nevpt2::hessian_product::pc_hessian_product) is
//! [`sc_hessian_product`](crate::nevpt2::hessian_product::sc_hessian_product)'s:
//! the walk backwards at the caller's floor, each class with a solve
//! walked with its report on the pool and its S, K and S₁ kept; Ė by
//! [`class_energy_hvp_at`] over those base walks; and Ë by
//! [`pc_second::class_energy_second`] over them, the solve's second
//! tangent in SC's finish's place, both with the kept span's rotation
//! taken ([`Rotation::In`]). Sijrs, with no solve, is SC's throughout. The
//! passes, Φ's share, X and A and the sphere are SC's, the bars' Taylor
//! line being the class walks' alone. A class whose base walk is kept
//! below [`KEPT`](crate::nevpt2::pc_lift::KEPT) of its metric's largest eigenvalue
//! has no second derivative and is refused right after that walk, as
//! [`pc_second::class_energy_second`] would refuse it later. It reports,
//! as the Hessian's product reports a direction, each class's Schur lift
//! along the line's CI part u, and PC has no empty perturbers.

use std::cell::RefCell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::line::{At, line_product, line_scratch};
#[cfg(doc)]
use super::sc::sc_cubic_product_scratch;
use crate::class::{Batch, Class};
use crate::integrals::Counts;
use crate::nevpt2::adjoint::{Built, Functional};
use crate::nevpt2::hessian_product::{
    class_lifts, pc_hessian_product_pool, pc_walks, product_len, store_len,
};
use crate::nevpt2::pc_adjoint::{
    Held, HeldPool, Pooled, class_couplings_walk_pooled, matrices_len,
};
use crate::nevpt2::pc_hvp::{Rotation, class_energy_hvp_at};
use crate::nevpt2::pc_lift::{Lift, kept_refusal};
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy};
use crate::nevpt2::sc_adjoint::EnergyBars;
use crate::nevpt2::sc_second::{class_energy_second, second_scratch};
use crate::nevpt2::{pc, pc_adjoint, pc_second, sc_hvp};

/// What [`pc_cubic_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PcCubicProduct {
    /// PC's class energies at the point, as
    /// [`pc_hessian_product`](crate::nevpt2::hessian_product::pc_hessian_product)'s.
    pub energies: pc::ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// Each class's Schur lift in [`Class::ALL`]'s order along the line's CI
    /// part, as [`pc_hessian_product`](crate::nevpt2::hessian_product::pc_hessian_product)
    /// reports a direction's.
    pub lifts: [Lift; 8],
}

/// [`pc_cubic_product`]'s name in its errors.
const PC_WHO: &str = "nevpt2::pc_cubic_product";

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`pc_cubic_product`] takes at `f`'s shape over the sigma `sigma` lays
/// out.
///
/// The walks are at `batch` and `lwork` is syevd's work, as
/// [`pc_hessian_product_scratch`](crate::nevpt2::hessian_product::pc_hessian_product_scratch)
/// takes them. They are the base walks' S, K and S₁ (one store, every
/// class with a solve) before [`sc_cubic_product_scratch`]'s with PC's
/// walks in SC's places, Sijrs's second tangent [`second_scratch`]'s. The
/// caller adds one `i32` on the device and one pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::pc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = pc_cubic_product_scratch(&f, &sigma, (Batch::Width(0), 64)).unwrap();
/// let hessian = pc_hessian_product_scratch(&f, &sigma, 2, (Batch::Width(0), 64)).unwrap();
/// assert!(cubic.0 > hessian.0);
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's, [`Functional::adjoint_tangent_scratch`]'s,
/// [`Functional::tangent_scratch`]'s and [`Functional::adjoint_scratch`]'s.
pub fn pc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let walks = pc_walks(&f.counts, n_det, batch, lwork)?;
    let second = second_scratch(Class::Sijrs, &f.counts, batch)?;
    let (device, pinned, work) = line_scratch(f, sigma, walks, second)?;
    Ok((store_len(&f.counts, 1) + device, pinned, work))
}

/// Returns the slabs, in doubles, of the [`HeldPool`] [`pc_cubic_product`]
/// holds its base walks' reports on over `counts`.
///
/// They are [`pc_hessian_product_pool`]'s at one root, and a second of its
/// last, the rows a class's second tangent carries ([`pc_second`]'s "On
/// the device, and what it holds") two of. A step's `mem_budget` makes
/// each through its `Budget`; every call hands them back by its return.
///
/// ```
/// use fb_mrpt::nevpt2::cubic_product::pc_cubic_product_pool;
/// use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_pool;
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// let hessian: Vec<usize> = pc_hessian_product_pool(&counts, 1).collect();
/// let cubic: Vec<usize> = pc_cubic_product_pool(&counts).collect();
/// assert_eq!(cubic.len(), hessian.len() + 1);
/// assert_eq!(cubic[cubic.len() - 2..], [2 * 50 * 4 + 50; 2]);
/// ```
pub fn pc_cubic_product_pool(counts: &Counts) -> impl Iterator<Item = usize> {
    let rows = pc_hessian_product_pool(counts, 1).last();
    pc_hessian_product_pool(counts, 1).chain(rows)
}

/// Returns PC-NEVPT2's second line tangent of E_corr + Φ's adjoint, as
/// [`sc_cubic_product`]'s with PC's walks in SC's places (the module's
/// "PC").
///
/// It runs at the conditioning floor `floor` (`[hessian] pc_floor`):
/// `vector`, `sigma`, the line and `product` are as there. It returns PC's
/// class energies, Φ and the line's lifts. The host end and `work` hold
/// [`pc_cubic_product_scratch`]'s, and so does `scratch`; `info` and
/// `host_info` one `i32` each, and `pool` [`pc_cubic_product_pool`]'s
/// slabs, every one back in it by the return.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under the
/// base walks' store and its held head or an extent past the BLAS's 32-bit
/// dispatch, and before the adjoint runs for a `vector` whose |c|² is more
/// than 1e-10 from 1; `Numerical` for a class whose base walk is kept
/// below [`KEPT`](crate::nevpt2::pc_lift::KEPT) of its metric's largest
/// eigenvalue, before any walk past it; then [`sc_cubic_product`]'s, the
/// walks' in SC's (`InvalidConfig` for a `pool` with no free slab to hold
/// a field) and the lifts'.
///
/// # Panics
/// [`adjoint_tangent`]'s and [`class_energy_second`]'s; if the host end is
/// not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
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
    reason = "sc_cubic_product's, with the floor, the pool and the solver's flag"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the three walks' closures: the walk backwards, its second order and the bars' second tangent"
)]
#[expect(
    clippy::disallowed_methods,
    reason = "eight class energies and their base walks"
)]
#[track_caller]
pub fn pc_cubic_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    (batch, floor): (Batch, f64),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<PcCubicProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let counts = f.counts;
    let held = store_len(&counts, 1);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {held} the base walks' store holds",
            scratch.len()
        )));
    }
    let (store, mut rest) = split_at_mut(scratch, held);
    let walks = RefCell::new((
        store,
        Vec::<Held<Pooled>>::with_capacity(Class::ALL.len()),
        None::<pc::ClassEnergies>,
        part_mut(info, 0, 1),
        host_info,
    ));
    let (_, phi, lifts) = line_product(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (vector, z, PC_WHO),
        line,
        product,
        (host, work),
        &mut rest,
        (
            |x: &Built<'_>,
             bars: &mut EnergyBars<'_>,
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, energies, info, host_info) = &mut *held;
                let (blocks, inputs) = (x.blocks(), x.inputs());
                let mut classes = Vec::with_capacity(Class::ALL.len());
                let mut at = 0;
                for &class in &Class::ALL {
                    if class == Class::Sijrs {
                        classes.push(pc_adjoint::class_energy_adjoint(
                            gpu,
                            class,
                            &counts,
                            &blocks,
                            &inputs,
                            batch,
                            floor,
                            bars,
                            (&mut *lambda, frozen),
                            host,
                            host_info,
                            scratch,
                            info,
                        )?);
                        bases.push(Held::empty());
                        continue;
                    }
                    let len = matrices_len(class, &counts);
                    let (mut no_bras, mut scratch) = split_at_mut(scratch, 0);
                    let (energy, _, base) = class_couplings_walk_pooled(
                        gpu,
                        class,
                        &counts,
                        &blocks,
                        (&inputs, 1.0),
                        &[],
                        (batch, floor),
                        None::<(&Held, _)>,
                        bars,
                        &mut no_bras,
                        (&mut *lambda, frozen),
                        (Some(&mut part_mut(store, at, len)), pool),
                        (host, host_info),
                        &mut scratch,
                        info,
                    )?;
                    // A class kept too thin has no second derivative:
                    // refused before any walk past its own.
                    kept_refusal(class, &base, None).map_err(|e| e.with_context(PC_WHO))?;
                    bases.push(base);
                    at += len;
                    classes.push(energy);
                }
                let total = classes.iter().map(|c| c.energy).sum();
                let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                    .map_err(|_| Error::config(format!("{PC_WHO}: not eight classes")))?;
                let sc = classes.clone().map(|c| ClassEnergy {
                    norm: 0.0,
                    energy: c.energy,
                    amplitudes: Vec::new(),
                });
                *energies = Some(pc::ClassEnergies { classes, total });
                Ok(ClassEnergies { classes: sc, total })
            },
            |x: &Built<'_>,
             dot: &Built<'_>,
             u: Option<Part<'_, f64>>,
             bars: &mut EnergyBars<'_>,
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, _, info, host_info) = &mut *held;
                let (blocks, inputs) = (x.blocks(), x.inputs());
                let direction = (&dot.blocks(), &dot.inputs());
                let mut at = 0;
                for (&class, base) in Class::ALL.iter().zip(&*bases) {
                    if class == Class::Sijrs {
                        sc_hvp::class_energy_hvp(
                            gpu,
                            class,
                            &counts,
                            &blocks,
                            &inputs,
                            direction,
                            batch,
                            bars,
                            (&mut *lambda, frozen),
                            host,
                            scratch,
                        )?;
                        continue;
                    }
                    let len = matrices_len(class, &counts);
                    class_energy_hvp_at(
                        gpu,
                        class,
                        &counts,
                        &blocks,
                        &inputs,
                        direction,
                        (batch, floor, Rotation::In),
                        (base, part(&*store, at, len)),
                        bars,
                        (&mut *lambda, frozen),
                        (host, host_info),
                        scratch,
                        info,
                    )?;
                    at += len;
                }
                u.map(|u| {
                    class_lifts(
                        gpu,
                        (&counts, strings),
                        (&inputs, direction.1, u),
                        (bases, floor),
                        (host, host_info),
                        scratch,
                        info,
                    )
                })
                .transpose()
            },
            |(blocks, inputs): At<'_, '_>,
             line,
             bars: &mut EnergyBars<'_>,
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, _, info, host_info) = &mut *held;
                let mut at = 0;
                for (&class, base) in Class::ALL.iter().zip(&*bases) {
                    if class == Class::Sijrs {
                        class_energy_second(
                            gpu,
                            class,
                            &counts,
                            blocks,
                            inputs,
                            line,
                            batch,
                            bars,
                            (&mut *lambda, frozen),
                            host,
                            scratch,
                        )?;
                        continue;
                    }
                    let len = matrices_len(class, &counts);
                    pc_second::class_energy_second(
                        gpu,
                        class,
                        &counts,
                        blocks,
                        inputs,
                        line,
                        (batch, floor, Rotation::In),
                        (base, part(&*store, at, len)),
                        bars,
                        (&mut *lambda, frozen),
                        (host, host_info),
                        scratch,
                        info,
                    )?;
                    at += len;
                }
                Ok(())
            },
        ),
    )?;
    let (_, _, energies, _, _) = walks.into_inner();
    match (energies, lifts) {
        (Some(energies), Some(lifts)) => Ok(PcCubicProduct {
            energies,
            phi,
            lifts,
        }),
        _ => Err(Error::config(format!("{PC_WHO}: the line took no walk"))),
    }
}
