//! Computes PC's Hessian-vector product of one state, SC's body with PC's walks and
//! each class's Schur lift.
//!
//! # PC
//!
//! [`pc_hessian_product`] is the same body with PC's walks in SC's places
//! (`docs/nevpt2_hessian.md`, "PC"), at the caller's floor `[hessian]
//! pc_floor`, with no partners (PC has no empty perturbers). The walk
//! backwards runs each class with a solve as `pc_adjoint`'s own walk with
//! its report on the caller's [`HeldPool`] (U, V, M, M_Δ and the rows
//! each a [`Pooled`] slab, [`pc_hessian_product_pool`]'s, back in the pool when
//! the call's end drops them), keeping its S, K and S₁ in one store held
//! across the call's directions: the first chunk's walk backwards fills
//! the store and keeps the base walks, and every later chunk's is the
//! fixed walk at them (`docs/nevpt2_hessian.md`, "PC"), so
//! every chunk reads one set of matrices; and Sijrs as SC's; along each
//! direction each class's second order is `pc_hvp`'s at that base walk
//! and its matrices, the kept
//! span's rotation in ([`Rotation::In`]: the derivative wherever the cut
//! drops a mode), and Sijrs's SC's. Then each class's Schur lift
//! ([`class_lift`]) along the direction's CI part u, the path c(t) =
//! cos(t |u|) c + sin(t |u|) u / |u|, whose RDMs' derivatives are the
//! builders' tangent's Γ(c, u) + Γ(u, c) and 2 Γ(u, u) − 2 |u|² Γ(c, c): ℓ
//! and t* in the direction's own units, per direction and class, reported
//! and not refused.

use std::cell::RefCell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::phi::phi_held;
#[cfg(doc)]
use super::phi::phi_tangent_scratch;
#[cfg(doc)]
use super::qd_pc::qd_pc_hessian_product;
#[cfg(doc)]
use super::qd_sc::qd_sc_hessian_product;
#[cfg(doc)]
use super::sc::sc_hessian_product_scratch;
use super::sc::{chunk, product_fixed, product_len, product_set, stacked};
use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::integrals::Counts;
use crate::nevpt2::adjoint::{Built, Functional, read};
use crate::nevpt2::pc_adjoint::{
    Held, HeldPool, Pooled, class_couplings_walk_pooled, matrices_len, transition_matrices_len,
};
use crate::nevpt2::pc_hvp::{Rotation, class_energy_hvp_at};
use crate::nevpt2::pc_lift::{Lift, class_lift, lift_scratch};
use crate::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_pool;
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy, EnergyInputs};
use crate::nevpt2::sc_adjoint::{EnergyBars, sc_effective_hamiltonian_adjoint_seeds_host};
use crate::nevpt2::{pc, pc_adjoint, pc_hvp, sc_hvp, zc};

/// What [`pc_hessian_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PcHessianProduct {
    /// PC's class energies at the point, as `pc_adjoint`'s
    /// `class_energies_adjoint` returns them at the floor.
    pub energies: pc::ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// Per direction, each class's Schur lift in [`Class::ALL`]'s order
    /// along the direction's CI part (the module's "PC"), ℓ and t* in the
    /// direction's own units; Sijrs's, with no metric, lifts nothing.
    pub lifts: Vec<[Lift; 8]>,
}

/// What Sijrs and a class whose path moves no null mode lift: nothing.
const NO_LIFT: Lift = Lift {
    null: 0,
    lift: 0.0,
    step: f64::INFINITY,
};

/// A ket's base walks' S, K and S₁ over `roots` roots held one class after
/// another, every class with a solve in [`Class::ALL`]'s order
/// ([`matrices_len`] each), each with its `roots − 1` bras' S^(J,I) and
/// S₁^(J,I) after it ([`transition_matrices_len`] each).
pub(in crate::nevpt2) fn store_len(counts: &Counts, roots: usize) -> usize {
    Class::ALL
        .iter()
        .filter(|&&c| c != Class::Sijrs)
        .map(|&c| {
            matrices_len(c, counts) + roots.saturating_sub(1) * transition_matrices_len(c, counts)
        })
        .sum()
}

/// The `(device, pinned)` doubles PC's walks take over `n_det`
/// determinants: the most of the walk backwards', each class's second
/// order (Sijrs's SC's) and the lift's (u's norm and Γ(u, u) held before
/// the more of a lift's and a transition RDM's tile of one determinant).
pub(in crate::nevpt2) fn pc_walks(
    counts: &Counts,
    n_det: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let n = counts.act;
    let rdms = n.pow(2) + n.pow(4) + n.pow(6);
    let (mut device, mut pinned) =
        pc_adjoint::class_energies_adjoint_scratch(counts, batch, lwork)?;
    for &class in &Class::ALL {
        let (d, p) = if class == Class::Sijrs {
            sc_hvp::hvp_scratch(class, counts, batch)?
        } else {
            let (ld, lp) = lift_scratch(class, counts, lwork)?;
            let (hd, hp) = pc_hvp::hvp_scratch(class, counts, batch, lwork)?;
            let lift = 1 + rdms + ld.max(rdm3_scratch_len(n, n_det, 1, Parity::None));
            (hd.max(lift), hp.max(lp))
        };
        device = device.max(d);
        pinned = pinned.max(p);
    }
    Ok((device, pinned))
}

/// The `(device, pinned)` doubles past [`pc_hessian_product`]'s held
/// head: the more of the adjoint's tangent's at PC's walks and Φ's
/// tangent's, `zc` being [`zc::adjoint_scratch`]'s at one root.
fn pc_product_work(
    f: &Functional,
    n_det: usize,
    (batch, lwork): (Batch, usize),
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let walks = pc_walks(&f.counts, n_det, batch, lwork)?;
    let (td, tp) = f.adjoint_tangent_scratch(n_det, walks)?;
    Ok((td.max(phi_held(f, n_det) + zc.0), tp.max(zc.1)))
}

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`pc_hessian_product`] takes at `f`'s shape over `count` directions,
/// the sigma `sigma` lays out and the walk's `batch`.
///
/// `lwork` is syevd's work at every order up to the largest basis (as
/// `pc_adjoint`'s `class_energies_adjoint_scratch` takes it). They are
/// [`sc_hessian_product_scratch`]'s held head with no partners, the base
/// walks' S, K and S₁ beside it (one store of them, every class with a
/// solve), and the more of [`Functional::adjoint_tangent_scratch`]'s at
/// PC's walks and [`phi_tangent_scratch`]'s. A smaller scratch is taken in
/// chunks of directions (the module's "Batched from the budget"), at least
/// one direction's. The caller adds one `i32` on the device and one
/// pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::{pc_hessian_product_scratch, phi_tangent_scratch};
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let one = pc_hessian_product_scratch(&f, &sigma, 1, (Batch::Width(0), 64)).unwrap();
/// let two = pc_hessian_product_scratch(&f, &sigma, 2, (Batch::Width(0), 64)).unwrap();
/// assert_eq!(two.0 - one.0, f.outputs_len() + 36);
/// assert_eq!(one.2, phi_tangent_scratch(&f, &sigma).2);
/// ```
///
/// # Errors
/// The walks' scratch's and [`Functional::adjoint_tangent_scratch`]'s.
pub fn pc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    count: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, 1, sigma);
    let (work, pinned) = pc_product_work(f, n_det, (batch, lwork), zc)?;
    Ok((
        product_fixed(f, n_det) + store_len(&f.counts, 1) + count * product_set(f, n_det) + work,
        pinned,
        zc.2,
    ))
}

/// Returns the slabs, in doubles, of the [`HeldPool`]
/// [`qd_sc_hessian_product`] lends its rows from over `counts` at `roots`.
///
/// They are its pair walks', [`sc_effective_hamiltonian_hvp_pool`]'s, then
/// one for the base adjoint's perturbers,
/// [`sc_effective_hamiltonian_adjoint_seeds_host`]'s at one seed, which
/// the walks take in turn. A step's `mem_budget` makes each through its
/// `Budget`; every call hands them back by its return.
///
/// ```
/// use fb_mrpt::nevpt2::hessian_product::qd_sc_hessian_product_pool;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_pool;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let walks = sc_effective_hamiltonian_hvp_pool(&counts, 2).count();
/// assert_eq!(qd_sc_hessian_product_pool(&counts, 2).count(), walks + 1);
/// // The adjoint's: (2 states (1 + 1) + 2) of the 66 perturbers' rows, and
/// // the largest class's 20 for its one seed.
/// assert_eq!(qd_sc_hessian_product_pool(&counts, 2).last(), Some(6 * 66 + 20));
/// ```
pub fn qd_sc_hessian_product_pool(counts: &Counts, roots: usize) -> impl Iterator<Item = usize> {
    sc_effective_hamiltonian_hvp_pool(counts, roots)
        .chain(std::iter::once(
            sc_effective_hamiltonian_adjoint_seeds_host(counts, roots, 1),
        ))
        .filter(|&len| len > 0)
}

/// Returns the slabs, in doubles, of the [`HeldPool`]
/// [`pc_hessian_product`] (`roots` 1) or [`qd_pc_hessian_product`]
/// (`roots` its roots) holds its base walks' reports on (the module's
/// "PC").
///
/// Over `counts` they are every root's every class with a solve four, U,
/// V, M and M_Δ, each that class's `d²` (U is `d × m` and M and M_Δ `m ×
/// m`, at `m ≤ d` kept modes), and its rows, y and ȳ `shares · tuples · d`
/// each, the bras' y and ȳ `(roots − 1) · tuples · d` each (none at one
/// root) and Δ `tuples`; then one for the rows a class's product carries
/// from one fixed walk to the next (`docs/nevpt2_hessian.md`, "What it
/// holds"), the largest class's `(shares + bras) · tuples · d + tuples` at
/// `roots − 1` bras, the classes' products running one at a time. A step's
/// `mem_budget` makes each through its `Budget`; every call hands them
/// back by its return, so one pool serves the calls in turn.
///
/// ```
/// use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_pool;
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// // Seven classes with a solve, per root four slabs and three of rows
/// // each (five with a bra), and the product's rows'.
/// assert_eq!(pc_hessian_product_pool(&counts, 1).count(), 7 * 7 + 1);
/// assert_eq!(pc_hessian_product_pool(&counts, 2).count(), 2 * 7 * 9 + 1);
/// // Sr's and Si's metrics are n_act³ on a side.
/// assert_eq!(pc_hessian_product_pool(&counts, 1).max(), Some(4usize.pow(6)));
/// // The rows': Srsi's two shares of its 50 tuples at d = 4, and Δ̇; with
/// // a bra, Srs's share and the bra's of its 25 at d = 16.
/// assert_eq!(pc_hessian_product_pool(&counts, 1).last(), Some(2 * 50 * 4 + 50));
/// assert_eq!(pc_hessian_product_pool(&counts, 2).last(), Some(2 * 25 * 16 + 25));
/// ```
pub fn pc_hessian_product_pool(counts: &Counts, roots: usize) -> impl Iterator<Item = usize> {
    let counts = *counts;
    let classes = Class::ALL.into_iter().filter(|&c| c != Class::Sijrs);
    let bras = roots.saturating_sub(1);
    let rows = classes
        .clone()
        .map(|c| pc_hvp::rows_len(c, &counts, bras, sizes(c, &counts).0))
        .max()
        .unwrap_or(0);
    (0..roots)
        .flat_map(move |_| {
            (classes.clone()).flat_map(move |c| {
                let (d, extent) = sizes(c, &counts);
                let count = tuples(c, &counts, extent);
                let (own, theirs) = (shares(c) * count * d, bras * count * d);
                std::iter::repeat_n(d * d, 4)
                    .chain([own, own, theirs, theirs, count])
                    .filter(|&len| len > 0)
            })
        })
        .chain(std::iter::once(rows))
}

/// [`pc_hessian_product`]'s name in its errors.
const PC_WHO: &str = "nevpt2::pc_hessian_product";

/// What PC's walks hold between the base walk and the directions': the
/// store of the base walks' matrices, each class's base walk, the first
/// chunk's energies and the solver's flag.
struct PcWalks<'s, I> {
    store: PartMut<'s, f64>,
    bases: Vec<Held<Pooled>>,
    energies: Option<pc::ClassEnergies>,
    info: PartMut<'s, i32>,
    host_info: &'s mut Option<I>,
}

/// Returns PC-NEVPT2's Hessian-vector product of E_corr + Φ in (h, B, c)
/// at the point `(h_mo, b_mo, vector)` and the fixed multipliers `z` (the
/// module's "PC").
///
/// It is for one root of weight 1, all-electron, the class walks PC's at
/// `batch` and the conditioning floor `floor` (`[hessian] pc_floor`),
/// `lwork` as [`pc_hessian_product_scratch`] takes it.
///
/// It is [`sc_hessian_product`] with PC's walks in SC's places and no
/// partners: `vector`, `sigma`, the directions and `product` are as there,
/// [`product_len`] doubles a direction field by field. It returns PC's
/// class energies, Φ and each direction's lifts. The host end and `work`
/// hold [`pc_hessian_product_scratch`]'s, `info` and `host_info` one
/// `i32` each, and `pool` [`pc_hessian_product_pool`]'s slabs at one
/// root, every one back in it by the return; the directions are taken in chunks of the most `scratch`
/// holds, all of them in one at [`pc_hessian_product_scratch`]'s over
/// every direction.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a scratch under one
/// direction's, an extent past the BLAS's 32-bit dispatch, or a `vector`
/// whose |c|² is more than 1e-10 from 1; then [`adjoint_tangent`]'s, the
/// walks' (a class the energy refuses, `InvalidConfig` for a `pool` with
/// no free slab to hold a field, a base walk kept under 1e-10 of its
/// metric's largest eigenvalue, `Numerical`), [`builders_tangent`]'s,
/// [`zc::adjoint`]'s, [`phi_tangent`]'s and [`source_tangent`]'s; a
/// `trans_rdm3`'s, a gemv's, a read's, a copy's or a permute's failure.
///
/// # Panics
/// [`adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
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
    reason = "sc_hessian_product's but the partners, with the floor and the solver's flag"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the sizes, then each chunk's walks backwards and their second order"
)]
#[track_caller]
pub fn pc_hessian_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    (batch, floor, lwork): (Batch, f64, usize),
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<PcHessianProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let count = directions.0.len() / m2;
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
    let (need, _) = pc_product_work(f, n_det, (batch, lwork), zc)?;
    let held = store_len(&f.counts, 1);
    let (fixed, per) = (product_fixed(f, n_det) + held, product_set(f, n_det));
    let width = (scratch.len().saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || scratch.len() < fixed + need {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {} one direction takes",
            scratch.len(),
            fixed + need + per
        )));
    }

    let (store, mut scratch) = split_at_mut(scratch, held);
    let walks = RefCell::new(PcWalks {
        store,
        bases: Vec::new(),
        energies: None,
        info: part_mut(info, 0, 1),
        host_info,
    });
    let (mut ht, mut rest) = split_at_mut(product, count * m2);
    let (mut lt, mut rest) = split_at_mut(&mut rest, count * bq);
    let (mut yt, mut rest) = split_at_mut(&mut rest, count * n_det);
    let (mut xt, mut at) = split_at_mut(&mut rest, count * m2);
    let sizes = (m2, bq, n_det);
    let none = (part(&h_mo, 0, 0), part(&h_mo, 0, 0), part(&h_mo, 0, 0));
    #[expect(clippy::disallowed_methods, reason = "a direction's lifts")]
    let mut lifts = Vec::with_capacity(count);
    let mut phi = None;
    let counts = f.counts;
    let mut k = 0;
    loop {
        let w = width.min(count - k);
        let (_, at_phi, got) = chunk(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, strings),
            (vector, z, PC_WHO),
            (stacked(&directions, (k, w), sizes), none),
            (
                &mut part_mut(&mut ht, k * m2, w * m2),
                &mut part_mut(&mut lt, k * bq, w * bq),
                &mut part_mut(&mut yt, k * n_det, w * n_det),
                &mut part_mut(&mut xt, k * m2, w * m2),
                &mut part_mut(&mut at, k * m2, w * m2),
            ),
            (&mut *host, &mut *work),
            &mut scratch,
            (
                |x: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 (lambda, frozen): (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut held = walks.borrow_mut();
                    let PcWalks {
                        store,
                        bases,
                        energies,
                        info,
                        host_info,
                    } = &mut *held;
                    let (blocks, inputs) = (x.blocks(), x.inputs());
                    // The first chunk's base walks fill the store; every
                    // later chunk's are the fixed walks at them.
                    let own = bases.is_empty();
                    #[expect(clippy::disallowed_methods, reason = "eight class energies")]
                    let mut classes = Vec::with_capacity(Class::ALL.len());
                    let mut at = 0;
                    for (c, &class) in Class::ALL.iter().enumerate() {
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
                            if own {
                                bases.push(Held::empty());
                            }
                            continue;
                        }
                        let len = matrices_len(class, &counts);
                        let (mut no_bras, mut scratch) = split_at_mut(scratch, 0);
                        let energy = if own {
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
                            bases.push(base);
                            energy
                        } else {
                            pc_adjoint::couplings_walk(
                                gpu,
                                class,
                                &counts,
                                &blocks,
                                (&inputs, 1.0),
                                &[],
                                (batch, floor),
                                (Some((&bases[c], Some(part(&*store, at, len)))), None),
                                bars,
                                &mut no_bras,
                                (&mut *lambda, frozen),
                                (None, false),
                                (host, host_info),
                                &mut scratch,
                                info,
                            )?
                            .0
                        };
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
                    energies.get_or_insert(pc::ClassEnergies { classes, total });
                    Ok(ClassEnergies { classes: sc, total })
                },
                |x: &Built<'_>,
                 dot: &Built<'_>,
                 _: Option<&Built<'_>>,
                 u: Part<'_, f64>,
                 bars: &mut EnergyBars<'_>,
                 (lambda, frozen): (&mut PartMut<'_, f64>, usize),
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut held = walks.borrow_mut();
                    let PcWalks {
                        store,
                        bases,
                        info,
                        host_info,
                        ..
                    } = &mut *held;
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
                    class_lifts(
                        gpu,
                        (&counts, strings),
                        (&inputs, direction.1, u),
                        (bases, floor),
                        (host, host_info),
                        scratch,
                        info,
                    )
                },
            ),
        )?;
        lifts.extend(got);
        phi.get_or_insert(at_phi);
        k += w;
        if k >= count {
            break;
        }
    }
    let energies = walks.into_inner().energies;
    match (energies, phi) {
        (Some(energies), Some(phi)) => Ok(PcHessianProduct {
            energies,
            phi,
            lifts,
        }),
        _ => Err(Error::config(format!("{PC_WHO}: no chunk ran"))),
    }
}

/// Every class's Schur lift along the path of the CI part `u` (u ⊥ c) of
/// one direction at the state `inputs` (the module's "PC"), whose RDMs'
/// first derivatives are the direction's tangent `dot`'s, Γ(c, u) +
/// Γ(u, c), and second 2 Γ(u, u) − 2 |u|² Γ(c, c), over each class's base
/// walk at `floor`. The scratch holds |u|² and Γ(u, u) before the lifts'.
#[track_caller]
pub(in crate::nevpt2) fn class_lifts<H, I>(
    gpu: &GpuResources,
    (counts, strings): (&Counts, (&DeviceStringSet, &DeviceStringSet)),
    (inputs, dot, u): (&EnergyInputs<'_>, &EnergyInputs<'_>, Part<'_, f64>),
    (bases, floor): (&[Held<Pooled>], f64),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut PartMut<'_, f64>,
    info: &mut PartMut<'_, i32>,
) -> Result<[Lift; 8]>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = counts.act;
    let n_det = u.len();
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let ni = i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "{PC_WHO}: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })?;
    let (mut norm, mut rest) = split_at_mut(scratch, 1);
    let (mut g1, mut rest) = split_at_mut(&mut rest, n.pow(2));
    let (mut g2, mut rest) = split_at_mut(&mut rest, n.pow(4));
    let (mut g3, mut work) = split_at_mut(&mut rest, n.pow(6));
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    gpu.gemv(OP_T, ni, 1, 1.0, &u, ni, &u, 0.0, &mut norm)?;
    let norm2 = read(gpu, host, &norm)?[0];
    trans_rdm3(
        gpu,
        strings,
        (&u, &u),
        (Parity::None, Parity::None),
        (&mut g1, &mut g2, &mut g3),
        &mut work,
    )?;
    for (base, g) in [
        (&inputs.dm1, &mut g1),
        (&inputs.dm2, &mut g2),
        (&inputs.dm3, &mut g3),
    ] {
        let whole = Block::whole(&[base.len()]);
        permute(gpu, -2.0 * norm2, (base, &whole), 2.0, (g, &whole))?;
    }
    let mut lifts = [NO_LIFT; 8];
    for ((&class, base), lift) in Class::ALL.iter().zip(bases).zip(&mut lifts) {
        if class == Class::Sijrs {
            continue;
        }
        *lift = class_lift(
            gpu,
            class,
            counts,
            inputs,
            (
                (dot.dm1, dot.dm2, dot.dm3),
                (
                    part(&g1, 0, g1.len()),
                    part(&g2, 0, g2.len()),
                    part(&g3, 0, g3.len()),
                ),
            ),
            (base, floor),
            (host, host_info),
            &mut work,
            info,
        )?;
    }
    Ok(lifts)
}
