//! Computes PC-QD's Hessian-vector product, SC-QD's with PC's pair walks in SC's places.
//!
//! # PC-QD
//!
//! [`qd_pc_hessian_product`] is [`qd_sc_hessian_product`] with PC's pair
//! walks in SC's places (`docs/nevpt2_hessian.md`, "PC"), every pair at
//! the caller's floor. The walk backwards runs each ket's classes with a
//! solve as `pc_adjoint`'s `class_couplings_walk`, its bras beside it, its
//! report on the caller's [`HeldPool`] (every ket's,
//! [`pc_hessian_product_pool`]'s at the roots) and its S, K and S₁ kept in
//! one store of every ket's, the first chunk's, every later chunk's walk
//! backwards each ket's fixed walk at them, and
//! Sijrs SC's at tr W; along each direction, first the Schur lift on every
//! model state (`qd_hvp`'s `pc_effective_hamiltonian_lifts`), a block
//! [`PcQdLifts::refused`] along the direction and its partner refused
//! `Numerical`, then `qd_hvp`'s `pc_effective_hamiltonian_hvp` over those
//! base walks. The partners serve the refusal alone: PC has no empty
//! perturbers, so no walk reads them, and they carry no weight slot, as
//! SC-QD's. At one root the lifts are the same call's, along u = ċ − (c·ċ) c
//! per |u|², with no bra to overlap or refuse a block with.

use std::cell::RefCell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

#[cfg(doc)]
use super::pc::pc_hessian_product_pool;
use super::pc::store_len;
use super::phi::phi_held;
#[cfg(doc)]
use super::qd_body::qd_adjoint_tangent;
use super::qd_body::qd_adjoint_tangent_scratch;
use super::qd_chunk::{QdAlong, QdDirections, QdProduct, QdRoom, QdSets, qd_chunk};
#[cfg(doc)]
use super::qd_sc::QdScHessianProduct;
#[cfg(doc)]
use super::qd_sc::qd_sc_hessian_product;
#[cfg(doc)]
use super::qd_sc::qd_sc_hessian_product_scratch;
use super::qd_sc::{qd_product_fixed, qd_product_set};
use super::sc::{Directions, Ends, Lens, Point, Sets, Walks, product_len};
use crate::class::{Batch, Class};
use crate::functional::Functional;
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint;
use crate::nevpt2::pc_adjoint::{
    Held, HeldPool, Pooled, class_couplings_walk_pooled, matrices_len,
    pc_effective_hamiltonian_adjoint_scratch, transition_matrices_len,
};
use crate::nevpt2::pc_hvp::host_end;
use crate::nevpt2::pc_lift::LIFT_OVERLAP;
#[cfg(doc)]
use crate::nevpt2::qd_adjoint::qd_adjoint;
use crate::nevpt2::qd_adjoint::{Handoff, QdAdjoint, QdBuilt};
use crate::nevpt2::qd_hvp::{
    PcQdLifts, pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
    pc_effective_hamiltonian_lifts, pc_effective_hamiltonian_lifts_scratch,
};
use crate::nevpt2::sc_adjoint::{Seed, joined, reverse as sc_reverse, transition_len};
use crate::{class_solve, zc};

/// What [`qd_pc_hessian_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdPcHessianProduct {
    /// [`qd_adjoint()`]'s at the point: PC's pair walk's n² elements at the
    /// floor, ε_SA, γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<class_solve::ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// Per direction, the Schur lifts on every model state: per ket and
    /// class its lift and t* in the direction's own units, and its null
    /// modes' overlap with each bra ([`PcQdLifts`]).
    pub lifts: Vec<PcQdLifts>,
    /// ṗ_r of direction k at `k n + r`, as [`QdScHessianProduct::p_dot`].
    pub p_dot: Vec<f64>,
}

/// [`qd_pc_hessian_product`]'s name in its errors.
const QD_PC_WHO: &str = "nevpt2::qd_pc_hessian_product";

/// The `(device, pinned)` doubles past the PC-QD product's held head: the
/// more of [`qd_adjoint_tangent`]'s at PC's pair walks (the walk
/// backwards', its second order's and the lifts') and Φ^SA's tangent's,
/// `zc` being [`zc::adjoint_scratch`]'s at the roots; pinned, under
/// [`Batch::Budget`], [`host_end`]'s at least.
fn qd_pc_product_work(
    f: &Functional,
    roots: usize,
    n_det: usize,
    (batch, lwork): (Batch, usize),
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let c = &f.counts;
    let (ad, ap) = pc_effective_hamiltonian_adjoint_scratch(c, roots, batch, lwork)?;
    let (hd, hp) = pc_effective_hamiltonian_hvp_scratch(c, roots, batch, lwork)?;
    let (ld, lp) = pc_effective_hamiltonian_lifts_scratch(c, n_det, roots, lwork)?;
    let stage = |walks| qd_adjoint_tangent_scratch(f, roots, n_det, walks);
    let (td, tp) = stage((ad.max(hd).max(ld), ap.max(hp).max(lp)))?;
    let (work, pinned) = (td.max(phi_held(f, roots * n_det) + zc.0), tp.max(zc.1));
    let end = host_end(
        c,
        batch,
        work,
        |device| Ok(stage((device, 0))?.0),
        |batch| pc_effective_hamiltonian_hvp_scratch(c, roots, batch, lwork),
    )?;
    Ok((work, pinned.max(end)))
}

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`qd_pc_hessian_product`] takes at `f`'s shape over `roots` roots,
/// `count` sets, the sigma `sigma` lays out and the walk's `batch`.
///
/// `lwork` is syevd's work at every order up to the largest basis: a
/// direction one set and a partnered one two, as
/// [`qd_sc_hessian_product_scratch`]'s; the held head that one's, every
/// root's base walks' S, K and S₁ and its bras' transition metrics beside
/// it (one store of them, ket after ket), and the more of
/// [`qd_adjoint_tangent_scratch`]'s at PC's pair walks and lifts and
/// Φ^SA's. The caller adds one `i32` on the device and one pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::{pc_hessian_product_scratch, qd_pc_hessian_product_scratch};
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let two = qd_pc_hessian_product_scratch(&f, &sigma, 2, 1, (Batch::Width(0), 64)).unwrap();
/// let more = qd_pc_hessian_product_scratch(&f, &sigma, 2, 3, (Batch::Width(0), 64)).unwrap();
/// let one = pc_hessian_product_scratch(&f, &sigma, 1, (Batch::Width(0), 64)).unwrap();
/// // Two roots hold two kets' base walks and every ordered pair's bars.
/// assert!(two.0 > one.0 + 2 * 4usize.pow(6));
/// assert!(more.0 > two.0);
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_adjoint_tangent_scratch`]'s.
pub fn qd_pc_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    count: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, roots, sigma);
    let (work, pinned) = qd_pc_product_work(f, roots, n_det, (batch, lwork), zc)?;
    Ok((
        qd_product_fixed(f, roots, n_det)
            + roots * store_len(&f.counts, roots)
            + count * qd_product_set(f, roots, n_det)
            + work,
        pinned,
        zc.2,
    ))
}

/// What PC-QD's walks read, and hold between the walk backwards and the
/// directions': the store of every ket's base walks' matrices, ket after
/// ket and class after class, the base walks, per ket and class, and the
/// solver's flag.
struct PcQdWalks<'r, 's, I> {
    gpu: &'r GpuResources,
    counts: Counts,
    strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    /// The roots, stacked.
    vectors: Part<'r, f64>,
    /// H̄ = W.
    w: &'r [f64],
    batch: Batch,
    floor: f64,
    pool: &'r HeldPool,
    /// Every direction's raw ċ, and every partner's or none.
    raw: Part<'r, f64>,
    partners: Part<'r, f64>,
    /// The direction the next second walk runs along, of all of them.
    next: usize,
    store: PartMut<'s, f64>,
    bases: Vec<Held<Pooled>>,
    info: PartMut<'s, i32>,
    host_info: &'s mut Option<I>,
}

impl<I: HostSliceMut<i32> + DerefMut<Target = [i32]>> PcQdWalks<'_, '_, I> {
    /// PC's pair walk backwards at the value `qd`: the first chunk's base
    /// walks fill the store, every later chunk's are the fixed walks at
    /// them. It returns the n² elements.
    fn back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        qd: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<Vec<class_solve::ClassEnergies>> {
        let (elements, walked) = pc_qd_walk_back(
            self.gpu,
            &self.counts,
            qd,
            (self.w, self.batch, self.floor),
            room.bars,
            room.lambda,
            room.transition,
            (room.host, &mut *self.host_info, self.pool),
            (&self.bases, &mut self.store, room.scratch, &mut self.info),
        )?;
        if self.bases.is_empty() {
            self.bases = walked;
        }
        Ok(elements)
    }

    /// The Schur lift on every model state, then PC's pair walk's second
    /// order over the base walks, along the next direction; returns the
    /// direction's lifts.
    ///
    /// # Errors
    /// `Numerical` for a block the lifts refuse along the direction and
    /// its partner (itself without one); the lifts' and the walk's.
    fn second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        along: &QdAlong<'_, '_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<PcQdLifts> {
        let QdRoom {
            bars,
            lambda: (lambda, frozen),
            transition,
            host,
            scratch,
        } = room;
        let at = self.next;
        self.next += 1;
        let (raw, partners, ny) = (self.raw, self.partners, self.vectors.len());
        let pairs = along.x.pairs();
        // The Schur lift on every model state, before the walk: along the
        // direction and its partner (itself without one).
        let direction = part(&raw, at * ny, ny);
        let own = self.lifts(&pairs, &along.dot.pairs(), direction, host, scratch)?;
        let other = match along.partner {
            Some(p) => {
                let partner = part(&partners, at * ny, ny);
                Some(self.lifts(&pairs, &p.pairs(), partner, host, scratch)?)
            }
            None => None,
        };
        lift_refusal(at, &own, other.as_ref())?;
        let len = self.store.len();
        pc_effective_hamiltonian_hvp(
            self.gpu,
            &self.counts,
            &along.x.blocks(),
            &pairs,
            self.w,
            (self.batch, self.floor),
            (&self.bases, part(&self.store, 0, len)),
            &[(&along.dot.blocks(), &along.dot.pairs()[..])],
            bars,
            (std::slice::from_mut(lambda), frozen),
            |_, j, i, got| transition(j, i, got),
            (&mut *host, &mut *self.host_info),
            (&mut *scratch, &mut self.info),
        )?;
        Ok(own)
    }

    /// The Schur lift on every model state at `pairs` along the direction
    /// whose tangent's pairs are `entries` and raw ċ `raw`.
    fn lifts<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        pairs: &[EnergyInputs<'_>],
        entries: &[EnergyInputs<'_>],
        raw: Part<'_, f64>,
        host: &mut Option<H>,
        scratch: &mut PartMut<'_, f64>,
    ) -> Result<PcQdLifts> {
        pc_effective_hamiltonian_lifts(
            self.gpu,
            (&self.counts, self.strings),
            pairs,
            (&self.bases, self.floor),
            self.vectors,
            &[(entries, raw)],
            (&mut *host, &mut *self.host_info),
            (&mut *scratch, &mut self.info),
        )?
        .pop()
        .ok_or_else(|| Error::config(format!("{QD_PC_WHO}: the lifts gave no direction")))
    }
}

/// Refuses direction `at` where its lifts `own` and its partner's `other`
/// (its own without one) refuse a block, naming every block.
fn lift_refusal(at: usize, own: &PcQdLifts, other: Option<&PcQdLifts>) -> Status {
    let blocks = own.refused(other.unwrap_or(own));
    if blocks.is_empty() {
        return Ok(());
    }
    let named: Vec<String> = blocks
        .iter()
        .map(|b| {
            format!(
                "the coupling ({}, {})'s {:?}, ket {}'s null modes lifting with t* {:.3e} along \
                 the direction and {:.3e} along its partner",
                b.bra, b.ket, b.class, b.ket, b.steps[0], b.steps[1]
            )
        })
        .collect();
    Err(Error::numerical(format!(
        "{QD_PC_WHO}: direction {at} has no Hessian on {} block(s), each ket's null modes past \
         {LIFT_OVERLAP} units of first-order overlap with the bra along both (Eq. qd-pcfail): {}",
        blocks.len(),
        named.join("; ")
    )))
}

/// The directions one chunk of [`qd_pc_hessian_product`] takes in `room`
/// doubles of scratch at the point `at`, the store ahead of them, `per`
/// one direction's doubles of each field.
///
/// # Errors
/// `InvalidConfig` for partners neither none nor one a direction, or a
/// room under one direction's; the walks' scratch's.
fn qd_pc_width(
    at: &Point<'_>,
    sigma: &Sigma<'_>,
    batch: Batch,
    lwork: usize,
    sets: &Sets<'_>,
    per: Lens,
    room: usize,
) -> Result<usize> {
    let (f, n) = (at.f, at.weights.len());
    let (directions, partners) = (&sets.directions, &sets.partners);
    let n_det = per.c / n.max(1);
    let count = directions.h.len() / per.h;
    let partnered = !(partners.h.is_empty() && partners.b.is_empty() && partners.c.is_empty());
    if partnered && partners.lens() != directions.lens() {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: the partners are none or one a direction: {} doubles of ḣ, {} of Ḃ and \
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
    let (need, _) = qd_pc_product_work(f, n, n_det, (batch, lwork), zc)?;
    let (fixed, set) = (
        qd_product_fixed(f, n, n_det) + n * store_len(&f.counts, n),
        (1 + usize::from(partnered)) * qd_product_set(f, n, n_det),
    );
    let width = (room.saturating_sub(fixed + need) / set).min(count);
    if (count > 0 && width == 0) || room < fixed + need {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: the scratch is {room} doubles, under the {} one direction takes",
            fixed + need + set
        )));
    }
    Ok(width)
}

/// PC-QD's couplings backwards at H̄ = `w` over `qd`'s pairs at `floor`
/// onto `bars`, Λ and, through `transition`, each ordered pair's
/// transition bars, as `pc_adjoint`'s `pc_effective_hamiltonian_adjoint`
/// runs it, but each ket's classes with a solve through
/// `class_couplings_walk` with its report on `pool` and its S, K and S₁
/// and its bras' S^(J,I) and S₁^(J,I) kept in `store`, ket after ket: it
/// returns the n² elements and the base
/// walks, per ket and class (Sijrs's empty), as
/// [`pc_effective_hamiltonian_hvp`] takes them. With `held` an earlier
/// call's base walks (not empty), each ket's class is instead the fixed
/// walk at that held set and `store`'s matrices, and no base walk is
/// returned: every chunk of directions reads one set of matrices
/// (`docs/nevpt2_hessian.md`, "PC"). Sijrs is SC's at tr W.
#[expect(
    clippy::too_many_arguments,
    reason = "the QD walk's, the floor, the held walks and store, and PC's ends"
)]
#[expect(
    clippy::type_complexity,
    reason = "the held walks beside the store, the scratch and the flag they read"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the n² elements of eight classes, the forward's answer"
)]
#[track_caller]
pub(in crate::nevpt2) fn pc_qd_walk_back<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    qd: &QdBuilt<'_>,
    (w, batch, floor): (&[f64], Batch, f64),
    bars: &mut [EnergyBars<'_>],
    (lambda, frozen): (&mut PartMut<'_, f64>, usize),
    transition: &mut Handoff<'_>,
    (host, host_info, pool): (&mut Option<H>, &mut Option<I>, &HeldPool),
    (held, store, scratch, info): (
        &[Held<Pooled>],
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, i32>,
    ),
) -> Result<(Vec<class_solve::ClassEnergies>, Vec<Held<Pooled>>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (blocks, pairs) = (qd.blocks(), qd.pairs());
    let n = bars.len();
    if n == 0 || pairs.len() != n * n || w.len() != n * n {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: {n} bar sets take {} pairs and a W of as many; given {} and {}",
            n * n,
            pairs.len(),
            w.len()
        )));
    }
    let (pair_bars, work) = split_at_mut(scratch, (n - 1) * transition_len(counts.act));
    if !held.is_empty() && held.len() != n * Class::ALL.len() {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: {} held walks for {n} kets of {} classes",
            held.len(),
            Class::ALL.len()
        )));
    }
    let (first, rest) = bars.split_at_mut(1);
    let shared = &mut first[0];
    let mut kets = KetsBack {
        gpu,
        counts,
        blocks: &blocks,
        pairs: &pairs,
        n,
        w,
        batch,
        floor,
        held,
        pool,
        lambda,
        frozen,
        transition,
        store,
        offset: 0,
        pair_bars,
        work,
        info,
        host,
        host_info,
        elements: vec![Vec::new(); n * n],
        bases: Vec::new(),
    };
    for j in 0..n {
        let mut on = joined(&mut *shared, j.checked_sub(1).map(|r| &mut rest[r]));
        kets.ket(j, &mut on)?;
    }
    let bases = std::mem::take(&mut kets.bases);
    Ok((kets.finish(shared)?, bases))
}

/// What [`pc_qd_walk_back`]'s kets share: what every class's walk reads,
/// Λ and the hand-off they write, PC's ends, and what the walk gathers.
struct KetsBack<'r, 'l, 't, 's, 'w, 'i, H, I> {
    gpu: &'r GpuResources,
    counts: &'r Counts,
    blocks: &'r MoBlocks<Part<'r, f64>>,
    pairs: &'r [EnergyInputs<'r>],
    /// The kets.
    n: usize,
    w: &'r [f64],
    batch: Batch,
    floor: f64,
    /// An earlier call's base walks, per ket and class; empty where this
    /// walk fills the store.
    held: &'r [Held<Pooled>],
    pool: &'r HeldPool,
    lambda: &'r mut PartMut<'l, f64>,
    frozen: usize,
    transition: &'r mut Handoff<'t>,
    store: &'r mut PartMut<'s, f64>,
    /// Where the next class's matrices start in the store.
    offset: usize,
    /// One ket's bras' transition bars, bra after bra.
    pair_bars: PartMut<'w, f64>,
    work: PartMut<'w, f64>,
    info: &'r mut PartMut<'i, i32>,
    host: &'r mut Option<H>,
    host_info: &'r mut Option<I>,
    /// Each element's classes so far, element (i, j) at `i n + j`.
    elements: Vec<Vec<class_solve::ClassEnergy>>,
    /// The base walks this walk fills, per ket and class.
    bases: Vec<Held<Pooled>>,
}

impl<H, I> KetsBack<'_, '_, '_, '_, '_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// Ket `j`'s classes with a solve backwards onto `on`, its own bars,
    /// and its bras' transition bars through the hand-off; Sijrs's place
    /// is held for [`Self::finish`].
    #[track_caller]
    fn ket(&mut self, j: usize, on: &mut EnergyBars<'_>) -> Status {
        let (n, pairs, w) = (self.n, self.pairs, self.w);
        let at = |i: usize, j: usize| i * n + j;
        let none = || class_solve::ClassEnergy {
            energy: 0.0,
            dropped: 0,
            cut: 0.0,
            kept: 0.0,
            u: Vec::new(),
            g: Vec::new(),
        };
        self.gpu.stream().zero(&mut self.pair_bars)?;
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        // C_IJ reads the pair (J, I) and ket J.
        let bras: Vec<(&EnergyInputs<'_>, f64)> = others
            .iter()
            .map(|&i| (&pairs[at(j, i)], w[at(i, j)]))
            .collect();
        for &class in &Class::ALL {
            if class == Class::Sijrs {
                for i in 0..n {
                    self.elements[at(i, j)].push(none());
                }
                if self.held.is_empty() {
                    self.bases.push(Held::empty());
                }
                continue;
            }
            let (own, couplings) = self.class(class, j, &bras, on)?;
            for (&i, c) in others.iter().zip(couplings) {
                self.elements[at(i, j)].push(class_solve::ClassEnergy {
                    energy: c,
                    u: Vec::new(),
                    g: Vec::new(),
                    ..own
                });
            }
            self.elements[at(j, j)].push(class_solve::ClassEnergy {
                u: Vec::new(),
                g: Vec::new(),
                ..own
            });
        }
        let act = self.counts.act;
        let (n2, n4, plen) = (act * act, act.pow(4), transition_len(act));
        for (b, &i) in others.iter().enumerate() {
            let base = b * plen;
            (self.transition)(
                j,
                i,
                [
                    part(&self.pair_bars, base, n2),
                    part(&self.pair_bars, base + n2, n4),
                    part(&self.pair_bars, base + n2 + n4, plen - n2 - n4),
                ],
            )?;
        }
        Ok(())
    }

    /// One class's walk backwards with a solve for ket `j` over `bras`
    /// onto `on`: the base walk that fills its run of the store, its
    /// report on the pool, or the fixed walk at the held one. It returns
    /// the ket's energy and each bra's coupling.
    #[track_caller]
    fn class(
        &mut self,
        class: Class,
        j: usize,
        bras: &[(&EnergyInputs<'_>, f64)],
        on: &mut EnergyBars<'_>,
    ) -> Result<(class_solve::ClassEnergy, Vec<f64>)> {
        let (n, counts) = (self.n, self.counts);
        let of_state = |e: Error| e.with_context(format!("{QD_PC_WHO}: state {j}"));
        let len = matrices_len(class, counts) + (n - 1) * transition_matrices_len(class, counts);
        let ket = (&self.pairs[j * n + j], self.w[j * n + j]);
        let offset = self.offset;
        let walked = if self.held.is_empty() {
            let (energy, couplings, base) = class_couplings_walk_pooled(
                self.gpu,
                class,
                counts,
                self.blocks,
                ket,
                bras,
                (self.batch, self.floor),
                None::<(&Held, _)>,
                on,
                &mut self.pair_bars,
                (&mut *self.lambda, self.frozen),
                (
                    Some(&mut part_mut(&mut *self.store, offset, len)),
                    self.pool,
                ),
                (&mut *self.host, &mut *self.host_info),
                &mut self.work,
                &mut *self.info,
            )
            .map_err(of_state)?;
            self.bases.push(base);
            (energy, couplings)
        } else {
            let c = Class::ALL.iter().position(|&x| x == class).unwrap_or(0);
            let (energy, couplings, _) = pc_adjoint::couplings_walk(
                self.gpu,
                class,
                counts,
                self.blocks,
                ket,
                bras,
                (self.batch, self.floor),
                (
                    Some((
                        &self.held[j * Class::ALL.len() + c],
                        Some(part(&*self.store, offset, len)),
                    )),
                    None,
                ),
                on,
                &mut self.pair_bars,
                (&mut *self.lambda, self.frozen),
                (None, false),
                (&mut *self.host, &mut *self.host_info),
                &mut self.work,
                &mut *self.info,
            )
            .map_err(of_state)?;
            (energy, couplings)
        };
        self.offset += len;
        Ok(walked)
    }

    /// Sijrs once, at tr W, onto the shared bars `shared`, then each
    /// element's eight classes and their sum; returns the n² elements.
    #[track_caller]
    fn finish(mut self, shared: &mut EnergyBars<'_>) -> Result<Vec<class_solve::ClassEnergies>> {
        let n = self.n;
        let trace: f64 = (0..n).map(|j| self.w[j * n + j]).sum();
        let sijrs = sc_reverse(
            self.gpu,
            Class::Sijrs,
            self.counts,
            self.blocks,
            &self.pairs[0],
            self.batch,
            Seed::Own {
                weight: trace,
                a: &[],
            },
            &mut joined(shared, None),
            (&mut *self.lambda, self.frozen),
            &mut *self.host,
            &mut self.work,
        )
        .map_err(|e| e.with_context(format!("{QD_PC_WHO}: state 0")))?;
        let k = Class::ALL
            .iter()
            .position(|&c| c == Class::Sijrs)
            .unwrap_or(2);
        self.elements
            .into_iter()
            .enumerate()
            .map(|(e, mut classes)| {
                if e % (n + 1) == 0 {
                    classes[k].energy = sijrs.energy;
                }
                let total = classes.iter().map(|c| c.energy).sum();
                let classes = <[class_solve::ClassEnergy; 8]>::try_from(classes)
                    .map_err(|_| Error::config(format!("{QD_PC_WHO}: not eight classes")))?;
                Ok(class_solve::ClassEnergies { classes, total })
            })
            .collect()
    }
}

/// Returns PC-QD-NEVPT2's Hessian-vector product of E\[W\] + Φ^SA in (h,
/// B, {c_r}) and, with a weight slot, in the weights (the module's
/// "PC-QD").
///
/// It is the port of `cpp-final:src/nevpt2/gradient/hessian_product.cpp`'s
/// `qd_pc_hessian_product`: [`qd_sc_hessian_product`] with PC's pair walks
/// in SC's places, every pair at the conditioning floor `floor`
/// (`[hessian] pc_floor`), `lwork` as [`qd_pc_hessian_product_scratch`]
/// takes it.
///
/// Its arguments are [`qd_sc_hessian_product`]'s, and the product, its
/// layout and ṗ the same. `partners` is empty or one a direction, laid out
/// as the directions but for ẇ, and pairs each direction with its partner
/// for the Schur lift's block refusal alone: PC has no empty perturbers,
/// so no walk reads it. It returns
/// [`qd_adjoint()`]'s result over PC's elements, Φ^SA, each direction's
/// [`PcQdLifts`] and ṗ. The host end and `work` hold
/// [`qd_pc_hessian_product_scratch`]'s, `info` and `host_info` one `i32`
/// each, and `pool` [`pc_hessian_product_pool`]'s slabs at the roots,
/// every one back in it by the return; the directions are taken in chunks
/// of the most `scratch` holds.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a `partners` neither
/// empty nor one a direction, a scratch under one direction's (two sets
/// where partnered), an extent past the BLAS's 32-bit dispatch, or two
/// roots whose overlap is more than 1e-10 from δ_rs; then
/// [`qd_adjoint_tangent`]'s, the walks' (a class the energy refuses,
/// `InvalidConfig` for a `pool` with no free slab to hold a field, a ket
/// kept under 1e-10 of its metric's largest eigenvalue, `Numerical`
/// naming the state), the lifts', **`Numerical` for a direction whose
/// lifts and its partner's refuse a block** (`docs/nevpt2_hessian.md`,
/// "PC": a ket's null modes past 100 units of first-order overlap with
/// another state along both), naming every block with its coupling, class
/// and both t*, [`qd_builders_tangent`]'s, [`zc::adjoint`]'s, Φ^SA's and
/// [`source_tangent`]'s; a gemm's, a read's, a copy's or a permute's
/// failure.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s; if the host end is not home: an earlier read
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
    reason = "qd_sc_hessian_product's, with the floor, lwork and PC's ends"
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
pub fn qd_pc_hessian_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (batch, floor, lwork): (Batch, f64, usize),
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    partners: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<QdPcHessianProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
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
        who: QD_PC_WHO,
    };
    let sets = Sets {
        directions,
        partners,
    };
    let width = qd_pc_width(&point, sigma, batch, lwork, &sets, per, scratch.len())?;

    let (store, mut scratch) = split_at_mut(scratch, n * store_len(&f.counts, n));
    let walks = RefCell::new(PcQdWalks {
        gpu,
        counts: f.counts,
        strings,
        vectors,
        w,
        batch,
        floor,
        pool,
        raw: directions.c,
        partners: partners.c,
        next: 0,
        store,
        bases: Vec::new(),
        info: part_mut(info, 0, 1),
        host_info,
    });
    #[expect(clippy::disallowed_methods, reason = "a direction's lifts")]
    let mut lifts = Vec::with_capacity(count);
    #[expect(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    let mut first = None;
    let mut k = 0;
    loop {
        let width = width.min(count - k);
        walks.borrow_mut().next = k;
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
            QdProduct {
                product: &mut *product,
                count,
                k,
            },
            Ends {
                host: &mut *host,
                work: &mut *work,
                scratch: &mut scratch,
            },
            Walks {
                back: |qd: &QdBuilt<'_>, room: QdRoom<'_, '_, '_, '_, '_, H>| {
                    walks.borrow_mut().back(qd, room)
                },
                second: |along: QdAlong<'_, '_>, room: QdRoom<'_, '_, '_, '_, '_, H>| {
                    walks.borrow_mut().second(&along, room)
                },
            },
        )?;
        lifts.extend(chunked.reports);
        p_dot.extend(chunked.p_dot);
        first.get_or_insert((chunked.adjoint, chunked.phi));
        k += width;
        if k >= count {
            break;
        }
    }
    let (adjoint, phi) =
        first.ok_or_else(|| Error::config(format!("{QD_PC_WHO}: no chunk ran")))?;
    Ok(QdPcHessianProduct {
        adjoint,
        phi,
        lifts,
        p_dot,
    })
}
