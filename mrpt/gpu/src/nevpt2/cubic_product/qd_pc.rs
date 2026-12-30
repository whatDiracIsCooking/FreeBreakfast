//! Computes PC-QD's second line tangent, [`qd_pc_cubic_product`], over
//! [`qd_pc_cubic_product_scratch`]'s scratch and
//! [`qd_pc_cubic_product_pool`]'s slabs.
//!
//! # PC-QD
//!
//! [`qd_pc_cubic_product`] is SC-QD's pair walk for pair walk, as
//! [`qd_pc_hessian_product`](crate::nevpt2::hessian_product::qd_pc_hessian_product)
//! is [`qd_sc_hessian_product`](crate::nevpt2::hessian_product::qd_sc_hessian_product)'s,
//! over [`qd_pc_cubic_product_scratch`]'s scratch and
//! [`qd_pc_cubic_product_pool`]'s slabs: the walk backwards each ket's
//! classes with a solve with its bras at the caller's floor, each report on
//! the pool and its S, K and S₁ and its bras' transition metrics kept; Ė
//! by [`pc_effective_hamiltonian_hvp`] over those base walks, the line's
//! Schur lifts on every model state taken first; and Ë by
//! [`pc_effective_hamiltonian_second`] over them, the kept span's rotation
//! taken. The passes, Φ^SA's share, the weight slot and X and A are
//! SC-QD's. The cubic takes no partners, so a block the line's own lifts
//! refuse is refused
//! (`docs/nevpt2_cubic.md`, "Where there is no cubic"), before the line's
//! second-order walk.
//!
//! **Which lifts a refusal reads.** The page's Schur-lift refusal is the
//! Hessian's, which stands: a step reads it from
//! [`qd_pc_hessian_product`](crate::nevpt2::hessian_product::qd_pc_hessian_product)'s
//! lifts along its generator u, never from this product's. The lifts here
//! are the raw line's, the path the stencil walks, and guard that walk
//! alone. The two share a path where every ċ_r is off the roots' span; ċ's
//! part in the span turns and rescales the root set, which E\[W\] does
//! not see, yet it lifts the raw line's kets (0.08–0.30 at the water point
//! against 1e-15 along u).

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
use super::pc::pc_cubic_product_pool;
use super::qd_line::{QdRoom, qd_line_product, qd_line_scratch};
#[cfg(doc)]
use super::qd_sc::{QdScCubicProduct, qd_sc_cubic_product_scratch};
use crate::class::Batch;
use crate::integrals::Counts;
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::hessian_product::{
    pc_hessian_product_pool, pc_qd_walk_back, product_len, store_len,
};
use crate::nevpt2::pc;
use crate::nevpt2::pc_adjoint::{Held, HeldPool, Pooled, pc_effective_hamiltonian_adjoint_scratch};
use crate::nevpt2::pc_lift::LIFT_OVERLAP;
use crate::nevpt2::qd_adjoint::{Handoff, QdAdjoint, QdBuilt};
use crate::nevpt2::qd_hvp::{
    PcQdLifts, pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
    pc_effective_hamiltonian_lifts, pc_effective_hamiltonian_lifts_scratch,
};
use crate::nevpt2::qd_second::{
    pc_effective_hamiltonian_second, pc_effective_hamiltonian_second_scratch,
};
use crate::nevpt2::sc_adjoint::EnergyBars;

/// What [`qd_pc_cubic_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdPcCubicProduct {
    /// [`qd_adjoint()`](crate::nevpt2::qd_adjoint::qd_adjoint)'s at the point: PC's
    /// pair walk's n² elements at the floor, ε_SA, γ̄_SA and the weights'
    /// bars.
    pub adjoint: QdAdjoint<Vec<pc::ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// p̈_r a root, as [`QdScCubicProduct::p_ddot`].
    pub p_ddot: Vec<f64>,
    /// The line's Schur lifts on every model state, as
    /// [`qd_pc_hessian_product`](crate::nevpt2::hessian_product::qd_pc_hessian_product)
    /// reports a direction's.
    pub lifts: PcQdLifts,
}

/// [`qd_pc_cubic_product`]'s name in its errors.
const QD_PC_WHO: &str = "nevpt2::qd_pc_cubic_product";

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`qd_pc_cubic_product`] takes at `f`'s shape over `roots` roots and the
/// sigma `sigma` lays out.
///
/// The walks are at `batch` and `lwork` is syevd's work at every order up
/// to the largest basis, as
/// [`qd_pc_hessian_product_scratch`](crate::nevpt2::hessian_product::qd_pc_hessian_product_scratch)
/// takes them. They are every root's base walks' S, K and S₁ and its bras'
/// transition metrics (one store, ket after ket) before
/// [`qd_sc_cubic_product_scratch`]'s with PC's pair walks and lifts in
/// SC's places, the bars' second tangent
/// [`pc_effective_hamiltonian_second_scratch`]'s. The caller adds one
/// `i32` on the device and one pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::qd_pc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::qd_pc_hessian_product_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = qd_pc_cubic_product_scratch(&f, &sigma, 2, (Batch::Width(0), 64)).unwrap();
/// let hessian = qd_pc_hessian_product_scratch(&f, &sigma, 2, 1, (Batch::Width(0), 64)).unwrap();
/// // The bars' Taylor line holds every ordered pair's transition bars three times.
/// assert!(cubic.0 > hessian.0 + 3 * 2 * 4usize.pow(6));
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_sc_cubic_product_scratch`]'s.
pub fn qd_pc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let c = &f.counts;
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let (ad, ap) = pc_effective_hamiltonian_adjoint_scratch(c, roots, batch, lwork)?;
    let (hd, hp) = pc_effective_hamiltonian_hvp_scratch(c, roots, batch, lwork)?;
    let (ld, lp) = pc_effective_hamiltonian_lifts_scratch(c, n_det, roots, lwork)?;
    let second = pc_effective_hamiltonian_second_scratch(c, roots, batch, lwork, 0)?;
    let walks = (ad.max(hd).max(ld), ap.max(hp).max(lp));
    let (device, pinned, work) = qd_line_scratch(f, sigma, roots, walks, second)?;
    Ok((roots * store_len(c, roots) + device, pinned, work))
}

/// Returns the slabs, in doubles, of the [`HeldPool`]
/// [`qd_pc_cubic_product`] holds its base walks' reports on over `counts`
/// at `roots` roots.
///
/// They are [`pc_hessian_product_pool`]'s at the roots, and a second of
/// its last, the rows a class's second tangent carries two of, as
/// [`pc_cubic_product_pool`]'s at one root.
///
/// ```
/// use fb_mrpt::nevpt2::cubic_product::{pc_cubic_product_pool, qd_pc_cubic_product_pool};
/// use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_pool;
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// let hessian: Vec<usize> = pc_hessian_product_pool(&counts, 2).collect();
/// let cubic: Vec<usize> = qd_pc_cubic_product_pool(&counts, 2).collect();
/// assert_eq!(cubic.len(), hessian.len() + 1);
/// assert_eq!(cubic[cubic.len() - 2..], [2 * 25 * 16 + 25; 2]);
/// assert!(qd_pc_cubic_product_pool(&counts, 1).eq(pc_cubic_product_pool(&counts)));
/// ```
pub fn qd_pc_cubic_product_pool(counts: &Counts, roots: usize) -> impl Iterator<Item = usize> {
    let rows = pc_hessian_product_pool(counts, roots).last();
    pc_hessian_product_pool(counts, roots).chain(rows)
}

/// Returns PC-QD-NEVPT2's second line tangent of E\[W\] + Φ^SA's adjoint,
/// as [`qd_sc_cubic_product`]'s with PC's pair walks in SC's places (the
/// module's "PC-QD").
///
/// Every pair is at the conditioning floor `floor` (`[hessian] pc_floor`):
/// the point, W, z, the line and `product` are as there. It returns
/// [`qd_adjoint()`](crate::nevpt2::qd_adjoint::qd_adjoint)'s result over PC's
/// elements, Φ^SA, p̈ and the line's lifts. The host end and `work` hold
/// [`qd_pc_cubic_product_scratch`]'s, and so does `scratch`; `info` and
/// `host_info` one `i32` each, and `pool` [`qd_pc_cubic_product_pool`]'s
/// slabs at the roots, every one back in it by the return.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under the
/// base walks' store and its held head or an extent past the BLAS's 32-bit
/// dispatch, and before the adjoint runs for two roots whose overlap is
/// more than 1e-10 from δ_rs; then the walks' (a class the energy refuses,
/// `InvalidConfig` for a `pool` with no free slab to hold a field), the
/// lifts' (`Numerical` for a ket kept below
/// [`KEPT`](crate::nevpt2::pc_lift::KEPT), naming the state), **`Numerical` for a
/// line whose lifts refuse a block** (`docs/nevpt2_cubic.md`, "Where there
/// is no cubic": a ket's null modes past
/// [`LIFT_OVERLAP`] units of first-order
/// overlap with another state along it, the cubic taking no partners),
/// naming every block with its coupling, class and t*, before the line's
/// second-order walk; and [`qd_sc_cubic_product`]'s past its walks.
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
    le!(1, weights.len())
        && eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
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
    eq!(line.0.len(), h_mo.len()) && eq!(line.1.len(), b_mo.len()) && eq!(line.2.len(), vectors.len()),
    "ḣ, Ḃ and every ċ_r are h's, B's and the roots' lengths"
)]
#[debug_requires(
    eq!(line.3.map_or(weights.len(), <[f64]>::len), weights.len()),
    "ẇ is one number a root"
)]
#[debug_requires(
    line.3.is_none_or(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    }),
    "ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(product.len(), product_len(f, vectors.len())),
    "product is one direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "qd_sc_cubic_product's, with the floor, the pool and the solver's flag"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's four entries, as qd_sc_hessian_product's directions"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the exact symmetry its caller builds, element copied to element"
)]
pub fn qd_pc_cubic_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (batch, floor): (Batch, f64),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<QdPcCubicProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let counts = f.counts;
    let held = weights.len() * store_len(&counts, weights.len());
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: the scratch is {} doubles, under the {held} the base walks' store holds",
            scratch.len()
        )));
    }
    let (store, mut rest) = split_at_mut(scratch, held);
    let walks = RefCell::new(PcQdLineWalks {
        gpu,
        counts,
        strings,
        vectors,
        c_dot: line.2,
        w,
        batch,
        floor,
        pool,
        store,
        bases: Vec::new(),
        info: part_mut(info, 0, 1),
        host_info,
    });
    let (adjoint, phi, p_ddot, lifts, ()) = qd_line_product(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors),
        (z, QD_PC_WHO),
        line,
        product,
        (host, work),
        &mut rest,
        (
            |qd: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let room = QdRoom {
                    sets,
                    lambda,
                    frozen,
                    transition,
                    host,
                    scratch,
                };
                walks.borrow_mut().walk_back(qd, room)
            },
            |x: &QdBuilt<'_>,
             along: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let room = QdRoom {
                    sets,
                    lambda,
                    frozen,
                    transition,
                    host,
                    scratch,
                };
                walks.borrow_mut().second_order(x, along, room)
            },
            |v: &QdBuilt<'_>,
             (first, second): (&QdBuilt<'_>, &QdBuilt<'_>),
             sets: &mut [EnergyBars<'_>],
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let room = QdRoom {
                    sets,
                    lambda,
                    frozen,
                    transition,
                    host,
                    scratch,
                };
                walks.borrow_mut().bars_second(v, first, second, room)
            },
        ),
    )?;
    Ok(QdPcCubicProduct {
        adjoint,
        phi,
        p_ddot,
        lifts,
    })
}

/// What PC-QD's walks read, and hold between the walk backwards and the
/// line's: the store of every ket's base walks' matrices, the base walks,
/// per ket and class, and the solver's flag.
struct PcQdLineWalks<'r, 's, I> {
    gpu: &'r GpuResources,
    counts: Counts,
    strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    /// The roots, stacked.
    vectors: Part<'r, f64>,
    /// The line's raw ċ, every root's.
    c_dot: Part<'r, f64>,
    /// H̄ = W.
    w: &'r [f64],
    batch: Batch,
    floor: f64,
    pool: &'r HeldPool,
    store: PartMut<'s, f64>,
    bases: Vec<Held<Pooled>>,
    info: PartMut<'s, i32>,
    host_info: &'s mut Option<I>,
}

impl<I: HostSliceMut<i32> + DerefMut<Target = [i32]>> PcQdLineWalks<'_, '_, I> {
    /// PC's pair walk backwards at the value `qd`, its base walks filling
    /// the store; it returns the n² elements.
    #[track_caller]
    fn walk_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        qd: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<Vec<pc::ClassEnergies>> {
        let (elements, walked) = pc_qd_walk_back(
            self.gpu,
            &self.counts,
            qd,
            (self.w, self.batch, self.floor),
            room.sets,
            (room.lambda, room.frozen),
            room.transition,
            (room.host, &mut *self.host_info, self.pool),
            (&[], &mut self.store, room.scratch, &mut self.info),
        )
        .map_err(|e| e.with_context(QD_PC_WHO))?;
        self.bases = walked;
        Ok(elements)
    }

    /// The line's Schur lifts on every model state, refused where a block
    /// has no cubic, then the pair walks' second order along `along` at
    /// the base walks.
    #[track_caller]
    fn second_order<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        x: &QdBuilt<'_>,
        along: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<PcQdLifts> {
        let (pairs, entries) = (x.pairs(), along.pairs());
        // The Schur lift on every model state along the line,
        // before its walk; with no partner, the line is its own.
        let lifts = pc_effective_hamiltonian_lifts(
            self.gpu,
            (&self.counts, self.strings),
            &pairs,
            (&self.bases[..], self.floor),
            self.vectors,
            &[(&entries[..], self.c_dot)],
            (&mut *room.host, &mut *self.host_info),
            (&mut *room.scratch, &mut self.info),
        )?
        .pop()
        .ok_or_else(|| Error::config(format!("{QD_PC_WHO}: the lifts gave no line")))?;
        let blocks = lifts.refused(&lifts);
        if !blocks.is_empty() {
            let named: Vec<String> = blocks
                .iter()
                .map(|b| {
                    format!(
                        "the coupling ({}, {})'s {:?}, ket {}'s null modes lifting with \
                         t* {:.3e}",
                        b.bra, b.ket, b.class, b.ket, b.steps[0]
                    )
                })
                .collect();
            return Err(Error::numerical(format!(
                "{QD_PC_WHO}: the line has no cubic on {} block(s), each ket's null \
                 modes past {LIFT_OVERLAP} units of first-order overlap with the bra \
                 along it, with no partner (Eq. qd-pcfail): {}",
                blocks.len(),
                named.join("; ")
            )));
        }
        let len = self.store.len();
        let transition = room.transition;
        pc_effective_hamiltonian_hvp(
            self.gpu,
            &self.counts,
            &x.blocks(),
            &pairs,
            self.w,
            (self.batch, self.floor),
            (&self.bases[..], part(&self.store, 0, len)),
            &[(&along.blocks(), &entries[..])],
            room.sets,
            (std::slice::from_mut(room.lambda), room.frozen),
            |_, j, i, got| transition(j, i, got),
            (&mut *room.host, &mut *self.host_info),
            (&mut *room.scratch, &mut self.info),
        )?;
        Ok(lifts)
    }

    /// The pair walks' bars' second tangent at the value `v` along the
    /// builders' first and second tangents `first` and `second`, at the
    /// base walks.
    #[track_caller]
    fn bars_second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        v: &QdBuilt<'_>,
        first: &QdBuilt<'_>,
        second: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Status {
        let (dot_blocks, dot_pairs) = (first.blocks(), first.pairs());
        let (ddot_blocks, ddot_pairs) = (second.blocks(), second.pairs());
        let len = self.store.len();
        pc_effective_hamiltonian_second(
            self.gpu,
            &self.counts,
            &v.blocks(),
            &v.pairs(),
            self.w,
            (self.batch, self.floor),
            (&self.bases[..], part(&self.store, 0, len)),
            (
                (&dot_blocks, &dot_pairs[..]),
                (&ddot_blocks, &ddot_pairs[..]),
            ),
            room.sets,
            (room.lambda, room.frozen),
            room.transition,
            (room.host, &mut *self.host_info),
            (room.scratch, &mut self.info),
        )
    }
}
