//! The cross terms over the fit: the cut of the ERI buffer into batches of
//! store columns, and each GPU's walk over the aux atoms at its batches.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, OP_N, OP_T, Part, blas_extent, part,
    part_mut,
};
use fb_core_gpu::flow::fan_out;

#[cfg(doc)]
use super::Localized;
use super::cross_layout::{CrossLayout, Room, Sides, copies, cross_batches, cross_layout};
#[cfg(doc)]
use super::gather::gather;
use super::resident::OnGpu;
use super::walk::Walk;
use super::{CrossSide, MAX_PAIRS, System};
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::GPU0;
use crate::df_eri::fragments::{Fragment, broadcast, reduce};
use crate::df_eri::jk_derivative::{Sizing, block_sizes, bra_work, kept_pairs};
use crate::df_eri::layout::share;
use crate::df_eri::manager::GpuState;

/// A localized run's rotation ([`Localized`]).
#[derive(Clone, Copy)]
pub(super) struct Rotation<'a> {
    /// U, `n_occ × n_occ` column-major on the host.
    pub(super) u: &'a [f64],
    /// τ, the fitted pair norm a row is kept at.
    pub(super) tau: f64,
}

/// What the cross terms read of their caller ([`EriManager::hessian`]'s
/// step 3).
pub(super) struct CrossInput<'a> {
    /// One or two pairs of a store and its partner.
    pub(super) pairs: &'a [[CrossSide<'a>; 2]],
    /// `M¹` on gpu0, `3 n_aux²`.
    pub(super) m1: Part<'a, f64>,
    pub(super) localized: Option<Rotation<'a>>,
}

/// The cross terms ([`EriManager::hessian`]'s step 3), into `terms`,
/// `[coulomb, exchange]` on the host, summed over `input.pairs`: one pair
/// is one side when the partner is the store (the same slab and factors),
/// else two; two pairs are four sides, each pair's products added into the
/// one Gram matrix of each term. The batches cut from gpu0's ERI
/// buffer, on several GPUs the factors and M¹ to the others through the
/// host ([`broadcast_factors`]), every GPU over its run of the batches
/// ([`cross_columns`]), then the Gram matrix and both t summed onto gpu0,
/// Coulomb's Gram matrix there, and both down ([`sums`]). It returns the
/// pairs exchange was built over and the store columns a batch.
pub(super) fn cross_terms(
    system: System<'_>,
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    ls: &[DeviceBuf<f64>],
    ons: &mut [OnGpu<'_>],
    input: &CrossInput<'_>,
    terms: [&mut [f64]; 2],
) -> Result<(usize, usize)> {
    let System { d, basis, aux } = system;
    let (n, n_atom, n_gpus) = (d.n_ao, basis.natoms() as usize, gpus.len());
    let pairs_of = input.pairs;
    let n_pairs = pairs_of.len();
    let [a, b] = pairs_of[0];
    // Every pair's sides in order, a pair's partner after its store; a
    // pair of one side's partner is never read but by its Coulomb vector.
    let sides: [CrossSide<'_>; 2 * MAX_PAIRS] =
        std::array::from_fn(|s| pairs_of[(s / 2).min(n_pairs - 1)][s % 2]);
    let one_side = n_pairs == 1
        && std::ptr::eq(a.slab, b.slab)
        && a.left.as_ptr().addr() == b.left.as_ptr().addr()
        && a.right.as_ptr().addr() == b.right.as_ptr().addr();
    let n_sides = if one_side { 1 } else { 2 * n_pairs };
    let (o, k) = (a.left.len() / n, a.right.len() / n);
    let kept = kept_pairs(d, basis, &ons[GPU0].bra);
    let bra_recs = bra_work(&kept);
    let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
    let at = Sides {
        n_occ: o,
        n_atom,
        nb,
        cells,
        h_cells,
        sides: n_sides,
        pairs: n_pairs,
    };
    let room = Room {
        device: state[GPU0].buf.len(),
        pinned: state[GPU0].pinned.len(),
    };
    let Some((columns, held)) = cross_batches(d, &at, k, n_gpus, room) else {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no batch of one store column of the Hessian's cross terms \
             fits the ERI buffer; raise it, and make the manager with EriManager::hessian_least",
        ));
    };
    let l = cross_layout(d, &at, columns, held);
    let plan = CrossPlan {
        system,
        l: &l,
        o,
        k,
        n_sides,
        n_pairs,
        columns,
        held,
        nb,
        cells,
        kept: &kept,
        bra_recs: &bra_recs,
        localized: input.localized,
        sides: &sides[..2 * n_pairs],
        m1: input.m1,
    };
    if n_gpus > 1 {
        broadcast_factors(gpus, state, &plan)?;
    }
    let batches: Vec<Range<usize>> = (0..k)
        .step_by(columns)
        .map(|j0| j0..k.min(j0 + columns))
        .collect();
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(ls.iter())
        .zip(ons.iter_mut())
        .collect();
    let pairs = fan_out(work, |(((gpu, st), l_fac), on)| {
        let mine = &batches[share(batches.len(), gpu.gpu(), n_gpus)];
        cross_columns(gpu, st, l_fac, on, &plan, mine)
    })?
    .into_iter()
    .sum();
    sums(gpus, state, &mut ons[GPU0], &plan, terms)?;
    Ok((pairs, columns))
}

/// Sends each side's factors and M¹ from gpu0 to every other GPU's copy
/// regions, through the host.
fn broadcast_factors(
    gpus: &[&mut GpuResources],
    state: &mut [GpuState],
    plan: &CrossPlan<'_>,
) -> Status {
    let CrossPlan {
        l,
        o,
        k,
        n_sides,
        sides,
        m1,
        ..
    } = *plan;
    let (n, q) = (plan.system.d.n_ao, plan.system.d.n_aux);
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    for (s, side) in sides[..n_sides].iter().enumerate() {
        let (lo, ro) = (n * o, n * k);
        let (lc, rc) = copies(l, s);
        broadcast(state, &side.left, &l.r.span(lc, lo), &l.p.span(l.h_x, lo))?;
        broadcast(state, &side.right, &l.r.span(rc, ro), &l.p.span(l.h_x, ro))?;
    }
    let m = 3 * q * q;
    broadcast(state, &m1, &l.r.span(l.m1, m), &l.p.span(l.h_x, m))
}

/// Sums exchange's Gram matrix and both t over the GPUs onto gpu0's
/// scratch `on0`, behind every GPU's walks, forms Coulomb's Gram matrix
/// beside it, and brings both down into `terms`, `[coulomb, exchange]`.
fn sums(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    on0: &mut OnGpu<'_>,
    plan: &CrossPlan<'_>,
    terms: [&mut [f64]; 2],
) -> Status {
    let [coulomb, exchange] = terms;
    let l = plan.l;
    let (q, n3) = (plan.system.d.n_aux, 3 * plan.system.basis.natoms() as usize);
    let stage = fb_core_gpu::scope!(trace, "sums");
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    let (hl, tl) = (n3 * n3, n3 * q);
    let OnGpu {
        gram, t, h_gram, ..
    } = on0;
    // ½ (t_Sᵀ t_T + t_Tᵀ t_S) of the second pair first, from gpu0's own
    // t: gpu0's first batch alone builds t, so its sum over the GPUs is
    // gpu0's. The first pair's then adds onto it after the sums.
    let first_beta = if let Some(second) = &l.second {
        let t2 = state[GPU0].buf.tenant(&l.r.span::<f64>(second.t, 2 * tl));
        coulomb_gram(gpus[GPU0], &t2, 0.0, gram, n3, q)?;
        1.0
    } else {
        0.0
    };
    {
        let (mut exchange_sum, mut t_sum) =
            (part_mut(&mut *gram, 0, hl), part_mut(&mut *t, 0, 2 * tl));
        let mut fragments = [
            Fragment::new(
                l.r.span(l.gram, hl),
                l.p.span(l.h_gram, hl),
                &mut exchange_sum,
            ),
            Fragment::new(l.r.span(l.t, 2 * tl), l.p.span(l.h_t, 2 * tl), &mut t_sum),
        ];
        reduce(gpus, state, &mut fragments)?;
    }
    // ½ (t_Sᵀ t_T + t_Tᵀ t_S).
    let gpu0 = &mut *gpus[GPU0];
    coulomb_gram(gpu0, &*t, first_beta, gram, n3, q)?;
    let ring: &ForkStream = &state[GPU0].ring[0];
    ring.fork_from(gpu0.stream())?;
    let home = h_gram.take().expect("the Gram matrices' host end is home");
    let down = ring.stream().download(home, &part(&*gram, 0, 2 * hl))?;
    let home = ring_wait!(down)?;
    ring.record_join()?;
    ring.join_into(gpu0.stream())?;
    // Element (x, y) of each, column-major, at x 3 n_atom + y.
    for y in 0..n3 {
        for x in 0..n3 {
            exchange[x * n3 + y] = home[x + n3 * y];
            coulomb[x * n3 + y] = home[hl + x + n3 * y];
        }
    }
    *h_gram = Some(home);
    stage.end([gpu0.stream()])
}

/// Adds a pair's `½ (t_Sᵀ t_T + t_Tᵀ t_S)` into Coulomb's Gram matrix,
/// `gram`'s second `(3 n_atom)²`, scaled by `beta` first: `t` holds t_S
/// then t_T, `3 n_atom n_aux` each.
fn coulomb_gram(
    gpu: &GpuResources,
    t: &impl DeviceSlice<f64>,
    beta: f64,
    gram: &mut impl DeviceSliceMut<f64>,
    n3: usize,
    q: usize,
) -> Status {
    let (hl, tl) = (n3 * n3, n3 * q);
    let (n3i, qi) = (blas_extent("n3", n3)?, blas_extent("q", q)?);
    for (first, second, beta) in [(0, tl, beta), (tl, 0, 1.0)] {
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            qi,
            0.5,
            &part(t, first, tl),
            qi,
            &part(t, second, tl),
            qi,
            beta,
            &mut part_mut(&mut *gram, hl, hl),
            n3i,
        )?;
    }
    Ok(())
}

/// What every GPU's share of the cross terms reads of their cut.
pub(super) struct CrossPlan<'p> {
    pub(super) system: System<'p>,
    pub(super) l: &'p CrossLayout,
    /// The store's `n_occ` and `k`.
    pub(super) o: usize,
    pub(super) k: usize,
    pub(super) n_sides: usize,
    pub(super) n_pairs: usize,
    /// The store columns a batch.
    pub(super) columns: usize,
    /// Whether U is held over the walks.
    pub(super) held: bool,
    /// [`block_sizes`]: the largest aux atom's functions and the largest
    /// launch's cells.
    pub(super) nb: usize,
    pub(super) cells: usize,
    /// The kept pairs and each class's bra records over them
    /// ([`bra_work`]).
    pub(super) kept: &'p [Vec<[i32; 4]>],
    pub(super) bra_recs: &'p [usize],
    pub(super) localized: Option<Rotation<'p>>,
    /// Every pair's two sides, a pair's partner after its store.
    pub(super) sides: &'p [CrossSide<'p>],
    /// `M¹` on gpu0.
    pub(super) m1: Part<'p, f64>,
}

/// A GPU's factors and M¹, gpu0's or its copies, and on one side the free
/// partner's region, which holds the left factor's columns gathered a
/// batch.
pub(super) struct Factors<'a> {
    pub(super) lefts: [Part<'a, f64>; 2 * MAX_PAIRS],
    pub(super) rights: [Part<'a, f64>; 2 * MAX_PAIRS],
    pub(super) m1: Part<'a, f64>,
    pub(super) gathered: Option<DeviceTenant<f64>>,
}

/// One GPU's batches `mine`, each a run of store columns p, its factors
/// and M¹ gpu0's or its copies: its Gram matrix and t zeroed and the twos
/// up ([`Walk::start`]), then for each batch each side's columns up
/// ([`Walk::open`]), a walk over the aux atoms building `T^x` for every
/// coordinate at the batch's columns of each side ([`Walk::block`]), `−
/// M^x S` ([`Walk::metric`]), the trsm ([`Walk::solve`]), and the batch's
/// products added into the Gram matrix ([`Walk::gram`]). gpu0's first
/// batch also builds both sides' t: its walk contracts X with each pair's
/// density, then `− M^x d` and the trsm. Localized, each batch's columns
/// are rotated and its rows gathered first ([`gather`]), and everything
/// after the walk's X and `X C` runs over them. It returns the pairs
/// `(a, b)` its batches kept.
fn cross_columns(
    gpu: &GpuResources,
    st: &mut GpuState,
    l_fac: &DeviceBuf<f64>,
    on: &OnGpu<'_>,
    plan: &CrossPlan<'_>,
    mine: &[Range<usize>],
) -> Result<usize> {
    let CrossPlan {
        l,
        o,
        k,
        n_sides,
        sides,
        ..
    } = *plan;
    let (n, q) = (plan.system.d.n_ao, plan.system.d.n_aux);
    let buf = &mut st.buf;
    // Each side's copies of its factors, the first pair's two regions
    // always laid out.
    let copies_of = |s: usize| (s < n_sides.max(2)).then(|| copies(l, s));
    let lcs: [_; 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        copies_of(s).map(|(lc, _)| buf.tenant(&l.r.span::<f64>(lc, n * o)))
    });
    let rcs: [_; 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        copies_of(s).map(|(_, rc)| buf.tenant(&l.r.span::<f64>(rc, n * k)))
    });
    let m1c = buf.tenant(&l.r.span::<f64>(l.m1, 3 * q * q));
    let on0 = gpu.gpu() == GPU0;
    // On one side (as every localized run is) the partner's copy region
    // is free, and holds the left factor's columns gathered a batch.
    let [lc0, lc1, lc2, lc3] = lcs;
    let (lc1, gathered) = if n_sides >= 2 {
        (lc1, None)
    } else {
        (None, lc1)
    };
    let lcs = [lc0, lc1, lc2, lc3];
    let factors: [(Part<'_, f64>, Part<'_, f64>); 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        match (on0, &lcs[s], &rcs[s]) {
            (false, Some(lc), Some(rc)) if s < n_sides => (part(lc, 0, n * o), part(rc, 0, n * k)),
            // gpu0's, or a side that is never read.
            _ => sides
                .get(s)
                .map_or((sides[0].left, sides[0].right), |side| {
                    (side.left, side.right)
                }),
        }
    });
    let factors = Factors {
        lefts: factors.map(|(left, _)| left),
        rights: factors.map(|(_, right)| right),
        m1: if on0 {
            plan.m1
        } else {
            part(&m1c, 0, 3 * q * q)
        },
        gathered,
    };
    let mut walk = Walk::carve(gpu, st, l_fac, on, plan, factors)?;
    walk.start()?;
    let mut pairs = 0;
    for (at, js) in mine.iter().enumerate() {
        let scope = fb_core_gpu::scope!("batch");
        let batch = walk.open(at, js)?;
        pairs += batch.ob * batch.jb;
        // T^x over the walk, and on the first batch g^x.
        for block_atom in 0..walk.blocks.len() {
            walk.block(&batch, block_atom)?;
        }
        walk.metric(&batch)?;
        walk.solve(&batch)?;
        walk.gram(&batch)?;
        scope.end([gpu.stream()])?;
    }
    Ok(pairs)
}
