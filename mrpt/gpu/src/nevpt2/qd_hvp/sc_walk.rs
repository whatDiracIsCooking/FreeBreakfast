//! Walks SC-QD's product: the base reads once a call, then each direction's
//! kets, ordered pairs, multipliers' tangent and Sijrs, its rows lent from a store.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of a walk's inputs ([`EnergyInputs`] and the five B blocks)
//! at fixed multipliers, every N, H and T table is a polynomial of degree at
//! most six and the bars of degree at most five ([`crate::nevpt2::sc_hvp`], "Exact
//! by degree, not a difference"); a transition entry's norm walk reads the
//! same slabs and blocks as an own walk's norm. So the seven-point weights
//! are the derivative exactly, the step chosen for rounding alone, each
//! entry its own (each ordered pair moves its own transition RDMs, and each
//! norm's derivative is exact at any step), and no generated reference
//! holds them. It does not hold for the multipliers, which recompute from
//! the tables, nor for Sijrs along ε̇: those are analytic.
//!
//! # The walk
//!
//! Once a call: each ket's own reads and each ordered pair's norms, at zero
//! multipliers. Then per direction: each ket's six shifted own passes at
//! its base multipliers; each ordered pair's six shifted norm passes at its
//! base B and one at Ḃ, its transition dm1, dm2 and dm3 bars' tangent, which
//! the pair's passes alone write, handed to the callback before the next
//! pair; each ket's own pass at the multipliers' tangent; and Sijrs's,
//! which reads no RDM, as [`crate::nevpt2::sc_hvp`]'s at weight tr W (the bars are
//! linear in it). The shared fields' bars land on the direction's first
//! state's set, each state's own RDMs' on its own, as the reverse pass
//! lays them.

use std::ops::{Deref, DerefMut};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, split_at_mut,
};

use self::direction::{Direction, Moved, Onto};
use super::empty::refusal;
use super::multipliers::Fixed;
use super::sc::{QdEmptyReport, WHO};
#[cfg(doc)]
use super::sc::{sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_pooled};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint::Report as Lender;
use crate::nevpt2::qd::states;
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy, walked};
use crate::nevpt2::sc_adjoint::{Report, transition_len};
use crate::nevpt2::sc_hvp::Rounding;

/// A report's rows, `count` zeros each, lent from `store`.
fn lent<R: Lender>(store: R, count: usize, eta: Option<(f64, f64)>) -> Result<Report<R::Buf>> {
    Ok(Report {
        norm: store.lend("a read's N", count)?,
        h: store.lend("a read's H", count)?,
        delta: store.lend("a read's Δ", count)?,
        eta,
    })
}

/// `count`-long rows, `K` of them, lent from `store`.
fn rows<R: Lender, const K: usize>(store: R, what: &str, count: usize) -> Result<[R::Buf; K]> {
    let mut out: [R::Buf; K] = std::array::from_fn(|_| R::Buf::default());
    for row in &mut out {
        *row = store.lend(what, count)?;
    }
    Ok(out)
}

/// A read's rows, borrowed.
fn view<B: Deref<Target = [f64]>>(read: &Report<B>) -> Report<&[f64]> {
    Report {
        norm: &read.norm,
        h: &read.h,
        delta: &read.delta,
        eta: read.eta,
    }
}

/// The point [`partnered`] walks: the guard, the spaces, the MO blocks,
/// the n × n entries, W, the batch and the frozen core's count.
pub(super) struct Point<'a, S> {
    /// The guard.
    pub(super) gpu: &'a GpuResources,
    /// The spaces.
    pub(super) counts: &'a Counts,
    /// The point's MO blocks.
    pub(super) blocks: &'a MoBlocks<S>,
    /// The point's entries, n × n row-major.
    pub(super) pairs: &'a [EnergyInputs<'a>],
    /// W, n × n row-major.
    pub(super) w: &'a [f64],
    /// The classes' batch.
    pub(super) batch: Batch,
    /// The frozen core's count, Λ's.
    pub(super) frozen: usize,
}

/// The lines [`partnered`] walks along: the directions and their partners.
pub(super) struct Lines<'a, D> {
    /// Each direction's blocks and entries.
    pub(super) directions: &'a [(&'a MoBlocks<D>, &'a [EnergyInputs<'a>])],
    /// None, or each direction's partner's blocks and entries.
    pub(super) partners: &'a [(&'a MoBlocks<D>, &'a [EnergyInputs<'a>])],
}

/// What [`partnered`] adds onto and hands over: the bar sets, the Λs and
/// the transition bars' callback.
pub(super) struct Sinks<'a, 'b, L, T> {
    /// Each direction's n bar sets, direction after direction.
    pub(super) bars: &'a mut [EnergyBars<'b>],
    /// Each direction's Λ.
    pub(super) lambdas: &'a mut [L],
    /// Takes `(u, bra, ket, [dm1, dm2, dm3])`, a pair's transition bars'
    /// tangent.
    pub(super) transition: T,
}

/// What every stage of [`partnered`] reads: the point, the rows' store
/// and the classes walked.
struct Walk<'a, S, R> {
    /// The point.
    point: &'a Point<'a, S>,
    /// The rows' store.
    store: R,
    /// The states.
    n: usize,
    /// The classes walked but Sijrs, in [`Class::ALL`]'s order.
    finished: Vec<Class>,
    /// Each of `finished`'s perturbers.
    sizes: Vec<usize>,
    /// The shifted inputs' lengths.
    lens: [usize; 15],
}

/// The host end and the carved scratch of [`partnered`].
struct Tenants<'a, 's, H> {
    /// The doubles' host end.
    host: &'a mut Option<H>,
    /// One pair's transition bars.
    pair_bars: PartMut<'s, f64>,
    /// The walks' scratch.
    work: PartMut<'s, f64>,
}

/// The base reads and multipliers of [`partnered`], once a call: per ket
/// or ordered pair, then per class walked.
struct Base<B> {
    /// `[ket][class]`: each ket's own tables.
    own: Vec<Vec<Report<B>>>,
    /// `[pair][class]`: each ordered pair's norms, the diagonal's empty.
    norms: Vec<Vec<B>>,
    /// `[ket][class]`: the amplitudes c.
    c: Vec<Vec<B>>,
    /// `[ket][class]`: τ.
    tau: Vec<Vec<B>>,
    /// `[ket][class]`: the multipliers (P, Q, a, b).
    fixed: Vec<Vec<Fixed<B>>>,
    /// Each ket's largest rounding bound, where W weighs it.
    rounding: Vec<Option<Rounding>>,
}

/// Refuses a W, directions, partners, bar sets or Λs that are not `n`
/// states'.
fn walk_extents<D>(
    n: usize,
    w: usize,
    lines: &Lines<'_, D>,
    bars: usize,
    lambdas: usize,
) -> Status {
    let Lines {
        directions,
        partners,
    } = lines;
    let m = directions.len();
    if w != n * n
        || m == 0
        || bars != m * n
        || lambdas != m
        || directions.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: {n} states take W of {} and, per direction, {} entries, {n} bar sets and one \
             Λ, at least one direction; given W of {}, {m} directions, {} bar sets and {} Λs",
            n * n,
            n * n,
            w,
            bars,
            lambdas
        )));
    }
    if !(partners.is_empty() || partners.len() == m)
        || partners.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: partners are none or one a direction, each of {} entries; given {} partners \
             for {m} directions",
            n * n,
            partners.len()
        )));
    }
    Ok(())
}

/// [`sc_effective_hamiltonian_hvp_partnered`]'s and
/// [`sc_effective_hamiltonian_hvp_pooled`]'s walk, its rows lent from
/// `store` (a `Vec` each, or a pool's slab), the diagonal elements'
/// amplitudes kept where `keep`.
#[expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "the call's few n- and class-long lists of rows, and the reports' defects, one a partner"
)]
#[track_caller]
pub(super) fn partnered<S, D, L, T, H, R>(
    point: &Point<'_, S>,
    lines: &Lines<'_, D>,
    sinks: Sinks<'_, '_, L, T>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    store: R,
    keep: bool,
) -> Result<(Vec<ClassEnergies>, Vec<QdEmptyReport>)>
where
    S: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    T: FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    R: Lender + Copy,
{
    let (counts, pairs) = (point.counts, point.pairs);
    let Lines {
        directions,
        partners,
    } = *lines;
    let Sinks {
        bars,
        lambdas,
        mut transition,
    } = sinks;
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let m = directions.len();
    walk_extents(n, point.w.len(), lines, bars.len(), lambdas.len())?;
    // Each direction's report holds one defect, its partner's, when
    // partners are given.
    let slots = usize::from(!partners.is_empty());
    let (mut couplings_refused, mut kets_refused) = (Vec::new(), Vec::new());
    let act = counts.act;
    let pair_len = transition_len(act);
    if scratch.len() < pair_len {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under one pair's {pair_len} transition bars",
            scratch.len()
        )));
    }
    let (pair_bars, work) = split_at_mut(scratch, pair_len);
    let walk = Walk::new(point, store, n);
    let mut tenants = Tenants {
        host,
        pair_bars,
        work,
    };
    // The base reads, once: each ket's own tables and each ordered pair's
    // norms, at zero multipliers (onto the first direction's bars, nothing).
    let own = walk.own_reads(&mut bars[..n], &mut lambdas[0], &mut tenants)?;
    let norms = walk.pair_reads(&own, &mut bars[0], &mut lambdas[0], &mut tenants)?;
    let whole = walk.base_multipliers(own, norms)?;
    let mut sijrs = ClassEnergy::none();
    let mut reports = Vec::with_capacity(m);
    for (u, &(dot_blocks, dot_entries)) in directions.iter().enumerate() {
        let mut onto = Onto {
            set: &mut bars[u * n..(u + 1) * n],
            lambda: &mut lambdas[u],
        };
        let along = Direction {
            walk: &walk,
            base: &whole,
            u,
            blocks: dot_blocks,
            entries: dot_entries,
            partner: partners.get(u).copied(),
        };
        let mut report = QdEmptyReport {
            coupling_defects: vec![0.0; slots],
            ..QdEmptyReport::default()
        };

        // Each ket's shifted own passes at its base multipliers, the reads'
        // derivatives, and the empty perturbers u populates: each its ray's
        // limit (T̄, η, N^uu, H^uu), N^uu zero where it is not populated
        // (a populated one's is above zero).
        let kets = along.kets_shifted(&mut onto, &mut tenants, &mut report, &mut kets_refused)?;
        // The amplitudes the fixed-multiplier term takes along u: c, and
        // T̄ on each perturber u populates.
        let rays = along.amplitudes(&kets)?;

        // Each ordered pair's shifted norm passes at its base B (T̄ on the
        // perturbers u populates), and one at Ḃ; its transition bars'
        // tangent handed over, and its T second tables kept. And, where its
        // bra or ket has a tuple u and the partner both populate, its six
        // shifted norm passes along the partner: Ṫ_v.
        let found = along.pairs_shifted(&kets, &rays, &mut onto, &mut tenants, &mut transition)?;
        let moved = Moved {
            kets: &kets,
            rays: &rays,
            found: &found,
        };

        // The coupling defects: per ket with a tuple both populate and per
        // bra, ρ_τ by the tuple's share of the coupling's first order.
        along.coupling_defects(&moved, &mut report, &mut couplings_refused);

        // Each ket's own pass at the multipliers' tangent, then the ray's
        // limit on its own tables.
        along.kets_tangent(&moved, &mut onto, &mut tenants, &mut report)?;

        // Sijrs at tr W.
        if walked(Class::Sijrs, counts) {
            sijrs = along.sijrs(&mut onto, &mut tenants)?;
        }
        reports.push(report);
    }
    if let Some(e) = refusal(&couplings_refused, &kets_refused) {
        return Err(e);
    }

    let elements = walk.elements(&whole, &sijrs, keep)?;
    Ok((elements, reports))
}

mod base;
mod direction;
