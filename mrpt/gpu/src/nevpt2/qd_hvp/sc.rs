//! Holds SC-QD's product's entries: its scratch, its no-partner, partnered and
//! pooled calls, the pool's slabs and each direction's report.
//!
//! # The rounding report
//!
//! Each ket's [`EmptyReport`] carries the largest [`Rounding`], ρ_t =
//! σ_t / |N_t|, over its own tables' kept perturbers, Sijrs and the
//! one-function classes skipped, where W weighs the ket (Σ_I |W_IJ| > 0),
//! none where it does not: the conditioning of the walks its couplings
//! read (`docs/nevpt2_hessian.md`, "SC"). The tables are the point's, so
//! every direction reports the same; refusing past the bar is the
//! assembly's.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part};

use super::sc_walk::{Lines, Point, Sinks, partnered};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint::HeldPool;
use crate::nevpt2::sc::{ClassEnergies, perturbers, walked};
use crate::nevpt2::sc_adjoint::transition_len;
#[cfg(doc)]
use crate::nevpt2::sc_hvp::Rounding;
use crate::nevpt2::sc_hvp::{EmptyReport, class_energies_hvp_scratch};

pub(super) const WHO: &str = "nevpt2::sc_effective_hamiltonian_hvp";

/// Returns the `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_hvp`] takes over `counts` at `batch`.
///
/// They are one ordered pair's transition dm1, dm2 and dm3 bars' tangent,
/// `n_act² + n_act⁴ + n_act⁶`, beside [`class_energies_hvp_scratch`]'s,
/// whose shifted inputs and reverse every walk of the call takes in turn.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_scratch;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc_hvp::class_energies_hvp_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = class_energies_hvp_scratch(&counts, Batch::Budget).unwrap();
/// let qd = sc_effective_hamiltonian_hvp_scratch(&counts, Batch::Budget).unwrap();
/// assert_eq!(qd, (one.0 + 9 + 81 + 729, one.1));
/// ```
///
/// # Errors
/// [`class_energies_hvp_scratch`]'s.
pub fn sc_effective_hamiltonian_hvp_scratch(
    counts: &Counts,
    batch: Batch,
) -> Result<(usize, usize)> {
    let (device, pinned) = class_energies_hvp_scratch(counts, batch)?;
    Ok((transition_len(counts.act) + device, pinned))
}

/// Builds the tangent of SC-QD-NEVPT2's couplings' bars along each of
/// `directions` (the module's two terms).
///
/// It is the tangent of every bar
/// [`sc_effective_hamiltonian_adjoint`](crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs` (n
/// × n row-major over the MO blocks `blocks` on gpu0, every entry given),
/// each added onto, as that reverse pass lays them. Direction u is its
/// blocks' tangent and n² entries' tangents in `pairs`' layout (δ's
/// unread, every entry's shared fields the same, a transition's f3ca and
/// f3ac unread); its bars are `bars[u n..(u + 1) n]` (the shared fields'
/// onto the first's, state J's own RDMs' onto the J-th's), its Λ's
/// `lambdas.0[u]` (Λ's layout, the `lambdas.1` frozen orbitals before the
/// correlated frame), and each ordered pair's transition dm1, dm2 and dm3
/// bars' tangent is handed to `transition(u, bra, ket, [dm1, dm2, dm3])`,
/// in `scratch` and queued on `gpu`'s stream, overwritten by the next
/// pair. `scratch` and `host` hold
/// [`sc_effective_hamiltonian_hvp_scratch`]'s doubles. It returns the
/// forward's n² elements, as
/// [`sc_effective_hamiltonian`](crate::nevpt2::qd::sc_effective_hamiltonian) gives
/// them, from the base reads.
///
/// Per direction it walks each finished class eight times a ket and eight
/// times an ordered pair, and Sijrs seven, synchronizing a few times a
/// slab.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::inputs::EnergyInputs;
/// use fb_mrpt::nevpt2::sc::ClassEnergies;
/// use fb_mrpt::inputs::EnergyBars;
///
/// // Two states' product at W = u uᵀ along one direction, each pair's
/// // transition bars' tangent kept as it comes.
/// #[expect(clippy::too_many_arguments)]
/// fn product(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: &[EnergyInputs<'_>],
///     direction: (&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>]),
///     u: [f64; 2],
///     bars: &mut [EnergyBars<'_>],
///     lambda: &mut [DeviceBuf<f64>],
///     kept: &mut [DeviceBuf<f64>],
///     host: &mut Option<PinnedBuf<f64>>,
///     scratch: &mut DeviceBuf<f64>,
/// ) -> Result<Vec<ClassEnergies>> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     sc_effective_hamiltonian_hvp(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         Batch::Budget,
///         &[direction],
///         bars,
///         (lambda, 0),
///         |_, bra, ket, [_dm1, _dm2, dm3]| gpu.stream().copy_device(&mut kept[bra * 2 + ket], &dm3),
///         host,
///         scratch,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, no direction, a direction not n² entries,
/// `bars` not n a direction, `lambdas` not one a direction, or a `scratch`
/// under one pair's transition bars; `InvalidConfig` naming the class and
/// the state when a ket's tables are not its transitions' perturbers;
/// `Numerical` when a one-function class is one at some rung and not at
/// another; the reverse's errors, the first walk's to fail, and
/// `transition`'s.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_hvp<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    (lambdas, frozen): (&mut [impl DeviceSliceMut<f64>], usize),
    transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<ClassEnergies>> {
    sc_effective_hamiltonian_hvp_partnered(
        gpu,
        counts,
        blocks,
        pairs,
        w,
        batch,
        directions,
        &[],
        bars,
        (lambdas, frozen),
        transition,
        host,
        scratch,
    )
    .map(|(elements, _)| elements)
}

/// What one direction's product did with the empty perturbers (the
/// module's "Empty perturbers"), [`sc_effective_hamiltonian_hvp_partnered`]'s
/// per-direction report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QdEmptyReport {
    /// Per ket, in the states' order, its own tables' report: the empty
    /// perturbers the direction populated by class, the population and the
    /// ket's population scale, and its diagonal defect against the
    /// direction's partner (one, none with no partners).
    pub kets: Vec<EmptyReport>,
    /// The ray's limit's share of ⟨u, HVP u⟩ through the couplings: Σ
    /// W_MN T̄ T^uu over each coupling (M, N), M ≠ N, whose bra's and ket's
    /// tuple are both empty, the ket's populated.
    pub coupling_k6: f64,
    /// The largest coupling defect against the direction's partner over
    /// every coupling (M, N), M ≠ N (one, none with no partners; the
    /// module's "Empty perturbers").
    pub coupling_defects: Vec<f64>,
}

/// Runs [`sc_effective_hamiltonian_hvp`] with `partners` (the module's
/// "Empty perturbers"): the same products, and per direction its
/// [`QdEmptyReport`].
///
/// `partners` is none or one a direction, each of n² entries in
/// `directions`' layout, direction u's partner the u-th, each pair scored
/// on the tuples both populate.
///
/// A partner costs, per direction, twelve shifted walks of each finished
/// class per ket whose tables the direction populates an empty tuple on
/// (six along the partner, six along their sum), and six for each ordered
/// pair whose bra or ket has a tuple both populate (along the partner);
/// none with no empty tuple.
///
/// # Errors
/// [`sc_effective_hamiltonian_hvp`]'s; `InvalidConfig`, before anything is
/// enqueued, for a partner count other than none or one a direction or a
/// partner not n² entries; `Numerical` naming every pair of the call whose
/// weighted defect is past 1e-6, in one error, the couplings' first: a
/// coupling's with the coupling (bra, ket), the class, the tuple, the
/// direction and ρ_τ, a ket's with the state, the class, the perturber, the
/// direction and ρ_τ.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    pairs.iter().enumerate().all(|(at, p)| {
        let n = counts.act;
        let own = at % (pairs.len().isqrt() + 1) == 0;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && (!own || (p.f3ca.len() == n.pow(6) && p.f3ac.len() == n.pow(6)))
    }),
    "every entry's orbital energies are n_core and n_virt long, its dm1, dm2 and dm3 n_act², \
     n_act⁴ and n_act⁶, and a state's own f3ca and f3ac n_act⁶"
)]
#[debug_requires(
    directions.iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each direction's blocks and entries are the point's lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_hvp_partnered<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    partners: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    lambdas: (&mut [impl DeviceSliceMut<f64>], usize),
    transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<ClassEnergies>, Vec<QdEmptyReport>)> {
    let (lambdas, frozen) = lambdas;
    let point = Point {
        gpu,
        counts,
        blocks,
        pairs,
        w,
        batch,
        frozen,
    };
    let lines = Lines {
        directions,
        partners,
    };
    let sinks = Sinks {
        bars,
        lambdas,
        transition,
    };
    partnered(&point, &lines, sinks, host, scratch, true, true)
}

/// Runs [`sc_effective_hamiltonian_hvp_partnered`] with its rows, each a
/// class's perturbers long, lent from `pool` and back in it by the return.
///
/// The rows are held as PC's walks hold theirs (`crate::nevpt2::pc_adjoint`, "The
/// held set's storage"): the same products and reports, the elements'
/// amplitudes left empty. `pool` holds
/// [`sc_effective_hamiltonian_hvp_pool`]'s slabs at `counts` and the
/// states.
///
/// # Errors
/// [`sc_effective_hamiltonian_hvp_partnered`]'s; `InvalidConfig` when no
/// free slab of `pool` holds a row.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    pairs.iter().enumerate().all(|(at, p)| {
        let n = counts.act;
        let own = at % (pairs.len().isqrt() + 1) == 0;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && (!own || (p.f3ca.len() == n.pow(6) && p.f3ac.len() == n.pow(6)))
    }),
    "every entry's orbital energies are n_core and n_virt long, its dm1, dm2 and dm3 n_act², \
     n_act⁴ and n_act⁶, and a state's own f3ca and f3ac n_act⁶"
)]
#[debug_requires(
    directions.iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each direction's blocks and entries are the point's lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_hvp_pooled<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    partners: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    lambdas: (&mut [impl DeviceSliceMut<f64>], usize),
    transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    pool: &HeldPool,
) -> Result<(Vec<ClassEnergies>, Vec<QdEmptyReport>)> {
    let (lambdas, frozen) = lambdas;
    let point = Point {
        gpu,
        counts,
        blocks,
        pairs,
        w,
        batch,
        frozen,
    };
    let lines = Lines {
        directions,
        partners,
    };
    let sinks = Sinks {
        bars,
        lambdas,
        transition,
    };
    partnered(&point, &lines, sinks, host, scratch, pool, false)
}

/// Returns the rows [`sc_effective_hamiltonian_hvp_pooled`]'s walk holds
/// at its most over the classes at once, a slab each.
///
/// They are a ket's own reads (N, H, Δ), its amplitudes, τ and multipliers
/// (P, Q, R) over the call; a direction's reads' derivatives, rays (T̄, η,
/// N^uu, H^uu), partner scores (five) and two amplitude rows a ket, and
/// three tangent rows an ordered pair; the base norms an ordered pair; and
/// the most a ket, a pair or a class's tangent takes in turn, 24 (a ket's
/// six rungs' reads, its two second tables and a partner's four). Per
/// finished class `22 n + 4 n (n − 1) + 24` slabs of its perturbers at
/// `states` n, and 18 of the largest class's, a partner's rung reads,
/// which take every class in turn. A step's `mem_budget` makes each
/// through its `Budget`.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_pool;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// // Seven finished classes at two states, 76 slabs each, and a partner's
/// // rung reads.
/// assert_eq!(sc_effective_hamiltonian_hvp_pool(&counts, 2).count(), 7 * 76 + 18);
/// // Srsi's 4 · 5 / 2 · 2 perturbers are the largest class's.
/// assert_eq!(sc_effective_hamiltonian_hvp_pool(&counts, 2).max(), Some(20));
/// ```
pub fn sc_effective_hamiltonian_hvp_pool(
    counts: &Counts,
    states: usize,
) -> impl Iterator<Item = usize> {
    let counts = *counts;
    let n = states;
    let each = 22 * n + 4 * n * n.saturating_sub(1) + 24;
    let finished = Class::ALL
        .into_iter()
        .filter(move |&c| c != Class::Sijrs && walked(c, &counts))
        .map(move |c| perturbers(c, &counts));
    let most = finished.clone().max().unwrap_or(0);
    finished
        .flat_map(move |len| std::iter::repeat_n(len, each))
        .chain(std::iter::repeat_n(most, 18))
        .filter(|&len| len > 0)
}
