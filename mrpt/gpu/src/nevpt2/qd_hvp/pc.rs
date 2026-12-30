//! Computes PC-QD's product over each ket's class product with its bras, and the
//! Schur lift on every model state.
//!
//! # PC-QD
//!
//! PC-QD's couplings run backwards in each ket's walk
//! ([`crate::nevpt2::pc_adjoint`], "PC-QD"), so their tangent is each ket's class
//! product with its bras beside it,
//! [`class_couplings_hvp_at`] (the
//! one body whose n = 1, weight-1 case is the one-root product), per
//! direction, ket J and class with a solve: J at W_JJ, each bra I's pair
//! (J, I) at W_IJ, every entry along its own direction, always with the
//! kept span's rotation ([`crate::nevpt2::pc_hvp`], "PC-QD"). Ket J's row of pairs'
//! transition bars' tangent is handed over after its classes, as the
//! reverse hands them, and Sijrs, which reads no RDM, is SC-QD's at tr W
//! above. Each ket's base walk is the caller's: the walk backwards that
//! gives the bars at the point keeps them (`class_couplings_walk` with its
//! report on and its matrices kept), as the one-root product's base walks
//! are its caller's, so no walk runs twice. PC has no empty perturbers. A
//! ket kept below [`KEPT`](crate::nevpt2::pc_lift::KEPT) in a class with a solve is refused before the
//! walk, naming the state and the class.
//!
//! **The Schur lift on every model state** is
//! [`pc_effective_hamiltonian_lifts`] (the gradient README's "The Schur
//! lift on every model state"), per direction, ket N and class with a
//! solve: [`class_couplings_lift`] along N's own path on the root set,
//! c_N(t) = e^{tK} c_N, K the generator of the raw {ċ_r} as the QD
//! products take it (u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s)). Its RDMs'
//! first derivative is the QD builders' tangent's own pair (N, N), and its
//! second
//!
//! ```text
//! Γ″ = Γ(K u_N, c_N) + Γ(c_N, K u_N) + 2 Γ(u_N, u_N),
//! K u_N = Σ_r [u_r (c_r·u_N) − c_r (ξ_r·u_N)],   ξ_r = u_r − Σ_s c_s (c_s·u_r),
//! ```
//!
//! which at n = 1 is the sphere's 2 Γ(u, u) − 2 |u|² Γ(c, c). Each ket is
//! lifted whatever W weighs it but one the direction moves only at round-off
//! (|u_N|² at most `dim ε²` of the largest |u_r|², reported as no lift), its ℓ reported per |u_N|² and t* in the
//! direction's own units, and its null modes' first-order overlap with
//! every other state's rows beside it ([`PcQdLifts`]).
//! [`PcQdLifts::refused`] gives the first (bra, ket, class) block past
//! [`LIFT_OVERLAP`] along a direction and its partner, the direction itself
//! without one, ket-major then bra then class as `cpp-final`'s product
//! stops at it; the error that names it is the caller's. The lifts are in
//! the point's sign gauge: within one run they repeat, and nothing
//! committed reads them.

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::walk_parts::sijrs_at_trace;
use crate::class;
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::adjoint::{put, read};
use crate::nevpt2::pc_adjoint::{Held, HeldField, matrices_len, transition_matrices_len};
use crate::nevpt2::pc_hvp::{Rotation, class_couplings_hvp_at, couplings_hvp_scratch};
use crate::nevpt2::pc_lift::{
    LIFT_OVERLAP, Lift, class_couplings_lift, kept_refusal, lift_scratch,
};
use crate::nevpt2::qd::states;
use crate::nevpt2::sc::{EnergyInputs, walked};
use crate::nevpt2::sc_adjoint::{EnergyBars, joined, transition_len};

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_hvp`] takes over `counts` for `states`
/// states at `batch`, `lwork` as [`couplings_hvp_scratch`]'s.
///
/// They are every other state's pair's transition dm1, dm2 and dm3 bars'
/// tangent, `(n − 1) (n_act² + n_act⁴ + n_act⁶)`, held across a ket's
/// classes, beside the most of each class's product of a ket with its `n −
/// 1` bras and Sijrs's ([`crate::nevpt2::sc_hvp::hvp_scratch`]'s).
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_hvp::couplings_hvp_scratch;
/// use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_hvp_scratch;
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (two, _) = pc_effective_hamiltonian_hvp_scratch(&counts, 2, Batch::Budget, 64).unwrap();
/// let (sr, _) = couplings_hvp_scratch(Class::Sr, &counts, Batch::Budget, 64, 1).unwrap();
/// assert!(two >= sr + 9 + 81 + 729);
/// ```
///
/// # Errors
/// [`couplings_hvp_scratch`]'s and
/// [`crate::nevpt2::sc_hvp::hvp_scratch`]'s.
pub fn pc_effective_hamiltonian_hvp_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let bras = states.saturating_sub(1);
    let sijrs = super::sc_hvp::hvp_scratch(Class::Sijrs, counts, batch)?;
    let (device, pinned) =
        Class::ALL
            .iter()
            .filter(|&&c| c != Class::Sijrs)
            .try_fold(sijrs, |(d, p), &class| {
                let (cd, cp) = couplings_hvp_scratch(class, counts, batch, lwork, bras)?;
                Ok::<_, Error>((d.max(cd), p.max(cp)))
            })?;
    Ok((bras * transition_len(counts.act) + device, pinned))
}

/// Builds the tangent of PC-QD-NEVPT2's couplings' bars along each of
/// `directions` (the module's "PC-QD").
///
/// It is the tangent of every bar
/// [`pc_effective_hamiltonian_adjoint`](crate::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major, symmetric or
/// not) over `pairs` (n × n row-major over the MO blocks `blocks` on gpu0,
/// every entry given) at `floor`, each added onto, as that reverse pass
/// lays them. Directions, `bars`, `lambdas` and `transition` are
/// [`sc_effective_hamiltonian_hvp`]'s: direction u's bars are `bars[u
/// n..(u + 1) n]` (the shared fields' onto the first's, state J's own
/// RDMs' onto the J-th's), its Λ's `lambdas.0[u]`, and each ordered pair's
/// transition dm1, dm2 and dm3 bars' tangent is handed to `transition(u,
/// J, I, [dm1, dm2, dm3])` after ket J's classes, the pair (J, I)'s
/// entry's, in row-major order, in `scratch` and queued on `gpu`'s stream,
/// overwritten by the next ket.
///
/// `bases` is each ket's base walks: per ket J and class in
/// [`Class::ALL`]'s order, the [`Held`] that
/// [`class_couplings_walk`](crate::nevpt2::pc_adjoint::class_couplings_walk) reports
/// of ket J at `W_JJ` with its bras, the pairs (J, I) at `W_IJ` in the
/// states' order, at `floor` and `pairs`' point (Sijrs's and a class with
/// no perturber's unread, [`Held::default`] say), and `store` the S, K and
/// S₁ each walk kept with its n − 1 bras' S^(J,I) and S₁^(J,I) after
/// them, ket after ket and class after class, [`matrices_len`] and n − 1
/// [`transition_matrices_len`] doubles each but Sijrs's: every walk at the
/// base inputs reads them. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_hvp_scratch`]'s doubles at syevd's work over
/// the classes' orders, `info` and `host_info` one `i32` each.
///
/// Per direction and ket it is
/// [`class_couplings_hvp_at`] of
/// each class with a solve, its bras beside it and the kept span's
/// rotation taken ([`Rotation::In`]), then Sijrs's at tr W. **A ket kept
/// below [`KEPT`](crate::nevpt2::pc_lift::KEPT)** of its metric's largest eigenvalue in a class with a
/// solve is refused before anything is enqueued, naming the state, the
/// class, its kept and the floor that would cut it.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::{GpuResources, Part};
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::pc_adjoint::Held;
/// use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_hvp;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
/// use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;
///
/// // Two states' product at W = u uᵀ and the default floor along one
/// // direction, each pair's transition bars' tangent kept as it comes.
/// #[expect(clippy::too_many_arguments)]
/// fn product(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: &[EnergyInputs<'_>],
///     bases: (&[Held], Part<'_, f64>),
///     direction: (&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>]),
///     u: [f64; 2],
///     bars: &mut [EnergyBars<'_>],
///     lambda: &mut [DeviceBuf<f64>],
///     kept: &mut [DeviceBuf<f64>],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
/// ) -> Result<()> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     pc_effective_hamiltonian_hvp(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         (Batch::Budget, 1e-10),
///         bases,
///         &[direction],
///         bars,
///         (lambda, 0),
///         |_, ket, bra, [_dm1, _dm2, dm3]| gpu.stream().copy_device(&mut kept[ket * 2 + bra], &dm3),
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
/// `bars` not n a direction, `lambdas` not one a direction, `bases` not
/// eight a ket, `store` not n kets' matrices, or a `scratch` under the
/// `n − 1` pairs' transition bars; `Numerical`, before anything is
/// enqueued, for a ket kept below [`KEPT`](crate::nevpt2::pc_lift::KEPT);
/// [`class_couplings_hvp_at`]'s,
/// with the ket's state in its context, the first to fail; Sijrs's walks'
/// and `transition`'s.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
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
    reason = "pc_effective_hamiltonian_adjoint's, the base walks and the directions"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_hvp<B, D, H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    (batch, floor): (Batch, f64),
    (bases, store): (&[Held<B>], Part<'_, f64>),
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    (lambdas, frozen): (&mut [impl DeviceSliceMut<f64>], usize),
    mut transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
) -> Status
where
    B: HeldField,
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(PC_WHO, &given)?;
    let mats: Vec<usize> = Class::ALL
        .iter()
        .map(|&c| {
            if c == Class::Sijrs {
                0
            } else {
                matrices_len(c, counts) + (n - 1) * transition_matrices_len(c, counts)
            }
        })
        .collect();
    let per_ket: usize = mats.iter().sum();
    let point = Product {
        gpu,
        counts,
        blocks,
        pairs,
        w,
        batch,
        floor,
        bases,
        store,
        frozen,
        n,
        mats,
        per_ket,
    };
    point.extents(directions, bars.len(), lambdas.len())?;
    // A ket kept below 1e-10 has no second derivative: refused before
    // anything is enqueued.
    kept_refusals(PC_WHO, n, counts, bases)?;
    let plen = transition_len(counts.act);
    let held = (n - 1) * plen;
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {} pairs' {held} transition bars",
            scratch.len(),
            n - 1
        )));
    }
    let (pair_bars, work) = split_at_mut(scratch, held);
    let mut tenants = Tenants {
        host,
        host_info,
        pair_bars,
        work,
        info,
    };
    let trace: f64 = (0..n).map(|j| w[j * n + j]).sum();
    for (u, &(dot_blocks, dot_entries)) in directions.iter().enumerate() {
        let along = Along {
            u,
            blocks: dot_blocks,
            entries: dot_entries,
        };
        let mut onto = Onto {
            set: &mut bars[u * n..(u + 1) * n],
            lambda: &mut lambdas[u],
        };
        for j in 0..n {
            point.ket(&along, j, &mut onto, &mut tenants, &mut transition)?;
        }
        if walked(Class::Sijrs, counts) {
            sijrs_at_trace(
                gpu,
                counts,
                (blocks, &pairs[0]),
                (dot_blocks, &dot_entries[0]),
                (batch, trace),
                &mut joined(&mut onto.set[0], None),
                (&mut *onto.lambda, frozen),
                tenants.host,
                &mut tenants.work,
            )?;
        }
    }
    Ok(())
}

/// What every ket of [`pc_effective_hamiltonian_hvp`] reads: the point, W,
/// the base walks with their store, and the store's layout.
struct Product<'a, S, B> {
    /// The guard.
    gpu: &'a GpuResources,
    /// The spaces.
    counts: &'a Counts,
    /// The point's MO blocks.
    blocks: &'a MoBlocks<S>,
    /// The point's entries, n × n row-major.
    pairs: &'a [EnergyInputs<'a>],
    /// W, n × n row-major.
    w: &'a [f64],
    /// The classes' batch.
    batch: Batch,
    /// The metric's floor.
    floor: f64,
    /// Each ket's base walks, eight a ket.
    bases: &'a [Held<B>],
    /// The matrices the base walks kept, ket after ket.
    store: Part<'a, f64>,
    /// The frozen core's count, Λ's.
    frozen: usize,
    /// The states.
    n: usize,
    /// Each class's doubles of `store` in a ket, in [`Class::ALL`]'s order.
    mats: Vec<usize>,
    /// A ket's doubles of `store`.
    per_ket: usize,
}

/// One direction of [`pc_effective_hamiltonian_hvp`]: its index, blocks and
/// entries.
struct Along<'a, D> {
    /// The direction's index.
    u: usize,
    /// Its MO blocks.
    blocks: &'a MoBlocks<D>,
    /// Its entries, n × n row-major.
    entries: &'a [EnergyInputs<'a>],
}

/// What one direction's product is added onto: its n bar sets and its Λ.
struct Onto<'a, 'b, L> {
    /// The direction's bar sets, a state each.
    set: &'a mut [EnergyBars<'b>],
    /// The direction's Λ.
    lambda: &'a mut L,
}

/// The host ends and the carved scratch of [`pc_effective_hamiltonian_hvp`].
struct Tenants<'a, 's, H, I, N> {
    /// The doubles' host end.
    host: &'a mut Option<H>,
    /// The solver's status' host end.
    host_info: &'a mut Option<I>,
    /// A ket's n − 1 pairs' transition bars' tangent.
    pair_bars: PartMut<'s, f64>,
    /// The classes' and Sijrs's scratch.
    work: PartMut<'s, f64>,
    /// The solver's status.
    info: &'a mut N,
}

impl<S: DeviceSlice<f64>, B: HeldField> Product<'_, S, B> {
    /// Refuses a W, a set of directions, of bars, of Λs, of base walks or a
    /// store that is not the states'.
    fn extents<D>(
        &self,
        directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
        bars: usize,
        lambdas: usize,
    ) -> Status {
        let (n, m) = (self.n, directions.len());
        if self.w.len() != n * n
            || m == 0
            || bars != m * n
            || lambdas != m
            || directions.iter().any(|(_, d)| d.len() != n * n)
            || self.bases.len() != n * Class::ALL.len()
            || self.store.len() != n * self.per_ket
        {
            return Err(Error::config(format!(
                "{PC_WHO}: {n} states take W of {} and, per direction, {} entries, {n} bar sets \
                 and one Λ, at least one direction, {} base walks and a store of {}; given W of \
                 {}, {m} directions, {} bar sets, {} Λs, {} base walks and a store of {}",
                n * n,
                n * n,
                n * Class::ALL.len(),
                n * self.per_ket,
                self.w.len(),
                bars,
                lambdas,
                self.bases.len(),
                self.store.len()
            )));
        }
        Ok(())
    }

    /// Adds ket `j`'s product along `along` onto `onto`: each class with a
    /// solve, its bras beside it, then its row's hand-off.
    #[track_caller]
    fn ket<D, L, H, I, N>(
        &self,
        along: &Along<'_, D>,
        j: usize,
        onto: &mut Onto<'_, '_, L>,
        tenants: &mut Tenants<'_, '_, H, I, N>,
        transition: &mut impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    ) -> Status
    where
        D: DeviceSlice<f64>,
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        N: DeviceSliceMut<i32>,
    {
        let Self {
            gpu,
            counts,
            pairs,
            w,
            n,
            ..
        } = *self;
        let at = |i: usize, j: usize| i * n + j;
        let _ket = scope!("ket product");
        gpu.stream().zero(&mut tenants.pair_bars)?;
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        // C_IJ reads the pair (J, I) and ket J.
        let bras: Vec<(&EnergyInputs<'_>, f64)> = others
            .iter()
            .map(|&i| (&pairs[at(j, i)], w[at(i, j)]))
            .collect();
        let dot_bras: Vec<&EnergyInputs<'_>> =
            others.iter().map(|&i| &along.entries[at(j, i)]).collect();
        let (first, rest) = onto.set.split_at_mut(1);
        let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
        let mut offset = j * self.per_ket;
        for (x, &class) in Class::ALL.iter().enumerate() {
            let len = self.mats[x];
            if class == Class::Sijrs || !walked(class, counts) {
                offset += len;
                continue;
            }
            class_couplings_hvp_at(
                gpu,
                class,
                counts,
                self.blocks,
                ((&pairs[at(j, j)], w[at(j, j)]), &bras),
                (along.blocks, &along.entries[at(j, j)], &dot_bras),
                (self.batch, self.floor, Rotation::In),
                (
                    &self.bases[j * Class::ALL.len() + x],
                    part(&self.store, offset, len),
                ),
                &mut on,
                &mut tenants.pair_bars,
                (&mut *onto.lambda, self.frozen),
                (&mut *tenants.host, &mut *tenants.host_info),
                &mut tenants.work,
                &mut *tenants.info,
            )
            .map_err(|e| e.with_context(format!("{PC_WHO}: state {j}")))?;
            offset += len;
        }
        self.hand_off(along.u, j, &others, &tenants.pair_bars, transition)
    }

    /// Hands ket `j`'s row of pairs' transition bars' tangent to
    /// `transition`, its bras `others` in the states' order.
    fn hand_off(
        &self,
        u: usize,
        j: usize,
        others: &[usize],
        pair_bars: &PartMut<'_, f64>,
        transition: &mut impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    ) -> Status {
        let act = self.counts.act;
        let (n2, n4) = (act * act, act.pow(4));
        let plen = transition_len(act);
        for (b, &i) in others.iter().enumerate() {
            let base = b * plen;
            transition(
                u,
                j,
                i,
                [
                    part(pair_bars, base, n2),
                    part(pair_bars, base + n2, n4),
                    part(pair_bars, base + n2 + n4, plen - n2 - n4),
                ],
            )?;
        }
        Ok(())
    }
}

/// Refuses, as `who`, the first of the `n` kets kept below
/// [`KEPT`](crate::nevpt2::pc_lift::KEPT) in a class with a solve, by its base
/// walk in `bases`.
fn kept_refusals<B>(who: &str, n: usize, counts: &Counts, bases: &[Held<B>]) -> Status {
    for j in 0..n {
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class != Class::Sijrs && walked(class, counts) {
                kept_refusal(class, &bases[j * Class::ALL.len() + x], Some(j))
                    .map_err(|e| e.with_context(who))?;
            }
        }
    }
    Ok(())
}

/// Holds one direction's Schur lifts on every model state (the module's
/// "PC-QD"), each class at its index in [`Class::ALL`].
///
/// Sijrs's, a class with no solve's and a ket with no null mode's [`Lift`]
/// are no lift, and their overlaps 0.
#[derive(Clone, Debug, PartialEq)]
pub struct PcQdLifts {
    /// `[N][class]`: ket N's lift along its own path, [`Lift::lift`] per
    /// |u_N|² (0 where u_N is) and [`Lift::step`] in the direction's own
    /// units.
    pub lifts: Vec<[Lift; 8]>,
    /// `[N][M][class]`: ket N's null modes' first-order overlap with bra
    /// M's rows, in units of its round-off ([`class_couplings_lift`]); 0 at
    /// M = N.
    pub overlaps: Vec<Vec<[f64; 8]>>,
}

/// A block a direction and its partner refuse ([`PcQdLifts::refused`]):
/// the coupling (bra, ket)'s first class past [`LIFT_OVERLAP`] along both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftBlock {
    /// The bra M.
    pub bra: usize,
    /// The ket N, whose null modes lift.
    pub ket: usize,
    /// The class.
    pub class: Class,
    /// The ket's t* in the class along the direction and along its
    /// partner.
    pub steps: [f64; 2],
}

impl PcQdLifts {
    /// The block this direction and `partner`'s refuse, if any: the first
    /// (bra, ket, class) whose overlap is past [`LIFT_OVERLAP`] along both,
    /// ket-major, then bra, then class in [`Class::ALL`]'s order, with both
    /// t* (the gradient README's "The refusal"; `cpp-final`'s
    /// `qd_pc_hessian_product` stops at it). One class past the bar is the
    /// block's refusal; the other classes' overlaps stay in the lifts, so
    /// the refusal names one, as `cpp-final`'s does. A direction
    /// with no partner is its own: pass `self`. At most one block.
    ///
    /// ```
    /// use fb_mrpt::nevpt2::pc_lift::{LIFT_OVERLAP, Lift};
    /// use fb_mrpt::nevpt2::qd_hvp::PcQdLifts;
    /// use fb_mrpt::class::Class;
    ///
    /// let none = Lift { null: 0, lift: 0.0, step: f64::INFINITY };
    /// let mut lifts = PcQdLifts { lifts: vec![[none; 8]; 2], overlaps: vec![vec![[0.0; 8]; 2]; 2] };
    /// lifts.overlaps[1][0][7] = 2.0 * LIFT_OVERLAP;
    /// lifts.overlaps[1][0][3] = 2.0 * LIFT_OVERLAP;
    /// let blocks = lifts.refused(&lifts);
    /// assert_eq!(blocks.len(), 1);
    /// assert_eq!((blocks[0].bra, blocks[0].ket, blocks[0].class), (0, 1, Class::Sijr));
    /// ```
    #[must_use]
    pub fn refused(&self, partner: &Self) -> Vec<LiftBlock> {
        let n = self.overlaps.len();
        for ket in 0..n {
            for bra in (0..n).filter(|&b| b != ket) {
                for (x, &class) in Class::ALL.iter().enumerate() {
                    let along = |l: &Self| {
                        l.overlaps
                            .get(ket)
                            .and_then(|o| o.get(bra))
                            .is_some_and(|o| o[x] > LIFT_OVERLAP)
                    };
                    if along(self) && along(partner) {
                        let step = |l: &Self| l.lifts.get(ket).map_or(f64::INFINITY, |s| s[x].step);
                        return Vec::from([LiftBlock {
                            bra,
                            ket,
                            class,
                            steps: [step(self), step(partner)],
                        }]);
                    }
                }
            }
        }
        Vec::new()
    }
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_lifts`] takes over `counts` for `states`
/// roots of `dim` determinants, `lwork` syevd's work over the classes'
/// orders.
///
/// They are the path's second derivative's dm1, dm2 and dm3 and one more
/// set, the generators' U and K u_N, four `n × n` coefficient blocks and a
/// ket's two coefficient columns of `n`, then the larger of `trans_rdm3`'s
/// one-determinant tile and the largest [`lift_scratch`].
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_lift::lift_scratch;
/// use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_lifts_scratch;
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (device, _) = pc_effective_hamiltonian_lifts_scratch(&counts, 9, 2, 64).unwrap();
/// assert!(device > lift_scratch(Class::Sr, &counts, 64).unwrap().0);
/// ```
///
/// # Errors
/// [`lift_scratch`]'s.
pub fn pc_effective_hamiltonian_lifts_scratch(
    counts: &Counts,
    dim: usize,
    states: usize,
    lwork: usize,
) -> Result<(usize, usize)> {
    let n = counts.act;
    let (mut lift, mut pinned) = (
        rdm3_scratch_len(n, dim, 1, Parity::None),
        5 * states * states,
    );
    for &class in Class::ALL.iter().filter(|&&c| c != Class::Sijrs) {
        let (d, p) = lift_scratch(class, counts, lwork)?;
        lift = lift.max(d);
        pinned = pinned.max(p);
    }
    let rdms = n.pow(2) + n.pow(4) + n.pow(6);
    Ok((
        2 * rdms + dim * (states + 1) + 4 * states * states + 2 * states + lift,
        pinned,
    ))
}

/// Returns each direction's Schur lifts on every model state (the module's
/// "PC-QD").
///
/// They are, per direction, ket N and class with a solve,
/// [`class_couplings_lift`] of N at its own entry of `pairs` (n × n
/// row-major, as [`pc_effective_hamiltonian_hvp`]'s) along N's own path on
/// the root set, its bras every other state's pairs (N, M), over `bases`,
/// [`pc_effective_hamiltonian_hvp`]'s base walks, at `floor`. `roots` is
/// the model states c_r, `dim × n` column-major and orthonormal, and
/// direction u is its n² entries' tangents in `pairs`' layout (dm1, dm2
/// and dm3 alone read) and its raw ċ, laid as `roots`. `strings` are the
/// CI's α and β strings. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_lifts_scratch`]'s doubles at syevd's work
/// over the classes' orders, `info` and `host_info` one `i32` each. It
/// synchronizes at each read back.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n,
/// `bases` not eight a ket, `roots` not n vectors, a direction not n²
/// entries or its ċ not `roots`' length, or a `scratch` or `host` under its
/// size; `Numerical` for a ket kept below [`KEPT`](crate::nevpt2::pc_lift::KEPT), naming the state and
/// the class; [`class_couplings_lift`]'s, with the ket's state in its
/// context; `trans_rdm3`'s.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "the point, its base walks, the roots, the directions and the tenants"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the generators, then per ket its path and its classes"
)]
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "small scratch: the report, a lift and an overlap per state, class and direction"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_lifts<B, H, I>(
    gpu: &GpuResources,
    (counts, strings): (&Counts, (&DeviceStringSet, &DeviceStringSet)),
    pairs: &[EnergyInputs<'_>],
    (bases, floor): (&[Held<B>], f64),
    roots: Part<'_, f64>,
    directions: &[(&[EnergyInputs<'_>], Part<'_, f64>)],
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
) -> Result<Vec<PcQdLifts>>
where
    B: Deref<Target = [f64]>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(LIFT_WHO, &given)?;
    let dim = roots.len() / n;
    let mut lwork = 0;
    for &class in Class::ALL.iter().filter(|&&c| c != Class::Sijrs) {
        lwork = lwork.max(gpu.syevd_lwork(class::sizes(class, counts).0)?);
    }
    let (need, pinned) = pc_effective_hamiltonian_lifts_scratch(counts, dim, n, lwork)?;
    let room = host.as_ref().map_or(0, HostSlice::len);
    if dim * n != roots.len()
        || dim == 0
        || bases.len() != n * Class::ALL.len()
        || directions
            .iter()
            .any(|(e, c)| e.len() != n * n || c.len() != roots.len())
        || scratch.len() < need
        || room < pinned
        || info.is_empty()
    {
        return Err(Error::config(format!(
            "{LIFT_WHO}: {n} states take {} roots' doubles, {} base walks and, per direction, {} \
             entries and a ċ of the roots' length, a scratch of {need} and a host end of {pinned}; \
             given {} roots' doubles, {} base walks, a scratch of {} and a host end of {room}",
            n * dim.max(1),
            n * Class::ALL.len(),
            n * n,
            roots.len(),
            bases.len(),
            scratch.len()
        )));
    }
    for j in 0..n {
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class != Class::Sijrs && walked(class, counts) {
                kept_refusal(class, &bases[j * Class::ALL.len() + x], Some(j))
                    .map_err(|e| e.with_context(LIFT_WHO))?;
            }
        }
    }
    let act = counts.act;
    let lens = [act * act, act.pow(4), act.pow(6)];
    let rdms: usize = lens.iter().sum();
    let at = |i: usize, j: usize| i * n + j;
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let fits = |x: usize| {
        i32::try_from(x).map_err(|_| {
            Error::config(format!(
                "{LIFT_WHO}: {x} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (di, ni) = (fits(dim)?, fits(n)?);
    let (mut second, mut rest) = split_at_mut(scratch, rdms);
    let (mut other, mut rest) = split_at_mut(&mut rest, rdms);
    let (mut gens, mut rest) = split_at_mut(&mut rest, dim * n);
    let (mut ku, mut rest) = split_at_mut(&mut rest, dim);
    let (mut gram, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut cu, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut uu, mut rest) = split_at_mut(&mut rest, n * n);
    // sym(Cᵀ Ċ)'s n², then a ket's a and b, n each: n² + 2n, which is
    // past 2 n² at one root.
    let (mut coef, mut work) = split_at_mut(&mut rest, n * n + 2 * n);
    let mut out = Vec::with_capacity(directions.len());
    for &(entries, c_dot) in directions {
        // U = Ċ − C sym(Cᵀ Ċ): the generators' u_r.
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &roots, di, &c_dot, di, 0.0, &mut gram, ni,
        )?;
        let g = read(gpu, host, &gram)?;
        let sym = (0..n * n).map(|k| 0.5 * (g[k] + g[(k % n) * n + k / n]));
        put(gpu, host, &mut part_mut(&mut coef, 0, n * n), sym)?;
        gpu.stream().copy_device(&mut gens, &c_dot)?;
        let sym = part(&coef, 0, n * n);
        gpu.gemm(
            OP_N, OP_N, di, ni, ni, -1.0, &roots, di, &sym, ni, 1.0, &mut gens, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &roots, di, &gens, di, 0.0, &mut cu, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &gens, di, &gens, di, 0.0, &mut uu, ni,
        )?;
        let (cu_h, uu_h) = (read(gpu, host, &cu)?, read(gpu, host, &uu)?);
        let mut lifts = vec![[NO_LIFT; 8]; n];
        let mut overlaps = vec![vec![[0.0; 8]; n]; n];
        // A ket the direction moves only at its round-off has no path.
        let moved = (0..n).map(|r| uu_h[r + r * n]).fold(0.0, f64::max);
        let still = f64::EPSILON.powi(2) * dim as f64 * moved;
        for ket in 0..n {
            if uu_h[ket + ket * n] <= still {
                continue;
            }
            let _ket = scope!("ket lift");
            // K u_N = U a − C b: a_r = c_r·u_N, b_r = ξ_r·u_N.
            let a = (0..n).map(|r| cu_h[r + ket * n]);
            let b = (0..n).map(|r| {
                uu_h[r + ket * n]
                    - (0..n)
                        .map(|s| cu_h[s + r * n] * cu_h[s + ket * n])
                        .sum::<f64>()
            });
            put(
                gpu,
                host,
                &mut part_mut(&mut coef, n * n, 2 * n),
                a.chain(b),
            )?;
            let (a, b) = (part(&coef, n * n, n), part(&coef, n * n + n, n));
            gpu.gemv(OP_N, di, ni, 1.0, &gens, di, &a, 0.0, &mut ku)?;
            gpu.gemv(OP_N, di, ni, -1.0, &roots, di, &b, 1.0, &mut ku)?;
            let c_n = part(&roots, ket * dim, dim);
            let u_n = part(&gens, ket * dim, dim);
            let ku_n = part(&ku, 0, dim);
            // Γ″ = Γ(K u_N, c_N) + Γ(c_N, K u_N) + 2 Γ(u_N, u_N).
            for (k, (bra, side, alpha)) in
                [(&ku_n, &c_n, 0.0), (&c_n, &ku_n, 1.0), (&u_n, &u_n, 2.0)]
                    .into_iter()
                    .enumerate()
            {
                let into = if k == 0 { &mut second } else { &mut other };
                let (mut g1, mut rest) = split_at_mut(into, lens[0]);
                let (mut g2, mut g3) = split_at_mut(&mut rest, lens[1]);
                trans_rdm3(
                    gpu,
                    strings,
                    (bra, side),
                    (Parity::None, Parity::None),
                    (&mut g1, &mut g2, &mut g3),
                    &mut work,
                )?;
                if k > 0 {
                    let whole = Block::whole(&[rdms]);
                    permute(gpu, alpha, (&other, &whole), 1.0, (&mut second, &whole))?;
                }
            }
            let norm2 = uu_h[ket + ket * n];
            let own = &entries[at(ket, ket)];
            let others: Vec<usize> = (0..n).filter(|&m| m != ket).collect();
            let bras: Vec<(&EnergyInputs<'_>, &EnergyInputs<'_>)> = others
                .iter()
                .map(|&m| (&pairs[at(ket, m)], &entries[at(ket, m)]))
                .collect();
            let path = (
                (own.dm1, own.dm2, own.dm3),
                (
                    part(&second, 0, lens[0]),
                    part(&second, lens[0], lens[1]),
                    part(&second, lens[0] + lens[1], lens[2]),
                ),
            );
            for (x, &class) in Class::ALL.iter().enumerate() {
                if class == Class::Sijrs || !walked(class, counts) {
                    continue;
                }
                let (lift, by_bra) = class_couplings_lift(
                    gpu,
                    (class, counts),
                    (&pairs[at(ket, ket)], &bras),
                    path,
                    (&bases[ket * Class::ALL.len() + x], floor, ket),
                    (&mut *host, &mut *host_info),
                    &mut work,
                    &mut *info,
                )
                .map_err(|e| e.with_context(format!("{LIFT_WHO}: state {ket}")))?;
                lifts[ket][x] = Lift {
                    lift: if norm2 > 0.0 { lift.lift / norm2 } else { 0.0 },
                    ..lift
                };
                for (&m, o) in others.iter().zip(by_bra) {
                    overlaps[ket][m][x] = o;
                }
            }
        }
        out.push(PcQdLifts { lifts, overlaps });
    }
    Ok(out)
}

/// [`pc_effective_hamiltonian_lifts`]' name in its errors.
const LIFT_WHO: &str = "nevpt2::pc_effective_hamiltonian_lifts";

/// No null mode, so no lift.
pub(super) const NO_LIFT: Lift = Lift {
    null: 0,
    lift: 0.0,
    step: f64::INFINITY,
};

/// [`pc_effective_hamiltonian_hvp`]'s name in its errors.
const PC_WHO: &str = "nevpt2::pc_effective_hamiltonian_hvp";
