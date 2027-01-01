//! Builds SC-QD-NEVPT2's third order: the second derivative of the couplings'
//! bars along a line of every pair's inputs.
//!
//! # The walk
//!
//! Each ket's own reads and each ordered pair's norms at zero multipliers,
//! then each ket's shifted own passes at its base multipliers (along ẋ by
//! the even stencil, along ẍ by the odd one), which give its c's jet; then
//! per ordered pair its passes along ẋ at 2Ḃ, which read Ṫ and ∂²T, along
//! ẋ at B by the even stencil, along ẍ at B, which read ∂_ẍ T, and its base
//! pass at B̈ and the even stencil's centre times B: its transition dm1, dm2
//! and dm3 bars' second tangent, which the pair's passes alone write,
//! handed to the callback before the next pair. Then each ket's passes
//! along ẋ at 2ṁ and its base pass at m̈ and the centre times m, and
//! Sijrs, which reads no RDM, as [`class_energy_second`] at weight tr W.
//! The shared fields' bars land on the first state's set, each state's own
//! RDMs' on its own, as the reverse pass lays them. Twenty walks of each
//! finished class a ket and an ordered pair, fourteen when ẍ moves none of
//! the entry's inputs.
//!
//! # Empty perturbers
//!
//! A ket's perturber its energy's guard drops (|N| ≤ 1e-14 on its own
//! tables) takes no multiplier at any order in any coupling with that ket,
//! as the energy leaves it: the ray's limit has no third-order form, and a
//! coordinate that populates one is refused by the cubic
//! (`docs/nevpt2_cubic.md`, "Where there is no cubic"). The call reports
//! each one's N̈ along the line, its population, and each coupling whose
//! bra's tuple is populated where its ket's is empty with the coupling's
//! first order there, Ṫ̄ (Eq. `qd-scfail`), for the caller's refusal
//! ([`QdSecondEmpty`]).
//!
//! [`class_energy_second`]: crate::nevpt2::sc_second::class_energy_second

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, split_at_mut,
};

use super::jets::amplitudes;
use super::{Scratch, TraceLine, sijrs_second_at_trace};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::qd::states;
use crate::nevpt2::sc::{ClassEnergies, perturbers, walked};
use crate::nevpt2::sc_adjoint::transition_len;
use crate::nevpt2::sc_hvp::{class_energies_hvp_scratch, shifted_lens};
use crate::nevpt2::sc_second::{Jet, second_scratch};

mod stages;

use self::stages::{SecondLine, Tenants};

const WHO: &str = "nevpt2::sc_effective_hamiltonian_second";

/// Returns the `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_second`] takes over `counts` at `batch` with
/// `frozen` frozen orbitals before the correlated frame.
///
/// They are one ordered pair's transition dm1, dm2 and dm3 bars, `n_act² +
/// n_act⁴ + n_act⁶`, beside the larger of
/// [`class_energies_hvp_scratch`]'s, whose shifted inputs and reverse
/// every finished class's walks take in turn, and Sijrs's
/// [`second_scratch`] beside a Λ of its own, `n_aux n_mo²`, which Sijrs's
/// bars land on before they are taken at tr W.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_scratch;
/// use fb_mrpt::nevpt2::qd_second::sc_effective_hamiltonian_second_scratch;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_second::second_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (hvp, _) = sc_effective_hamiltonian_hvp_scratch(&counts, Batch::Budget).unwrap();
/// let (sijrs, _) = second_scratch(Class::Sijrs, &counts, Batch::Budget).unwrap();
/// let (second, pinned) =
///     sc_effective_hamiltonian_second_scratch(&counts, Batch::Budget, 1).unwrap();
/// // One pair's transition bars, beside the walks' or Sijrs's and a Λ over
/// // one frozen and nine correlated orbitals.
/// let pair = 9 + 81 + 729;
/// assert!(second >= hvp && second >= pair + sijrs + 10 * 10 * 10 && pinned >= 8);
/// ```
///
/// # Errors
/// [`class_energies_hvp_scratch`]'s and [`second_scratch`]'s.
pub fn sc_effective_hamiltonian_second_scratch(
    counts: &Counts,
    batch: Batch,
    frozen: usize,
) -> Result<(usize, usize)> {
    let (walks, walks_pinned) = class_energies_hvp_scratch(counts, batch)?;
    let (sijrs, sijrs_pinned) = second_scratch(Class::Sijrs, counts, batch)?;
    let lambda = counts.aux * (frozen + counts.core + counts.act + counts.virt).pow(2);
    Ok((
        transition_len(counts.act) + walks.max(lambda + sijrs),
        walks_pinned.max(sijrs_pinned),
    ))
}

/// What [`sc_effective_hamiltonian_second`]'s line did with the empty
/// perturbers (the module's "Empty perturbers").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QdSecondEmpty {
    /// Per ket, in the states' order, each perturber its own tables' guard
    /// drops: its class, its index in the amplitudes' order and its N̈ along
    /// the line.
    pub kets: Vec<Vec<(Class, usize, f64)>>,
    /// Each coupling (bra, ket) whose bra's tuple is populated where its
    /// ket's is empty: the bra, the ket, the class, the tuple and Ṫ̄, the
    /// mean of the two ordered pairs' T tangents along the line.
    pub couplings: Vec<(usize, usize, Class, usize, f64)>,
}

/// Builds the second derivative of SC-QD-NEVPT2's couplings' bars along
/// the line whose first and second tangents are `line`'s (the parent's
/// three terms).
///
/// It is the second derivative of every bar
/// [`sc_effective_hamiltonian_adjoint`](crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs` (n
/// × n row-major over the MO blocks `blocks` on gpu0, every entry given),
/// each added onto, as that reverse pass lays them. Each tangent is its
/// blocks' and n² entries' tangents in `pairs`' layout (δ's unread, every
/// entry's shared fields the same, a transition's f3ca and f3ac unread);
/// the bars are `bars` (the shared fields' onto the first's, state J's own
/// RDMs' onto the J-th's), Λ's `lambda` (Λ's layout, the frozen orbitals
/// before the correlated frame), and each ordered pair's transition dm1,
/// dm2 and dm3 bars' second tangent is handed to `transition(bra, ket,
/// [dm1, dm2, dm3])`, in `scratch` and queued on `gpu`'s stream,
/// overwritten by the next pair. `scratch` and `host` hold
/// [`sc_effective_hamiltonian_second_scratch`]'s doubles at the frozen
/// count. It returns the forward's n² elements, as
/// [`sc_effective_hamiltonian`](crate::nevpt2::qd::sc_effective_hamiltonian) gives
/// them, from the base reads, and the empty perturbers' report.
///
/// It walks each finished class twenty times a ket and twenty times an
/// ordered pair, and Sijrs twenty, synchronizing a few times a slab.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, a tangent not n² entries, `bars` not n sets,
/// or a `scratch` under one pair's transition bars and a Λ; `Numerical` when
/// a one-function class is one at some rung and not at another; the
/// reverse's errors, the first walk's to fail, and `transition`'s.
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
    [line.0, line.1].iter().all(|(b, d)| {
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
    "each tangent's blocks and entries are the point's lengths"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_second<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    line: (
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
    ),
    bars: &mut [EnergyBars<'_>],
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    mut transition: impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<ClassEnergies>, QdSecondEmpty)> {
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let (first, second) = line;
    if w.len() != n * n || bars.len() != n || first.1.len() != n * n || second.1.len() != n * n {
        return Err(Error::config(format!(
            "{WHO}: {n} states take W of {} and, per tangent, {} entries, and {n} bar sets; \
             given W of {}, tangents of {} and {} entries and {} bar sets",
            n * n,
            n * n,
            w.len(),
            first.1.len(),
            second.1.len(),
            bars.len()
        )));
    }
    let pair_len = transition_len(counts.act);
    if scratch.len() < pair_len + lambda.len() {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under one pair's {pair_len} transition bars and \
             Sijrs's own Λ of {}",
            scratch.len(),
            lambda.len()
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, pair_len);
    let lens = shifted_lens(counts);
    let finished: Vec<Class> = Class::ALL
        .iter()
        .copied()
        .filter(|&c| c != Class::Sijrs && walked(c, counts))
        .collect();
    let sizes: Vec<usize> = finished.iter().map(|&c| perturbers(c, counts)).collect();
    let run = SecondLine {
        gpu,
        counts,
        blocks,
        pairs,
        w,
        batch,
        first,
        second,
        n,
        finished: &finished,
        sizes: &sizes,
        lens: &lens,
    };
    let mut tenants = Tenants {
        bars,
        pair_bars: &mut pair_bars,
        scratch: Scratch {
            lambda,
            frozen,
            host,
            work: &mut work,
        },
    };

    // The base reads: each ket's own tables and each ordered pair's norms,
    // at zero multipliers.
    let own = run.ket_reads(&mut tenants)?;
    let mut norms = run.pair_reads(&mut tenants)?;
    // Each ket's shifted own passes at its base multipliers: Ḟ and ∂²F along
    // ẋ by the even stencil, ∂_ẍ F along ẍ by the odd one; its c's jet.
    let kets = run.ket_shifted(&own, &norms, &mut tenants)?;
    // Each ket's amplitudes' jet, per class.
    let c: Vec<Vec<Vec<Jet>>> = kets
        .jets
        .iter()
        .map(|ket| ket.iter().map(amplitudes).collect())
        .collect();

    // Each ordered pair: along ẋ at 2Ḃ, which reads Ṫ and ∂²T; along ẋ at B
    // by the even stencil; along ẍ at B, which reads ∂_ẍ T; its base pass
    // at B̈ and the centre times B; its transition bars handed over.
    run.pair_second(&c, &mut norms, &mut transition, &mut tenants)?;

    // Each ket's passes along ẋ at 2ṁ and its base pass at m̈ and the
    // centre times m.
    run.ket_second(&kets, &norms, &mut tenants)?;

    // Sijrs, which reads no RDM, at tr W.
    let trace: f64 = (0..n).map(|j| w[j * n + j]).sum();
    let sijrs = sijrs_second_at_trace(
        gpu,
        counts,
        &TraceLine {
            blocks,
            inputs: &pairs[0],
            first: (first.0, &first.1[0]),
            second: (second.0, &second.1[0]),
            batch,
            trace,
        },
        &mut tenants.bars[0],
        tenants.scratch.lend(),
    )?;

    // The empty perturbers' report.
    let report = run.empty(&kets.jets, &norms);

    // The elements, from the base reads: the diagonal's Σ N c, the
    // couplings' Σ T̄ c of their ket.
    let out = run.elements(&own, &norms, &c, &sijrs)?;
    Ok((out, report))
}
