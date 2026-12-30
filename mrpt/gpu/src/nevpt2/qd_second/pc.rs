//! Builds PC-QD-NEVPT2's third order: the second derivative of the couplings'
//! bars along a line of every pair's inputs.
//!
//! # PC-QD
//!
//! PC's couplings read each ket's one solve ([`super::qd_hvp`], "PC-QD"),
//! so the line is per ket J [`class_couplings_second`] of each class with a
//! solve, J at `W_JJ` with its bras beside it, the pairs (J, I) at `W_IJ`,
//! over J's base walks and the kept span's rotation taken
//! ([`Rotation::In`]), every pair at the caller's floor: Ë of J's row of
//! couplings, its bras' transition dm1, dm2 and dm3 bars' second tangent
//! handed to the callback after J's classes. Then Sijrs, which reads no
//! RDM, as [`class_energy_second`] at weight tr W, as SC's. It is
//! [`super::qd_hvp`]'s `pc_effective_hamiltonian_hvp` with the class
//! product's second line tangent in its place; the lifts a cubic's caller
//! refuses by are the Hessian's
//! [`pc_effective_hamiltonian_lifts`](super::qd_hvp::pc_effective_hamiltonian_lifts),
//! unchanged.
//!
//! [`super::qd_hvp`]: crate::nevpt2::qd_hvp
//! [`class_energy_second`]: crate::nevpt2::sc_second::class_energy_second

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, split_at_mut,
};
use fb_core_gpu::scope;

use super::{Scratch, TraceLine, sijrs_second_at_trace};
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint::{Held, HeldField, matrices_len, transition_matrices_len};
use crate::nevpt2::pc_hvp::{Rotation, couplings_hvp_scratch};
use crate::nevpt2::pc_lift::kept_refusal;
use crate::nevpt2::pc_second::class_couplings_second;
use crate::nevpt2::qd::states;
use crate::nevpt2::sc::{EnergyInputs, walked};
use crate::nevpt2::sc_adjoint::{EnergyBars, joined, transition_len};
use crate::nevpt2::sc_second::second_scratch;

const PC_WHO: &str = "nevpt2::pc_effective_hamiltonian_second";

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_second`] takes over `counts` for `states`
/// states at `batch` with `frozen` frozen orbitals before the correlated
/// frame.
///
/// `lwork` is as [`couplings_hvp_scratch`]'s. They are every other state's
/// pair's transition dm1, dm2 and dm3 bars' second tangent, `(n − 1)
/// (n_act² + n_act⁴ + n_act⁶)`, held across a ket's classes, beside the
/// most of each class's [`couplings_hvp_scratch`] at its `n − 1` bras,
/// which [`class_couplings_second`] takes, and Sijrs's [`second_scratch`]
/// beside a Λ of its own, `n_aux n_mo²`.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_hvp::couplings_hvp_scratch;
/// use fb_mrpt::nevpt2::qd_second::pc_effective_hamiltonian_second_scratch;
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (three, _) =
///     pc_effective_hamiltonian_second_scratch(&counts, 3, Batch::Budget, 64, 0).unwrap();
/// let (sr, _) = couplings_hvp_scratch(Class::Sr, &counts, Batch::Budget, 64, 2).unwrap();
/// // Two bras' transition bars beside Sr's with its two bras.
/// assert!(three >= 2 * (9 + 81 + 729) + sr);
/// ```
///
/// # Errors
/// [`couplings_hvp_scratch`]'s and [`second_scratch`]'s.
pub fn pc_effective_hamiltonian_second_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
    frozen: usize,
) -> Result<(usize, usize)> {
    let bras = states.saturating_sub(1);
    let (sijrs, sijrs_pinned) = second_scratch(Class::Sijrs, counts, batch)?;
    let lambda = counts.aux * (frozen + counts.core + counts.act + counts.virt).pow(2);
    let (device, pinned) = Class::ALL.iter().filter(|&&c| c != Class::Sijrs).try_fold(
        (lambda + sijrs, sijrs_pinned),
        |(d, p), &class| {
            let (cd, cp) = couplings_hvp_scratch(class, counts, batch, lwork, bras)?;
            Ok::<_, Error>((d.max(cd), p.max(cp)))
        },
    )?;
    Ok((bras * transition_len(counts.act) + device, pinned))
}

/// Builds the second derivative of PC-QD-NEVPT2's couplings' bars along
/// the line whose first and second tangents are `line`'s (the module's
/// "PC-QD").
///
/// It is the second derivative of every bar
/// [`pc_effective_hamiltonian_adjoint`](crate::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs` (n
/// × n row-major over the MO blocks `blocks` on gpu0, every entry given)
/// at `floor`, each added onto, as that reverse pass lays them. Each
/// tangent is its blocks' and n² entries' tangents in `pairs`' layout (δ's
/// unread); the bars are `bars` (the shared fields' onto the first's,
/// state J's own RDMs' onto the J-th's), Λ's `lambda` (Λ's layout, the
/// frozen orbitals before the correlated frame), and each ordered pair's
/// transition dm1, dm2 and dm3 bars' second tangent is handed to
/// `transition(J, I, [dm1, dm2, dm3])` after ket J's classes, the pair (J,
/// I)'s entry's, in `scratch` and queued on `gpu`'s stream, overwritten by
/// the next ket.
///
/// `bases` and `store` are
/// [`pc_effective_hamiltonian_hvp`](crate::nevpt2::qd_hvp::pc_effective_hamiltonian_hvp)'s:
/// per ket J and class in [`Class::ALL`]'s order the [`Held`] that
/// [`class_couplings_walk`](crate::nevpt2::pc_adjoint::class_couplings_walk)
/// reports of J at `W_JJ` with its bras at `W_IJ` at `floor` and `pairs`'
/// point (Sijrs's and a class with no perturber's unread), and the S, K
/// and S₁ each walk kept with its n − 1 bras' S^(J,I) and S₁^(J,I) after
/// them, ket after ket and class after class. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_second_scratch`]'s doubles at the frozen
/// count and syevd's work over the classes' orders, `info` and
/// `host_info` one `i32` each. **A ket kept below
/// [`KEPT`](crate::nevpt2::pc_lift::KEPT)** of its metric's largest eigenvalue in a
/// class with a solve is refused before anything is enqueued, naming the
/// state, the class, its kept and the floor that would cut it.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, a tangent not n² entries, `bars` not n sets,
/// `bases` not eight a ket, `store` not n kets' matrices, or a `scratch`
/// under the `n − 1` pairs' transition bars and Sijrs's Λ; `Numerical`,
/// before anything is enqueued, for a ket kept below
/// [`KEPT`](crate::nevpt2::pc_lift::KEPT); [`class_couplings_second`]'s, with the
/// ket's state in its context, the first to fail; Sijrs's and
/// `transition`'s.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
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
    reason = "pc_effective_hamiltonian_hvp's, the line in the directions' place"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's two tangents, each as pc_effective_hamiltonian_hvp's direction"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the checks, then each ket's classes and its row's hand-off, and Sijrs"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_second<B, D, H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    (batch, floor): (Batch, f64),
    (bases, store): (&[Held<B>], Part<'_, f64>),
    line: (
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
        (&MoBlocks<D>, &[EnergyInputs<'_>]),
    ),
    bars: &mut [EnergyBars<'_>],
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    mut transition: impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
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
    let (first, second) = line;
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
    if w.len() != n * n
        || bars.len() != n
        || first.1.len() != n * n
        || second.1.len() != n * n
        || bases.len() != n * Class::ALL.len()
        || store.len() != n * per_ket
    {
        return Err(Error::config(format!(
            "{PC_WHO}: {n} states take W of {} and, per tangent, {} entries, {n} bar sets, {} \
             base walks and a store of {}; given W of {}, tangents of {} and {} entries, {} bar \
             sets, {} base walks and a store of {}",
            n * n,
            n * n,
            n * Class::ALL.len(),
            n * per_ket,
            w.len(),
            first.1.len(),
            second.1.len(),
            bars.len(),
            bases.len(),
            store.len()
        )));
    }
    // A ket kept below 1e-10 has no second derivative: refused before
    // anything is enqueued.
    for j in 0..n {
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class != Class::Sijrs && walked(class, counts) {
                kept_refusal(class, &bases[j * Class::ALL.len() + x], Some(j))
                    .map_err(|e| e.with_context(PC_WHO))?;
            }
        }
    }
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let plen = transition_len(act);
    let held = (n - 1) * plen;
    if scratch.len() < held + lambda.len() {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {} pairs' {held} transition bars and \
             Sijrs's own Λ of {}",
            scratch.len(),
            n - 1,
            lambda.len()
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, held);
    let at = |i: usize, j: usize| i * n + j;
    let of_state = |j: usize| move |e: Error| e.with_context(format!("{PC_WHO}: state {j}"));
    for j in 0..n {
        let _ket = scope!("ket second");
        gpu.stream().zero(&mut pair_bars)?;
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        // C_IJ reads the pair (J, I) and ket J.
        let bras: Vec<(&EnergyInputs<'_>, f64)> = others
            .iter()
            .map(|&i| (&pairs[at(j, i)], w[at(i, j)]))
            .collect();
        let [u_bras, a_bras]: [Vec<&EnergyInputs<'_>>; 2] =
            [first.1, second.1].map(|d| others.iter().map(|&i| &d[at(j, i)]).collect());
        let (head, rest) = bars.split_at_mut(1);
        let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
        let mut offset = j * per_ket;
        for (x, &class) in Class::ALL.iter().enumerate() {
            let len = mats[x];
            if class == Class::Sijrs || !walked(class, counts) {
                offset += len;
                continue;
            }
            class_couplings_second(
                gpu,
                class,
                counts,
                blocks,
                ((&pairs[at(j, j)], w[at(j, j)]), &bras),
                (
                    (first.0, &first.1[at(j, j)], &u_bras),
                    (second.0, &second.1[at(j, j)], &a_bras),
                ),
                (batch, floor, Rotation::In),
                (&bases[j * Class::ALL.len() + x], part(&store, offset, len)),
                &mut on,
                &mut pair_bars,
                (&mut *lambda, frozen),
                (&mut *host, &mut *host_info),
                &mut work,
                &mut *info,
            )
            .map_err(of_state(j))?;
            offset += len;
        }
        for (b, &i) in others.iter().enumerate() {
            let base = b * plen;
            transition(
                j,
                i,
                [
                    part(&pair_bars, base, n2),
                    part(&pair_bars, base + n2, n4),
                    part(&pair_bars, base + n2 + n4, plen - n2 - n4),
                ],
            )?;
        }
    }
    let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
    sijrs_second_at_trace(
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
        &mut bars[0],
        Scratch {
            lambda,
            frozen,
            host,
            work: &mut work,
        },
    )?;
    Ok(())
}
