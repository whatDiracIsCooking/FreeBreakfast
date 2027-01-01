//! SC-QD-NEVPT2's couplings over n states: the diagonal's walks, each pair's
//! transition norms and the couplings they give.
//!
//! **SC's coupling** of class k, ⟨I|V|Ψ_J⁽¹⁾⟩, is
//!
//! ```text
//! C_IJ = −Σ_t T̄^t_IJ / (Δ_t + H^J_t / N^J_t) = Σ_t T̄^t_IJ c^J_t
//! ```
//!
//! the denominator the ket's own and `c^J_t` its amplitude, 0 where its
//! guard drops t, and T̄ the mean over (I, J) and (J, I) of the class's
//! norm einsum over the pair's transition RDMs (SC's "A transition
//! entry"): PySCF folds two Hermitian conjugates of Sr's, Si's and Sir's
//! norms into one, which holds only at I = J, and the mean is the
//! unfolded sum. At I = J it is [`class_energies`](crate::nevpt2::sc::class_energies)' arithmetic, which is
//! what the diagonal runs. Sijrs reads no RDM: its off-diagonal is
//! ⟨I|J⟩ = 0 times its energy.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut};

use super::{eight, omissions, states};
use crate::class::{Batch, Class};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts};
use crate::nevpt2::sc::{
    ClassEnergies, ClassEnergy, class_energies_nearest, nearer, perturbers, transition_norms,
};

/// Returns the couplings of `pairs`, n × n entries row-major over the MO
/// blocks `blocks` on gpu0.
///
/// `pairs[I n + J]` is the inputs of bra I and ket J, its RDMs the
/// transition ones (`⟨I|E_pq|J⟩`, the dm2 and dm3 in `make_dm123`'s order)
/// and at I = J state I's own, or `None` where it is omitted. Every entry
/// shares the first given one's integrals, `h1e_v_*`, δ and orbital
/// energies.
///
/// Either every diagonal entry is given and `kets` is empty, or none is
/// and `kets` holds the n states' own [`ClassEnergies`], a diagonal call's
/// elements, whose amplitudes are the kets; an off-diagonal entry is given
/// only beside its transpose.
///
/// Each element is the entry's eight classes: at I = J state I's
/// [`class_energies`](crate::nevpt2::sc::class_energies), its amplitudes the ket's; off it, each class's
/// `norm` the transition norm `Σ_t T̄^t_IJ`, its `energy` the coupling
/// `C_IJ` and its amplitudes empty, `total` the classes' sum (the module's
/// "The coupling"). `None` where the entry is omitted. `scratch` and
/// `host` hold [`class_energies_scratch`](crate::nevpt2::sc::class_energies_scratch)'s
/// doubles at `batch`; each walk is SC's at `batch`.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::qd::sc_effective_hamiltonian;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::inputs::EnergyInputs;
/// use fb_mrpt::nevpt2::sc::ClassEnergies;
///
/// // The step's shape over two states: the diagonal, then the pair.
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     own: [EnergyInputs<'_>; 2],
///     pair: [EnergyInputs<'_>; 2],
///     host: &mut Option<PinnedBuf<f64>>,
///     scratch: &mut DeviceBuf<f64>,
/// ) -> fb_core::error_handling::Result<[f64; 4]> {
///     let batch = Batch::Budget;
///     let diagonal = [Some(own[0]), None, None, Some(own[1])];
///     let diagonal =
///         sc_effective_hamiltonian(gpu, counts, blocks, &diagonal, &[], batch, host, scratch)?;
///     let kets: Vec<ClassEnergies> = [0, 3].map(|k| diagonal[k].clone().unwrap()).to_vec();
///     let off = [None, Some(pair[0]), Some(pair[1]), None];
///     let off = sc_effective_hamiltonian(gpu, counts, blocks, &off, &kets, batch, host, scratch)?;
///     let total = |e: &Option<ClassEnergies>| e.as_ref().map_or(0.0, |e| e.total);
///     Ok([total(&diagonal[0]), total(&off[1]), total(&off[2]), total(&diagonal[3])])
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for pairs not n × n for
/// any n ≥ 1, none given, an entry not sharing the first given one's
/// integrals, δ and orbital energies, a diagonal given in part, an
/// off-diagonal without its transpose, or `kets` not the n states' when
/// the diagonal is omitted or given beside it; when a ket's amplitudes
/// are not its class's perturbers, `InvalidConfig` naming the class and
/// the state. [`class_energy`](crate::nevpt2::sc::class_energy)'s, the first walk's
/// to fail.
///
/// # Panics
/// [`class_energy`](crate::nevpt2::sc::class_energy)'s.
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && p.f3ca.len() == n.pow(6)
            && p.f3ac.len() == n.pow(6)
    }),
    "every given entry's orbital energies are n_core and n_virt long and its RDMs n_act², n_act⁴, n_act⁶"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_effective_hamiltonian<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[ClassEnergies],
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<Option<ClassEnergies>>> {
    sc_effective_hamiltonian_with_denominator(
        gpu, counts, blocks, pairs, kets, batch, host, scratch,
    )
    .map(|(elements, _)| elements)
}

/// Returns [`sc_effective_hamiltonian`]'s couplings and the smallest
/// perturber denominator of its diagonal walks.
///
/// The denominator is `min |Δ_t + H_t / N_t|` over every given state's
/// kept perturbers, Sijrs's `|ε_a + ε_b − ε_i − ε_j|` among them
/// (`docs/nevpt2_hessian.md`, "The QD Hessian", its "What divides, and
/// each one's refusal": reported, never refused): each walk's minimum
/// where its finish forms the amplitude `c_t = −1 / (Δ_t + H_t / N_t)`.
/// Infinite with the diagonal omitted, whose transition entries form none,
/// or no perturber kept; NaN where one is NaN.
///
/// # Errors
/// [`sc_effective_hamiltonian`]'s.
///
/// # Panics
/// [`sc_effective_hamiltonian`]'s.
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && p.f3ca.len() == n.pow(6)
            && p.f3ac.len() == n.pow(6)
    }),
    "every given entry's orbital energies are n_core and n_virt long and its RDMs n_act², n_act⁴, n_act⁶"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_with_denominator<
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[ClassEnergies],
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<Option<ClassEnergies>>, f64)> {
    let shared = Shared {
        gpu,
        counts,
        blocks,
        batch,
        host,
        scratch,
    };
    effective(shared, pairs, kets, None)
}

/// Runs [`sc_effective_hamiltonian_with_denominator`] over every entry,
/// the diagonal given, with the kets and the transition norms in `span`.
///
/// `span` is at least [`sc_effective_hamiltonian_host`]'s doubles: the
/// elements' amplitudes are left empty, so nothing perturber-long is held
/// on the heap.
///
/// # Errors
/// [`sc_effective_hamiltonian`]'s, and `InvalidConfig`, before anything is
/// enqueued, for the diagonal omitted or a `span` under its doubles.
///
/// # Panics
/// [`sc_effective_hamiltonian`]'s.
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && p.f3ca.len() == n.pow(6)
            && p.f3ac.len() == n.pow(6)
    }),
    "every given entry's orbital energies are n_core and n_virt long and its RDMs n_act², n_act⁴, n_act⁶"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_with_denominator_into<
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    batch: Batch,
    span: &mut [f64],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<Option<ClassEnergies>>, f64)> {
    let shared = Shared {
        gpu,
        counts,
        blocks,
        batch,
        host,
        scratch,
    };
    effective(shared, pairs, &[], Some(span))
}

/// Returns the host doubles
/// [`sc_effective_hamiltonian_with_denominator_into`]'s `span` takes over
/// `counts` for `states` states.
///
/// With P their [`perturbers`] over every class, they are the kets,
/// `states · P`, and one class's two transition norm runs.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd::sc_effective_hamiltonian_host;
/// use fb_mrpt::class::Class;
/// use fb_mrpt::nevpt2::sc::perturbers;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let p: usize = Class::ALL.iter().map(|&c| perturbers(c, &counts)).sum();
/// assert!(sc_effective_hamiltonian_host(&counts, 3) >= 3 * p);
/// ```
pub fn sc_effective_hamiltonian_host(counts: &Counts, states: usize) -> usize {
    let per = Class::ALL.iter().map(|&c| perturbers(c, counts));
    let (total, most) = per.fold((0, 0), |(t, m), p| (t + p, m.max(p)));
    states * total + 2 * most
}

/// What every walk of one call shares: the counts, the MO blocks, the batch
/// and the host and device scratch its walks run in.
struct Shared<'c, B, H, S> {
    gpu: &'c GpuResources,
    counts: &'c Counts,
    blocks: &'c B,
    batch: Batch,
    host: &'c mut Option<H>,
    scratch: &'c mut S,
}

/// [`sc_effective_hamiltonian_with_denominator`]'s body, the kets and the
/// norms in `span` when it is given ([`sc_effective_hamiltonian_with_denominator_into`]).
#[expect(
    clippy::disallowed_macros,
    reason = "n² elements of eight classes' sums, the call's answer: a few hundred bytes; and \
              without a span one class's two norm runs, a double a perturber"
)]
#[track_caller]
fn effective<B, H, S>(
    shared: Shared<'_, B, H, S>,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[ClassEnergies],
    span: Option<&mut [f64]>,
) -> Result<(Vec<Option<ClassEnergies>>, f64)>
where
    B: BlockSource,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
{
    let Shared {
        gpu,
        counts,
        blocks,
        batch,
        host,
        scratch,
    } = shared;
    let who = "nevpt2::sc_effective_hamiltonian";
    let n = states(who, pairs)?;
    let own = omissions(who, pairs, n, kets.len())?;
    let per = Class::ALL.map(|c| perturbers(c, counts));
    let start: Vec<usize> = (per.iter())
        .scan(0, |at, &p| {
            *at += p;
            Some(*at - p)
        })
        .collect();
    let (total, most) = (
        per.iter().sum::<usize>(),
        per.iter().copied().max().unwrap_or(0),
    );
    let mut local = None;
    let (mut held, norms) = match span {
        Some(span) => {
            let wanted = sc_effective_hamiltonian_host(counts, n);
            if !own || span.len() < wanted {
                return Err(Error::config(format!(
                    "{who}: a span of {} doubles takes every diagonal entry given and {wanted} \
                     doubles",
                    span.len()
                )));
            }
            let (held, rest) = span.split_at_mut(n * total);
            (Some(held), &mut rest[..2 * most])
        }
        None => (None, &mut local.insert(vec![0.0; 2 * most])[..]),
    };
    let mut out: Vec<Option<ClassEnergies>> = vec![None; n * n];
    let mut nearest = f64::INFINITY;
    if own {
        for j in 0..n {
            if let Some(inputs) = &pairs[j * n + j] {
                let into = held
                    .as_deref_mut()
                    .map(|h| &mut h[j * total..(j + 1) * total]);
                let (energies, at) = class_energies_nearest(
                    gpu, counts, blocks, inputs, batch, into, host, scratch,
                )?;
                nearest = nearer(nearest, at);
                out[j * n + j] = Some(energies);
            }
        }
    }
    let held = held.as_deref();
    for j in 0..n {
        for i in 0..j {
            let (Some(ij), Some(ji)) = (&pairs[i * n + j], &pairs[j * n + i]) else {
                continue;
            };
            // The kets read in place: the span's, the diagonal's own or the
            // caller's, as `pc_effective_hamiltonian_with_denominator` reads
            // them.
            let ket = |s: usize, k: usize| -> Option<&[f64]> {
                match held {
                    Some(h) => Some(&h[s * total + start[k]..s * total + start[k] + per[k]]),
                    None if own => out[s * n + s]
                        .as_ref()
                        .map(|e| &e.classes[k].amplitudes[..]),
                    None => kets.get(s).map(|e| &e.classes[k].amplitudes[..]),
                }
            };
            if ket(j, 0).is_none() || ket(i, 0).is_none() {
                continue;
            }
            let mut at_ij = Vec::new();
            let mut at_ji = Vec::new();
            for (k, &class) in Class::ALL.iter().enumerate() {
                let (n_ij, n_ji) = norms.split_at_mut(most);
                let (n_ij, n_ji) = (&mut n_ij[..per[k]], &mut n_ji[..per[k]]);
                transition_norms(gpu, class, counts, blocks, ij, batch, n_ij, host, scratch)?;
                transition_norms(gpu, class, counts, blocks, ji, batch, n_ji, host, scratch)?;
                let mean = Mean {
                    ij: &*n_ij,
                    ji: &*n_ji,
                };
                // C_IJ reads ket J's amplitudes, C_JI ket I's.
                at_ij.push(coupling(class, &mean, ket(j, k).unwrap_or_default(), j)?);
                at_ji.push(coupling(class, &mean, ket(i, k).unwrap_or_default(), i)?);
            }
            out[i * n + j] = Some(eight(at_ij)?);
            out[j * n + i] = Some(eight(at_ji)?);
        }
    }
    Ok((out, nearest))
}

/// One class's norms of the two ordered pairs, (I, J)'s and (J, I)'s, a
/// perturber each, whose mean is T̄.
struct Mean<'a> {
    ij: &'a [f64],
    ji: &'a [f64],
}

/// A transition element of `class`: the norm `Σ_t T̄_t` and the coupling
/// `Σ_t T̄_t c_t` over the ket amplitudes `ket` of state `state`, T̄ the
/// mean of the two ordered pairs' norms `of`; Sijrs's is zero.
fn coupling(class: Class, of: &Mean<'_>, ket: &[f64], state: usize) -> Result<ClassEnergy> {
    let Mean { ij, ji } = *of;
    if class != Class::Sijrs && ij.len() != ket.len() {
        return Err(Error::config(format!(
            "nevpt2::sc_effective_hamiltonian: state {state}'s {class:?} ket has {} amplitudes, \
             and the class {} perturbers",
            ket.len(),
            ij.len()
        )));
    }
    let mean = || ij.iter().zip(ji).map(|(a, b)| 0.5 * (a + b));
    Ok(ClassEnergy {
        norm: mean().sum(),
        energy: mean().zip(ket).map(|(t, c)| t * c).sum(),
        amplitudes: Vec::new(),
    })
}
