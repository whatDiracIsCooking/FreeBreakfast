//! Computes QD-NEVPT2's couplings over n states, SC's and PC's.
//!
//! It is the port of `cpp-final:src/nevpt2/energy/qd.cpp`'s
//! `sc_effective_hamiltonian` and `pc_effective_hamiltonian`,
//! `energy.cpp`'s `sc_couplings` and `pc.cpp`'s `pc_couplings`, the C++
//! README's "SC-QD-NEVPT2" and "PC-QD-NEVPT2" the spec, `docs/nevpt2.md`'s
//! "QD-NEVPT2" the design.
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
//! unfolded sum. At I = J it is [`class_energies`](super::sc::class_energies)' arithmetic, which is
//! what the diagonal runs. Sijrs reads no RDM: its off-diagonal is
//! ⟨I|J⟩ = 0 times its energy.
//!
//! **PC's coupling** of class k is `C_IJ = −c Σ_tk y_{I←J,tk} g_{J,tk}`
//! (PC's "A transition entry"): ket J's own S, K and S₁, cut and solved
//! once by its diagonal walk, whose U_J and amplitudes g_J are the ket, and
//! `y_{I←J}` the walk over pair (J, I)'s transition RDMs, unsymmetrized
//! and with no mean, so C is not symmetric. At I = J it is
//! [`pc::class_energies`]; a diagonal walk's refusal names the class and
//! the state.
//!
//! **The call shape** is the step's: the diagonal once, every state's own
//! entry and no other, which walks each state's classes once and hands
//! back its amplitudes, the kets; then per unordered pair I < J its two
//! transition entries alone, the kets passed back, so no state's own walk
//! runs twice. Each transition entry walks each class once: SC's its norm
//! table, the pair's two couplings reading the two walks; PC's its own
//! coupling against the other state's ket.
//!
//! **PC's whole call**, the diagonal given with transition entries beside
//! it (the gradient's forward walk), sums each coupling inside its ket's
//! own walk instead: ket J's class walks its slabs once a bra I,
//! the bra's `y` contracted from the same slabs against T_{I←J}, and
//! `C_IJ` summed from the batch's amplitudes while they are on the host,
//! so no amplitude is held past its batch and the diagonal's elements
//! come back with their amplitudes empty. A diagonal given alone hands
//! its amplitudes back whole: they are the kets of a later call.
//!
//! **The smallest denominator** of the diagonal's walks, which the QD
//! Hessian reports (`docs/nevpt2_hessian.md`, "The QD Hessian", its "What
//! divides, and each one's refusal"), comes beside the elements from
//! [`sc_effective_hamiltonian_with_denominator`] and
//! [`pc_effective_hamiltonian_with_denominator`], each walk's minimum
//! taken where its finish forms the denominator: no further pass.
//!
//! **PC's uniform couplings**, one perturber space for every root
//! ([`pc`]'s "The uniform solve"), are a second path beside the
//! conventional one, [`pc_effective_hamiltonian_uniform`]: every pair
//! given, the model-space h beside them.
//!
//! H_IJ = E_I δ_IJ + ½ (C_IJ + C_JI) and its eigenpairs on the host are
//! [`heff`], which the gradient's `nevpt2_response` step calls over its
//! forward walk's totals.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part};

use super::pc;
use super::sc::{
    ClassEnergies, ClassEnergy, EnergyInputs, class_energies_nearest, nearer, perturbers,
    transition_norms,
};
use crate::class::{self, Batch, Class};
use crate::integrals::{BlockSource, Counts};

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
/// [`class_energies`](super::sc::class_energies), its amplitudes the ket's; off it, each class's
/// `norm` the transition norm `Σ_t T̄^t_IJ`, its `energy` the coupling
/// `C_IJ` and its amplitudes empty, `total` the classes' sum (the module's
/// "The coupling"). `None` where the entry is omitted. `scratch` and
/// `host` hold [`class_energies_scratch`](super::sc::class_energies_scratch)'s
/// doubles at `batch`; each walk is SC's at `batch`.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::qd::sc_effective_hamiltonian;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::{ClassEnergies, EnergyInputs};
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
/// the state. [`class_energy`](super::sc::class_energy)'s, the first walk's
/// to fail.
///
/// # Panics
/// [`class_energy`](super::sc::class_energy)'s.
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
#[expect(clippy::too_many_arguments, reason = "class_energies' and the kets")]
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
#[expect(clippy::too_many_arguments, reason = "class_energies' and the kets")]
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
    effective(gpu, counts, blocks, pairs, kets, batch, None, host, scratch)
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
#[expect(clippy::too_many_arguments, reason = "class_energies' and the span")]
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
    effective(
        gpu,
        counts,
        blocks,
        pairs,
        &[],
        batch,
        Some(span),
        host,
        scratch,
    )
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

/// [`sc_effective_hamiltonian_with_denominator`]'s body, the kets and the
/// norms in `span` when it is given ([`sc_effective_hamiltonian_with_denominator_into`]).
#[expect(
    clippy::too_many_arguments,
    reason = "class_energies' and the kets, or the span"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "n² elements of eight classes' sums, the call's answer: a few hundred bytes; and \
              without a span one class's two norm runs, a double a perturber"
)]
#[track_caller]
fn effective<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[ClassEnergies],
    batch: Batch,
    span: Option<&mut [f64]>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<Option<ClassEnergies>>, f64)> {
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
                let mean = (&*n_ij, &*n_ji);
                // C_IJ reads ket J's amplitudes, C_JI ket I's.
                at_ij.push(coupling(class, mean, ket(j, k).unwrap_or_default(), j)?);
                at_ji.push(coupling(class, mean, ket(i, k).unwrap_or_default(), i)?);
            }
            out[i * n + j] = Some(eight(at_ij)?);
            out[j * n + i] = Some(eight(at_ji)?);
        }
    }
    Ok((out, nearest))
}

/// A transition element of `class`: the norm `Σ_t T̄_t` and the coupling
/// `Σ_t T̄_t c_t` over the ket amplitudes `ket` of state `state`, T̄ the
/// mean of the two ordered pairs' norms `(ij, ji)`; Sijrs's is zero.
fn coupling(
    class: Class,
    (ij, ji): (&[f64], &[f64]),
    ket: &[f64],
    state: usize,
) -> Result<ClassEnergy> {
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

/// The eight classes of an element and their total.
pub(super) fn eight(classes: Vec<ClassEnergy>) -> Result<ClassEnergies> {
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// Returns PC's couplings of `pairs`, n × n entries row-major over the MO
/// blocks `blocks` on gpu0, as [`sc_effective_hamiltonian`] takes them.
///
/// Either every diagonal entry is given and `kets` is empty, or none is
/// and `kets` holds the n states' own [`pc::ClassEnergies`], a diagonal
/// call's elements, whose U and amplitudes are the kets.
///
/// Each element is the entry's eight classes: at I = J state I's
/// [`pc::class_energies`] at `floor`, U included and its amplitudes
/// where no transition entry is given beside it (empty where one is: the
/// module's "PC's whole call"); off it,
/// each class's `energy` the coupling `C_IJ` over pair (J, I)'s
/// transition RDMs and ket J (the module's "PC's coupling"), its cut ket
/// J's and its U and amplitudes empty, `total` the classes' sum. `None`
/// where the entry is omitted. `scratch`, `host`, `info` and `host_info`
/// hold [`pc::class_energies_scratch`]'s doubles at `batch` and one
/// `i32` each; each walk is PC's at `batch`.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::pc::ClassEnergies;
/// use fb_mrpt::nevpt2::qd::pc_effective_hamiltonian;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
///
/// // The step's shape over two states: the diagonal, then the pair.
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     own: [EnergyInputs<'_>; 2],
///     pair: [EnergyInputs<'_>; 2],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
/// ) -> fb_core::error_handling::Result<[f64; 4]> {
///     let (batch, floor) = (Batch::Budget, 0.0);
///     let (host, host_info) = host;
///     let (scratch, info) = scratch;
///     let diagonal = [Some(own[0]), None, None, Some(own[1])];
///     let diagonal = pc_effective_hamiltonian(
///         gpu, counts, blocks, &diagonal, &[], batch, floor, host, host_info, scratch, info,
///     )?;
///     let kets: Vec<ClassEnergies> = [0, 3].map(|k| diagonal[k].clone().unwrap()).to_vec();
///     let off = [None, Some(pair[0]), Some(pair[1]), None];
///     let off = pc_effective_hamiltonian(
///         gpu, counts, blocks, &off, &kets, batch, floor, host, host_info, scratch, info,
///     )?;
///     let total = |e: &Option<ClassEnergies>| e.as_ref().map_or(0.0, |e| e.total);
///     Ok([total(&diagonal[0]), total(&off[1]), total(&off[2]), total(&diagonal[3])])
/// }
/// ```
///
/// # Errors
/// [`sc_effective_hamiltonian`]'s `InvalidConfig` for the pairs and the
/// kets, before anything is enqueued; [`pc::class_energy`]'s, the first
/// walk's to fail, with the state it walked for (the ket's, off the
/// diagonal) in its context, among them a ket whose U or amplitudes are
/// not its class's (`InvalidConfig`) and a diagonal's refusal
/// (`Numerical`, naming the class).
///
/// # Panics
/// [`pc::class_energy`]'s.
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "pc::class_energies' and the kets"
)]
#[track_caller]
pub fn pc_effective_hamiltonian<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[pc::ClassEnergies],
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<Option<pc::ClassEnergies>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    pc_effective_hamiltonian_with_denominator(
        gpu, counts, blocks, pairs, kets, batch, floor, host, host_info, scratch, info,
    )
    .map(|(elements, _)| elements)
}

/// Returns [`pc_effective_hamiltonian`]'s couplings and the smallest
/// perturber denominator of its diagonal walks.
///
/// The denominator is `min |λ_k + Δ_t|` over every given state's tuples
/// and kept modes (PC's Δ_t + H_t / N_t in K's eigenbasis over S's kept
/// range), Sijrs's SC's among them (`docs/nevpt2_hessian.md`, "The QD
/// Hessian", its "What divides, and each one's refusal": reported, never
/// refused): each walk's poles' nearest, which its finish forms beside the
/// amplitudes. Infinite with the diagonal omitted, whose couplings form
/// none, or no tuple; NaN where one is NaN.
///
/// # Errors
/// [`pc_effective_hamiltonian`]'s.
///
/// # Panics
/// [`pc_effective_hamiltonian`]'s.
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "pc::class_energies' and the kets"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_with_denominator<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[pc::ClassEnergies],
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<Option<pc::ClassEnergies>>, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let tenants = (host, host_info, scratch, info);
    pc_effective(
        gpu, counts, blocks, pairs, kets, batch, floor, None, tenants,
    )
}

/// Runs [`pc_effective_hamiltonian_with_denominator`] over every entry,
/// the diagonal given, each class's U read into `span` while the class
/// walks.
///
/// `span` is at least [`pc_effective_hamiltonian_host`]'s doubles, while
/// the class walks: every element's U is left empty, so no basis is held
/// on the heap.
///
/// # Errors
/// [`pc_effective_hamiltonian`]'s, and `InvalidConfig`, before anything is
/// enqueued, for the diagonal omitted or a `span` under its doubles.
///
/// # Panics
/// [`pc_effective_hamiltonian`]'s.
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "pc::class_energies' and the span"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_with_denominator_into<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    batch: Batch,
    floor: f64,
    span: &mut [f64],
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<Option<pc::ClassEnergies>>, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let tenants = (host, host_info, scratch, info);
    pc_effective(
        gpu,
        counts,
        blocks,
        pairs,
        &[],
        batch,
        floor,
        Some(span),
        tenants,
    )
}

/// Returns the host doubles a PC walk's U takes over `counts`, one class's
/// at a time, `d × m` with m ≤ d: the largest class basis squared, Sr's
/// and Si's `n_act⁶`.
///
/// It sizes the `span` of
/// [`pc_effective_hamiltonian_with_denominator_into`] and of
/// [`pc_pt2_transition_density_into`](super::nac::pc_pt2_transition_density_into),
/// which each hold one state's class at a time.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd::pc_effective_hamiltonian_host;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(pc_effective_hamiltonian_host(&counts), 27 * 27);
/// ```
pub fn pc_effective_hamiltonian_host(counts: &Counts) -> usize {
    let d = |&class: &Class| class::sizes(class, counts).0;
    Class::ALL.iter().map(d).max().unwrap_or(0).pow(2)
}

/// [`pc_effective_hamiltonian_with_denominator`]'s body, each class's U in
/// `span` when it is given ([`pc_effective_hamiltonian_with_denominator_into`]).
#[expect(
    clippy::too_many_arguments,
    reason = "pc::class_energies' and the kets, or the span"
)]
#[track_caller]
fn pc_effective<H, I, S, F>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[pc::ClassEnergies],
    batch: Batch,
    floor: f64,
    mut span: Option<&mut [f64]>,
    (host, host_info, scratch, info): (&mut Option<H>, &mut Option<I>, &mut S, &mut F),
) -> Result<(Vec<Option<pc::ClassEnergies>>, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    F: DeviceSliceMut<i32>,
{
    let who = "nevpt2::pc_effective_hamiltonian";
    let n = states(who, pairs)?;
    let own = omissions(who, pairs, n, kets.len())?;
    if let Some(span) = &span {
        let wanted = pc_effective_hamiltonian_host(counts);
        if !own || span.len() < wanted {
            return Err(Error::config(format!(
                "{who}: a span of {} doubles takes every diagonal entry given and {wanted} \
                 doubles",
                span.len()
            )));
        }
    }
    let of_state = |j: usize| move |e: Error| e.with_context(format!("{who}: state {j}"));
    #[expect(
        clippy::disallowed_macros,
        reason = "n² elements of eight classes' sums and the diagonal's kets, the call's answer"
    )]
    let mut out: Vec<Option<pc::ClassEnergies>> = vec![None; n * n];
    let mut nearest = f64::INFINITY;
    if own {
        // Each ket's couplings summed inside its own walk, from its
        // batches' amplitudes: none held past its batch. C_IJ reads
        // pair (J, I) and ket J.
        for j in 0..n {
            let Some(inputs) = &pairs[j * n + j] else {
                continue;
            };
            let bras: Vec<usize> = (0..n)
                .filter(|&i| i != j && pairs[j * n + i].is_some())
                .collect();
            let of: Vec<&EnergyInputs<'_>> = bras.iter().flat_map(|&i| &pairs[j * n + i]).collect();
            let (energies, at, couplings) = pc::class_energies_coupled(
                gpu,
                counts,
                blocks,
                inputs,
                &of,
                batch,
                floor,
                span.as_deref_mut(),
                host,
                host_info,
                scratch,
                info,
            )
            .map_err(of_state(j))?;
            nearest = nearer(nearest, at);
            out[j * n + j] = Some(energies);
            for (&i, coupling) in bras.iter().zip(couplings) {
                out[i * n + j] = Some(coupling);
            }
        }
        return Ok((out, nearest));
    }
    // The kets read in place, the caller's: a copy would hold every ket's
    // amplitudes twice, n_virt² n_core n_act a state.
    for j in 0..n {
        for i in 0..j {
            // C_IJ reads pair (J, I) and ket J, C_JI pair (I, J) and ket I.
            for (bra, ket) in [(i, j), (j, i)] {
                let Some(inputs) = &pairs[ket * n + bra] else {
                    continue;
                };
                let of = &kets[ket];
                let classes: Vec<pc::ClassEnergy> = Class::ALL
                    .iter()
                    .zip(&of.classes)
                    .map(|(&class, of_ket)| {
                        pc::coupling(
                            gpu, class, counts, blocks, inputs, of_ket, batch, host, host_info,
                            scratch, info,
                        )
                        .map_err(of_state(ket))
                    })
                    .collect::<Result<_>>()?;
                let total = classes.iter().map(|c| c.energy).sum();
                let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                    .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
                out[bra * n + ket] = Some(pc::ClassEnergies { classes, total });
            }
        }
    }
    Ok((out, nearest))
}

/// Returns PC's uniform couplings of `pairs` and the model-space
/// Hamiltonian `h` ([`pc`]'s "The uniform solve").
///
/// `pairs` is n × n entries row-major over the MO blocks `blocks` on gpu0
/// as [`pc_effective_hamiltonian`] takes them, every entry given, and the
/// model-space Hamiltonian `h`, n × n row-major and symmetric (⟨c_r|H|c_s⟩
/// whole, [`active_hamiltonian`](super::qd_adjoint::active_hamiltonian)'s,
/// which at the CASCI roots is their energies on its diagonal): per class
/// with an active index one solve over every root's span, its metric and
/// its A = K + S (h ⊗ 1) stacked from every pair, or with `block` one a
/// ket over its own, the conventional theory, which
/// [`pc_effective_hamiltonian`] is. Each element `(M, N)` is the eight
/// classes' C_MN in h's frame, each its cut ket N's span's and its U and
/// amplitudes empty, Sijrs's its SC energy on the diagonal; H_eff = h + ½
/// (C + Cᵀ). `scratch`, `host`, `info` and `host_info` hold
/// [`pc::uniform_scratch`]'s doubles at `batch` and one `i32` each.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for pairs not n × n for
/// any n ≥ 1, an entry omitted or not sharing the first's integrals, δ
/// and orbital energies, h not symmetric, or `block` with h not diagonal;
/// the first class's walk to fail otherwise, among them a refusal
/// (`Numerical`, naming the class and the state).
///
/// # Panics
/// [`pc::class_energy`]'s.
#[debug_requires(eq!(h.len(), pairs.len()), "h is n × n over the n × n pairs")]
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "pc_effective_hamiltonian's, h and the block switch for the kets"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "an h that is not symmetric to the bit is refused"
)]
pub fn pc_effective_hamiltonian_uniform<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    (h, block): (&[f64], bool),
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<pc::ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let who = "nevpt2::pc_effective_hamiltonian_uniform";
    let n = states(who, pairs)?;
    let given: Vec<&EnergyInputs<'_>> = pairs.iter().flatten().collect();
    if given.len() != n * n {
        return Err(Error::config(format!(
            "{who}: {} of the {} entries are given; the uniform solve reads every pair",
            given.len(),
            n * n
        )));
    }
    let off = |i: usize, j: usize| h[i * n + j];
    for (i, j) in (0..n).flat_map(|i| (0..i).map(move |j| (i, j))) {
        if off(i, j) != off(j, i) {
            return Err(Error::config(format!(
                "{who}: h is not symmetric at ({i}, {j}): {} against {}",
                off(i, j),
                off(j, i)
            )));
        }
        if block && off(i, j) != 0.0 {
            return Err(Error::config(format!(
                "{who}: the block switch takes h diagonal, and h({i}, {j}) is {}",
                off(i, j)
            )));
        }
    }
    let mut columns: Vec<Vec<pc::ClassEnergy>> = Vec::new();
    for &class in &Class::ALL {
        columns.push(pc::uniform_class(
            gpu,
            class,
            counts,
            blocks,
            &given,
            (h, block),
            batch,
            floor,
            host,
            host_info,
            scratch,
            info,
        )?);
    }
    (0..n * n)
        .map(|at| {
            let classes: Vec<pc::ClassEnergy> = columns.iter().map(|of| of[at].clone()).collect();
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
            Ok(pc::ClassEnergies { classes, total })
        })
        .collect()
}

/// Whether two device views are one: the same start and length.
fn same(a: Part<'_, f64>, b: Part<'_, f64>) -> bool {
    std::ptr::eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len()
}

/// n, when `pairs` is n × n for some n ≥ 1, some entry is given and every
/// given entry shares the first's integrals, δ and orbital energies; the
/// errors name `who`.
pub(super) fn states(who: &str, pairs: &[Option<EnergyInputs<'_>>]) -> Result<usize> {
    let n = pairs.len().isqrt();
    if n == 0 || n * n != pairs.len() {
        return Err(Error::config(format!(
            "{who}: {} pair inputs is not n × n for any n ≥ 1",
            pairs.len()
        )));
    }
    let Some(first) = pairs.iter().flatten().next() else {
        return Err(Error::config(format!("{who}: every entry is omitted")));
    };
    let shared = |p: &EnergyInputs<'_>| {
        same(p.h1e, first.h1e)
            && same(p.h2e, first.h2e)
            && same(p.h1e_v_sr, first.h1e_v_sr)
            && same(p.h1e_v_si, first.h1e_v_si)
            && same(p.h1e_v_sir, first.h1e_v_sir)
            && same(p.delta, first.delta)
            && std::ptr::eq(p.e_core, first.e_core)
            && std::ptr::eq(p.e_virt, first.e_virt)
    };
    for (at, p) in pairs.iter().enumerate() {
        if p.as_ref().is_some_and(|p| !shared(p)) {
            return Err(Error::config(format!(
                "{who}: pair ({}, {}) does not share the first given entry's integrals, δ and \
                 orbital energies",
                at / n,
                at % n
            )));
        }
    }
    Ok(n)
}

/// Whether the diagonal is given, when `pairs`' (n × n) omitted entries
/// are as [`sc_effective_hamiltonian`] and [`pc_effective_hamiltonian`]
/// take them: every diagonal entry or none, each off-diagonal beside its
/// transpose, and `kets` kets the n states' with the diagonal omitted and
/// none beside it.
fn omissions(who: &str, pairs: &[Option<EnergyInputs<'_>>], n: usize, kets: usize) -> Result<bool> {
    let given = |i: usize, j: usize| pairs[i * n + j].is_some();
    for i in 0..n {
        if given(i, i) != given(0, 0) {
            return Err(Error::config(format!(
                "{who}: state {i}'s own entry is {} and state 0's is not: give every diagonal \
                 entry or none",
                if given(i, i) { "given" } else { "omitted" }
            )));
        }
        for j in 0..i {
            if given(i, j) != given(j, i) {
                let (a, b) = if given(i, j) { (i, j) } else { (j, i) };
                return Err(Error::config(format!(
                    "{who}: pair ({a}, {b}) is given without its transpose"
                )));
            }
        }
    }
    let own = given(0, 0);
    if own && kets != 0 {
        return Err(Error::config(format!(
            "{who}: the diagonal is given, and so are {kets} kets"
        )));
    }
    if !own && kets != n {
        return Err(Error::config(format!(
            "{who}: the diagonal is omitted, and {kets} kets are given for {n} states"
        )));
    }
    Ok(own)
}

/// Builds the effective Hamiltonian H_eff = E δ + ½ (C + Cᵀ) over the
/// roots' CASSCF `energies` and the couplings' `totals`, and returns its
/// eigenpairs, on the host by [`jacobi`].
///
/// `totals` is `C_IJ` at `I n + J`, the elements' totals of
/// [`sc_effective_hamiltonian`] or [`pc_effective_hamiltonian`]. The
/// eigenpairs are the eigenvalues ascending, and the eigenvectors column k
/// at `k n`, each signed so its largest-magnitude component is positive,
/// as [`state::QdResults`](super::state::QdResults)' are.
///
/// ```
/// use fb_mrpt::nevpt2::qd::heff;
///
/// // H_eff = [[-1, 0.1], [0.1, -1]]: -1.1 along (1, -1), -0.9 along (1, 1).
/// let (values, vectors) = heff(&[-1.0, -1.0], &[0.0, 0.1, 0.1, 0.0]);
/// assert!((values[0] + 1.1).abs() < 1e-14 && (values[1] + 0.9).abs() < 1e-14);
/// let h = std::f64::consts::FRAC_1_SQRT_2;
/// assert!((vectors[0].abs() - h).abs() < 1e-14 && vectors[0] * vectors[1] < 0.0);
/// assert!((vectors[2] - h).abs() < 1e-14 && (vectors[3] - h).abs() < 1e-14);
/// ```
#[debug_requires(
    eq!(totals.len(), energies.len() * energies.len()),
    "a coupling an ordered pair of roots"
)]
#[must_use]
pub fn heff(energies: &[f64], totals: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = energies.len();
    let mut a: Vec<f64> = (0..n * n)
        .map(|at| {
            let (i, j) = (at % n, at / n);
            let diagonal = if i == j { energies[i] } else { 0.0 };
            diagonal + 0.5 * (totals[i * n + j] + totals[j * n + i])
        })
        .collect();
    let mut vectors: Vec<f64> = (0..n * n).map(|_| 0.0).collect();
    jacobi(&mut a, &mut vectors, n);
    let order = ascending(&a, n);
    let values = order.iter().map(|&k| a[k + n * k]).collect();
    let sorted = (order.iter())
        .flat_map(|&k| {
            let u = &vectors[k * n..(k + 1) * n];
            let big = u
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b });
            u.iter().map(move |x| x * big.signum())
        })
        .collect();
    (values, sorted)
}
