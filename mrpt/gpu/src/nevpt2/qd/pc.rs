//! PC-QD-NEVPT2's couplings over n states: each ket's walk with its bras'
//! couplings, a pair's against a held ket, and the uniform solve's.
//!
//! **PC's coupling** of class k is `C_IJ = −c Σ_tk y_{I←J,tk} g_{J,tk}`
//! (`class_solve::coupling`'s "A transition entry"): ket J's own S, K and
//! S₁, cut and solved once by its diagonal walk, whose U_J and amplitudes g_J are the ket, and
//! `y_{I←J}` the walk over pair (J, I)'s transition RDMs, unsymmetrized
//! and with no mean, so C is not symmetric. At I = J it is
//! [`pc::class_energies`]; a diagonal walk's refusal names the class and
//! the state.
//!
//! **PC's whole call**, the diagonal given with transition entries beside
//! it (the gradient's forward walk), sums each coupling inside its ket's
//! own walk instead: ket J's class walks its slabs once a bra I,
//! the bra's `y` contracted from the same slabs against T_{I←J}, and
//! `C_IJ` summed from the batch's amplitudes while they are on the host,
//! so no amplitude is held past its batch and the diagonal's elements
//! come back with their amplitudes empty. A diagonal given alone hands
//! its amplitudes back whole: they are the kets of a later call.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut};

use super::{omissions, states};
use crate::class::{self, Batch, Class};
use crate::class_solve;
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts};
use crate::nevpt2::pc;
use crate::nevpt2::sc::nearer;

/// Returns PC's couplings of `pairs`, n × n entries row-major over the MO
/// blocks `blocks` on gpu0, as [`sc_effective_hamiltonian`](super::sc_effective_hamiltonian) takes them.
///
/// Either every diagonal entry is given and `kets` is empty, or none is
/// and `kets` holds the n states' own [`class_solve::ClassEnergies`], a diagonal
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
/// use fb_mrpt::class_solve::ClassEnergies;
/// use fb_mrpt::nevpt2::qd::pc_effective_hamiltonian;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::inputs::EnergyInputs;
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
/// [`sc_effective_hamiltonian`](super::sc_effective_hamiltonian)'s `InvalidConfig` for the pairs and the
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
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn pc_effective_hamiltonian<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[class_solve::ClassEnergies],
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<Option<class_solve::ClassEnergies>>>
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
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_with_denominator<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[class_solve::ClassEnergies],
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<Option<class_solve::ClassEnergies>>, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let shared = Shared {
        gpu,
        counts,
        blocks,
        batch,
        floor,
        host,
        host_info,
        scratch,
        info,
    };
    pc_effective(shared, pairs, kets, None)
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
    reason = "its callers are outside this file group"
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
) -> Result<(Vec<Option<class_solve::ClassEnergies>>, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let shared = Shared {
        gpu,
        counts,
        blocks,
        batch,
        floor,
        host,
        host_info,
        scratch,
        info,
    };
    pc_effective(shared, pairs, &[], Some(span))
}

/// Returns the host doubles a PC walk's U takes over `counts`, one class's
/// at a time, `d × m` with m ≤ d: the largest class basis squared, Sr's
/// and Si's `n_act⁶`.
///
/// It sizes the `span` of
/// [`pc_effective_hamiltonian_with_denominator_into`] and of
/// [`pc_pt2_transition_density_into`](crate::nevpt2::nac::pc_pt2_transition_density_into),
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

/// What every walk of one call shares: the counts, the MO blocks, the
/// batch, the floor and the host and device scratch its walks run in.
struct Shared<'c, B, H, I, S, F> {
    gpu: &'c GpuResources,
    counts: &'c Counts,
    blocks: &'c B,
    batch: Batch,
    floor: f64,
    host: &'c mut Option<H>,
    host_info: &'c mut Option<I>,
    scratch: &'c mut S,
    info: &'c mut F,
}

/// [`pc_effective_hamiltonian_with_denominator`]'s body, each class's U in
/// `span` when it is given ([`pc_effective_hamiltonian_with_denominator_into`]).
#[track_caller]
fn pc_effective<B, H, I, S, F>(
    shared: Shared<'_, B, H, I, S, F>,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[class_solve::ClassEnergies],
    mut span: Option<&mut [f64]>,
) -> Result<(Vec<Option<class_solve::ClassEnergies>>, f64)>
where
    B: BlockSource,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    F: DeviceSliceMut<i32>,
{
    let Shared {
        gpu,
        counts,
        blocks,
        batch,
        floor,
        host,
        host_info,
        scratch,
        info,
    } = shared;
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
    let mut out: Vec<Option<class_solve::ClassEnergies>> = vec![None; n * n];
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
                let classes: Vec<class_solve::ClassEnergy> = Class::ALL
                    .iter()
                    .zip(&of.classes)
                    .map(|(&class, of_ket)| {
                        class_solve::coupling(
                            gpu, class, counts, blocks, inputs, of_ket, batch, host, host_info,
                            scratch, info,
                        )
                        .map_err(of_state(ket))
                    })
                    .collect::<Result<_>>()?;
                let total = classes.iter().map(|c| c.energy).sum();
                let classes = <[class_solve::ClassEnergy; 8]>::try_from(classes)
                    .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
                out[bra * n + ket] = Some(class_solve::ClassEnergies { classes, total });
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
/// whole, [`active_hamiltonian`](crate::nevpt2::qd_adjoint::active_hamiltonian)'s,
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
    reason = "its callers are outside this file group"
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
) -> Result<Vec<class_solve::ClassEnergies>>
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
    let mut columns: Vec<Vec<class_solve::ClassEnergy>> = Vec::new();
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
            let classes: Vec<class_solve::ClassEnergy> =
                columns.iter().map(|of| of[at].clone()).collect();
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[class_solve::ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
            Ok(class_solve::ClassEnergies { classes, total })
        })
        .collect()
}
