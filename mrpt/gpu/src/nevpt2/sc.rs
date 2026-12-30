//! Computes the strongly contracted NEVPT2 of one state, class by class,
//! and the norms of a QD transition entry.
//!
//! It is the port of the class walks of
//! `cpp-final:src/nevpt2/energy/energy.cpp`, its README the spec. A
//! state's inputs are [`EnergyInputs`]; one class's norm, energy and
//! amplitudes are [`class_energy`], over the scratch [`scratch`] sizes;
//! the eight and their total are [`class_energies`], over
//! [`class_energies_scratch`]'s.
//!
//! # The walk
//!
//! A class builds its RDM-only intermediates once ([`make`]), in the
//! order the table's column lists them, each held through its walk; then
//! it walks its batch axis ([`ExtBlock::batch_axis`]) a [`Batch`] at a
//! time: each step builds its slabs ([`slab`]) and contracts them, its
//! rows of `h1e_v` and its intermediates or RDMs into the slab's norm and
//! H tables, one value a perturber, which are read back and finished on
//! the host. The finish is elementwise, so splitting it by slab only
//! reassociates the sums. Srsi fills its whole `(v, v, c)` tables first,
//! since its symmetrization pairs `(r, s)` with `(s, r)` across slabs.
//! The `n_act⁶` intermediates held at once are at most two, Si's a22 and
//! dm3_h.
//!
//! **The batch** ([`Batch`]) is the caller's width, 0 the whole extent, or
//! the widest the scratch and the host end hold, fitted to them by
//! `fb_core_gpu::budget::widest_in` when the class's walk starts
//! (`docs/memory.md`, "Adaptive widths"): its bytes at a width are its
//! layout's ([`scratch`]), and a class none of whose widths fits, not one
//! row of its batch axis, is refused.
//!
//! **The finish** is PySCF's `_norm_to_energy`: the class's norm `Σ_k N_k`
//! and energy `−Σ_k N_k / (Δ_k + H_k / N_k)` over the perturbers whose
//! norm does not vanish (`|N_k| > 1e-14`), and each perturber's amplitude
//! `c_k = −1 / (Δ_k + H_k / N_k)`, 0 where the guard drops it, so the
//! energy is `Σ_k N_k c_k`. **A one-function class** (the C++ README, "One-function
//! classes"), Srs at two active electrons or Sij at two active holes,
//! keeps every perturber at `c_k = −1 / (Δ_k + η)`, η its one function's
//! Dyall energy `⟨X, Y⟩ / ⟨Y, Y⟩` read from its blocks (X its Dyall
//! block, Y its metric in the pairing its tables contract), none when
//! `⟨Y, Y⟩ ≤ 1e-14`.
//!
//! | class | slabs | intermediates | tables | Δ | amplitudes |
//! |---|---|---|---|---|---|
//! | Sr | `[r,a,b,c]` | a16, h1e_sr, a17, a19 | `(r)` | `ε_r` | `(r)` |
//! | Si | `[t,u,i,v]` | a22, a23, a25, dm3_h, dm2_h, hdm1 | `(i)` | `−ε_i` | `(i)` |
//! | Sijrs | `[i,a,j,b]` | none | none: θ = 2 g_iajb − g_ibja, `Σ g θ` and `Σ g θ / D` | `ε_i + ε_j − ε_a − ε_b` | none |
//! | Sijr | `[r,p,j,i]` | hdm1, a3 | `(r, j, i)`, symmetrized in `(i, j)`, the diagonal halved | `ε_r − ε_j − ε_i` | `(r, j ≤ i)` |
//! | Srsi | `[r,s,i,p]`, `[s,r,i,a]` | k27 | `(r, s, i)` whole, symmetrized in `(r, s)`, the diagonal halved | `ε_r + ε_s − ε_i` | `(r ≤ s, i)` |
//! | Srs | `[r,s,q,p]` | rm2, rm3, a7 | `(r, s)` | `ε_r + ε_s` | `(r, s)` |
//! | Sij | `[q,p,i,j]` | dm2b, hdm2, hdm3, a9 | `(i, j)` | `−ε_i − ε_j` | `(i, j)` |
//! | Sir | `[r,t,i,u]`, `[r,u,t,i]` | a12, a13 | `(i, r)` | `ε_r − ε_i` | `(r, i)` |
//!
//! Each table is the C++'s einsum strings, operands in the string's
//! order, by `quadratic` where a slab meets itself, another slab or a row
//! of `h1e_v` through an intermediate or an RDM. `h1e_v` is a batch's
//! rows of `h1e_v_sr` or `h1e_v_sir`, or its columns of `h1e_v_si`, laid
//! dense by a permute first. **Sijrs** is `sijrs_kernel`'s
//! fold: the slab permuted to `[j, i, a, b]`, θ by two permutes, its norm
//! a dot, θ divided by `fb_recipes::divide_t1` over the occupied `ε_j` and
//! the "virtual" `ε_a + ε_b − ε_i` of each `(i, a, b)` (the denominator
//! is `ε_j − (ε_a + ε_b − ε_i)`), and its energy a second dot; PySCF
//! applies no guard to it.
//!
//! **A transition entry** (QD-NEVPT2's (I, J), I ≠ J; [`super::qd`]) walks
//! the norm table alone, over the pair's transition RDMs: the class's
//! norm intermediates (each class's below) less what reads δ alone, which
//! is ⟨I|J⟩ = 0 (hdm1's 2δ and hdm2's two δδ rows), and its norm terms less
//! the one that reads no RDM (Sir's `ri,ri`). Each perturber's packed norm
//! is kept in the amplitudes' order in place of its amplitude; there is no
//! H table, no one-function η and no guard. Sijrs reads no RDM: it is not
//! walked.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part};

use crate::class::{Batch, Class};
use crate::integrals::{BlockSource, Counts};
#[cfg(doc)]
use crate::integrals::{ExtBlock, slab};
#[cfg(doc)]
use crate::intermediates::make;

mod finish;
mod plan;
mod tables;
mod walk;

pub(super) use self::finish::{nearer, sijrs_nearest};
use self::plan::plan;
pub(super) use self::plan::{Plan, fit};
pub use self::tables::perturbers;
pub(super) use self::tables::{
    Src, Term, builds, extent, h_terms, h1e_v_dims, norm_builds, norm_terms, one_function,
    reads_state, slab_dims, slabs, src_dims, table_count, walked, whole_count,
};
pub(super) use self::walk::without_overlap;
use self::walk::{Entry, Tenants, walk};

/// PySCF's `NUMERICAL_ZERO`: a perturber whose norm is at most this is
/// dropped, and a one-function class whose ⟨Y, Y⟩ is falls back to it.
pub(super) const NUMERICAL_ZERO: f64 = 1e-14;

/// Holds one state's arrays the classes read, each dense row-major on gpu0
/// but the orbital energies, which the host finish reads.
///
/// The state has `n_act` active, `n_core` correlated core and `n_virt`
/// virtual orbitals ([`Counts`]). The energy is a function of `(h, B, c)`
/// through them: B through the slabs, the CI vector through the RDMs. Sr,
/// Si and Sir read the `h1e_v_*`; Sr, Si, Sir, Srs and Sij dm3, and Sr and
/// Si f3ca and f3ac.
#[derive(Clone, Copy)]
pub struct EnergyInputs<'a> {
    /// The active `h1eff`, `n_act²`.
    pub h1e: Part<'a, f64>,
    /// `h2e[t, u, v, w] = (tv|uw)`, `n_act⁴`, as
    /// [`h2e`](crate::integrals::h2e) writes it.
    pub h2e: Part<'a, f64>,
    /// `h1eff[v, a] − Σ_b (vb|ba)`, `n_virt × n_act`: Sr's.
    pub h1e_v_sr: Part<'a, f64>,
    /// `h1eff[a, c]`, `n_act × n_core`: Si's.
    pub h1e_v_si: Part<'a, f64>,
    /// `h1eff[v, c]`, `n_virt × n_core`: Sir's.
    pub h1e_v_sir: Part<'a, f64>,
    /// The spin-summed 1-RDM, `n_act²`.
    pub dm1: Part<'a, f64>,
    /// The 2-RDM, `n_act⁴`, PySCF `make_dm123`'s.
    pub dm2: Part<'a, f64>,
    /// The 3-RDM, `n_act⁶`, `make_dm123`'s, not reordered.
    pub dm3: Part<'a, f64>,
    /// PySCF's f3ca, `n_act⁶`.
    pub f3ca: Part<'a, f64>,
    /// PySCF's f3ac, `n_act⁶`.
    pub f3ac: Part<'a, f64>,
    /// The identity, `n_act²`: the intermediates' δ.
    pub delta: Part<'a, f64>,
    /// The canonical correlated core orbital energies, `n_core`, host.
    pub e_core: &'a [f64],
    /// The canonical virtual orbital energies, `n_virt`, host.
    pub e_virt: &'a [f64],
}

/// One class's answer for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergy {
    /// `Σ_k N_k`.
    pub norm: f64,
    /// The class's correlation energy, hartree.
    pub energy: f64,
    /// `c_k` per perturber, the module's table's order: the state's
    /// first-order wave function holds `c_k P_k V|Ψ⟩`. Empty for Sijrs.
    pub amplitudes: Vec<f64>,
}

impl ClassEnergy {
    /// A class with no perturber.
    pub(super) fn none() -> Self {
        Self {
            norm: 0.0,
            energy: 0.0,
            amplitudes: Vec::new(),
        }
    }
}

/// The eight classes of one state and their total.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergies {
    /// Each class's, in [`Class::ALL`]'s order.
    pub classes: [ClassEnergy; 8],
    /// `Σ` of the classes' energies: the SC-NEVPT2 correlation energy,
    /// hartree.
    pub total: f64,
}

/// Returns the `(device, pinned)` doubles of scratch [`class_energy`]
/// takes for `class` over `counts` at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one. They are the class's
/// intermediates, then the larger of their builds' scratch and the walk's
/// (its slabs, a batch's `h1e_v`, its tables and contractions); pinned,
/// its tables and what the one-function test reads.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc::scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = scratch(Class::Srs, &counts, Batch::Width(0)).unwrap();
/// let (one, _) = scratch(Class::Srs, &counts, Batch::Width(1)).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn scratch(class: Class, counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width).map(|p| (p.device, p.pinned))
}

/// The `(device, pinned)` doubles of scratch [`class_energies`] takes
/// over `counts` at `batch`: the most of the eight classes' [`scratch`],
/// since each class takes the one scratch in turn.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc::{class_energies_scratch, scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_scratch(&counts, Batch::Width(0)).unwrap();
/// let sr = scratch(Class::Sr, &counts, Batch::Width(0)).unwrap();
/// assert!(sr.0 <= all.0 && sr.1 <= all.1);
/// ```
///
/// # Errors
/// [`scratch`]'s.
pub fn class_energies_scratch(counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = scratch(class, counts, batch)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Returns the norm, energy and amplitudes of `class` for the state
/// `inputs` over the MO blocks `blocks` on gpu0 (the module's "The walk").
///
/// Its slabs are walked `batch` of its batch axis at a time, each read
/// back through the host end `host` (the module's "The walk"). `scratch`
/// and `host` hold [`scratch`]'s doubles. It synchronizes once a slab.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`scratch`]'s, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; an intermediate's, a slab's, a contraction's, a copy's or a
/// divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    inputs.h1e.len() == counts.act.pow(2)
        && inputs.h2e.len() == counts.act.pow(4)
        && inputs.dm1.len() == counts.act.pow(2)
        && inputs.dm2.len() == counts.act.pow(4)
        && inputs.delta.len() == counts.act.pow(2),
    "the active arrays are n_act², n_act⁴"
)]
#[debug_requires(
    matches!(class, Class::Sijrs | Class::Sijr | Class::Srsi)
        || inputs.dm3.len() == counts.act.pow(6),
    "Sr's, Si's, Srs's, Sij's and Sir's dm3 is n_act⁶"
)]
#[debug_requires(
    !matches!(class, Class::Sr | Class::Si)
        || (inputs.f3ca.len() == counts.act.pow(6) && inputs.f3ac.len() == counts.act.pow(6)),
    "Sr's and Si's f3ca and f3ac are n_act⁶"
)]
#[debug_requires(
    inputs.h1e_v_sr.len() == counts.virt * counts.act
        && inputs.h1e_v_si.len() == counts.act * counts.core
        && inputs.h1e_v_sir.len() == counts.virt * counts.core,
    "the h1e_v are n_virt n_act, n_act n_core and n_virt n_core"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn class_energy<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let entry = Entry {
        inputs,
        own: true,
        into: None,
    };
    let tenants = Tenants { host, scratch };
    walk(gpu, class, counts, blocks, entry, batch, tenants).map(|(energy, _)| energy)
}

/// [`class_energy`] with its amplitudes written into `amplitudes`, the
/// class's [`perturbers`] long, and its own left empty.
///
/// # Errors
/// [`class_energy`]'s, and `InvalidConfig`, before anything is enqueued,
/// for `amplitudes` not the class's perturbers long.
///
/// # Panics
/// [`class_energy`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn class_energy_into<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    amplitudes: &mut [f64],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let entry = Entry {
        inputs,
        own: true,
        into: Some(amplitudes),
    };
    let tenants = Tenants { host, scratch };
    walk(gpu, class, counts, blocks, entry, batch, tenants).map(|(energy, _)| energy)
}

/// Writes the packed norm of each perturber of `class` for the transition
/// entry `inputs` into `into` (the module's "A transition entry").
///
/// `into` is its [`perturbers`] long, in [`ClassEnergy::amplitudes`]'
/// order (the module's "A transition entry"); none for Sijrs. Its scratch
/// and host end are [`class_energy_into`]'s.
///
/// # Errors
/// [`class_energy_into`]'s.
///
/// # Panics
/// [`class_energy`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn transition_norms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    into: &mut [f64],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    if class == Class::Sijrs {
        return Ok(());
    }
    let entry = Entry {
        inputs,
        own: false,
        into: Some(into),
    };
    let tenants = Tenants { host, scratch };
    walk(gpu, class, counts, blocks, entry, batch, tenants).map(|_| ())
}

/// The eight classes of the state `inputs`, in [`Class::ALL`]'s order,
/// and their total: [`class_energy`] of each in turn over the one
/// `scratch` and `host`, which hold [`class_energies_scratch`]'s doubles.
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy`]'s.
#[track_caller]
pub fn class_energies<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| class_energy(gpu, class, counts, blocks, inputs, batch, host, scratch))
        .collect::<Result<_>>()?;
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// [`class_energies`] and the smallest denominator its walks form,
/// `min |Δ_t + H_t / N_t|` over the kept perturbers (the guard's, and a
/// one-function class's `|Δ_t + η|` over every one), Sijrs's
/// `|ε_a + ε_b − ε_i − ε_j|` over all of its ([`sijrs_nearest`]);
/// infinite with none kept, NaN where one is NaN. QD's diagonal walk
/// ([`super::qd::sc_effective_hamiltonian_with_denominator`]). With
/// `into`, every class's [`perturbers`] long one after another in
/// [`Class::ALL`]'s order, the amplitudes are written there and the
/// classes' own left empty.
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail, and `InvalidConfig` for
/// `into` not the classes' perturbers long.
///
/// # Panics
/// [`class_energy`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(super) fn class_energies_nearest<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    mut into: Option<&mut [f64]>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, f64)> {
    let total: usize = Class::ALL.iter().map(|&c| perturbers(c, counts)).sum();
    if let Some(into) = &into
        && into.len() != total
    {
        return Err(Error::config(format!(
            "nevpt2: a state's {total} perturbers' amplitudes are given {} doubles",
            into.len()
        )));
    }
    let mut nearest = f64::INFINITY;
    let mut classes = Vec::new();
    let mut start = 0;
    for &class in &Class::ALL {
        let count = perturbers(class, counts);
        let run =
            (into.as_deref_mut()).map(|i| i.get_mut(start..start + count).unwrap_or_default());
        start += count;
        let entry = Entry {
            inputs,
            own: true,
            into: run,
        };
        let tenants = Tenants {
            host: &mut *host,
            scratch: &mut *scratch,
        };
        let (energy, at) = walk(gpu, class, counts, blocks, entry, batch, tenants)?;
        nearest = nearer(nearest, at);
        classes.push(energy);
    }
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2: not eight classes"))?;
    Ok((ClassEnergies { classes, total }, nearest))
}
