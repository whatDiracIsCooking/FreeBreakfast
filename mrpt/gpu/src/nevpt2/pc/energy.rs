//! Walks a state's classes: one class's energy, the eight, and its bras' couplings beside them.
//!
//! **A coupling inside the ket's walk** is `class_solve::coupling`'s sum
//! with no held `g_J` (`class_energies_coupled`): the ket's own walk
//! contracts each batch's slabs against a bra's T_{I←J} beside its own T,
//! and the finish sums `C_IJ` from the batch's own rows, `g_tk = y_tk / (λ_k + Δ_t)`, the
//! exchange partner's from its own row (Sijr's) or the exchange rows
//! (Srsi's) over the same Δ. The bras take turns, one T and t1 at a time,
//! so the ket's class walks once a bra; the state's energy and poles are
//! the first walk's. A caller that reads every amplitude as it is formed,
//! D^PT2's (`crate::nevpt2::nac`), takes them from `class_energy_each`.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut};

use super::super::sc;
use super::walk::Entry;
#[cfg(doc)]
use super::{class_energies_scratch, scratch};
use crate::class::{Batch, Class, sizes, tuples};
#[cfg(doc)]
use crate::class_solve::coupling;
use crate::class_solve::{
    Amplitudes, ClassEnergies, ClassEnergy, Walk, sijrs, sijrs_nearest, step,
};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts};

/// Returns the PC energy, cut and amplitudes of `class` for the state
/// `inputs` over the MO blocks `blocks` on gpu0.
///
/// Its slabs are walked `batch` of its batch axis at a time, each read
/// back through the host end `host` (the module's "The walk"), S cut at
/// `max(1e-13, 100 ε √d, floor)` of its largest eigenvalue
/// ([`crate::class_solve`]'s "The cut"; 0 the round-off cut alone). `scratch` and `host` hold
/// [`scratch`]'s doubles at syevd's work over the class's orders, which
/// this queries on `gpu`; `info` and `host_info` one `i32` each, the
/// eigensolves' flag. It synchronizes twice for the solve and once a slab.
/// Sijrs is [`crate::class_solve`]'s, its energy alone.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`scratch`]'s, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; `Numerical` naming the class for a failed eigensolve, a
/// metric with no positive eigenvalue, an intruder or a denominator at
/// round-off ([`crate::class_solve`]'s "Poles, not signs"); an
/// intermediate's, a slab's, a contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the blocks, the state, the floor and the four tenants"
)]
#[track_caller]
pub fn class_energy<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    own_class(
        gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
    )
    .map(|(energy, _)| energy)
}

/// [`class_energy`]'s body, and beside it the smallest denominator its
/// walk forms, `min |λ_k + Δ_t|` over every tuple and kept mode (the
/// poles' nearest), Sijrs's its own ([`sijrs_nearest`]); infinite with
/// no tuple, NaN where one is NaN.
#[expect(clippy::too_many_arguments, reason = "class_energy's")]
#[track_caller]
pub(super) fn own_class<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        let (_, energy) = sijrs(gpu, counts, blocks, inputs, batch, host, scratch)?;
        let nearest = match sc::walked(class, counts) {
            true => sijrs_nearest(inputs.e_core, inputs.e_virt),
            false => f64::INFINITY,
        };
        let energy = ClassEnergy {
            energy,
            ..ClassEnergy::none()
        };
        return Ok((energy, nearest));
    }
    let extent = sizes(class, counts).1;
    if tuples(class, counts, extent) == 0 {
        return Ok((ClassEnergy::none(), f64::INFINITY));
    }
    let step = step(gpu, class, counts, batch, host, scratch, 0)?;
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let entry = Entry {
        floor,
        span: None,
        bras: &[],
        amplitudes: Amplitudes::Held,
    };
    let (energy, nearest, _) = walk.class(class, blocks, step, entry, scratch, info)?;
    Ok((energy, nearest))
}

/// Runs the eight classes of the state `inputs` in [`Class::ALL`]'s order
/// and returns each one's energy and their total.
///
/// It runs [`class_energy`] of each in turn at `floor` over the one
/// `scratch` and `host`, which hold [`class_energies_scratch`]'s doubles.
/// A refused class is the call's error: a total without it is not
/// PC-NEVPT2.
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy`]'s.
#[expect(clippy::too_many_arguments, reason = "class_energy's but the class")]
#[track_caller]
pub fn class_energies<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergies>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| {
            class_energy(
                gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
            )
        })
        .collect::<Result<_>>()?;
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// [`class_energies`] of state J, `inputs`, and the couplings of the
/// bras `bras` against it (`class_solve::coupling`'s "A transition
/// entry"), each bra the transition entry of a pair (J, I), bra J and ket
/// I, whose coupling
/// `C_IJ` reads J's solve: each class walks J's slabs once a bra (once
/// with none), the bra's `y` contracted from the same slabs and its
/// coupling summed from the batch's amplitudes while they are on the
/// host, so no amplitude is held past its batch. With no bra each
/// class's amplitudes are held in its [`ClassEnergy::g`], the kets a later
/// [`coupling`] reads; with any, every `g` is empty. With `span`, each
/// class's U is read into its head, the class's and its bras' while the
/// class walks, and every [`ClassEnergy::u`] is empty. Beside them the
/// smallest denominator J's walks form, `min |λ_k + Δ_t|` over every
/// class's tuples and kept modes, Sijrs's its own ([`sijrs_nearest`]);
/// infinite with none, NaN where one is NaN. Each bra's element is its
/// eight classes, each `energy` the coupling, its cut the ket's and its U
/// and amplitudes empty, Sijrs's zero (⟨I|J⟩ = 0). QD's diagonal walk
/// ([`crate::nevpt2::qd::pc_effective_hamiltonian_with_denominator`]).
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy's but the class, and the bras"
)]
#[track_caller]
pub(in crate::nevpt2) fn class_energies_coupled<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    bras: &[&EnergyInputs<'_>],
    batch: Batch,
    floor: f64,
    mut span: Option<&mut [f64]>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergies, f64, Vec<ClassEnergies>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let mut nearest = f64::INFINITY;
    let mut classes = Vec::new();
    let mut coupled: Vec<Vec<ClassEnergy>> = bras.iter().map(|_| Vec::new()).collect();
    for &class in &Class::ALL {
        let extent = sizes(class, counts).1;
        let (energy, at, couplings) = if class == Class::Sijrs || tuples(class, counts, extent) == 0
        {
            let (energy, at) = own_class(
                gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
            )?;
            (energy, at, bras.iter().map(|_| 0.0).collect())
        } else {
            let slots = usize::from(!bras.is_empty());
            let step = step(gpu, class, counts, batch, host, scratch, slots)?;
            let mut walk = Walk {
                gpu,
                counts,
                inputs,
                host: &mut *host,
                host_info: &mut *host_info,
            };
            let kept = if bras.is_empty() {
                Amplitudes::Held
            } else {
                Amplitudes::Dropped
            };
            let entry = Entry {
                floor,
                span: span.as_deref_mut(),
                bras,
                amplitudes: kept,
            };
            walk.class(class, blocks, step, entry, scratch, info)?
        };
        nearest = sc::nearer(nearest, at);
        for (to, c) in coupled.iter_mut().zip(couplings) {
            to.push(ClassEnergy {
                energy: c,
                dropped: energy.dropped,
                cut: energy.cut,
                kept: energy.kept,
                u: Vec::new(),
                g: Vec::new(),
            });
        }
        classes.push(energy);
    }
    let eight = |classes: Vec<ClassEnergy>| -> Result<ClassEnergies> {
        let total = classes.iter().map(|c| c.energy).sum();
        let classes = <[ClassEnergy; 8]>::try_from(classes)
            .map_err(|_| Error::config("nevpt2 PC: not eight classes"))?;
        Ok(ClassEnergies { classes, total })
    };
    let bras = coupled.into_iter().map(eight).collect::<Result<_>>()?;
    Ok((eight(classes)?, nearest, bras))
}

/// `class`'s PC energy for the state `inputs`, as [`class_energy`] gives
/// it but with its amplitudes handed to `each` as its walk forms them,
/// `each(U, t, k, g_tk)`, U the class's `d × m` column-major and `t` the
/// tuple in the module's order, and none held: its `g` empty. With
/// `span`, U is read into its head, not the heap, and its `u` is empty.
/// Sijrs and a class with no tuple form none. Its scratch and host ends
/// are [`scratch`]'s, as [`class_energy`]'s.
///
/// # Errors
/// [`class_energy`]'s.
///
/// # Panics
/// [`class_energy`]'s.
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "class_energy's, and the hand-over, U and one amplitude"
)]
#[track_caller]
pub(in crate::nevpt2) fn class_energy_each<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    span: Option<&mut [f64]>,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    each: &mut dyn FnMut(&[f64], usize, usize, f64),
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let extent = sizes(class, counts).1;
    if class == Class::Sijrs || tuples(class, counts, extent) == 0 {
        return class_energy(
            gpu, class, counts, blocks, inputs, batch, floor, host, host_info, scratch, info,
        );
    }
    let step = step(gpu, class, counts, batch, host, scratch, 0)?;
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let entry = Entry {
        floor,
        span,
        bras: &[],
        amplitudes: Amplitudes::Each(each),
    };
    walk.class(class, blocks, step, entry, scratch, info)
        .map(|(energy, ..)| energy)
}
