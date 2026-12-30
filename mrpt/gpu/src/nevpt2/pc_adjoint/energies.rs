//! Runs the eight classes of one state backwards, one after another.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, HostSliceMut};

use super::one_class::class_energy_adjoint;
use super::plan::adjoint_scratch;
use crate::class::{Batch, Class};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::nevpt2::pc::{ClassEnergies, ClassEnergy};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::EnergyBars;

/// Returns the `(device, pinned)` doubles of scratch
/// [`class_energies_adjoint`] takes over `counts` at `batch`.
///
/// They are the most of the eight classes' [`adjoint_scratch`], since each
/// class takes the one scratch in turn, `lwork` syevd's work at every
/// order up to the largest basis, `max(n_act³, 2 n_act²)`, as
/// [`crate::nevpt2::pc::class_energies_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{adjoint_scratch, class_energies_adjoint_scratch};
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_adjoint_scratch(&counts, Batch::Width(0), 64).unwrap();
/// let sr = adjoint_scratch(Class::Sr, &counts, Batch::Width(0), 64).unwrap();
/// assert!(sr.0 <= all.0 && sr.1 <= all.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn class_energies_adjoint_scratch(
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = adjoint_scratch(class, counts, batch, lwork)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Runs the eight classes of the state `inputs` backwards, in
/// [`Class::ALL`]'s order.
///
/// It runs [`class_energy_adjoint`] of each in turn at `floor` over the
/// one `scratch` and `host`, which hold
/// [`class_energies_adjoint_scratch`]'s doubles, the PC correlation
/// energy's raw partial derivatives added onto `bars` and onto Λ; it
/// returns the forward's [`class_energies`](crate::nevpt2::pc::class_energies),
/// each class's energy, cut and dropped count. A refused class is the
/// call's error, the energy's own.
///
/// # Errors
/// [`class_energy_adjoint`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's but the class"
)]
#[track_caller]
pub fn class_energies_adjoint<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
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
            class_energy_adjoint(
                gpu,
                class,
                counts,
                blocks,
                inputs,
                batch,
                floor,
                bars,
                &mut lambda,
                host,
                host_info,
                scratch,
                info,
            )
        })
        .collect::<Result<_>>()?;
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2 PC reverse: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}
