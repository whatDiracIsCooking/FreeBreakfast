//! Holds one call of QD-NEVPT2's couplings, SC's or PC's, and the kets a
//! diagonal call hands back.

use fb_core::error_handling::Result;

use crate::class::Batch;
use crate::integrals::{BlockSource, Counts};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::{pc, sc};

/// One call of the couplings, SC's or PC's: its n × n elements.
pub(super) enum Coupled {
    Sc(Vec<Option<sc::ClassEnergies>>),
    Pc(Vec<Option<pc::ClassEnergies>>),
}

/// The kets a diagonal call hands back.
pub(super) enum Kets {
    Sc(Vec<sc::ClassEnergies>),
    Pc(Vec<pc::ClassEnergies>),
}

impl Coupled {
    /// [`crate::nevpt2::qd::sc_effective_hamiltonian`] or
    /// [`crate::nevpt2::qd::pc_effective_hamiltonian`] (where `pc`) of `pairs`, at
    /// the walks' widest batch and PC's floor 0, with `kets` passed back
    /// off the diagonal.
    pub(super) fn of<H, I>(
        pc: bool,
        gpu: &fb_core_gpu::device::GpuResources,
        (counts, blocks, pairs): (&Counts, &impl BlockSource, &[Option<EnergyInputs<'_>>]),
        kets: Option<&Kets>,
        (host, host_info): (&mut Option<H>, &mut Option<I>),
        (scratch, info): (
            &mut impl fb_core_gpu::device::DeviceSliceMut<f64>,
            &mut impl fb_core_gpu::device::DeviceSliceMut<i32>,
        ),
    ) -> Result<Self>
    where
        H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
        I: fb_core_gpu::device::HostSliceMut<i32> + std::ops::DerefMut<Target = [i32]>,
    {
        let batch = Batch::Budget;
        Ok(match (pc, kets) {
            (false, kets) => {
                let kets = match kets {
                    Some(Kets::Sc(k)) => &k[..],
                    _ => &[],
                };
                Self::Sc(crate::nevpt2::qd::sc_effective_hamiltonian(
                    gpu, counts, blocks, pairs, kets, batch, host, scratch,
                )?)
            }
            (true, kets) => {
                let kets = match kets {
                    Some(Kets::Pc(k)) => &k[..],
                    _ => &[],
                };
                Self::Pc(crate::nevpt2::qd::pc_effective_hamiltonian(
                    gpu, counts, blocks, pairs, kets, batch, 0.0, host, host_info, scratch, info,
                )?)
            }
        })
    }

    /// The diagonal's elements, the n states' kets.
    pub(super) fn kets(&self, n: usize) -> Kets {
        let own = |k: usize| k * n + k;
        match self {
            Self::Sc(e) => Kets::Sc((0..n).filter_map(|k| e[own(k)].clone()).collect()),
            Self::Pc(e) => Kets::Pc((0..n).filter_map(|k| e[own(k)].clone()).collect()),
        }
    }

    /// Element `at`'s total, 0 where it is omitted.
    pub(super) fn total(&self, at: usize) -> f64 {
        match self {
            Self::Sc(e) => e[at].as_ref().map_or(0.0, |e| e.total),
            Self::Pc(e) => e[at].as_ref().map_or(0.0, |e| e.total),
        }
    }
}
