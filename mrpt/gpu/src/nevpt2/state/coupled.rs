//! Holds one call of QD-NEVPT2's couplings, SC's or PC's, and the kets a
//! diagonal call hands back.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{GpuResources, Part};

use crate::class::Batch;
use crate::class_solve;
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts};
use crate::nevpt2::sc;

/// What every call of the couplings reads: the guard, the walks' source,
/// the inputs every element shares, and (tu|vw) and δ.
pub(super) struct Coupling<'x, B> {
    /// gpu0's guard.
    pub(super) gpu: &'x GpuResources,
    /// The walks' source over the shared blocks.
    pub(super) blocks: &'x B,
    /// The shared orbitals' inputs, an element's RDMs over them.
    pub(super) base: EnergyInputs<'x>,
    /// (tu|vw), `n_act⁴`.
    pub(super) eri: Part<'x, f64>,
    /// δ, `n_act²`.
    pub(super) delta: Part<'x, f64>,
}

/// The class walk's scratch and its host ends.
pub(super) struct WalkScratch<'x, 'l> {
    /// The walk's device scratch, `trans_rdm3`'s tiles in its front first.
    pub(super) walk: &'x mut DeviceScratch<'l, f64>,
    /// PC's eigensolve flags.
    pub(super) info: &'x mut DeviceScratch<'l, i32>,
    /// The walk's host end.
    pub(super) host: &'x mut Option<PinnedScratch<'l, f64>>,
    /// The flags' host end.
    pub(super) host_info: &'x mut Option<PinnedScratch<'l, i32>>,
}

/// One call of the couplings, SC's or PC's: its n × n elements.
pub(super) enum Coupled {
    Sc(Vec<Option<sc::ClassEnergies>>),
    Pc(Vec<Option<class_solve::ClassEnergies>>),
}

/// The kets a diagonal call hands back.
pub(super) enum Kets {
    Sc(Vec<sc::ClassEnergies>),
    Pc(Vec<class_solve::ClassEnergies>),
}

impl Coupled {
    /// [`crate::nevpt2::qd::sc_effective_hamiltonian`] or
    /// [`crate::nevpt2::qd::pc_effective_hamiltonian`] (where `pc`) of `pairs`, at
    /// the walks' widest batch and PC's floor 0, with `kets` passed back
    /// off the diagonal.
    pub(super) fn of<B: BlockSource>(
        pc: bool,
        counts: &Counts,
        at: &Coupling<'_, B>,
        pairs: &[Option<EnergyInputs<'_>>],
        kets: Option<&Kets>,
        w: &mut WalkScratch<'_, '_>,
    ) -> Result<Self> {
        let (gpu, blocks, batch) = (at.gpu, at.blocks, Batch::Budget);
        Ok(match (pc, kets) {
            (false, kets) => {
                let kets = match kets {
                    Some(Kets::Sc(k)) => &k[..],
                    _ => &[],
                };
                Self::Sc(crate::nevpt2::qd::sc_effective_hamiltonian(
                    gpu,
                    counts,
                    blocks,
                    pairs,
                    kets,
                    batch,
                    &mut *w.host,
                    &mut *w.walk,
                )?)
            }
            (true, kets) => {
                let kets = match kets {
                    Some(Kets::Pc(k)) => &k[..],
                    _ => &[],
                };
                Self::Pc(crate::nevpt2::qd::pc_effective_hamiltonian(
                    gpu,
                    counts,
                    blocks,
                    pairs,
                    kets,
                    batch,
                    0.0,
                    &mut *w.host,
                    &mut *w.host_info,
                    &mut *w.walk,
                    &mut *w.info,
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
