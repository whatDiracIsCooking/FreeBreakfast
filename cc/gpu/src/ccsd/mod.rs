//! The closed-shell DF-CCSD energy's phases (`docs/ccsd.md`, "The
//! phases"), each a walk of tasks dealt over every GPU, over the
//! contraction and kernels of the crate.

#![forbid(unsafe_code)]

use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Part};

pub mod density;
pub mod dress;
pub mod hessian;
pub mod iteration;
pub mod ladder;
pub mod lambda;
pub mod relaxation;
pub mod residual;

/// Says where the ladder and residual phases read `B̃_vv`.
///
/// `B̃_vv` is `n_aux × n_vir × n_vir` with `B̃_Q,ac` at `Q + n_aux (c + n_vir
/// a)` (`docs/ccsd.md`, "The phases"): its host slab, which a phase uploads
/// into its own scratch through its staging, or the caller's copy on the
/// phase's GPU, which a phase cut [`in_place`](ladder::LadderPhase::in_place)
/// reads where it is, holding none of it.
#[derive(Clone, Copy)]
pub enum Vv<'a> {
    /// The host slab.
    Host(&'a [f64]),
    /// The caller's copy on the phase's GPU, written by
    /// [`DressPhase::run_share`](dress::DressPhase::run_share) or
    /// [`DressPhase::upload_vv`](dress::DressPhase::upload_vv).
    Device(Part<'a, f64>),
}

impl Vv<'_> {
    /// Its doubles.
    pub(crate) fn len(&self) -> usize {
        match self {
            Vv::Host(vv) => vv.len(),
            Vv::Device(vv) => vv.len(),
        }
    }

    /// Whether it is the caller's device copy.
    pub(crate) fn on_device(&self) -> bool {
        matches!(self, Vv::Device(_))
    }
}

/// One GPU's share of a phase's tasks, and where it is enqueued.
///
/// A phase dealt over `n_gpus` GPUs gives GPU `k` the tasks `p ≡ k (mod
/// n_gpus)`; one GPU's run is the share `k = 0` of `n_gpus = 1`.
#[derive(Clone, Copy)]
pub struct Share<'a> {
    /// The GPU's index among those the phase is dealt over.
    pub k: usize,
    /// How many GPUs the phase is dealt over.
    pub n_gpus: usize,
    /// The GPU the share is enqueued on.
    pub gpu: &'a GpuResources,
    /// The stream the pinned buffers' copies run on.
    pub ring: &'a ForkStream,
}

/// The two pinned buffers a share runs through and hands back.
#[derive(Debug)]
pub struct Pinned<S, L> {
    /// What goes up is copied through it.
    pub staging: S,
    /// What comes down lands in it.
    pub landing: L,
}

/// The orbitals a phase is cut over, by kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrbitalCounts {
    /// The frozen occupied orbitals.
    pub n_frz: usize,
    /// The active occupied orbitals.
    pub n_act: usize,
    /// The virtuals.
    pub n_vir: usize,
}

/// Every GPU's guard and ring stream, gpu0 first.
pub struct Gpus<'a, 'g> {
    /// Every GPU's guard.
    pub guards: &'a mut [&'g mut GpuResources],
    /// Every GPU's ring stream, in the guards' order.
    pub rings: &'a [&'a ForkStream],
}

/// The tenants carved from the GPUs' scratch for an iteration or a body.
pub struct Carved<'a, O, Z> {
    /// Every GPU's tenants, gpu0's first.
    pub on: &'a mut [O],
    /// What gpu0 holds beside them.
    pub zero: &'a mut Z,
}

/// A singles and a doubles vector: the amplitudes, the multipliers or a
/// first-order pair of either.
#[derive(Clone, Copy, Debug)]
pub struct Vector<S, D = S> {
    /// The singles, `n_act × n_vir`.
    pub singles: S,
    /// The doubles, `n_act × n_act × n_vir × n_vir`.
    pub doubles: D,
}
