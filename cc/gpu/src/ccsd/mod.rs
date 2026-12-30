//! The closed-shell DF-CCSD energy's phases (`docs/ccsd.md`, "The
//! phases"), each a walk of tasks dealt over every GPU, over the
//! contraction and kernels of the crate.

#![forbid(unsafe_code)]

use fb_core_gpu::device::{DeviceSlice, Part};

pub mod density;
pub mod dress;
pub mod hessian;
pub mod iteration;
pub mod ladder;
pub mod lambda;
pub mod relaxation;
pub mod residual;

/// Where the ladder and residual phases read `B̃_vv`: its host slab, or the
/// caller's copy on the phase's GPU.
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
