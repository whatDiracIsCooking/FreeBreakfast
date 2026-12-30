//! What `nevpt2_hessian_response`'s stages share: the lengths they index
//! by ([`Lens`]), what `compute` gathered off the bus ([`Reads`]), and
//! the reads with the `Output` and the copies' host end ([`Body`]), whose
//! methods the stages are.

use fb_basis::BasisSet;
use fb_ci::strings::StringSet;
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::View;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::Rotations;
use fb_mrpt::nevpt2::adjoint::Functional;

use super::super::files::Nevpt2HessianResponseOutput;
use super::super::product::Pc;
use super::super::response::Nevpt2HessianResponseStep;
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfOutput;
use crate::steps::casscf::hessian::response::CasscfHessianResponseOutput;
use crate::steps::hessian_shell::HessianShellOutput;
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;

/// The lengths the stages index by.
#[derive(Clone, Copy)]
pub(super) struct Lens {
    /// The AOs, and the orbitals: every orbital is an AO's.
    pub(super) n: usize,
    /// The aux functions.
    pub(super) q: usize,
    /// The active orbitals.
    pub(super) a: usize,
    /// The core orbitals.
    pub(super) nc: usize,
    /// The Cartesians, `3 n_atom`.
    pub(super) x: usize,
    /// An orbital block, `n²`.
    pub(super) m2: usize,
    /// B's, `q n²`.
    pub(super) qm2: usize,
    /// The packed rotating pairs.
    pub(super) count: usize,
    /// The determinants, every root's.
    pub(super) rd: usize,
    /// The roots' rotations the operator makes parameters.
    pub(super) theta_len: usize,
    /// The operator's columns' length, `count + rd + theta_len`.
    pub(super) size: usize,
}

/// What the stages read, as [`compute`](super::compute) gathered it off
/// the bus.
#[derive(Clone, Copy)]
pub(super) struct Reads<'a> {
    pub(super) view: &'a View<'a, MainBus, Nevpt2HessianResponseStep>,
    pub(super) scratch: &'a Lease<'a>,
    pub(super) shared: &'a Shared,
    pub(super) aux: &'a BasisSet,
    pub(super) manager: &'a EriManager,
    pub(super) f: &'a Functional,
    pub(super) pairs: &'a Pairs,
    pub(super) sets: &'a (StringSet, StringSet),
    pub(super) casscf: &'a CasscfOutput,
    pub(super) lagrangian: &'a Nevpt2ResponseOutput,
    pub(super) store: &'a HessianShellOutput,
    pub(super) cp: &'a CasscfHessianResponseOutput,
    /// h_AO on gpu0.
    pub(super) h: Part<'a, f64>,
    /// C on gpu0.
    pub(super) c: Part<'a, f64>,
    /// The root on gpu0, every root of a QD state.
    pub(super) vector: Part<'a, f64>,
    /// The metric on gpu0.
    pub(super) metric: Part<'a, f64>,
    /// The roots' weights, one of 1 at one root.
    pub(super) weights: &'a [f64],
    /// Whether the state is a QD one.
    pub(super) quasi: bool,
    pub(super) rotations: Rotations,
    /// PC's floor, none under SC.
    pub(super) pc: Option<Pc>,
    pub(super) lens: Lens,
}

/// What every stage holds: the reads, the `Output` and the copies' host
/// end, home between two copies.
pub(super) struct Body<'s, 'a> {
    pub(super) r: Reads<'a>,
    pub(super) out: &'s mut Nevpt2HessianResponseOutput,
    pub(super) io: Option<PinnedScratch<'a, f64>>,
}
