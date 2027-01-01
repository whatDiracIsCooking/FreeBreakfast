//! Computes QD-NEVPT2's third order, SC's and PC's, for a QD state's cubic
//! (`docs/nevpt2_cubic.md`, "The second line tangent", "A QD state").
//!
//! It is the second derivative Ë of the couplings' bars along a line of
//! every pair's inputs, x(s) with x′(0) = ẋ and x″(0) = ẍ, forward over
//! forward over the QD reverse pass, one order past [`super::qd_hvp`]'s
//! pair walk, for a QD state's cubic (`docs/nevpt2_cubic.md`, "The second
//! line tangent", "A QD state"): SC's [`sc_effective_hamiltonian_second`]
//! over the reverse pass of
//! [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint),
//! over the scratch [`sc_effective_hamiltonian_second_scratch`] sizes, at
//! one root and W = 1 [`class_energy_second`] of every class; PC's
//! [`pc_effective_hamiltonian_second`] (the module's "PC-QD") over
//! [`pc_effective_hamiltonian_second_scratch`]'s.
//!
//! # The three terms, at every coupling
//!
//! L = Σ_IN W_IN C_IN, each perturber's coupling with ket N the one finish
//! g = −T̄ N / d, d = N Δ + H, over ket N's own tables (N, H, Δ), T̄ the
//! mean of the two ordered pairs' packed norms, T̄_NN = N ([`super::qd_hvp`],
//! "One finish for every coupling", `nevpt2.tex` eq. `qd-scfinish`). Its
//! multipliers are, with τ = Σ_I W_IN T̄_IN and c = −N / d,
//!
//! ```text
//! P = −τ H / d² + W_NN c     Q = τ N / d²     R = τ N² / d²      on N's own N, H, Δ
//! B_MN = ½ (W_MN c^N + W_NM c^M)                                  on each ordered norm of {M, N}
//! ```
//!
//! (a one-function class's c = −1 / (Δ + η), P = W_NN c, R = τ c² and η's
//! bar Σ R onto its blocks), so the bars are linear in m = (P, Q, R, B) at
//! the tables, and along the line, as [`super::sc_second`]'s,
//!
//! ```text
//! Ë = B(x; m̈) + 2 ∂_ẋ B(x; ṁ) + ∂²_ẋẋ B(x; m) + ∂_ẍ B(x; m)
//! ```
//!
//! - **The multipliers' second tangent** m̈, analytic: c, τ, P, Q, R and B
//!   carried as truncated Taylor series in s through products and 1/d from
//!   the tables' (F, Ḟ, F̈), τ's from each ket's own N and each ordered
//!   pair's T. Each ket's c reads its own tables alone, so its jet, and
//!   every B's, is known from the ket's own passes before any pair walks;
//!   τ's needs every pair's.
//! - **The bars at the multipliers' tangent**: each ket's six shifted own
//!   passes and each ordered pair's six shifted norm passes along ẋ at 2ṁ
//!   (2Ḃ), by [`super::sc_hvp`]'s first-derivative weights.
//! - **The bars at fixed multipliers**: each walk's six shifted passes along
//!   ẋ at m by the even stencil, its centre folded into the base pass's
//!   seed, and six along ẍ at m by the first-derivative weights.
//!
//! At fixed multipliers the bars and every N, H and T table are polynomials
//! along a straight line ([`super::sc_second`], "Exact by degree, not a
//! difference"), so each stencil is the derivative, its step for rounding
//! alone and each entry's its own; the tables' reads give Ḟ and ∂²F along
//! ẋ, ∂_ẍ F along ẍ. Euler's three zeros of the off-diagonal finish and its
//! rank-one (H, Δ) block (`nevpt2.tex`, "qd-scfinish") are identities of
//! these formulas, not separately formed.

use std::ops::DerefMut;

use fb_core::error_handling::Result;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::sc::{ClassEnergy, walked};
use super::sc_second::class_energy_second;
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::intermediates::adjoint::whole_mut;

mod jets;
mod pc;
mod sc;

pub use self::pc::{pc_effective_hamiltonian_second, pc_effective_hamiltonian_second_scratch};
pub use self::sc::{
    QdSecondEmpty, sc_effective_hamiltonian_second, sc_effective_hamiltonian_second_scratch,
};

/// What a pass of the line takes beside its bars: Λ with its frozen count,
/// the pinned host end and the device scratch.
struct Scratch<'a, 's, L, H> {
    /// Λ's bars, in Λ's layout.
    lambda: &'a mut L,
    /// The frozen orbitals before the correlated frame.
    frozen: usize,
    /// The pinned host end.
    host: &'a mut Option<H>,
    /// The device scratch the passes take in turn.
    work: &'a mut PartMut<'s, f64>,
}

impl<'s, L, H> Scratch<'_, 's, L, H> {
    /// Lends the four to one stage, to be taken again after it.
    fn lend(&mut self) -> Scratch<'_, 's, L, H> {
        Scratch {
            lambda: &mut *self.lambda,
            frozen: self.frozen,
            host: &mut *self.host,
            work: &mut *self.work,
        }
    }
}

/// Sijrs's line: the point, its first and second tangents, the batch and
/// the weight tr W.
struct TraceLine<'a, B, D> {
    /// The point's MO blocks.
    blocks: &'a MoBlocks<B>,
    /// The point's inputs, the first entry's.
    inputs: &'a EnergyInputs<'a>,
    /// The first tangent, as [`class_energy_second`] takes it.
    first: (&'a MoBlocks<D>, &'a EnergyInputs<'a>),
    /// The second tangent, as the first.
    second: (&'a MoBlocks<D>, &'a EnergyInputs<'a>),
    /// The batch every walk takes.
    batch: Batch,
    /// tr W.
    trace: f64,
}

/// Sijrs's second line tangent along `line` at its weight, which reads no
/// RDM: [`class_energy_second`]'s bars onto a Λ and orbital energies of its
/// own in `scratch`'s device end, then taken at the trace onto `shared`'s
/// and `scratch`'s Λ; none where the class has no perturber.
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' bars at tr W, a double an orbital"
)]
#[track_caller]
fn sijrs_second_at_trace<B, D, L, H>(
    gpu: &GpuResources,
    counts: &Counts,
    line: &TraceLine<'_, B, D>,
    shared: &mut EnergyBars<'_>,
    scratch: Scratch<'_, '_, L, H>,
) -> Result<ClassEnergy>
where
    B: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    if !walked(Class::Sijrs, counts) {
        return Ok(ClassEnergy::none());
    }
    let _sijrs = scope!("sijrs");
    let Scratch {
        lambda,
        frozen,
        host,
        work,
    } = scratch;
    let (mut own_lambda, mut rest) = split_at_mut(work, lambda.len());
    gpu.stream().zero(&mut own_lambda)?;
    let (mut e_core, mut e_virt) = (vec![0.0; counts.core], vec![0.0; counts.virt]);
    let mut on = EnergyBars {
        h1e: whole_mut(&mut shared.h1e),
        h2e: whole_mut(&mut shared.h2e),
        h1e_v_sr: whole_mut(&mut shared.h1e_v_sr),
        h1e_v_si: whole_mut(&mut shared.h1e_v_si),
        h1e_v_sir: whole_mut(&mut shared.h1e_v_sir),
        dm1: whole_mut(&mut shared.dm1),
        dm2: whole_mut(&mut shared.dm2),
        dm3: whole_mut(&mut shared.dm3),
        f3ca: whole_mut(&mut shared.f3ca),
        f3ac: whole_mut(&mut shared.f3ac),
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    let (sijrs, _) = class_energy_second(
        gpu,
        Class::Sijrs,
        counts,
        line.blocks,
        line.inputs,
        (line.first, line.second),
        line.batch,
        &mut on,
        (&mut own_lambda, frozen),
        host,
        &mut rest,
    )?;
    let whole = Block::whole(&[lambda.len()]);
    permute(
        gpu,
        line.trace,
        (&own_lambda, &whole),
        1.0,
        (&mut *lambda, &whole),
    )?;
    for (to, v) in shared.e_core.iter_mut().zip(&e_core) {
        *to += line.trace * v;
    }
    for (to, v) in shared.e_virt.iter_mut().zip(&e_virt) {
        *to += line.trace * v;
    }
    Ok(sijrs)
}
