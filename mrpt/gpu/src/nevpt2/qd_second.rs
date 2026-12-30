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
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, split_at_mut};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::sc::{ClassEnergy, EnergyInputs, walked};
use super::sc_adjoint::{EnergyBars, whole_mut};
use super::sc_second::class_energy_second;
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};

mod jets;
mod pc;
mod sc;

pub use self::pc::{pc_effective_hamiltonian_second, pc_effective_hamiltonian_second_scratch};
pub use self::sc::{
    QdSecondEmpty, sc_effective_hamiltonian_second, sc_effective_hamiltonian_second_scratch,
};

/// Sijrs's second line tangent along `line` at weight `trace`, which reads
/// no RDM: [`class_energy_second`]'s bars onto a Λ and orbital energies of
/// its own in `work`, then taken at the trace onto `shared`'s and
/// `lambda`; none where the class has no perturber.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_second's, the trace and the shared set in its bars' place"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's two tangents, as class_energy_second takes them"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' bars at tr W, a double an orbital"
)]
#[track_caller]
fn sijrs_second_at_trace<D, H>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    line: (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
    (batch, trace): (Batch, f64),
    shared: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy>
where
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    if !walked(Class::Sijrs, counts) {
        return Ok(ClassEnergy::none());
    }
    let _sijrs = scope!("sijrs");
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
        blocks,
        inputs,
        line,
        batch,
        &mut on,
        (&mut own_lambda, frozen),
        host,
        &mut rest,
    )?;
    let whole = Block::whole(&[lambda.len()]);
    permute(
        gpu,
        trace,
        (&own_lambda, &whole),
        1.0,
        (&mut *lambda, &whole),
    )?;
    for (to, v) in shared.e_core.iter_mut().zip(&e_core) {
        *to += trace * v;
    }
    for (to, v) in shared.e_virt.iter_mut().zip(&e_virt) {
        *to += trace * v;
    }
    Ok(sijrs)
}
