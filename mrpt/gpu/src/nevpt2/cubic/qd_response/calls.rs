//! [`qd_response`](super::qd_response())'s calls whose contraction picks
//! the body (its stages 2, 3 and 6): E^corr\[W\]'s walk backwards, the
//! Hessian's first-order product and the cubic product at W, SC's or PC's,
//! the QD siblings of the one-root response's.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{GpuResources, Part, PartMut, part};

use super::super::response::calls::PcEnds;
use super::spans::BATCH;
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::cubic_product::{qd_pc_cubic_product, qd_sc_cubic_product};
use crate::nevpt2::hessian_product::{qd_pc_hessian_product, qd_sc_hessian_product};
use crate::nevpt2::pc_adjoint::{HeldPool, pc_effective_hamiltonian_adjoint};
use crate::nevpt2::qd_adjoint::{Handoff, QdBuilt};
use crate::nevpt2::qd_hvp::QdEmptyReport;
use crate::nevpt2::sc_adjoint::{EnergyBars, sc_effective_hamiltonian_adjoint};

/// A run's or a line's (ḣ, Ḃ, ċ) and at dynamic weights its slot ẇ, a root
/// a direction, as the products take them.
pub(super) type Slotted<'h, 'b, 'c, 'w> = (
    Part<'h, f64>,
    Part<'b, f64>,
    Part<'c, f64>,
    Option<&'w [f64]>,
);

/// The point the products take: h and B over every orbital, the average's
/// weights and roots, W and the Lagrangian's z^c, and the strings.
#[derive(Clone, Copy)]
pub(super) struct At<'a> {
    pub(super) f: &'a Functional,
    pub(super) integrals: (Part<'a, f64>, Part<'a, f64>),
    pub(super) average: (&'a [f64], Part<'a, f64>),
    pub(super) wz: (&'a [f64], Part<'a, f64>),
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
}

/// E^corr\[W\]'s couplings backwards over `qd`'s pairs at `w` onto the bars,
/// Λ and the pairs' hand-off, SC's or PC's at the floor, the closure
/// [`qd_adjoint`](crate::nevpt2::qd_adjoint::qd_adjoint()) takes.
///
/// # Errors
/// The walk's.
pub(super) fn walk(
    gpu: &GpuResources,
    f: &Functional,
    (qd, w): (&QdBuilt<'_>, &[f64]),
    (bars, lambda, handoff): (
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
    ),
    (host, scratch): (&mut Option<PinnedScratch<'_, f64>>, &mut PartMut<'_, f64>),
    pc: Option<&mut PcEnds<'_, '_>>,
) -> Status {
    let (counts, blocks, pairs) = (&f.counts, qd.blocks(), qd.pairs());
    match pc {
        None => sc_effective_hamiltonian_adjoint(
            gpu, counts, &blocks, &pairs, w, BATCH, bars, lambda, handoff, host, scratch,
        )
        .map(|_| ()),
        Some(p) => pc_effective_hamiltonian_adjoint(
            gpu,
            counts,
            &blocks,
            &pairs,
            w,
            BATCH,
            p.pc.floor,
            bars,
            lambda,
            handoff,
            (host, p.h_info),
            scratch,
            p.info,
        )
        .map(|_| ()),
    }
}

/// The QD Hessian's first-order product along a run's `directions`, at
/// dynamic weights with their slot ẇ, into `into`, its ṗ beside, with each raw ẏ, partner-free and over `pool`: SC's with its
/// empty-perturber reports, or PC's at the floor, which reports none and
/// refuses a block its lifts along the generator u refuse.
///
/// # Errors
/// The product's.
pub(super) fn qd_hessian_product(
    gpu: &GpuResources,
    at: At<'_>,
    sigma: &mut Sigma<'_>,
    directions: Slotted<'_, '_, '_, '_>,
    into: &mut PartMut<'_, f64>,
    (end, work, pool): (&mut Option<PinnedScratch<'_, f64>>, &mut [f64], &HeldPool),
    (scratch, pc): (&mut PartMut<'_, f64>, Option<&mut PcEnds<'_, '_>>),
) -> Result<(Vec<QdEmptyReport>, Vec<f64>)> {
    let none = part(&at.integrals.0, 0, 0);
    let (spare, none) = ((sigma, at.strings), (none, none, none));
    match pc {
        None => qd_sc_hessian_product(
            gpu,
            at.f,
            at.integrals,
            spare,
            at.average,
            at.wz,
            BATCH,
            directions,
            none,
            into,
            (end, work, pool),
            scratch,
        )
        .map(|got| (got.reports, got.p_dot)),
        Some(p) => qd_pc_hessian_product(
            gpu,
            at.f,
            at.integrals,
            spare,
            at.average,
            at.wz,
            (BATCH, p.pc.floor, p.pc.lwork),
            directions,
            none,
            into,
            (end, p.h_info, work, pool),
            scratch,
            p.info,
        )
        .map(|got| (Vec::new(), got.p_dot)),
    }
}

/// The cubic product along one line `l`, its slot ẇ with it, into `g` and
/// as many of its p̈ as `p_ddot` takes, SC's or PC's at the
/// floor over the pool, the closure
/// [`qd_body`](crate::nevpt2::cubic::qd_body::qd_body()) takes. PC's
/// refuses a line whose own raw path lifts a block: a guard of its stencil,
/// the page's refusal being the Hessian's along u.
///
/// # Errors
/// The product's.
#[allow(
    clippy::type_complexity,
    reason = "the closure's arguments, spelled out as qd_body hands them"
)]
pub(super) fn qd_cubic_product(
    gpu: &GpuResources,
    at: At<'_>,
    (spare, l, g, p_ddot): (
        &mut Sigma<'_>,
        Slotted<'_, '_, '_, '_>,
        &mut PartMut<'_, f64>,
        &mut [f64],
    ),
    (h_line, work): (&mut Option<PinnedScratch<'_, f64>>, &mut [f64]),
    (line, pc): (&mut DeviceScratch<'_, f64>, Option<&mut PcEnds<'_, '_>>),
) -> Status {
    let spare = (spare, at.strings);
    let got = match pc {
        None => qd_sc_cubic_product(
            gpu,
            at.f,
            at.integrals,
            spare,
            at.average,
            at.wz,
            BATCH,
            l,
            g,
            (h_line, work),
            line,
        )
        .map(|got| got.p_ddot)?,
        Some(p) => qd_pc_cubic_product(
            gpu,
            at.f,
            at.integrals,
            spare,
            at.average,
            at.wz,
            (BATCH, p.pc.floor),
            l,
            g,
            (h_line, p.h_info, work, p.pool),
            line,
            p.info,
        )
        .map(|got| got.p_ddot)?,
    };
    p_ddot.copy_from_slice(&got[..p_ddot.len()]);
    Ok(())
}
