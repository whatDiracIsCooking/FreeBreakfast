//! The terms of the degenerate pairs PC's rule recorded (the step's doc,
//! stage 4; `docs/nevpt2_hessian.md`, "A degenerate inactive pair"), one
//! root's or a QD state's, shared by [`super::product`] and
//! [`super::pc_qd`] in a module of its own, which would pass the
//! product's length cap with it.

use std::ops::DerefMut;

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSliceMut, HostSliceMut, Part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::hessian::{Coordinates, degenerate_pairs, degenerate_terms};
use fb_mrpt::nevpt2::hessian_tangents::Degenerate;
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use super::product::Pc;
use super::tenants::BATCH;
use crate::steps::GPU0;

/// The pairs PC's rule recorded, `records` along the Cartesians, their
/// part in the coordinates `q` (`k × k` column-major) and the largest
/// rotation shift, by [`degenerate_terms`] at the point `(h_mo, b_mo,
/// vector)`, z = 0 and `pc`'s floor, `energy` E_corr there; a QD state's
/// with `qd` its weights, W and the coordinates' weight slot ẇ (`None`
/// at fixed weights), `vector` every root's and `stacks`' ċ every
/// root's. `None` where no pair is recorded, the path not entered.
/// `scratch` holds [`degenerate_scratch`]'s device doubles, `info` the
/// solver's flag; `end`, `host_info`, `h_work`, `pool` and `work` the
/// product's host end, its flag's, host work, base walks' slabs and
/// device scratch.
///
/// [`degenerate_scratch`]: fb_mrpt::nevpt2::hessian::degenerate_scratch
///
/// # Errors
/// [`degenerate_pairs`]' and [`degenerate_terms`]'.
#[expect(
    clippy::too_many_arguments,
    reason = "degenerate_terms', with the records and the coordinates"
)]
#[expect(
    clippy::type_complexity,
    reason = "the product's operands, as it takes them"
)]
pub(super) fn degenerate<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    (f, pc): (&Functional, Pc),
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, qd, energy): (Part<'_, f64>, Option<(&[f64], &[f64], Option<&[f64]>)>, f64),
    (stacks, (records, q)): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&[Degenerate], &Coordinates),
    ),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
    (end, host_info, h_work, pool): (
        &mut Option<PinnedScratch<'_, f64>>,
        &mut Option<impl HostSliceMut<i32> + DerefMut<Target = [i32]>>,
        &mut [f64],
        &HeldPool,
    ),
    work: &mut D,
) -> Result<Option<(Vec<[usize; 2]>, Vec<f64>, f64)>> {
    let pairs = degenerate_pairs(records)?;
    if pairs.is_empty() {
        return Ok(None);
    }
    let _stage = scope!(info, "degenerate pairs");
    // φ^P_i and d^P_i, `i + k P`, from the Cartesian records: Σ_x Q_ix of
    // each, Q's row i at `i n_x`.
    let (k, np) = (q.k(), pairs.len());
    let n_x = q.rows().len() / k.max(1);
    #[expect(clippy::disallowed_macros, reason = "two np k doubles on the host")]
    let (mut phi, mut split) = (vec![0.0; np * k], vec![0.0; np * k]);
    for d in records {
        let at = (pairs.iter()).position(|p| *p == [d.p, d.q]);
        let at = at.unwrap_or_default();
        for i in 0..k {
            let q_ix = q.rows()[i * n_x + d.coordinate];
            phi[at * k + i] += q_ix * d.f;
            split[at * k + i] += q_ix * d.split;
        }
    }
    let got = degenerate_terms(
        held.gpu(GPU0),
        f,
        point_mo,
        (sigma, strings),
        (vector, qd),
        (BATCH, pc.floor, pc.lwork),
        (&pairs, &phi, &split, energy),
        stacks,
        scratch,
        (end, host_info, h_work, pool),
        work,
        info,
    )?;
    Ok(Some((pairs, got.part, got.rotation_shift)))
}
