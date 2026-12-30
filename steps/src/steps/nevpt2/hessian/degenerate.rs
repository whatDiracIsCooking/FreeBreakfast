//! The terms of the degenerate pairs PC's rule recorded (the step's doc,
//! stage 4; `docs/nevpt2_hessian.md`, "A degenerate inactive pair"), one
//! root's or a QD state's, shared by [`super::product`] and
//! [`super::pc_qd`] in a module of its own, which would pass the
//! product's length cap with it.

use fb_core::error_handling::Result;
use fb_core_gpu::device::DeviceSliceMut;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mrpt::nevpt2::hessian::{degenerate_pairs, degenerate_terms};

use super::product::{At, DegenerateTenants, Pc, Run, Wz};
use super::tenants::BATCH;
use crate::steps::GPU0;

/// What the degenerate pairs give a product's terms.
pub(super) struct DegeneratePart {
    /// The pairs PC's rule recorded.
    pub(super) pairs: Vec<[usize; 2]>,
    /// Their part in the coordinates, `k × k` column-major.
    pub(super) part: Vec<f64>,
    /// The largest shift of E_corr in a turned basis.
    pub(super) rotation_shift: f64,
}

/// The [`DegeneratePart`] of the pairs PC's rule recorded along the
/// Cartesians (`at`'s records).
///
/// By [`degenerate_terms`] at `at`'s point, z = 0 and `pc`'s floor,
/// `energy` E_corr there; a QD state's with `wz` its W and the
/// coordinates' weight slot (its z^c is not read), `at`'s vectors and ċ
/// every root's. `None` where no pair is recorded, the path not entered.
///
/// # Errors
/// [`degenerate_pairs`]' and [`degenerate_terms`]'.
pub(super) fn degenerate<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    pc: Pc,
    wz: Option<Wz<'_>>,
    energy: f64,
    tenants: DegenerateTenants<'_, '_>,
    run: Run<'_, '_, '_, D>,
) -> Result<Option<DegeneratePart>> {
    let (records, q) = (at.records, at.q);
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
    let qd = wz.map(|wz| (at.weights, wz.w, wz.w_dot));
    let got = degenerate_terms(
        held.gpu(GPU0),
        at.f,
        at.point_mo,
        (run.sigma, at.strings),
        (at.vectors, qd),
        (BATCH, pc.floor, pc.lwork),
        (&pairs, &phi, &split, energy),
        at.stacks,
        tenants.scratch,
        (run.end, tenants.host_info, run.h_work, run.pool),
        run.work,
        tenants.info,
    )?;
    Ok(Some(DegeneratePart {
        pairs,
        part: got.part,
        rotation_shift: got.rotation_shift,
    }))
}
