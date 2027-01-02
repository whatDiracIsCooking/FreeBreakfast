//! The terms of the degenerate pairs PC's rule recorded (the step's doc,
//! stage 4; `docs/nevpt2_hessian.md`, "A degenerate inactive pair"), one
//! root's or a QD state's: the pairs with φ and d in the coordinates
//! ([`Recorded`]), what a reading of them is taken at and run through
//! ([`reading_point`], [`reading_run`]), which [`super::pc_batches`] takes
//! a batch at a time, and [`degenerate`], a PC-QD state's over its whole
//! Ḃ.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::DeviceSliceMut;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mrpt::nevpt2::hessian::{
    QdReading, ReadingPoint, ReadingRun, degenerate_pairs, degenerate_terms,
};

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

/// The pairs PC's rule recorded along the Cartesians, and φ^P_i and
/// d^P_i in the coordinates, `i + k P`.
pub(super) struct Recorded {
    pub(super) pairs: Vec<[usize; 2]>,
    pub(super) phi: Vec<f64>,
    pub(super) split: Vec<f64>,
}

impl Recorded {
    /// `at`'s records', none where the rule recorded none.
    ///
    /// # Errors
    /// [`degenerate_pairs`]'.
    pub(super) fn of(at: &At<'_>) -> Result<Self> {
        let (records, q) = (at.records, at.q);
        let pairs = degenerate_pairs(records)?;
        let (k, np) = (q.k(), pairs.len());
        let n_x = q.rows().len() / k.max(1);
        #[expect(clippy::disallowed_macros, reason = "two np k doubles on the host")]
        let (mut phi, mut split) = (vec![0.0; np * k], vec![0.0; np * k]);
        // Σ_x Q_ix of each record, Q's row i at `i n_x`.
        for d in records {
            let at = (pairs.iter()).position(|p| *p == [d.p, d.q]);
            let at = at.unwrap_or_default();
            for i in 0..k {
                let q_ix = q.rows()[i * n_x + d.coordinate];
                phi[at * k + i] += q_ix * d.f;
                split[at * k + i] += q_ix * d.split;
            }
        }
        Ok(Self { pairs, phi, split })
    }
}

/// What a reading is taken at: `at`'s point and the coordinates' ḣ and ċ
/// at `pc`'s floor, `energy` E_corr there, and a QD state's W and weight
/// slot `wz` (its z^c is not read).
pub(super) fn reading_point<'s>(
    at: &'s At<'_>,
    pc: Pc,
    wz: Option<Wz<'s>>,
    energy: f64,
) -> ReadingPoint<'s> {
    ReadingPoint {
        f: at.f,
        h_mo: at.point_mo.0,
        b_mo: at.point_mo.1,
        vector: at.vectors,
        strings: at.strings,
        qd: wz.map(|wz| QdReading {
            weights: at.weights,
            w: wz.w,
            w_dot: wz.w_dot,
        }),
        batch: BATCH,
        floor: pc.floor,
        lwork: pc.lwork,
        energy,
        h_dot: at.stacks.0,
        c_dot: at.stacks.2,
    }
}

/// [`reading_run`]'s.
type Reading<'s, 'g, 'h, 'l, D> = ReadingRun<
    's,
    'g,
    PinnedScratch<'h, f64>,
    PinnedScratch<'l, i32>,
    DeviceScratch<'l, f64>,
    D,
    DeviceScratch<'l, i32>,
>;

/// What a reading runs through: `run`'s, and the readings' own `tenants`.
pub(super) fn reading_run<'s, 'g, 'h, 'l, D>(
    run: Run<'s, 'g, 'h, D>,
    tenants: &'s mut DegenerateTenants<'_, 'l>,
) -> Reading<'s, 'g, 'h, 'l, D> {
    ReadingRun {
        sigma: run.sigma,
        host: run.end,
        host_info: &mut *tenants.host_info,
        work: run.h_work,
        pool: run.pool,
        held: &mut *tenants.scratch,
        scratch: run.work,
        info: &mut *tenants.info,
    }
}

/// The [`DegeneratePart`] of the pairs PC's rule recorded along the
/// Cartesians (`at`'s records).
///
/// By [`degenerate_terms`] at `at`'s point, z = 0 and `pc`'s floor,
/// `energy` E_corr there, with `wz` the QD state's W and the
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
    let Recorded { pairs, phi, split } = Recorded::of(at)?;
    if pairs.is_empty() {
        return Ok(None);
    }
    let _stage = scope!(info, "degenerate pairs");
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
