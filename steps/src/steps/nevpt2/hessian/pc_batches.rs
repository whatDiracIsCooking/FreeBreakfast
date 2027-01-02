//! `nevpt2_hessian_response`'s one-root PC product (the step's doc, stage
//! 4): [`pc_product`], every coordinate's [`pc_hessian_product`] at the
//! run's floor through [`batches`], a batch of directions at a time, what
//! it reports of them, and the terms of the degenerate pairs PC's rule
//! recorded, whose Λ̇_P are the loop's columns past the directions'.

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSliceMut, Part, PartMut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mrpt::class_solve::ClassEnergies;
use fb_mrpt::nevpt2::hessian::{PairReadings, degenerate_part, degenerate_readings};
use fb_mrpt::nevpt2::hessian_product::pc_hessian_product;
use fb_mrpt::nevpt2::pc_lift::Lift;

use super::batches::{Batched, Directions, Loop, batches};
use super::degenerate::{Recorded, reading_point, reading_run};
use super::pc_qd::lift_refusal;
use super::pc_uniform::least_steps;
use super::product::{At, DegenerateTenants, Pc, Run};
use super::tenants::{BATCH, down};
use crate::steps::GPU0;

/// What PC's product hands the step: Σ ⟨t_i, product(t_j)⟩, `k × k`
/// column-major, (i, j) at `i + k j`, not symmetrized; each class's
/// smallest kept metric eigenvalue over its largest, and its smallest
/// Schur-lift step t* over the coordinates, bohr, `None` where nothing
/// lifts; both in `Class::ALL`'s order; the degenerate pairs, their part
/// (`k × k` column-major, zero where there are none) and the largest shift
/// of E_corr in a turned basis.
pub(super) struct PcTerms {
    pub(super) hvp: Vec<f64>,
    pub(super) kept: [f64; 8],
    pub(super) lift_step: [Option<f64>; 8],
    pub(super) pairs: Vec<[usize; 2]>,
    pub(super) degenerate: Vec<f64>,
    pub(super) rotation_shift: f64,
}

/// The one-root PC product's batches.
struct PcBatches<'s, 'l> {
    at: &'s At<'s>,
    pc: Pc,
    /// z^c on gpu0.
    z: Part<'s, f64>,
    tenants: DegenerateTenants<'s, 'l>,
    /// The classes' energies at the point, every batch's the same.
    energies: Option<ClassEnergies>,
    /// Each coordinate's lifts, in turn.
    lifts: Vec<[Lift; 8]>,
    readings: PairReadings<'s>,
    /// The degenerate pairs.
    pairs: usize,
}

impl PcBatches<'_, '_> {
    /// E_corr at the point, once a batch's product is in.
    fn energy(&self) -> f64 {
        self.energies.as_ref().map_or(0.0, |e| e.total)
    }
}

impl<D: DeviceSliceMut<f64>> Batched<D> for PcBatches<'_, '_> {
    fn product(
        &mut self,
        held: &mut Held<'_>,
        _: Range<usize>,
        directions: &Directions<'_>,
        into: &mut PartMut<'_, f64>,
        run: Run<'_, '_, '_, D>,
    ) -> Status {
        let (at, pc) = (self.at, self.pc);
        let got = pc_hessian_product(
            held.gpu(GPU0),
            at.f,
            at.point_mo,
            (run.sigma, at.strings),
            at.vectors,
            self.z,
            (BATCH, pc.floor, pc.lwork),
            (directions.h_dot, directions.b_dot, directions.c_dot),
            into,
            (run.end, self.tenants.host_info, run.h_work, run.pool),
            run.work,
            self.tenants.info,
        )?;
        self.energies = Some(got.energies);
        self.lifts.extend(got.lifts);
        Ok(())
    }

    fn columns(&mut self) -> Result<usize> {
        let per_ket: Vec<&[[Lift; 8]]> = (self.lifts.iter()).map(std::slice::from_ref).collect();
        lift_refusal(&per_ket, self.pc.keyed, false)?;
        Ok(self.pairs)
    }

    fn column(
        &mut self,
        held: &mut Held<'_>,
        columns: Range<usize>,
        into: &mut PartMut<'_, f64>,
        run: Run<'_, '_, '_, D>,
    ) -> Status {
        let _stage = scope!(info, "degenerate pairs");
        let point = reading_point(self.at, self.pc, None, self.energy());
        degenerate_readings(
            held.gpu(GPU0),
            &point,
            &mut self.readings,
            columns,
            into,
            &mut reading_run(run, &mut self.tenants),
        )
    }

    fn rows(&mut self, columns: Range<usize>, rows: &[f64]) {
        self.readings.add_walk(columns, rows);
    }
}

/// [`PcTerms`] over `at`'s k coordinates, through `on`'s batches, X(t)
/// filled on the way: PC's product at the point, the fixed multipliers `z`
/// and `pc`'s floor, its pairing read, then the terms of the
/// degenerate pairs over `tenants`.
///
/// # Errors
/// [`Recorded::of`]'s; [`pc_hessian_product`]'s, as they stand (a pole
/// among them, its kind and message unchanged); [`lift_refusal`]'s over
/// every coordinate; [`batches`]', the readings' and a read's failure.
///
/// # Panics
/// If `at.pc` is none, or the copies' host end is not home: an earlier
/// copy failed and took it.
pub(super) fn pc_product<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    z: Part<'_, f64>,
    on: &mut Loop<'_, '_>,
    tenants: DegenerateTenants<'_, '_>,
    run: Run<'_, '_, '_, D>,
) -> Result<PcTerms> {
    let mut run = run;
    let pc = at.pc.expect("one root's PC");
    let k = at.q.k();
    let Recorded { pairs, phi, split } = Recorded::of(at)?;
    let mut products = PcBatches {
        at,
        pc,
        z,
        tenants,
        energies: None,
        lifts: Vec::new(),
        readings: PairReadings::new(&pairs, k),
        pairs: pairs.len(),
    };
    let _walks = batches(held, at, on, run.again(), &mut products)?;
    let end = on.io.take().expect("the copies' host end is home");
    let end = down(held, end, &*on.paired, k * k)?;
    let hvp = end[..k * k].to_vec();
    *on.io = Some(end);
    let mut kept = [0.0; 8];
    for (kept, class) in kept
        .iter_mut()
        .zip(products.energies.iter().flat_map(|e| &e.classes))
    {
        *kept = class.kept;
    }
    #[expect(clippy::disallowed_macros, reason = "the pairs' part, k² on the host")]
    let mut degenerate = vec![0.0; k * k];
    let mut rotation_shift = 0.0;
    if !pairs.is_empty() {
        let _stage = scope!(info, "degenerate pairs");
        let point = reading_point(at, pc, None, products.energy());
        let got = degenerate_part(
            held.gpu(GPU0),
            &point,
            &products.readings,
            &phi,
            &split,
            on.slab,
            &mut reading_run(run, &mut products.tenants),
        )?;
        (degenerate, rotation_shift) = (got.part, got.rotation_shift);
    }
    let lift_step = least_steps(products.lifts.iter());
    Ok(PcTerms {
        hvp,
        kept,
        lift_step,
        pairs,
        degenerate,
        rotation_shift,
    })
}
