//! `nevpt2_cubic_response`'s calls whose contraction picks the body (the
//! step's doc, stages 4, 7, 9 and 10): the Hessian's first-order product,
//! the degenerate-pair records taken into the coordinates, N's walk
//! backwards and the cubic product, SC's or PC's, in a module of its own
//! beside the body, which would pass its length's cap with them.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{GpuResources, Part, PartMut, part};
use fb_mcscf::nevpt2::adjoint::{Built, Functional};
use fb_mcscf::nevpt2::cubic_product::{pc_cubic_product, sc_cubic_product};
use fb_mcscf::nevpt2::hessian_product::{pc_hessian_product, sc_hessian_product};
use fb_mcscf::nevpt2::hessian_tangents::Degenerate;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::sc::{ClassEnergies, ClassEnergy};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
use fb_mcscf::nevpt2::sc_hvp::EmptyReport;
use fb_mcscf::nevpt2::{pc_adjoint, sc_adjoint};

use super::super::tenants::{BATCH, Pc};

/// PC's walks' floor and work, the products' pool and the walks' status
/// on gpu0 and its pinned end; none under SC.
pub(super) struct PcEnds<'a, 'l> {
    pub(super) pc: Pc,
    pub(super) pool: &'a HeldPool,
    pub(super) info: &'a mut DeviceScratch<'l, i32>,
    pub(super) h_info: &'a mut Option<PinnedScratch<'l, i32>>,
}

/// The point the products take: h and B over every orbital, the root and
/// the Lagrangian's z^c on gpu0, and the strings.
#[derive(Clone, Copy)]
pub(super) struct At<'a> {
    pub(super) f: &'a Functional,
    pub(super) integrals: (Part<'a, f64>, Part<'a, f64>),
    pub(super) vector: Part<'a, f64>,
    pub(super) zc: Part<'a, f64>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
}

impl<'a> At<'a> {
    /// The point at `f`, `integrals`, `vector`, `zc` and `strings`.
    pub(super) fn new(
        f: &'a Functional,
        integrals: (Part<'a, f64>, Part<'a, f64>),
        vector: Part<'a, f64>,
        zc: Part<'a, f64>,
        strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    ) -> Self {
        Self {
            f,
            integrals,
            vector,
            zc,
            strings,
        }
    }
}

/// The Hessian's first-order product along a run's `directions` into
/// `into`, partner-free: SC's with its empty-perturber reports, or PC's at
/// the floor over the pool, which reports none.
///
/// # Errors
/// The product's.
pub(super) fn hessian_product(
    gpu: &GpuResources,
    at: At<'_>,
    sigma: &mut Sigma<'_>,
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    into: &mut PartMut<'_, f64>,
    (end, work): (&mut Option<PinnedScratch<'_, f64>>, &mut [f64]),
    (scratch, pc): (&mut PartMut<'_, f64>, Option<&mut PcEnds<'_, '_>>),
) -> Result<Vec<EmptyReport>> {
    let spare = (sigma, at.strings);
    match pc {
        None => {
            let none = part(&at.vector, 0, 0);
            let got = sc_hessian_product(
                gpu,
                at.f,
                at.integrals,
                spare,
                at.vector,
                at.zc,
                BATCH,
                directions,
                (none, none, none),
                (into, false),
                (end, work),
                scratch,
            )?;
            Ok(got.reports)
        }
        Some(p) => {
            pc_hessian_product(
                gpu,
                at.f,
                at.integrals,
                spare,
                at.vector,
                at.zc,
                (BATCH, p.pc.floor, p.pc.lwork),
                directions,
                into,
                (end, p.h_info, work, p.pool),
                scratch,
                p.info,
            )?;
            Ok(Vec::new())
        }
    }
}

/// N's walk backwards at `built` onto Λ, SC's or PC's at the floor, the
/// closure `sc_adjoint` takes.
///
/// # Errors
/// The walk's.
pub(super) fn walk(
    gpu: &GpuResources,
    f: &Functional,
    (built, bars, lambda): (
        &Built<'_>,
        &mut EnergyBars<'_>,
        (&mut PartMut<'_, f64>, usize),
    ),
    (host, scratch): (&mut Option<PinnedScratch<'_, f64>>, &mut PartMut<'_, f64>),
    pc: Option<&mut PcEnds<'_, '_>>,
) -> Result<ClassEnergies> {
    let (blocks, inputs) = (built.blocks(), built.inputs());
    let Some(p) = pc else {
        return sc_adjoint::class_energies_adjoint(
            gpu, &f.counts, &blocks, &inputs, BATCH, bars, lambda, host, scratch,
        );
    };
    let energies = pc_adjoint::class_energies_adjoint(
        gpu, &f.counts, &blocks, &inputs, BATCH, p.pc.floor, bars, lambda, host, p.h_info, scratch,
        p.info,
    )?;
    Ok(ClassEnergies {
        classes: energies.classes.map(|c| ClassEnergy {
            norm: 0.0,
            energy: c.energy,
            amplitudes: Vec::new(),
        }),
        total: energies.total,
    })
}

/// The cubic product along one line `l` into `g`, SC's or PC's at the
/// floor over the pool, the closure `one_root` takes.
///
/// # Errors
/// The product's.
#[allow(
    clippy::type_complexity,
    reason = "the closure's arguments, spelled out as one_root hands them"
)]
pub(super) fn cubic_product(
    gpu: &GpuResources,
    at: At<'_>,
    (spare, l, g): (
        &mut Sigma<'_>,
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        &mut PartMut<'_, f64>,
    ),
    (h_line, work): (&mut Option<PinnedScratch<'_, f64>>, &mut [f64]),
    (line, pc): (&mut DeviceScratch<'_, f64>, Option<&mut PcEnds<'_, '_>>),
) -> Status {
    let spare = (spare, at.strings);
    match pc {
        None => sc_cubic_product(
            gpu,
            at.f,
            at.integrals,
            spare,
            at.vector,
            at.zc,
            BATCH,
            l,
            g,
            (h_line, work),
            line,
        )
        .map(|_| ()),
        Some(p) => pc_cubic_product(
            gpu,
            at.f,
            at.integrals,
            spare,
            at.vector,
            at.zc,
            (BATCH, p.pc.floor),
            l,
            g,
            (h_line, p.h_info, work, p.pool),
            line,
            p.info,
        )
        .map(|_| ()),
    }
}

/// The Hessian's Cartesian `records` taken into the k coordinates of
/// `rows` (`k × 3 n_atom`): a pair recorded along any Cartesian x with
/// Q_ix nonzero is coordinate i's, its f^(A) and split Σ_x Q_ix of the
/// recorded ones, as the Hessian's degenerate terms take them.
pub(super) fn coordinate_records(
    records: &[Degenerate],
    rows: &[f64],
    n_x: usize,
) -> Vec<Degenerate> {
    let k = rows.len() / n_x.max(1);
    #[allow(
        clippy::disallowed_methods,
        reason = "a few pair records on the host, the Hessian's own Vec's size"
    )]
    let mut out: Vec<Degenerate> = Vec::new();
    for d in records {
        for i in 0..k {
            let q_ix = rows[i * n_x + d.coordinate];
            if q_ix == 0.0 {
                continue;
            }
            let at = (out.iter_mut()).find(|r| (r.coordinate, r.p, r.q) == (i, d.p, d.q));
            match at {
                Some(r) => {
                    r.f += q_ix * d.f;
                    r.split += q_ix * d.split;
                }
                None => out.push(Degenerate {
                    coordinate: i,
                    f: q_ix * d.f,
                    split: q_ix * d.split,
                    ..*d
                }),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pair recorded along two Cartesians lands on each coordinate that
    /// takes either, its f^(A) and split the rows' combination; a
    /// coordinate past both takes none.
    #[test]
    fn a_cartesian_record_is_each_coordinate_that_takes_it() {
        let record = |coordinate: usize, f: f64| Degenerate {
            coordinate,
            p: 4,
            q: 3,
            gap: 1e-6,
            f,
            split: 2.0 * f,
        };
        let rows = [0.6, 0.8, 0.0, 0.0, 0.0, 1.0];
        let got = coordinate_records(&[record(0, 1.0), record(1, 2.0)], &rows, 3);
        assert_eq!(got.len(), 1);
        assert_eq!((got[0].coordinate, got[0].p, got[0].q), (0, 4, 3));
        assert!((got[0].f - 2.2).abs() < 1e-15 && (got[0].split - 4.4).abs() < 1e-15);
    }
}
