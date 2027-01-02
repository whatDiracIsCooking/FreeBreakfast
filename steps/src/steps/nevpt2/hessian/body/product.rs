//! `nevpt2_hessian_response`'s third and fourth stages: the product, SC's
//! or PC's or a QD state's ([`Body::product`]), kept in a [`Produced`],
//! then the rotation terms and each coupling pair's product and rotation
//! rows ([`Body::rotation_terms`]), both at [`Reads::product_at`].

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Read};
use fb_core_gpu::scope;
use fb_mrpt::nevpt2::hessian::RotationTerms;

use super::super::eigenvector::{Nevpt2EigenvectorResponseOutput, Nevpt2EigenvectorResponseStep};
use super::super::pairs_dw::Keep;
use super::super::pc_qd::qd_state;
use super::super::product::{At, Product, Run, Wz, product};
use super::super::qd_pairs::{PairTenants, QdCarve, each_pair};
use super::super::qd_product::w_of;
use super::super::tenants::{PcTenants, copy_up};
use super::super::terms::{Turn, rotation};
use super::point::{Fixed, Point};
use super::tangents::{Kept, Tangents};
use super::{Body, Reads};
use crate::steps::GPU0;

/// The product's spans of the step's layout.
pub(super) struct Spans {
    /// Z in the operator's layout, z^c, h̄, Λ and the coordinates' X(t).
    pub(super) multipliers: [Span<f64>; 5],
    pub(super) h_work: Span<f64>,
    pub(super) pc_tenants: PcTenants,
    /// A partnered pair's spans, SC-QD's.
    pub(super) pair: Option<[Span<f64>; 2]>,
}

/// The product's terms and tenants, the stage's result.
pub(super) struct Produced<'a> {
    pub(super) product: Product<'a>,
    /// A QD state's product's tenants, which its coupling pairs' take
    /// after.
    qd_carve: Option<QdCarve<'a>>,
    /// Z in the operator's layout, the Z terms'.
    pub(super) z: DeviceScratch<'a, f64>,
    zc: DeviceScratch<'a, f64>,
    h_bar: DeviceScratch<'a, f64>,
    lambda: DeviceScratch<'a, f64>,
    /// The coordinates' X(t) at (h̄, Λ), filled anew with them.
    x_t: DeviceScratch<'a, f64>,
    /// The product's host work.
    h_work: PinnedScratch<'a, f64>,
    /// The eigenvectors' response, where the plan holds it.
    pub(super) ev: Option<Read<'a, Nevpt2EigenvectorResponseOutput>>,
}

impl Reads<'_> {
    /// What the products and the rotation rows are taken at: the reads,
    /// the `point` and the coordinates' stacks `kept`.
    fn product_at<'s>(&'s self, point: &'s Fixed<'_>, kept: &'s Kept<'_>) -> At<'s> {
        let (m2, qm2, k) = (self.lens.m2, self.lens.qm2, kept.q.k());
        let stacks = (part(&kept.h_dot, 0, k * m2), part(&kept.b_dot, 0, k * qm2));
        let stacks = (stacks.0, stacks.1, part(&kept.c_dot, 0, k * self.lens.rd));
        let kappas = (
            part(&kept.kappa, 0, k * m2),
            part(&kept.kappa_nr, 0, k * m2),
        );
        At {
            f: self.f,
            pc: self.pc,
            records: &kept.records[..],
            q: &kept.q,
            keyed: kept.keyed,
            x: self.lens.x,
            point_mo: point.point_mo(m2, qm2),
            strings: point.strings(),
            weights: self.weights,
            vectors: self.vector,
            stacks,
            rotating: (stacks.0, stacks.1, kappas.0, kappas.1),
        }
    }
}

impl<'a> Body<'_, 'a> {
    /// The product at `point` and the `tangents`' stacks, at
    /// `nevpt2_response`'s z^c: a QD state's at W = R_P R_Pᵀ, else one
    /// root's.
    ///
    /// # Errors
    /// z^c's upload's, [`w_of`]'s, [`qd_state`]'s or [`product`]'s.
    ///
    /// # Panics
    /// If the copies' host end is not home: an earlier copy failed and
    /// took it.
    pub(super) fn product(
        &mut self,
        held: &mut Held<'_>,
        point: &mut Point<'a>,
        tangents: &mut Tangents<'a>,
        spans: Spans,
    ) -> Result<Produced<'a>> {
        let r = self.r;
        let scratch = r.scratch;
        let stage = scope!(info, "product");
        let [z, mut zc, h_bar, lambda, x_t] =
            spans.multipliers.map(|span| scratch.device(GPU0, span));
        let home = self.io.take().expect("the copies' host end is home");
        self.io = Some(copy_up(held, home, &r.lagrangian.zc[..], &mut zc)?);
        let mut h_work = scratch.pinned(GPU0, spans.h_work);
        let ev = r.view.read_optional(Nevpt2EigenvectorResponseStep);
        let at = r.product_at(&point.fixed, &tangents.kept);
        let mut run = Run {
            sigma: &mut point.sigma,
            pool: &self.out.pool,
            end: &mut tangents.end,
            h_work: &mut h_work[..],
            work: &mut tangents.work,
        };
        let z_c = part(&zc, 0, r.lens.m2);
        let (product, qd_carve) = match r.quasi {
            // W = R_P R_Pᵀ of the state's H_eff eigenvector, term (ii)'s.
            true => {
                let w = w_of(r.lagrangian, ev.as_deref())?;
                let mut carve = QdCarve::carve(spans.pc_tenants, spans.pair, scratch);
                let dynamic = tangents.dynamic.as_ref();
                let slot = dynamic.and_then(|d| d.slot(at.q.rows()));
                let wz = Wz {
                    w: &w[..],
                    z: z_c,
                    w_dot: slot.as_deref(),
                };
                let terms = qd_state(held, &at, wz, &mut carve, run.again())?;
                (Product::Qd(terms), Some(carve))
            }
            false => (
                product(held, &at, spans.pc_tenants, scratch, z_c, run.again())?,
                None,
            ),
        };
        drop(stage);
        Ok(Produced {
            product,
            qd_carve,
            z,
            zc,
            h_bar,
            lambda,
            x_t,
            h_work,
            ev,
        })
    }

    /// The rotation terms at the Lagrangian's MO adjoint, then each
    /// coupling pair's product and rotation rows at its W^PQ and kept
    /// z^c and adjoint; the degenerate records into the `Output` after.
    ///
    /// # Errors
    /// [`rotation`]'s, [`Keep::of`]'s and [`each_pair`]'s.
    pub(super) fn rotation_terms(
        &mut self,
        held: &mut Held<'_>,
        point: &mut Point<'a>,
        tangents: &mut Tangents<'a>,
        produced: &mut Produced<'a>,
    ) -> Result<RotationTerms> {
        let r = self.r;
        let stage = scope!(info, "rotation terms");
        let at = r.product_at(&point.fixed, &tangents.kept);
        let run = Run {
            sigma: &mut point.sigma,
            pool: &self.out.pool,
            end: &mut tangents.end,
            h_work: &mut produced.h_work[..],
            work: &mut tangents.work,
        };
        let turn = Turn {
            point_mo: at.point_mo,
            stacks: at.rotating,
            h_bar: &mut produced.h_bar,
            lambda: &mut produced.lambda,
            x_t: &mut produced.x_t,
            io: &mut self.io,
            b_end: &mut point.b_end,
            end: &mut *run.end,
            work: &mut *run.work,
        };
        let rotation = rotation(held, r.f, &r.lagrangian.adjoint(0), turn)?;
        // Each coupling pair's, at its W^PQ and kept z^c and adjoint.
        if let (Some(carve), Some(into), Some(ev)) = (
            produced.qd_carve.as_mut(),
            self.out.product_pairs.as_deref_mut(),
            produced.ev.as_deref(),
        ) {
            let tenants = PairTenants {
                carve,
                zc: &mut produced.zc,
                h_bar: &mut produced.h_bar,
                lambda: &mut produced.lambda,
                x_t: &mut produced.x_t,
                io: &mut self.io,
                b_end: &mut point.b_end,
            };
            let dynamic = tangents.dynamic.as_ref();
            let kept = self.out.dynamic.as_mut();
            let dw = Keep::of(r.view, (dynamic, &produced.product), ev, kept)?;
            each_pair(held, &at, tenants, run, ev, into, dw)?;
        }
        self.out
            .keep_records(std::mem::take(&mut tangents.kept.records));
        drop(stage);
        Ok(rotation)
    }
}
