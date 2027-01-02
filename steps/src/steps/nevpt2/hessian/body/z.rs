//! `nevpt2_hessian_response`'s last stage, the Z terms
//! ([`Body::z_terms`]): the operator's two Z terms at the state's and
//! each pair's multipliers, the product's and the rotation terms' blocks,
//! then a QD state's E_ρ and ζ parts or one root's L_AB, the dynamic
//! weights' corrections, the parts back in Cartesians and the report.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::Span;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::{sa_terms, third_derivative};
use fb_mrpt::nevpt2::hessian::RotationTerms;

use super::super::coordinates::to_cartesian;
use super::super::e_rho::Reused;
use super::super::product::Product;
use super::super::qd_product::report;
use super::super::rho_zeta;
use super::super::tenants::{Own, down};
use super::super::terms::{LAb, Passes, l_ab, pair};
use super::super::z_terms::{At, ZTerms};
use super::Body;
use super::point::{Point, active, fock_matrices};
use super::product::Produced;
use super::tangents::Tangents;

/// The Z terms' spans of the step's layout.
pub(super) struct Spans {
    pub(super) op: third_derivative::Spans,
    pub(super) terms: sa_terms::Spans,
    /// The operator's columns Λ and their Y.
    pub(super) columns: [Span<f64>; 2],
    pub(super) h_lxl: Span<f64>,
    /// L_AB's at one root; ζ's xx share's and E_ρ's places' of a QD state.
    pub(super) own: Own,
}

impl<'a> Body<'_, 'a> {
    /// The Z terms over the Cartesians at `point` and the `tangents`'
    /// columns, `produced`'s and `rotation`'s blocks beside them, and the
    /// step's report.
    ///
    /// # Errors
    /// [`ZTerms::state_and_pairs`]', [`rho_zeta::state_and_pairs`]' or
    /// Z's read's and [`l_ab`]'s, and the dynamic weights' corrections'.
    ///
    /// # Panics
    /// If the copies' host end is not home: an earlier copy failed and
    /// took it.
    pub(super) fn z_terms(
        &mut self,
        held: &mut Held<'_>,
        point: &mut Point<'a>,
        tangents: &mut Tangents<'a>,
        produced: Produced<'a>,
        rotation: &RotationTerms,
        spans: Spans,
    ) -> Status {
        let r = self.r;
        let (shared, scratch, strings) = (r.shared, r.scratch, point.fixed.strings());
        let (x, count, rd, size) = (r.lens.x, r.lens.count, r.lens.rd, r.lens.size);
        let (a, m2, k) = (r.lens.a, r.lens.m2, tangents.kept.q.k());
        let (product, ev) = (produced.product, produced.ev);
        let (s_x, h_x) = (&point.fixed.s_x[..], &point.fixed.h_x[..]);
        let (m1, e_core) = (point.fixed.m1(r.lens.q), point.fixed.e_core);
        let (cp_o, cp_c) = (tangents.cp_o, tangents.cp_c);

        let _terms = scope!(info, "z terms");
        // x over the Cartesians: λ_o, ξ every root's and, of a QD state, θ
        // every pair's, the CP solve's at an unequal pair and Eq. `qd-theta`'s
        // at an equal one.
        let lambda_columns = Columns::new((cp_o, cp_c, &tangents.found.theta), (count, rd), x);
        let bases = (&shared.basis, r.aux);
        let z_at = At {
            x,
            op: (r.manager, &shared.dims.eri, bases),
            point: ((r.c, r.h), strings, (r.vector, r.weights), r.rotations),
            first: (s_x, h_x, m1),
            columns: &lambda_columns,
        };
        let z_spans = (spans.op, spans.terms, spans.columns, spans.h_lxl);
        let mut zt = ZTerms::carve(z_spans, scratch, produced.z);
        let of = (r.lagrangian, ev.as_deref(), (count, rd, r.lens.theta_len));
        let z_into = (&mut self.out.parts[..], self.out.z_pairs.as_deref_mut());
        zt.state_and_pairs(held, (&z_at, &mut tangents.walk), &mut self.io, of, z_into)?;
        let four = [
            &rotation.tau[..],
            &rotation.kappa,
            &rotation.kappa_oo,
            product.degenerate(),
        ];
        let z_lxy = pair(&mut self.out.parts, product.hvp(k), four, x);
        let into = active(&mut point.integrals, a, m2);
        let mut zeta_shares = None;
        match spans.own {
            Own::Qd(own) => {
                // L_AB is folded into `DfHessian<Casscf>`'s explicit pass at
                // a QD state; E_ρ's two places and ζ's shares over the
                // columns.
                let reuse = Reused {
                    rdms: point.rdms.each_mut(),
                    matrices: point.matrices.each_mut(),
                };
                let mut own = rho_zeta::Own::carve(own.zeta, own.e_rho, scratch, reuse);
                let to = rho_zeta::targets(self.out, x);
                let at = rho_zeta::At {
                    strings,
                    e_core,
                    active: &into,
                    sigma: &mut point.sigma,
                    x_o: cp_o,
                    x_c: cp_c,
                    x_t: &tangents.found.theta[..],
                    columns: part(&zt.v, 0, x * size),
                };
                let shares = rho_zeta::state_and_pairs(r.view, held, at, &mut own, to)?;
                zeta_shares = Some(shares);
            }
            Own::One(tenants) => {
                let home = self.io.take().expect("the copies' host end is home");
                let h_z = down(held, home, &zt.z, size)?;
                let matrices = fock_matrices(&mut point.matrices, m2, count);
                let passes = Passes {
                    terms: &mut zt.terms,
                    walk: &mut tangents.walk,
                    sigma: &mut point.sigma,
                    tenants,
                };
                let at = LAb {
                    manager: r.manager,
                    shared,
                    aux: r.aux,
                    strings,
                    c: r.c,
                    h: r.h,
                    fock: &matrices,
                    rdm1: part(&point.rdms[0], 0, a * a),
                    rdm2: part(&point.rdms[1], 0, a.pow(4)),
                    root: r.vector,
                    s_x,
                    h_x,
                    metric: r.metric,
                    m1,
                    e_core,
                    into: &into,
                    z: &h_z[..size],
                };
                l_ab(held, passes, scratch, &at, z_lxy)?;
            }
        }
        let (q_rows, keyed) = (&tangents.kept.q, tangents.kept.keyed);
        if let (Some(d), Product::Qd(qd)) = (&tangents.dynamic, &product) {
            d.corrections(
                r.view,
                (q_rows, keyed),
                qd,
                &mut self.out.parts[11 * x * x..],
            )?;
        }
        // The product and the rotation terms, taken along the coordinates'
        // stacks, back in Cartesians; the Z terms' are Cartesian.
        if keyed {
            to_cartesian(q_rows, &mut self.out.parts[3 * x * x..8 * x * x]);
        }
        self.out.report = report(&product, tangents.mix, &tangents.found, zeta_shares);
        Ok(())
    }
}
