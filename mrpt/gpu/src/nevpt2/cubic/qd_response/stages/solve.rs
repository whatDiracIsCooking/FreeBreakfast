//! Holds [`qd_response`](super::super::qd_response())'s stages 4 to 6:
//! the shares and b^A, the solve, and the parts.
//!
//! [`Line::shares`] is the packed multipliers, Z's share and the states'
//! shares, a method each, then b^A.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::{scope, turn_read};
use fb_mcscf::third_derivative::{self, Rotations, ThirdDerivative};
use fb_mcscf::zvector::{BlockSpans, rotating_pairs};

use super::super::dynamic::{ShareEnds, ShareInputs};
use super::super::parts::{Inputs as PartInputs, Tenants as PartTenants, parts};
use super::super::{GPU0, equal_rotations, expand, project};
use super::{
    Adjoint, BodySpans, Carried, Ends, Extents, Integrals, Line, Out, Product, ShareSpans, Solved,
    Sourced,
};
use crate::nevpt2::cubic_response::qd_dynamic_solve::qd_dynamic_solve;
use crate::nevpt2::cubic_response::qd_pairs_share::{QdPairsShare, qd_pairs_share};
use crate::nevpt2::cubic_response::qd_solve::qd_solve;
use crate::nevpt2::cubic_response::qd_source::qd_source;
use crate::nevpt2::cubic_response::qd_z_share::qd_z_share;
use crate::nevpt2::cubic_response::rho_share::{QdRhoShare, rho_share};
use crate::nevpt2::cubic_response::z_share::ZShare;

impl<'l> Line<'_, 'l, '_> {
    /// Stage 4: E_ρ's share at ρ = diag W, Z's and the pairs' at p_sr, and
    /// b^A, the CASSCF side's orbital rows expanded onto the Cartesians.
    pub(in super::super) fn shares(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        io: PinnedScratch<'l, f64>,
        adjoint: &mut Adjoint<'l>,
        integrals: &Integrals<'l>,
        spans: ShareSpans,
        product: Product,
    ) -> Result<(Sourced, PinnedScratch<'l, f64>)> {
        let _stage = scope!(info, "shares");
        let Extents {
            x, k, count, per, ..
        } = self.e;
        let rows = self.i.kept.1;
        let Product { n_share, mut omega } = product;
        let mut lambda = self.scratch.device(GPU0, spans.lambda);
        let io = self.multipliers(ends, io, &mut lambda)?;
        let z_share = self.z_share(ends, adjoint, integrals, &lambda, spans.op)?;
        let (rho, turned) = self.state_shares(ends, adjoint, &mut omega)?;
        let host = &mut *ends.host;
        // The CASSCF side's orbital rows: b^A's past N's share.
        for coordinate in 0..k {
            let at = coordinate * per;
            for l in 0..count {
                let joint = z_share.joint[at + l] + z_share.frame[at + l];
                host.kappa[coordinate * count + l] = rho.rows[at + l] + joint + turned.rows[at + l];
            }
        }
        let sources = &host.kappa;
        expand(
            rows,
            x,
            (count, |c, l| sources[c * count + l]),
            &mut host.shares,
        );
        let b = qd_source(n_share, &rho, &z_share, &turned);
        Ok((Sourced { b, omega }, io))
    }

    /// Packs the Lagrangian's (Z, {z_r}) into `lambda` on gpu0 and reads
    /// it to the host, Θ at the rotating pairs past it there.
    fn multipliers(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        lambda: &mut DeviceScratch<'l, f64>,
    ) -> Result<PinnedScratch<'l, f64>> {
        let i = self.i;
        let Extents {
            ny,
            count,
            cas,
            per,
            ..
        } = self.e;
        let (weights, _, _) = i.average;
        let (held, host) = (&mut *ends.held, &mut *ends.host);
        let (z_o, z_r) = i.lagrangian.z;
        let stream = held.gpu(GPU0).stream();
        stream.zero(&mut part_mut(lambda, 0, per))?;
        stream.copy_device(&mut part_mut(lambda, 0, count), &part(&z_o, 0, count))?;
        stream.copy_device(&mut part_mut(lambda, count, ny), &part(&z_r, 0, ny))?;
        io = turn_read!(stream.download(io, &part(&*lambda, 0, cas))?)?;
        host.lagrangian[..cas].copy_from_slice(&io[..cas]);
        let rotates = || rotating_pairs(weights);
        host.lagrangian[cas..].fill(0.0);
        let held_theta = (i.lagrangian.theta.iter().zip(rotates())).filter(|(_, rotates)| *rotates);
        for (to, (theta, _)) in host.lagrangian[cas..].iter_mut().zip(held_theta) {
            *to = *theta;
        }
        Ok(io)
    }

    /// Z's share by [`qd_z_share`], over the operator at the packed
    /// multipliers `lambda` and every pair's rotation.
    fn z_share(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        adjoint: &mut Adjoint<'l>,
        integrals: &Integrals<'l>,
        lambda: &DeviceScratch<'l, f64>,
        op: third_derivative::Spans,
    ) -> Result<ZShare> {
        let (i, strings, work_len) = (self.i, self.strings, self.work_len);
        let Extents {
            m,
            nc,
            a,
            m2,
            qm2,
            k,
            count,
            cas,
            per,
            ..
        } = self.e;
        let ((dims, _), manager) = (i.at, i.manager);
        let ([_, _, c_dot, kappa, _], _, _) = i.kept;
        let (weights, _, vectors) = i.average;
        let (c, h) = i.build;
        let Ends {
            held,
            relaxed,
            end,
            work,
            host,
            ..
        } = ends;
        let mut op = op.carve(self.scratch);
        let mut third = ThirdDerivative::with_rotations(
            manager,
            (dims, i.bases.0),
            held,
            (c, h),
            strings,
            (vectors, weights),
            part(lambda, 0, per),
            &mut op,
            Rotations::Every,
        )?;
        qd_z_share(
            held,
            (&mut third, &mut **relaxed),
            (&mut adjoint.sigma, strings),
            (m, nc, a),
            (
                vectors,
                (&host.lagrangian[..count], &host.lagrangian[count..cas]),
            ),
            (
                &part(&integrals.h_a, 0, k * m2),
                &part(&integrals.tau_a, 0, k * m2),
                &part(&integrals.w_a, 0, k * qm2),
            ),
            (kappa, c_dot),
            &mut part_mut(work, 0, work_len),
            &mut *end,
        )
    }

    /// E_ρ's share at ρ = diag W, at dynamic weights at the mix with the
    /// weights' own onto `omega`, and the pairs' at p_sr.
    fn state_shares(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        adjoint: &mut Adjoint<'l>,
        omega: &mut [f64],
    ) -> Result<(QdRhoShare, QdPairsShare)> {
        let (i, f, strings, work_len) = (self.i, self.i.f, self.strings, self.work_len);
        let Extents {
            m2,
            qm2,
            x,
            r,
            ny,
            dim,
            ..
        } = self.e;
        let ([h_dot, b_dot, c_dot, _, _], rows, _) = i.kept;
        let (weights, energies, _) = i.average;
        let sigma = &mut adjoint.sigma;
        let Ends {
            held,
            end,
            work,
            host,
            ..
        } = ends;
        let host = &mut **host;
        let rotates = || rotating_pairs(weights);
        let (rho, p): (Vec<f64>, Vec<f64>) = (
            (0..r).map(|s| i.w[s * r + s]).collect(),
            (0..r)
                .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
                .zip(i.lagrangian.theta.iter().zip(i.lagrangian.zeta))
                .zip(rotates())
                .map(|(((low, high), (theta, zeta)), rotates)| match rotates {
                    true => 2.0 * (weights[low] - weights[high]) * theta,
                    false => *zeta,
                })
                .collect(),
        );
        let rho = match &self.moving {
            None => rho_share(
                held.gpu(GPU0),
                f,
                (&host.h_mo[..m2], &host.b_mo[..qm2]),
                ((&host.roots[..ny], dim), &rho),
                (h_dot, b_dot, c_dot),
                (&mut *sigma, strings),
                (&mut part_mut(work, 0, work_len), &mut host.b_line),
                &mut *end,
            )?,
            Some((dynamic, kept)) => dynamic.shares(
                held.gpu(GPU0),
                &ShareInputs {
                    f,
                    energies,
                    rho: &rho,
                    kept,
                    rows,
                    x,
                    h_dot,
                    b_dot,
                    c_dot,
                    sets: strings,
                },
                omega,
                ShareEnds {
                    sigma: &mut *sigma,
                    scratch: &mut part_mut(work, 0, work_len),
                    end: &mut *end,
                    host,
                },
            )?,
        };
        let (at_point, at_roots) = (
            (&host.h_mo[..m2], &host.b_mo[..qm2]),
            (&host.roots[..ny], dim),
        );
        let turned = qd_pairs_share(
            held.gpu(GPU0),
            f,
            at_point,
            (at_roots, &p),
            (h_dot, b_dot, c_dot),
            (&mut *sigma, strings),
            (&mut part_mut(work, 0, work_len), &mut host.b_line),
            &mut *end,
        )?;
        Ok((rho, turned))
    }

    /// Stage 5: z^c,A, ζ^A and (Z, {z_r}, Θ)^A, under PC past the
    /// degenerate-pair records, written with b^A into `out`.
    pub(in super::super) fn solve<'o>(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        adjoint: &mut Adjoint<'l>,
        block: BlockSpans,
        sourced: &Sourced,
        out: Out<'o>,
    ) -> Result<Solved<'o>> {
        let _stage = scope!(info, "solve");
        let (i, f, strings, work_len) = (self.i, self.i.f, self.strings, self.work_len);
        let Extents {
            m2,
            qm2,
            k,
            ny,
            dim,
            count,
            cas,
            per,
            ..
        } = self.e;
        let (h_mo, b_mo, diagonal) = (self.h_mo, self.b_mo, self.diagonal);
        let (weights, energies, vectors) = i.average;
        let (eps, tolerance) = i.solve;
        let c_dot = i.kept.0[2];
        let (b, omega, records) = (&sourced.b, &sourced.omega, &self.records);
        let sigma = &mut adjoint.sigma;
        let Ends {
            held,
            relaxed,
            end,
            work,
            host_work,
            host,
            ..
        } = ends;
        let (at_point, at_roots) = (
            (&host.h_mo[..m2], &host.b_mo[..qm2]),
            (&host.roots[..ny], dim),
        );
        let rotates = || rotating_pairs(weights);
        let turned = equal_rotations(weights, at_roots, c_dot);
        let mut block = block.carve(self.scratch);
        let mut mu = Vec::new();
        let got = match &i.dynamic {
            None => qd_solve(
                held,
                (&mut block, &mut **relaxed),
                (diagonal, tolerance),
                f,
                ((&b.rows, &b.koo), eps, records.as_deref()),
                (energies, &turned),
                ((h_mo, b_mo), at_point, vectors),
                (&mut *sigma, strings),
                (&mut *end, &mut **host_work),
                &mut part_mut(work, 0, work_len),
            )?,
            Some(dynamic) => {
                let got = qd_dynamic_solve(
                    held,
                    (&mut block, &mut **relaxed),
                    (diagonal, tolerance),
                    f,
                    ((&b.rows, &b.koo, omega), eps, records.as_deref()),
                    (energies, dynamic.gradients, Some(dynamic.weights)),
                    ((h_mo, b_mo), at_point, vectors),
                    (&mut *sigma, strings),
                    (&mut *end, &mut **host_work),
                    &mut part_mut(work, 0, work_len),
                )?;
                mu = got.mu;
                let mut responses = got.responses;
                responses.residuals.extend(got.residuals);
                responses
            }
        };
        let Out {
            b: b_out,
            zc: zc_out,
            z: z_out,
        } = out;
        for c in 0..k {
            let column = &mut b_out[c * (per + m2)..(c + 1) * (per + m2)];
            column[..per].copy_from_slice(&b.rows[c * per..(c + 1) * per]);
            column[per..].copy_from_slice(&b.koo[c * m2..(c + 1) * m2]);
            let z = &mut z_out[c * per..(c + 1) * per];
            z[..count].copy_from_slice(&got.orbital[c * count..(c + 1) * count]);
            z[count..cas].copy_from_slice(&got.ci[c * ny..(c + 1) * ny]);
            for (values, kind) in [(&got.theta, true), (&got.zeta, false)] {
                let own = &values[c * (values.len() / k)..];
                let places = (z[cas..].iter_mut().zip(rotates())).filter(|(_, r)| *r == kind);
                places.zip(own).for_each(|((to, _), v)| *to = *v);
            }
        }
        zc_out.copy_from_slice(&got.zc[..k * m2]);
        Ok(Solved {
            got,
            mu,
            turned,
            zc: zc_out,
            z: z_out,
        })
    }

    /// Stage 6: the twelve parts by [`parts`] onto `into`, each then
    /// projected by P on every index; returns the product's raw
    /// asymmetry.
    pub(in super::super) fn parts(
        &self,
        ends: Ends<'_, '_, 'l, '_, '_>,
        io: PinnedScratch<'l, f64>,
        carried: Carried<'l>,
        solved: &Solved<'_>,
        spans: BodySpans,
        mut into: [&mut [f64]; 12],
    ) -> Result<f64> {
        let (i, scratch) = (self.i, self.scratch);
        let Extents { q, m2, x, .. } = self.e;
        let (_, _, vectors) = i.average;
        let ([_, _, _, kappa, kappa_nr], _, _) = i.kept;
        let Ends {
            held,
            relaxed,
            mut end,
            work,
            mut pc,
            host_work,
            host,
        } = ends;
        let Carried {
            integrals,
            adjoint,
            kept,
        } = carried;
        let Adjoint {
            mut sigma,
            zc,
            adjoint,
        } = adjoint;
        let asymmetry = parts(
            held,
            (i, &self.pairs),
            &PartInputs {
                fit: (i.metric, part(&integrals.m1, 0, 3 * q * q)),
                first: (&integrals.s_x[..], &integrals.h_x[..]),
                point: (self.h_mo, self.b_mo, vectors),
                zc: part(&zc, 0, m2),
                strings: self.strings,
                active: self.active,
                fock: self.fock,
                rdms: self.rdms,
                kappa: (kappa, kappa_nr),
                solved: (solved.zc, solved.z),
                turned: &solved.turned,
                mu: &solved.mu,
            },
            (
                PartTenants {
                    stacks: kept.stacks,
                    first: kept.first,
                    adjoint,
                    roots: spans.roots,
                    line: scratch.device(GPU0, spans.line),
                    h_line: Some(scratch.pinned(GPU0, spans.h_line)),
                    h_chunk: Some(scratch.pinned(GPU0, spans.h_chunk)),
                    work,
                },
                spans.body,
                scratch,
            ),
            (relaxed, &mut sigma),
            (io, &mut end, host_work),
            pc.as_mut(),
            into.each_mut().map(|p| &mut **p),
            host,
        )?;
        for part in into {
            project(part, &host.p, x, &mut host.next);
        }
        Ok(asymmetry)
    }
}
