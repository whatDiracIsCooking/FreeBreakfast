//! Solves a batch's pass at fixed weights: the rows up, the CI rows' w, the reduced orbital
//! rows, H̃'s columns, and λ_c and Θ back.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::LinearOperator;

use super::super::super::{GPU0, MAX_PRODUCTS};
use super::super::{BlockTenants, Lambda};
use super::{Batch, Extents, INNER_SHARE, Parts, Rows, System, UNREDUCED_SHARE, rotations};
use crate::relaxed_hessian::RelaxedHessian;
use crate::{OP_N, home};

impl BlockTenants<'_> {
    /// b and −y up, t on the host: the caller's rows on the first
    /// pass, the unreduced residual's after it (b = r_o, −y = −r_c,
    /// t = r_Θ, the solve's coordinates); Θ^w = −t / (E_s − E_r).
    pub(super) fn pass_rows(
        &mut self,
        held: &mut Held<'_>,
        rhs: Rows<'_>,
        weights: &[f64],
        at: Extents,
        batch: Batch,
        pass: usize,
    ) -> Status {
        let Extents { p, li, .. } = at;
        let Batch {
            kb,
            nk,
            lk,
            pb,
            kbi,
            ..
        } = batch;
        if pass == 0 {
            self.rows(held, rhs, weights, at, batch)?;
        } else {
            let Parts {
                b,
                minus,
                w,
                minus_y,
                t,
                y_theta,
                ..
            } = self.parts(at);
            let stream = held.gpu(GPU0).stream();
            stream.copy_device(&mut part_mut(b, 0, nk), &part(minus, 0, nk))?;
            held.gpu(GPU0).geam(
                OP_N,
                OP_N,
                li,
                kbi,
                -1.0,
                &part(w, 0, lk),
                li,
                0.0,
                &part(w, 0, lk),
                li,
                &mut part_mut(minus_y, 0, lk),
                li,
            )?;
            for (to, rotated) in t[..pb].iter_mut().zip(&y_theta[..pb]) {
                *to += rotated;
            }
        }
        let Parts {
            theta_w, t, gaps, ..
        } = self.parts(at);
        for j in 0..kb {
            for place in 0..p {
                theta_w[j * p + place] = -t[j * p + place] / gaps[place];
            }
        }
        Ok(())
    }

    /// The caller's right-hand side for the batch's columns in the solve's
    /// coordinates (`block`'s "The block solve"): b over the pairs and
    /// −y = −b_c,r / (2 w_r) over the CI rows, up through the host end, and
    /// t_sr = b_Θ,sr / (2 (w_r − w_s)) on the host.
    ///
    /// # Errors
    /// An upload's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took the host end
    /// with it.
    pub(super) fn rows(
        &mut self,
        held: &mut Held<'_>,
        rhs: Rows<'_>,
        weights: &[f64],
        at: Extents,
        batch: Batch,
    ) -> Status {
        let Parts {
            h_io,
            b,
            minus_y,
            t,
            ..
        } = self.parts(at);
        let (start, kb, n, full) = (batch.first, batch.kb, at.n, at.full);
        let (l, p) = (weights.len() * full, rotations(weights).count());
        let (nk, lk) = (n * kb, l * kb);
        let gpu = held.gpu(GPU0);
        let mut host = home(h_io, "block solve's reads");
        host[..nk].copy_from_slice(&rhs.orbital[start * n..][..nk]);
        host = turn_read!(gpu.stream().upload(&mut part_mut(b, 0, nk), host)?)?;
        for (at, (to, v)) in host[..lk].iter_mut().zip(&rhs.ci[start * l..]).enumerate() {
            *to = -v / (2.0 * weights[(at % l) / full]);
        }
        host = turn_read!(gpu.stream().upload(&mut part_mut(minus_y, 0, lk), host)?)?;
        *h_io = Some(host);
        for j in 0..kb {
            for (place, (_, low, high)) in rotations(weights).enumerate() {
                let at = j * p + place;
                t[at] = rhs.rotation[start * p + at] / (2.0 * (weights[low] - weights[high]));
            }
        }
        Ok(())
    }

    /// λ = the start, its unreduced residual the pass's.
    ///
    /// # Panics
    /// If `start` is none: the walk's own choice.
    pub(super) fn take_start(
        &mut self,
        held: &mut Held<'_>,
        start: Option<Rows<'_>>,
        at: Extents,
        batch: Batch,
    ) -> Status {
        let Parts {
            h_io,
            lambda_o,
            lambda_c,
            theta,
            ..
        } = self.parts(at);
        let Extents { n, l, p, .. } = at;
        let Batch {
            first, nk, lk, pb, ..
        } = batch;
        let Rows {
            orbital,
            ci,
            rotation,
        } = start.expect("a start");
        let gpu = held.gpu(GPU0);
        let mut host = home(h_io, "block solve's reads");
        host[..nk].copy_from_slice(&orbital[first * n..][..nk]);
        host = turn_read!(gpu.stream().upload(&mut part_mut(lambda_o, 0, nk), host)?)?;
        host[..lk].copy_from_slice(&ci[first * l..][..lk]);
        host = turn_read!(gpu.stream().upload(&mut part_mut(lambda_c, 0, lk), host)?)?;
        *h_io = Some(host);
        theta[..pb].copy_from_slice(&rotation[first * p..][..pb]);
        Ok(())
    }

    /// w = −(H₀ − E_r)⁻¹ P y_r: the coupled product's CI rows at
    /// x_o = 0 solved for −y, with no J/K call; whether the batch has CI rows back.
    pub(super) fn schur_rows(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        system: &System<'_>,
        at: Extents,
        batch: Batch,
        pass: usize,
    ) -> Result<bool> {
        let Parts { minus_y, w, .. } = self.parts(at);
        let l = at.l;
        let Batch { first, kb, lk, .. } = batch;
        let (rhs, tolerance) = (system.rhs, system.tolerance);
        let any_ci = pass > 0 || rhs.ci[first * l..][..lk].iter().any(|v| *v != 0.0);
        if any_ci {
            relaxed.respond(
                held,
                kb,
                &part(minus_y, 0, lk),
                &mut part_mut(w, 0, lk),
                UNREDUCED_SHARE * tolerance,
            )?;
        } else {
            held.gpu(GPU0).stream().zero(&mut part_mut(w, 0, lk))?;
        }
        Ok(any_ci)
    }

    /// −b̃ = −(b + H_oc (w + Θ^w)).
    pub(super) fn reduced(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        any_ci: bool,
        at: Extents,
        batch: Batch,
    ) -> Status {
        let Parts {
            b,
            minus,
            zeros,
            y_o,
            w,
            y_c,
            theta_w,
            y_theta,
            ..
        } = self.parts(at);
        let ni = at.ni;
        let Batch {
            kb,
            nk,
            lk,
            pb,
            kbi,
            ..
        } = batch;
        if any_ci || theta_w[..pb].iter().any(|v| *v != 0.0) {
            relaxed.apply_coupled(
                held,
                kb,
                (&part(zeros, 0, nk), &part(w, 0, lk), &theta_w[..pb]),
                (
                    &mut part_mut(y_o, 0, nk),
                    &mut part_mut(y_c, 0, lk),
                    &mut y_theta[..pb],
                ),
            )?;
        } else {
            held.gpu(GPU0).stream().zero(&mut part_mut(y_o, 0, nk))?;
        }
        held.gpu(GPU0).geam(
            OP_N,
            OP_N,
            ni,
            kbi,
            -1.0,
            &part(b, 0, nk),
            ni,
            -1.0,
            &part(y_o, 0, nk),
            ni,
            &mut part_mut(minus, 0, nk),
            ni,
        )?;
        Ok(())
    }

    /// λ_o: H̃ λ_o = −b̃, each column's products counted, H̃'s
    /// products bounding e_δ meanwhile (the last one's δ is λ_c's).
    pub(super) fn orbital_columns(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        tolerance: f64,
        at: Extents,
        batch: Batch,
        into: &mut Lambda<'_>,
    ) -> Status {
        let Parts {
            solver,
            minus,
            inverse,
            lambda_o,
            residuals,
            ..
        } = self.parts(at);
        let Batch { first, kb, nk, .. } = batch;
        relaxed.bound = INNER_SHARE * tolerance;
        relaxed.relax(true);
        let products = &mut into.products[first..first + kb];
        let mut counted = |held: &mut Held<'_>,
                           block: &[usize],
                           input: &Part<'_, f64>,
                           output: &mut PartMut<'_, f64>,
                           fp32: bool|
         -> Status {
            for &j in block {
                products[j] += 1;
            }
            relaxed.apply(held, block, input, output, fp32)
        };
        let solved = solver.solve(
            held,
            "the CP-CASSCF's columns",
            (&part(minus, 0, nk), &*inverse),
            &mut part_mut(lambda_o, 0, nk),
            (UNREDUCED_SHARE * tolerance, MAX_PRODUCTS, false),
            &mut residuals[..kb],
            &mut counted,
        );
        relaxed.bound = f64::INFINITY;
        relaxed.relax(false);
        solved?;
        Ok(())
    }

    /// λ_c = δ + w, and Θ off δ's part along the roots plus Θ^w:
    /// the last product was at λ_o, every column.
    pub(super) fn back_substitute(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        at: Extents,
        batch: Batch,
    ) -> Status {
        let Parts {
            w,
            lambda_c,
            y_c,
            theta_w,
            theta,
            along,
            ..
        } = self.parts(at);
        let Extents { l, r, p, li, .. } = at;
        let Batch { kb, lk, kbi, .. } = batch;
        let weights: &[f64] = relaxed.weights;
        for j in 0..kb {
            relaxed.delta(held, j, &mut part_mut(y_c, j * l, l), along)?;
            for (place, (_, low, high)) in rotations(weights).enumerate() {
                let at = j * p + place;
                theta[at] = 0.5 * (along[high + r * low] - along[low + r * high]) + theta_w[at];
            }
        }
        held.gpu(GPU0).geam(
            OP_N,
            OP_N,
            li,
            kbi,
            1.0,
            &part(y_c, 0, lk),
            li,
            1.0,
            &part(w, 0, lk),
            li,
            &mut part_mut(lambda_c, 0, lk),
            li,
        )?;
        Ok(())
    }
}
