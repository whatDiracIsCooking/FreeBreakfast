//! Checks a batch's λ on the unreduced equations: a refinement's sum, the coupled product,
//! each column's residual, and λ down into the caller's stacks.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::super::super::GPU0;
use super::super::{BlockTenants, Dynamic, Lambda};
use super::{Batch, Extents, Largest, Parts, Rows};
use crate::relaxed_hessian::RelaxedHessian;
use crate::{OP_N, OP_T, as_i32, as_i64, home};

impl<'a> BlockTenants<'a> {
    /// A refinement's λ is its correction's plus the passes' before,
    /// in the caller's stacks; the unreduced equations are the
    /// caller's rows again.
    pub(super) fn accumulate(
        &mut self,
        held: &mut Held<'_>,
        rhs: Rows<'_>,
        weights: &[f64],
        at: Extents,
        batch: Batch,
        into: &Lambda<'_>,
    ) -> Status {
        let Parts {
            minus,
            lambda_o,
            y_o,
            w,
            lambda_c,
            y_c,
            h_io,
            theta,
            ..
        } = self.parts(at);
        let Extents {
            n, l, p, ni, li, ..
        } = at;
        let Batch {
            first,
            nk,
            lk,
            pb,
            kbi,
            ..
        } = batch;
        let gpu = held.gpu(GPU0);
        let mut host = home(h_io, "block solve's reads");
        host[..nk].copy_from_slice(&into.orbital[first * n..][..nk]);
        host = turn_read!(gpu.stream().upload(&mut part_mut(y_o, 0, nk), host)?)?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            kbi,
            1.0,
            &part(lambda_o, 0, nk),
            ni,
            1.0,
            &part(y_o, 0, nk),
            ni,
            &mut part_mut(minus, 0, nk),
            ni,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(lambda_o, 0, nk), &part(minus, 0, nk))?;
        host[..lk].copy_from_slice(&into.ci[first * l..][..lk]);
        host = turn_read!(gpu.stream().upload(&mut part_mut(y_c, 0, lk), host)?)?;
        *h_io = Some(host);
        gpu.geam(
            OP_N,
            OP_N,
            li,
            kbi,
            1.0,
            &part(lambda_c, 0, lk),
            li,
            1.0,
            &part(y_c, 0, lk),
            li,
            &mut part_mut(w, 0, lk),
            li,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(lambda_c, 0, lk), &part(w, 0, lk))?;
        for (to, before) in theta[..pb].iter_mut().zip(&into.theta[first * p..]) {
            *to += before;
        }
        self.rows(held, rhs, weights, at, batch)
    }

    /// The unreduced equations at λ: A λ (with G W′ Gᵀ λ_o), one coupled
    /// product.
    pub(super) fn unreduced(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        dynamic: Option<&Dynamic<'_>>,
        at: Extents,
        batch: Batch,
    ) -> Status {
        let Parts {
            lambda_o,
            y_o,
            lambda_c,
            y_c,
            dots,
            h_io,
            y_theta,
            theta,
            w_prime,
            c,
            ..
        } = self.parts(at);
        let Extents { r, ni, ri, .. } = at;
        let Batch {
            kb,
            nk,
            lk,
            pb,
            kbi,
            ..
        } = batch;
        relaxed.apply_coupled(
            held,
            kb,
            (&part(lambda_o, 0, nk), &part(lambda_c, 0, lk), &theta[..pb]),
            (
                &mut part_mut(y_o, 0, nk),
                &mut part_mut(y_c, 0, lk),
                &mut y_theta[..pb],
            ),
        )?;
        if let Some(d) = dynamic {
            let gpu = held.gpu(GPU0);
            gpu.gemm(
                OP_T,
                OP_N,
                ri,
                kbi,
                ni,
                1.0,
                &d.gradients,
                ni,
                &part(lambda_o, 0, nk),
                ni,
                0.0,
                &mut part_mut(dots, 0, r * kb),
                ri,
            )?;
            let mut host = home(h_io, "block solve's reads");
            host = turn_read!(gpu.stream().download(host, &part(dots, 0, r * kb))?)?;
            for j in 0..kb {
                for row in 0..r {
                    c[j * r + row] = (0..r).map(|q| w_prime[row + r * q] * host[j * r + q]).sum();
                }
            }
            host[..r * kb].copy_from_slice(&c[..r * kb]);
            host = turn_read!(gpu.stream().upload(&mut part_mut(dots, 0, r * kb), host)?)?;
            *h_io = Some(host);
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                kbi,
                ri,
                1.0,
                &d.gradients,
                ni,
                &part(dots, 0, r * kb),
                ri,
                1.0,
                &mut part_mut(y_o, 0, nk),
                ni,
            )?;
        }
        Ok(())
    }

    /// The unreduced residual A λ + b over the orbital and the CI rows,
    /// each column's squared norms into the dots.
    pub(super) fn norms(&mut self, held: &mut Held<'_>, at: Extents, batch: Batch) -> Status {
        let Parts {
            b,
            minus,
            y_o,
            minus_y,
            w,
            y_c,
            dots,
            ..
        } = self.parts(at);
        let Extents { n, l, ni, li, .. } = at;
        let Batch {
            kb, nk, lk, kbi, ..
        } = batch;
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            kbi,
            1.0,
            &part(y_o, 0, nk),
            ni,
            1.0,
            &part(b, 0, nk),
            ni,
            &mut part_mut(minus, 0, nk),
            ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            li,
            kbi,
            1.0,
            &part(y_c, 0, lk),
            li,
            -1.0,
            &part(minus_y, 0, lk),
            li,
            &mut part_mut(w, 0, lk),
            li,
        )?;
        for (at, (of, len)) in [(&*minus, n), (&*w, l)].into_iter().enumerate() {
            let every = part(of, 0, len * kb);
            gpu.gemm_strided_batched(
                OP_T,
                OP_N,
                1,
                1,
                as_i32(len)?,
                1.0,
                &every,
                as_i32(len)?,
                as_i64(len)?,
                &every,
                as_i32(len)?,
                as_i64(len)?,
                0.0,
                &mut part_mut(dots, at * kb, kb),
                1,
                1,
                kbi,
            )?;
        }
        Ok(())
    }

    /// Each column's unreduced residual into `into`, the norms read; the
    /// host end, still out, and the largest column back.
    ///
    /// # Errors
    /// `Divergence` naming a column whose residual is above `ceiling` or
    /// NaN; the read's failure.
    pub(super) fn judge(
        &mut self,
        held: &mut Held<'_>,
        at: Extents,
        batch: Batch,
        ceiling: f64,
        into: &mut Lambda<'_>,
    ) -> Result<(PinnedScratch<'a, f64>, Largest)> {
        let Parts {
            dots,
            h_io,
            y_theta,
            t,
            residuals,
            ..
        } = self.parts(at);
        let p = at.p;
        let Batch { first, kb, .. } = batch;
        let gpu = held.gpu(GPU0);
        let host = home(h_io, "block solve's reads");
        let host = turn_read!(gpu.stream().download(host, &part(dots, 0, 2 * kb))?)?;
        // The largest column and its rows' parts, orbital, CI and
        // rotation, for the pass's line.
        let mut largest = Largest {
            column: first,
            residual: f64::NEG_INFINITY,
            rows: [0.0; 3],
        };
        for j in 0..kb {
            let rotation: f64 = (0..p)
                .map(|q| (y_theta[j * p + q] + t[j * p + q]).powi(2))
                .sum();
            let residual = (host[j] + host[kb + j] + rotation).sqrt();
            if residual > largest.residual {
                largest = Largest {
                    column: first + j,
                    residual,
                    rows: [host[j], host[kb + j], rotation],
                };
            }
            into.residuals[first + j] = residual;
            if residual.is_nan() || residual > ceiling {
                *h_io = Some(host);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "f32's digits print a tolerance's sum as 1.1e-5"
                )]
                let ceiling = ceiling as f32;
                return Err(Error::divergence(format!(
                    "mcscf: the CP-CASSCF's column {}: its unreduced residual {residual:.3e} \
                 is above {ceiling:e}, H̃'s true residual {:.3e} (a saddle \
                 an inner CI solve stopped on, or a singular H̃)",
                    first + j,
                    residuals[j]
                )));
            }
        }
        Ok((host, largest))
    }

    /// λ down into the caller's stacks, through the host end `host`, home
    /// after.
    pub(super) fn lambda_down(
        &mut self,
        held: &mut Held<'_>,
        host: PinnedScratch<'a, f64>,
        at: Extents,
        batch: Batch,
        into: &mut Lambda<'_>,
    ) -> Status {
        let Parts {
            lambda_o,
            lambda_c,
            h_io,
            theta,
            ..
        } = self.parts(at);
        let Extents { n, l, p, .. } = at;
        let Batch {
            first, nk, lk, pb, ..
        } = batch;
        let gpu = held.gpu(GPU0);
        let host = turn_read!(gpu.stream().download(host, &part(lambda_o, 0, nk))?)?;
        into.orbital[first * n..][..nk].copy_from_slice(&host[..nk]);
        let host = turn_read!(gpu.stream().download(host, &part(lambda_c, 0, lk))?)?;
        into.ci[first * l..][..lk].copy_from_slice(&host[..lk]);
        *h_io = Some(host);
        into.theta[first * p..][..pb].copy_from_slice(&theta[..pb]);
        Ok(())
    }
}
